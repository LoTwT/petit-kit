//! Task execution context bridging causal frame capture, guarded input orchestration,
//! interruptible sleeps, and bounded asynchronous UID-masked diagnostics.
//!
//! ## Fishing Input Hard Constraints
//! 1. **3D pointer-lock prohibition on `MoveAbs`**: While the game is in 3D pointer-lock mode
//!    (aiming / casting / reeling), callers MUST NEVER use `click_left`, `drag_left`, or
//!    `InputAction::MouseLeftDown(pt)` because those inject an absolute cursor move (`MoveAbs`).
//!    Always use [`TaskContext::set_held_inputs`] or [`TaskContext::with_mouse_left_held`] (which
//!    dispatches pure `MOUSEEVENTF_LEFTDOWN` / `MOUSEEVENTF_LEFTUP` without `MoveAbs`).
//! 2. **Red-line reel fast-release exception**: Fast left-mouse releases during fishing tension
//!    red-line protection (~45 ms / `>= 2` frames) are an explicit exception to
//!    `MIN_KEY_PULSE_MS = 70` and are controlled via `set_held_inputs` / `with_mouse_left_held`
//!    (whose pure-release path is exempt from single-frame `DEFAULT_INTENT_TTL` expiration).

use crate::game::{ClientPoint, LogicalKey, RefPoint};
use crate::platform::{
    Clock, Frame, FrameSource, HeldInputs, InputAction, InputController, InputIntent,
    MIN_KEY_PULSE_MS,
};
use crate::runtime::config::{AssetPaths, DEFAULT_FREEZE_THRESHOLD_MS};
use crate::runtime::diagnostics::{DiagBox, DiagDrawFn, DiagnosticRequest, DiagnosticWriter};
use crate::runtime::telemetry::TaskTelemetry;
use crate::runtime::{validate_intent, RuntimeError, StopReason, StopSignal};
use crate::tasks::cooking::vision::CookingVision;
use crate::tasks::fishing::FishingLedgerStore;
use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Default number of intermediate frames skipped after an action to align with ~90 ms
/// game/DWM rendering latency (at ~32 fps, 3 frames ≈ 94 ms).
pub const DEFAULT_ACTION_SKIP_FRAMES: usize = 3;

/// Default intent validity TTL for orchestrated actions (`click_*`, `key_tap`, `drag_left`, `set_held_inputs`).
pub const DEFAULT_INTENT_TTL: Duration = Duration::from_millis(250);

/// Maximum horizontal relative mouse delta per [`TaskContext::move_rel`] call (3D camera).
pub const MAX_MOVE_REL_DX: i32 = 600;

/// Maximum vertical relative mouse delta per [`TaskContext::move_rel`] call (3D camera, aligned with MaaPetit `|dy| <= 300`).
pub const MAX_MOVE_REL_DY: i32 = 300;

/// Continuation TTL window for [`TaskContext::move_rel`] multi-step 3D camera gestures so
/// sequences longer than `DEFAULT_INTENT_TTL` (e.g. `7 × (0, 200)` @ 30 ms pitch reset or
/// continuous aiming servos) do not falsely expire while still bounding truly frozen streams.
const MOVE_REL_CONTINUATION_TTL: Duration = Duration::from_millis(DEFAULT_FREEZE_THRESHOLD_MS);

/// Structured reason why a pre-emit guard hook blocked a press-class input action.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EmitBlockReason {
    HighQualityModal { detail: String },
    Other(String),
}

impl fmt::Display for EmitBlockReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::HighQualityModal { detail } => write!(f, "high_quality_modal: {detail}"),
            Self::Other(msg) => write!(f, "{msg}"),
        }
    }
}

/// Decision returned by a pre-emit guard hook before any press-class input is sent to HAL.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EmitGuardDecision {
    Allow,
    Abort(EmitBlockReason),
}

/// Returns `true` strictly for press/initiation actions gated by `PreEmitHook`.
/// Releases (`*Up`, `ReleaseAll`) and cursor movements (`MoveAbs`, `MoveRel3d`) ALWAYS bypass
/// pre-emit hooks so a late popup can never cause stuck keys or block drag/cursor-park recovery.
pub fn is_press_action(action: &InputAction) -> bool {
    matches!(
        action,
        InputAction::MouseLeftDown(_)
            | InputAction::MouseRightDown(_)
            | InputAction::KeyDown(_)
    )
}

/// Hook evaluated against the newest available frame immediately prior to emitting an input action
/// (e.g., Stage 1 high-quality ingredient confirmation popup interception).
pub type PreEmitHook = Arc<dyn Fn(&Frame, &InputAction) -> EmitGuardDecision + Send + Sync>;

/// Phase-label callback allowing a running task to update `EnginePhase::Running { phase_label, .. }`.
pub type PhaseUpdater = Arc<dyn Fn(&str) + Send + Sync>;

/// Telemetry callback allowing a running task to publish [`TaskTelemetry`] into `EngineStatus`.
pub type TelemetryUpdater = Arc<dyn Fn(TaskTelemetry) + Send + Sync>;

/// RAII cleanup guard covering a multi-step orchestrated press/hold gesture.
/// If any intermediate step OR the final release (`MouseLeftUp`/`MouseRightUp`/`KeyUp`) fails
/// or unwinds, `Drop` unconditionally calls `input.emergency_release_all()` so no key/button sticks.
struct PressReleaseGuard<'a> {
    input: &'a dyn InputController,
    active: bool,
}

impl<'a> PressReleaseGuard<'a> {
    fn arm(input: &'a dyn InputController) -> Self {
        Self {
            input,
            active: true,
        }
    }

    fn complete(mut self) {
        self.active = false;
    }
}

impl Drop for PressReleaseGuard<'_> {
    fn drop(&mut self) {
        if self.active {
            self.input.emergency_release_all();
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum HeldTarget {
    Key(LogicalKey),
    MouseLeft,
}

impl HeldTarget {
    fn is_held(self, held: &HeldInputs) -> bool {
        match self {
            Self::Key(key) => held.keys.contains(&key),
            Self::MouseLeft => held.left_mouse,
        }
    }

    fn press_action(self) -> InputAction {
        match self {
            Self::Key(key) => InputAction::KeyDown(key),
            Self::MouseLeft => InputAction::MouseLeftDown(ClientPoint { x: 0, y: 0 }),
        }
    }
}

#[derive(Debug, Default, Clone, Copy)]
struct HeldScopeEntry {
    active_count: usize,
    owned_by_scopes: bool,
}

/// RAII cleanup guard for compound hold scopes (`with_key_held` / `with_mouse_left_held`).
/// Tracks active overlapping/nested scopes via `TaskContext::held_scopes` and guarantees release
/// when the final owning scope exits across normal return, `Err`, or panic unwind; falls back
/// immediately to `input.emergency_release_all()` if normal release fails.
struct HeldInputGuard<'a> {
    ctx: &'a TaskContext,
    source_frame: &'a Frame,
    target: HeldTarget,
    active: bool,
}

impl<'a> HeldInputGuard<'a> {
    fn arm(ctx: &'a TaskContext, source_frame: &'a Frame, target: HeldTarget) -> Self {
        Self {
            ctx,
            source_frame,
            target,
            active: true,
        }
    }

    fn release_now(&mut self) -> Result<(), RuntimeError> {
        if !self.active {
            return Ok(());
        }
        self.active = false;
        self.ctx.release_held_scope(self.target, self.source_frame)
    }
}

impl Drop for HeldInputGuard<'_> {
    fn drop(&mut self) {
        if self.active {
            let _ = self.release_now();
        }
    }
}

/// Per-run context passed into every task state machine.
pub struct TaskContext {
    run_id: u64,
    frames: Arc<dyn FrameSource>,
    input: Arc<dyn InputController>,
    stop: Arc<StopSignal>,
    clock: Arc<dyn Clock>,
    diagnostics: Arc<DiagnosticWriter>,
    asset_paths: AssetPaths,
    preloaded_cooking_vision: Option<Arc<CookingVision>>,
    fishing_ledger: Option<Arc<FishingLedgerStore>>,
    pre_emit_hooks: Mutex<Vec<PreEmitHook>>,
    held_scopes: Mutex<HashMap<HeldTarget, HeldScopeEntry>>,
    phase_updater: Option<PhaseUpdater>,
    telemetry_updater: Option<TelemetryUpdater>,
}

impl TaskContext {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        run_id: u64,
        frames: Arc<dyn FrameSource>,
        input: Arc<dyn InputController>,
        stop: Arc<StopSignal>,
        clock: Arc<dyn Clock>,
        diagnostics: Arc<DiagnosticWriter>,
        phase_updater: Option<PhaseUpdater>,
    ) -> Self {
        Self {
            run_id,
            frames,
            input,
            stop,
            clock,
            diagnostics,
            asset_paths: AssetPaths::default(),
            preloaded_cooking_vision: None,
            fishing_ledger: None,
            pre_emit_hooks: Mutex::new(Vec::new()),
            held_scopes: Mutex::new(HashMap::new()),
            phase_updater,
            telemetry_updater: None,
        }
    }

    pub fn with_asset_paths(mut self, asset_paths: AssetPaths) -> Self {
        self.asset_paths = asset_paths;
        self
    }

    pub fn with_preloaded_cooking_vision(mut self, vision: Option<Arc<CookingVision>>) -> Self {
        self.preloaded_cooking_vision = vision;
        self
    }

    pub fn with_telemetry_updater(mut self, updater: Option<TelemetryUpdater>) -> Self {
        self.telemetry_updater = updater;
        self
    }

    pub fn with_fishing_ledger(mut self, ledger: Option<Arc<FishingLedgerStore>>) -> Self {
        self.fishing_ledger = ledger;
        self
    }

    pub fn preloaded_cooking_vision(&self) -> Option<Arc<CookingVision>> {
        self.preloaded_cooking_vision.clone()
    }

    pub fn fishing_ledger(&self) -> Option<&Arc<FishingLedgerStore>> {
        self.fishing_ledger.as_ref()
    }

    pub fn asset_paths(&self) -> &AssetPaths {
        &self.asset_paths
    }

    /// Return the target game window's live native handle (`HWND` on Windows) when available.
    pub fn target_hwnd(&self) -> Option<isize> {
        self.input
            .live_window_state()
            .ok()
            .map(|w| w.hwnd)
            .filter(|&h| h != 0)
    }

    pub fn clock(&self) -> &Arc<dyn Clock> {
        &self.clock
    }

    pub fn run_id(&self) -> u64 {
        self.run_id
    }

    pub fn now(&self) -> Instant {
        self.clock.now()
    }

    /// Wall-clock Unix timestamp in milliseconds derived from `self.clock`.
    pub fn system_time_ms(&self) -> u64 {
        self.clock.system_time_ms()
    }

    pub fn is_stopped(&self) -> bool {
        self.stop.is_stopped()
    }

    pub fn stop_reason(&self) -> Option<StopReason> {
        self.stop.reason()
    }

    pub fn set_phase_label(&self, label: &str) {
        if let Some(ref updater) = self.phase_updater {
            updater(label);
        }
    }

    /// Publish an updated live [`TaskTelemetry`] snapshot to `EngineStatus.telemetry`.
    pub fn update_telemetry(&self, telemetry: TaskTelemetry) {
        if let Some(ref updater) = self.telemetry_updater {
            updater(telemetry);
        }
    }

    /// Register a pre-emit guard hook checked before every input action.
    /// If any registered hook returns `EmitGuardDecision::Abort(reason)`, emission is refused.
    pub fn register_pre_emit_hook(&self, hook: PreEmitHook) {
        self.pre_emit_hooks
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(hook);
    }

    /// Read the latest frame idempotently (does not pop or advance replay cursor).
    pub fn latest_frame(&self) -> Option<Arc<Frame>> {
        self.frames.latest_frame()
    }

    /// Wait for a frame with strictly higher sequence number (`frame.seq > prev_seq`).
    /// If the frame source wakes early because `StopSignal` triggered, returns `RuntimeError::Stopped`.
    pub fn wait_frame_after_seq(
        &self,
        prev_seq: u64,
        timeout: Duration,
    ) -> Result<Arc<Frame>, RuntimeError> {
        if self.stop.is_stopped() {
            return Err(RuntimeError::Stopped(self.stop.reason()));
        }
        match self.frames.wait_frame_after_seq(prev_seq, timeout) {
            Ok(f) => Ok(f),
            Err(_) if self.stop.is_stopped() => Err(RuntimeError::Stopped(self.stop.reason())),
            Err(e) => Err(RuntimeError::Platform(e)),
        }
    }

    /// Wait for a frame captured strictly after `after`.
    /// If the frame source wakes early because `StopSignal` triggered, returns `RuntimeError::Stopped`.
    pub fn capture_fresh_after(
        &self,
        after: Instant,
        timeout: Duration,
    ) -> Result<Arc<Frame>, RuntimeError> {
        if self.stop.is_stopped() {
            return Err(RuntimeError::Stopped(self.stop.reason()));
        }
        match self.frames.capture_fresh_after(after, timeout) {
            Ok(f) => Ok(f),
            Err(_) if self.stop.is_stopped() => Err(RuntimeError::Stopped(self.stop.reason())),
            Err(e) => Err(RuntimeError::Platform(e)),
        }
    }

    /// Skip `skip_frames` intermediate frames (default `DEFAULT_ACTION_SKIP_FRAMES = 3` for ~90ms
    /// render latency at 32fps) and return the subsequent settled frame.
    ///
    /// With current frame `seq = N`:
    /// - `skip_frames = 0` returns the 1st newer frame (`seq > N`).
    /// - `skip_frames = 3` skips 3 newer frames and returns the 4th newer frame.
    pub fn after_action_frame(
        &self,
        skip_frames: usize,
        timeout: Duration,
    ) -> Result<Arc<Frame>, RuntimeError> {
        let deadline = self.clock.now() + timeout;
        let mut cur_seq = self.frames.latest_frame().map(|f| f.seq).unwrap_or(0);
        let mut last_frame: Option<Arc<Frame>> = None;

        for _ in 0..=skip_frames {
            if self.stop.is_stopped() {
                return Err(RuntimeError::Stopped(self.stop.reason()));
            }
            let remain = deadline.saturating_duration_since(self.clock.now());
            let next = match self.frames.wait_frame_after_seq(cur_seq, remain) {
                Ok(f) => f,
                Err(_) if self.stop.is_stopped() => {
                    return Err(RuntimeError::Stopped(self.stop.reason()));
                }
                Err(e) => return Err(RuntimeError::Platform(e)),
            };
            cur_seq = next.seq;
            last_frame = Some(next);
        }

        last_frame.ok_or_else(|| {
            RuntimeError::Platform(crate::platform::PlatformError::FrozenFrame(timeout))
        })
    }

    /// Sleep for `dur`, waking immediately if `StopSignal` triggers.
    /// Returns `Ok(())` if the full duration elapsed, or `Err(RuntimeError::Stopped(_))` if interrupted.
    pub fn sleep_interruptible(&self, dur: Duration) -> Result<(), RuntimeError> {
        if self.clock.wait_interruptible(&self.stop, dur) {
            Err(RuntimeError::Stopped(self.stop.reason()))
        } else {
            Ok(())
        }
    }

    fn run_pre_emit_hooks(
        &self,
        source_frame: &Frame,
        action: &InputAction,
    ) -> Result<(), RuntimeError> {
        // Pre-emit hooks ONLY gate press/initiation actions (`MouseLeftDown`, `MouseRightDown`,
        // `KeyDown`). Releases (`*Up`, `ReleaseAll`) and cursor movements (`MoveAbs`, `MoveRel3d`)
        // bypass hooks unconditionally to prevent stuck keys or stalled drags.
        if !is_press_action(action) {
            return Ok(());
        }
        let hooks: Vec<PreEmitHook> = self
            .pre_emit_hooks
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        if hooks.is_empty() {
            return Ok(());
        }
        let latest = self.frames.latest_frame();
        let frame_for_guard: &Frame = latest.as_deref().unwrap_or(source_frame);
        for hook in hooks {
            if let EmitGuardDecision::Abort(reason) = hook(frame_for_guard, action) {
                return Err(RuntimeError::EmitBlocked(reason));
            }
        }
        Ok(())
    }

    /// Emit one atomic HAL `InputAction` gated by:
    /// 1. `StopSignal`
    /// 2. Registered pre-emit guard hooks
    /// 3. Live `WindowState` + `validate_intent`
    /// 4. `InputController` armed gate + `io_lock` live OS checks
    pub fn emit(
        &self,
        action: InputAction,
        source_frame: &Frame,
        ttl: Duration,
    ) -> Result<(), RuntimeError> {
        if self.stop.is_stopped() {
            return Err(RuntimeError::Stopped(self.stop.reason()));
        }
        self.run_pre_emit_hooks(source_frame, &action)?;

        let window = self
            .input
            .live_window_state()
            .map_err(RuntimeError::Platform)?;
        let intent = InputIntent {
            run_id: self.run_id,
            source_frame: source_frame.seq,
            geometry_epoch: source_frame.geometry_epoch,
            expires_at: source_frame.captured_at + ttl,
            action,
        };
        validate_intent(&intent, self.run_id, &self.stop, &window, self.clock.now())?;
        self.input
            .execute_intent(&intent)
            .map_err(RuntimeError::Platform)
    }

    /// Emit the follow-up step of a multi-step orchestrated gesture (such as `MouseLeftUp` / `KeyUp`),
    /// preferring the latest frame if it shares the same `geometry_epoch` so long holds do not falsely
    /// trip the initial frame's short TTL while still preserving focus/stop/geometry-epoch safety.
    fn emit_continuation(
        &self,
        action: InputAction,
        source_frame: &Frame,
        elapsed_budget: Duration,
    ) -> Result<(), RuntimeError> {
        if let Some(latest) = self.frames.latest_frame() {
            if latest.geometry_epoch == source_frame.geometry_epoch {
                return self.emit(action, &latest, DEFAULT_INTENT_TTL + elapsed_budget);
            }
        }
        self.emit(action, source_frame, DEFAULT_INTENT_TTL + elapsed_budget)
    }

    /// Move the cursor to `pt` (in 1280×720 reference coordinates) without clicking.
    /// Used e.g. to park the cursor away from a button after clicking so hover highlights do not
    /// interfere with yellow-ratio or `dimmed` classification. Bypasses press-only `PreEmitHook`.
    pub fn move_ref(&self, pt: RefPoint, source_frame: &Frame) -> Result<(), RuntimeError> {
        let cp = pt.to_client(source_frame.width, source_frame.height);
        self.emit(InputAction::MoveAbs(cp), source_frame, DEFAULT_INTENT_TTL)
    }

    /// Emit a relative 3D camera mouse move (`InputAction::MoveRel3d { dx, dy }`), clamping
    /// `(dx, dy)` to `[-MAX_MOVE_REL_DX, MAX_MOVE_REL_DX]` × `[-MAX_MOVE_REL_DY, MAX_MOVE_REL_DY]`.
    ///
    /// Uses continuation semantics (preferring the latest frame sharing `source_frame.geometry_epoch`
    /// with a bounded continuation TTL) so multi-step pitch resets (e.g. `7 × (0, 200)` @ 30 ms)
    /// and continuous aiming servos are not falsely rejected by the 250 ms single-frame TTL while
    /// preserving `StopSignal`, `run_id`, focus, armed state, and `geometry_epoch` hard checks.
    pub fn move_rel(
        &self,
        dx: i32,
        dy: i32,
        source_frame: &Frame,
    ) -> Result<(), RuntimeError> {
        let action = InputAction::MoveRel3d {
            dx: dx.clamp(-MAX_MOVE_REL_DX, MAX_MOVE_REL_DX),
            dy: dy.clamp(-MAX_MOVE_REL_DY, MAX_MOVE_REL_DY),
        };
        if let Some(latest) = self.frames.latest_frame() {
            if latest.geometry_epoch == source_frame.geometry_epoch {
                return self.emit(action, &latest, MOVE_REL_CONTINUATION_TTL);
            }
        }
        self.emit(action, source_frame, MOVE_REL_CONTINUATION_TTL)
    }

    /// Atomically acquire a reference-counted hold scope for `target` without ever holding
    /// `held_scopes` across `PreEmitHook` callbacks or `body()`.
    ///
    /// Two-step lock-safe protocol:
    /// 1. Under `held_scopes`, check live `self.input.held_inputs()` (even when `active_count > 0`,
    ///    so a manual mid-body `set_held_inputs` release is detected and re-pressed). If `target`
    ///    is currently physically held, increment `active_count` (setting `owned_by_scopes = false`
    ///    only when `active_count` was `0`) and return immediately without duplicate press.
    /// 2. If `target` is NOT physically held, drop `held_scopes`, evaluate press-only
    ///    `PreEmitHook`s lock-free (eliminating reentrant-hook deadlock), then re-acquire
    ///    `held_scopes` and re-verify live held state: if still unheld, commit the press via
    ///    `commit_held_press_without_hooks` (enforcing `StopSignal`, TTL/epoch/focus `validate_intent`,
    ///    and HAL gate) and set `owned_by_scopes = true`, `active_count += 1` only upon success.
    fn acquire_held_scope<'a>(
        &'a self,
        target: HeldTarget,
        source_frame: &'a Frame,
    ) -> Result<HeldInputGuard<'a>, RuntimeError> {
        let mut pre_emit_checked = false;
        loop {
            if self.stop.is_stopped() {
                return Err(RuntimeError::Stopped(self.stop.reason()));
            }

            {
                let mut scopes = self
                    .held_scopes
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                let current = self.input.held_inputs();
                if target.is_held(&current) {
                    let entry = scopes.entry(target).or_default();
                    if entry.active_count == 0 {
                        entry.owned_by_scopes = false;
                    }
                    entry.active_count += 1;
                    return Ok(HeldInputGuard::arm(self, source_frame, target));
                }

                if pre_emit_checked {
                    let mut desired = current;
                    match target {
                        HeldTarget::Key(key) => {
                            desired.keys.insert(key);
                        }
                        HeldTarget::MouseLeft => {
                            desired.left_mouse = true;
                        }
                    }
                    if let Err(err) = self.commit_held_press_without_hooks(&desired, source_frame) {
                        if scopes.get(&target).is_some_and(|e| e.active_count == 0) {
                            scopes.remove(&target);
                        }
                        return Err(err);
                    }
                    let entry = scopes.entry(target).or_default();
                    entry.active_count += 1;
                    entry.owned_by_scopes = true;
                    return Ok(HeldInputGuard::arm(self, source_frame, target));
                }
            }

            // Evaluate `PreEmitHook`s strictly outside `held_scopes` to prevent reentrant deadlock.
            self.run_pre_emit_hooks(source_frame, &target.press_action())?;
            pre_emit_checked = true;
        }
    }

    /// Release one reference-counted hold scope under `held_scopes`.
    /// Only when `active_count` reaches `0` AND `owned_by_scopes == true` is `target` physically
    /// released (via atomic `release_held_inputs_ttl_exempt`, falling back to
    /// `emergency_release_all()` on failure). Keeping the short `held_scopes` lock across the
    /// non-sleeping HAL release prevents a concurrent entrant from racing with teardown.
    fn release_held_scope(
        &self,
        target: HeldTarget,
        source_frame: &Frame,
    ) -> Result<(), RuntimeError> {
        let mut scopes = self
            .held_scopes
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let should_release = match scopes.get_mut(&target) {
            Some(entry) if entry.active_count > 1 => {
                entry.active_count -= 1;
                false
            }
            Some(entry) => {
                let owned = entry.owned_by_scopes;
                scopes.remove(&target);
                owned
            }
            None => false,
        };
        if !should_release {
            return Ok(());
        }

        // Build an exact keep-mask retaining every input except `target`, then release atomically
        // inside HAL `io_lock` (`live_held ∩ keep`) so concurrent changes to other keys are
        // preserved and ZERO Down events can ever be synthesized.
        let mut keep = HeldInputs {
            keys: LogicalKey::ALL.into_iter().collect(),
            left_mouse: true,
            right_mouse: true,
        };
        match target {
            HeldTarget::Key(key) => {
                keep.keys.remove(&key);
            }
            HeldTarget::MouseLeft => {
                keep.left_mouse = false;
            }
        }
        if let Err(err) = self.release_held_inputs_ttl_exempt(&keep, source_frame) {
            self.input.emergency_release_all();
            return Err(err);
        }
        Ok(())
    }

    fn with_target_held<F, R>(
        &self,
        target: HeldTarget,
        source_frame: &Frame,
        body: F,
    ) -> Result<R, RuntimeError>
    where
        F: FnOnce() -> Result<R, RuntimeError>,
    {
        let mut guard = self.acquire_held_scope(target, source_frame)?;
        let body_res = body();
        let release_res = guard.release_now();
        match body_res {
            Ok(val) => {
                release_res?;
                Ok(val)
            }
            Err(err) => Err(err),
        }
    }

    /// Hold `key` via differential `set_held_inputs` for the duration of `body` and guarantee
    /// release via an RAII `Drop` guard across `Ok`, `Err`, and panic unwind (intended for e.g.
    /// holding `LogicalKey::ToolWheel` (`Tab`) while moving cursor and visually verifying slot).
    ///
    /// **Overlapping & nested scope reference counting**: per-target active scopes are tracked
    /// atomically under a short-held mutex (never held across `body()`). Simultaneous or nested
    /// callers emit at most one initial press, keep `key` held regardless of exit order until the
    /// final active scope exits, and never release a `key` that was already pre-held outside the
    /// scope group. If normal release fails, immediately triggers `input.emergency_release_all()`.
    pub fn with_key_held<F, R>(
        &self,
        key: LogicalKey,
        source_frame: &Frame,
        body: F,
    ) -> Result<R, RuntimeError>
    where
        F: FnOnce() -> Result<R, RuntimeError>,
    {
        self.with_target_held(HeldTarget::Key(key), source_frame, body)
    }

    /// Hold the left mouse button via differential `set_held_inputs` (NEVER injecting `MoveAbs`,
    /// safe in 3D pointer-lock aiming/reeling) for the duration of `body` and guarantee release
    /// via an RAII `Drop` guard across `Ok`, `Err`, and panic unwind.
    ///
    /// **Overlapping & nested scope reference counting**: per-target active scopes are tracked
    /// atomically under a short-held mutex (never held across `body()`). Simultaneous or nested
    /// callers emit at most one initial press, keep the left button held regardless of exit order
    /// until the final active scope exits, and never release a button that was already pre-held
    /// outside the scope group. If normal release fails, immediately triggers
    /// `input.emergency_release_all()`.
    pub fn with_mouse_left_held<F, R>(
        &self,
        source_frame: &Frame,
        body: F,
    ) -> Result<R, RuntimeError>
    where
        F: FnOnce() -> Result<R, RuntimeError>,
    {
        self.with_target_held(HeldTarget::MouseLeft, source_frame, body)
    }

    /// Orchestrated left click (`MouseLeftDown` -> `sleep_interruptible(MIN_KEY_PULSE_MS)` -> `MouseLeftUp`).
    /// Any failure after `MouseLeftDown` (including final `MouseLeftUp` rejection) triggers `emergency_release_all()`.
    pub fn click_left(&self, pt: RefPoint, source_frame: &Frame) -> Result<(), RuntimeError> {
        let cp = pt.to_client(source_frame.width, source_frame.height);
        let hold = Duration::from_millis(MIN_KEY_PULSE_MS);
        self.emit(
            InputAction::MouseLeftDown(cp),
            source_frame,
            DEFAULT_INTENT_TTL,
        )?;
        let guard = PressReleaseGuard::arm(&*self.input);
        self.sleep_interruptible(hold)?;
        self.emit_continuation(InputAction::MouseLeftUp, source_frame, hold)?;
        guard.complete();
        Ok(())
    }

    /// Orchestrated right click (`MouseRightDown` -> `sleep_interruptible(MIN_KEY_PULSE_MS)` -> `MouseRightUp`).
    /// Any failure after `MouseRightDown` (including final `MouseRightUp` rejection) triggers `emergency_release_all()`.
    pub fn click_right(&self, pt: RefPoint, source_frame: &Frame) -> Result<(), RuntimeError> {
        let cp = pt.to_client(source_frame.width, source_frame.height);
        let hold = Duration::from_millis(MIN_KEY_PULSE_MS);
        self.emit(
            InputAction::MouseRightDown(cp),
            source_frame,
            DEFAULT_INTENT_TTL,
        )?;
        let guard = PressReleaseGuard::arm(&*self.input);
        self.sleep_interruptible(hold)?;
        self.emit_continuation(InputAction::MouseRightUp, source_frame, hold)?;
        guard.complete();
        Ok(())
    }

    /// Orchestrated key tap enforcing at least `MIN_KEY_PULSE_MS` hold time via `sleep_interruptible`.
    /// Any failure after `KeyDown` (including final `KeyUp` rejection) triggers `emergency_release_all()`.
    pub fn key_tap(
        &self,
        key: LogicalKey,
        hold_ms: u64,
        source_frame: &Frame,
    ) -> Result<(), RuntimeError> {
        let hold = Duration::from_millis(hold_ms.max(MIN_KEY_PULSE_MS));
        self.emit(InputAction::KeyDown(key), source_frame, DEFAULT_INTENT_TTL)?;
        let guard = PressReleaseGuard::arm(&*self.input);
        self.sleep_interruptible(hold)?;
        self.emit_continuation(InputAction::KeyUp(key), source_frame, hold)?;
        guard.complete();
        Ok(())
    }

    /// Orchestrated left-button drag from `from` to `to` over `duration_ms` with an optional
    /// terminal hold `end_hold_ms` before releasing the left mouse button.
    /// Any failure after `MouseLeftDown` (including final `MouseLeftUp` rejection) triggers `emergency_release_all()`.
    pub fn drag_left(
        &self,
        from: RefPoint,
        to: RefPoint,
        duration_ms: u64,
        end_hold_ms: u64,
        source_frame: &Frame,
    ) -> Result<(), RuntimeError> {
        let start_cp = from.to_client(source_frame.width, source_frame.height);
        let end_cp = to.to_client(source_frame.width, source_frame.height);
        let total_budget = Duration::from_millis(duration_ms.saturating_add(end_hold_ms));

        self.emit(
            InputAction::MouseLeftDown(start_cp),
            source_frame,
            DEFAULT_INTENT_TTL,
        )?;
        let guard = PressReleaseGuard::arm(&*self.input);

        let steps = ((duration_ms / 16).max(1)) as usize;
        let step_dur = Duration::from_millis(duration_ms / steps as u64);
        for step in 1..=steps {
            if step_dur > Duration::ZERO {
                self.sleep_interruptible(step_dur)?;
            }
            let t = step as f64 / steps as f64;
            let cur = ClientPoint {
                x: (f64::from(start_cp.x) + (f64::from(end_cp.x - start_cp.x) * t)).round() as i32,
                y: (f64::from(start_cp.y) + (f64::from(end_cp.y - start_cp.y) * t)).round() as i32,
            };
            self.emit_continuation(InputAction::MoveAbs(cur), source_frame, total_budget)?;
        }

        if end_hold_ms > 0 {
            self.sleep_interruptible(Duration::from_millis(end_hold_ms))?;
        }

        self.emit_continuation(InputAction::MouseLeftUp, source_frame, total_budget)?;
        guard.complete();
        Ok(())
    }

    /// Release any held inputs NOT in `keep` atomically inside HAL `io_lock` (`live_held ∩ keep`),
    /// exempt from single-frame `DEFAULT_INTENT_TTL` expiration while still strictly validating
    /// `StopSignal`, `run_id`, `armed`, focus/minimized, and `geometry_epoch`. Never emits any Down event.
    fn release_held_inputs_ttl_exempt(
        &self,
        keep: &HeldInputs,
        source_frame: &Frame,
    ) -> Result<(), RuntimeError> {
        if self.stop.is_stopped() {
            return Err(RuntimeError::Stopped(self.stop.reason()));
        }
        let window = self
            .input
            .live_window_state()
            .map_err(RuntimeError::Platform)?;
        let now = self.clock.now();
        let effective_seq = self
            .frames
            .latest_frame()
            .filter(|f| f.geometry_epoch == source_frame.geometry_epoch)
            .map(|f| f.seq)
            .unwrap_or(source_frame.seq);
        let sentinel = InputIntent {
            run_id: self.run_id,
            source_frame: effective_seq,
            geometry_epoch: source_frame.geometry_epoch,
            expires_at: now,
            action: InputAction::ReleaseAll,
        };
        validate_intent(&sentinel, self.run_id, &self.stop, &window, now)?;
        self.input
            .release_held_inputs_not_in(self.run_id, source_frame.geometry_epoch, keep)
            .map_err(RuntimeError::Platform)
    }

    /// Validate `StopSignal`, live window state, and `DEFAULT_INTENT_TTL` and commit a press-capable
    /// `HeldInputs` update to HAL WITHOUT invoking `PreEmitHook`s (caller MUST have already run
    /// press-only hooks lock-free for every newly added input).
    fn commit_held_press_without_hooks(
        &self,
        desired: &HeldInputs,
        source_frame: &Frame,
    ) -> Result<(), RuntimeError> {
        if self.stop.is_stopped() {
            return Err(RuntimeError::Stopped(self.stop.reason()));
        }
        let window = self
            .input
            .live_window_state()
            .map_err(RuntimeError::Platform)?;
        let now = self.clock.now();
        let sentinel = InputIntent {
            run_id: self.run_id,
            source_frame: source_frame.seq,
            geometry_epoch: source_frame.geometry_epoch,
            expires_at: source_frame.captured_at + DEFAULT_INTENT_TTL,
            action: InputAction::ReleaseAll,
        };
        validate_intent(&sentinel, self.run_id, &self.stop, &window, now)?;
        self.input
            .set_held_inputs(self.run_id, source_frame.geometry_epoch, desired)
            .map_err(RuntimeError::Platform)
    }

    /// Reconcile held keys and left/right mouse buttons via differential update in `InputController`.
    ///
    /// - **3D pointer-lock safe**: left/right mouse transitions emit pure button down/up events
    ///   without injecting `MoveAbs`.
    /// - **Press-only `PreEmitHook`s**: evaluated strictly for newly added keys/buttons (never for
    ///   already-held or released inputs). On a mixed release+press call where a newly added press
    ///   is blocked by a hook, any requested releases are still safely applied via HAL's atomic
    ///   `release_held_inputs_not_in` before returning `Err(RuntimeError::EmitBlocked(_))` so
    ///   released keys/buttons never stick and reentrant releases can never be re-pressed.
    /// - **Pure-release TTL exemption**: when the diff contains NO newly added keys or mouse
    ///   buttons (including the downgraded release-only subset of a hook-blocked mixed call),
    ///   release executes via HAL `release_held_inputs_not_in` (`live_held ∩ keep` inside `io_lock`,
    ///   mathematically incapable of emitting any Down event) and is NEVER rejected by
    ///   `source_frame.captured_at + DEFAULT_INTENT_TTL`. `StopSignal`, `run_id`, `armed`,
    ///   focus/minimized, and `geometry_epoch` remain strictly enforced on both press and release
    ///   paths, and newly added presses still enforce `DEFAULT_INTENT_TTL`.
    pub fn set_held_inputs(
        &self,
        desired: &HeldInputs,
        source_frame: &Frame,
    ) -> Result<(), RuntimeError> {
        if self.stop.is_stopped() {
            return Err(RuntimeError::Stopped(self.stop.reason()));
        }

        let current = self.input.held_inputs();
        let keys_to_add: Vec<LogicalKey> = desired
            .keys
            .iter()
            .copied()
            .filter(|k| !current.keys.contains(k))
            .collect();
        let left_to_add = desired.left_mouse && !current.left_mouse;
        let right_to_add = desired.right_mouse && !current.right_mouse;
        let has_any_press = !keys_to_add.is_empty() || left_to_add || right_to_add;

        let mut press_block: Option<RuntimeError> = None;
        for key in keys_to_add {
            if let Err(err) = self.run_pre_emit_hooks(source_frame, &InputAction::KeyDown(key)) {
                press_block = Some(err);
                break;
            }
        }
        if press_block.is_none() && left_to_add {
            if let Err(err) = self.run_pre_emit_hooks(
                source_frame,
                &InputAction::MouseLeftDown(ClientPoint { x: 0, y: 0 }),
            ) {
                press_block = Some(err);
            }
        }
        if press_block.is_none() && right_to_add {
            if let Err(err) = self.run_pre_emit_hooks(
                source_frame,
                &InputAction::MouseRightDown(ClientPoint { x: 0, y: 0 }),
            ) {
                press_block = Some(err);
            }
        }

        if let Some(block_err) = press_block {
            let release_only = HeldInputs {
                keys: current
                    .keys
                    .intersection(&desired.keys)
                    .copied()
                    .collect(),
                left_mouse: current.left_mouse && desired.left_mouse,
                right_mouse: current.right_mouse && desired.right_mouse,
            };
            if release_only != current {
                self.release_held_inputs_ttl_exempt(&release_only, source_frame)?;
            }
            return Err(block_err);
        }

        if !has_any_press {
            return self.release_held_inputs_ttl_exempt(desired, source_frame);
        }

        self.commit_held_press_without_hooks(desired, source_frame)
    }

    /// Non-blocking enqueue of a diagnostic PNG (overlay boxes/draw callback applied BEFORE
    /// mandatory bottom-right UID masking and zero-byte verification).
    /// `filename` must be a single relative filename without `/` / `\` / `..`.
    /// Returns `true` if queued, `false` if invalid or dropped because the bounded queue is full.
    pub fn save_diagnostic(
        &self,
        filename: impl Into<String>,
        frame: Arc<Frame>,
        boxes: Vec<DiagBox>,
        draw: Option<DiagDrawFn>,
    ) -> bool {
        self.diagnostics.enqueue(DiagnosticRequest {
            filename: filename.into(),
            frame,
            boxes,
            draw,
            metadata_json: None,
        })
    }

    /// Non-blocking enqueue of a diagnostic PNG paired with an atomic sibling `.json` sidecar.
    pub fn save_diagnostic_with_metadata(
        &self,
        filename: impl Into<String>,
        frame: Arc<Frame>,
        boxes: Vec<DiagBox>,
        draw: Option<DiagDrawFn>,
        metadata_json: String,
    ) -> bool {
        self.diagnostics.enqueue(DiagnosticRequest {
            filename: filename.into(),
            frame,
            boxes,
            draw,
            metadata_json: Some(metadata_json),
        })
    }

    pub fn diagnostics_writer(&self) -> &Arc<DiagnosticWriter> {
        &self.diagnostics
    }
}

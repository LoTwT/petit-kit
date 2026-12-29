//! Zero-OCR fishing rod detection, active-rod reset, `Tab` tool-wheel switching,
//! 3D-safe line retraction, and top-down camera pitch reset.
//!
//! ## Hard 3D Pointer-Lock Invariant
//! Every helper in this module operates strictly in 3D pointer-lock mode and NEVER emits
//! `MoveAbs`, `click_left`, `drag_left`, or `MouseLeftDown(pt)`. All camera/wheel nudges use
//! [`TaskContext::move_rel`] and all button holds/taps use [`TaskContext::with_key_held`],
//! [`TaskContext::with_mouse_left_held`], and [`TaskContext::set_held_inputs`].

use crate::game::{LogicalKey, RefPoint};
use crate::platform::{Frame, HeldInputs, PlatformError, MIN_KEY_PULSE_MS};
use crate::runtime::{EmitBlockReason, RuntimeError, TaskContext};
use crate::tasks::fishing::guard::{
    resolve_stamina_emit_block, FishingPreEmitGuard, FishingStopGuard,
};
use crate::tasks::fishing::vision::FishingVision;
use crate::vision::cv::FrameView;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Canonical `1280×720` center of the radial `Tab` tool wheel.
pub const WHEEL_CENTER_XY: RefPoint = RefPoint::new(640, 360);

/// Default `1280×720` fishing-rod slot position on the radial tool wheel.
pub const WHEEL_ROD_DEFAULT_XY: RefPoint = RefPoint::new(642, 206);

/// Default per-frame capture wait timeout shared across fishing modules (`1200 ms`, strictly
/// below the `1500 ms` global freeze watchdog so brief inference/frame spikes do not abort tasks).
pub const DEFAULT_FISHING_FRAME_TIMEOUT_MS: u64 = 1200;

/// Default maximum attempts to switch to the fishing rod via the `Tab` tool wheel.
pub const DEFAULT_ROD_EQUIP_MAX_ATTEMPTS: usize = 3;

/// Default top-down camera pitch step count (aligned with MaaPetit `FishingModeConfig`).
pub const DEFAULT_PITCH_STEPS: usize = 12;

/// Default lightweight top-down pitch step count for recovery and periodic self-healing.
pub const DEFAULT_LIGHT_PITCH_STEPS: usize = 2;

/// Default per-step downward relative mouse delta (`dy > 0`, clamped by `MAX_MOVE_REL_DY = 300`).
pub const DEFAULT_PITCH_DY: i32 = 240;

/// Default inter-step delay during [`pitch_to_top_down`].
pub const DEFAULT_PITCH_STEP_DELAY_MS: u64 = 30;

/// Default final settle delay after [`pitch_to_top_down`].
pub const DEFAULT_PITCH_SETTLE_MS: u64 = 120;

/// Timing and retry configuration for [`ensure_fishing_rod_equipped`] and [`reset_active_rod`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RodEquipConfig {
    pub max_attempts: usize,
    pub active_reset_wait_ms: u64,
    pub wheel_open_wait_ms: u64,
    pub wheel_retry_wait_ms: u64,
    pub wheel_nudge_settle_ms: u64,
    pub release_settle_ms: u64,
    pub retry_cooldown_ms: u64,
    pub retract_timeout_ms: u64,
    pub retract_retries: usize,
    pub frame_timeout_ms: u64,
}

impl Default for RodEquipConfig {
    fn default() -> Self {
        Self {
            max_attempts: DEFAULT_ROD_EQUIP_MAX_ATTEMPTS,
            active_reset_wait_ms: 350,
            wheel_open_wait_ms: 280,
            wheel_retry_wait_ms: 220,
            wheel_nudge_settle_ms: 150,
            release_settle_ms: 420,
            retry_cooldown_ms: 200,
            retract_timeout_ms: 2400,
            retract_retries: 2,
            frame_timeout_ms: DEFAULT_FISHING_FRAME_TIMEOUT_MS,
        }
    }
}

/// Successful outcome of [`ensure_fishing_rod_equipped`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RodEquipOutcome {
    /// Fishing rod was already equipped in idle state.
    AlreadyEquipped,
    /// Fishing rod was in active aiming/cast state and was safely reset back to idle.
    ResetFromActive,
    /// Switched to the fishing rod via the `Tab` tool wheel and verified on a post-action frame.
    SwitchedViaWheel { attempts: usize },
}

/// Configuration for [`pitch_to_top_down`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PitchConfig {
    pub steps: usize,
    pub dy_step: i32,
    pub step_delay_ms: u64,
    pub settle_ms: u64,
}

impl Default for PitchConfig {
    fn default() -> Self {
        Self {
            steps: DEFAULT_PITCH_STEPS,
            dy_step: DEFAULT_PITCH_DY,
            step_delay_ms: DEFAULT_PITCH_STEP_DELAY_MS,
            settle_ms: DEFAULT_PITCH_SETTLE_MS,
        }
    }
}

impl PitchConfig {
    /// Lightweight 2-step top-down pitch self-healing config (recovery points & periodic backstop).
    pub const fn light() -> Self {
        Self {
            steps: DEFAULT_LIGHT_PITCH_STEPS,
            dy_step: 200,
            step_delay_ms: DEFAULT_PITCH_STEP_DELAY_MS,
            settle_ms: 80,
        }
    }
}

/// Returns `true` when the bottom-right HUD shows the idle overworld state (idle rod or `Tab`).
pub(crate) fn is_idle_hud(vision: &FishingVision, view: &FrameView<'_>) -> bool {
    vision.is_fishing_rod_equipped(view) || vision.is_tool_visible(view)
}

/// Returns `true` when the HUD is strictly idle AND does not display an active aiming/cast rod.
pub(crate) fn is_settled_idle_hud(vision: &FishingVision, view: &FrameView<'_>) -> bool {
    is_idle_hud(vision, view) && !vision.is_fishing_rod_active(view)
}

/// Maximum age of a cached `latest_frame` that may be reused directly to authorize new press
/// intents (well below `DEFAULT_INTENT_TTL = 250 ms`). Older frames trigger a fresh capture.
const FRESH_ACTION_FRAME_MAX_AGE: Duration = Duration::from_millis(80);

/// Obtain a fresh frame suitable for authorizing new input intents (reusing `latest_frame` only
/// when its age is within `FRESH_ACTION_FRAME_MAX_AGE`, otherwise waiting for a strictly newer
/// frame so multi-step pauses like `pitch_to_top_down` never hand stale frames to `validate_intent`).
pub(crate) fn current_or_fresh_frame(
    ctx: &TaskContext,
    timeout: Duration,
) -> Result<Arc<Frame>, RuntimeError> {
    if ctx.is_stopped() {
        return Err(RuntimeError::Stopped(ctx.stop_reason()));
    }
    if let Some(frame) = ctx.latest_frame() {
        if ctx.now().saturating_duration_since(frame.captured_at) <= FRESH_ACTION_FRAME_MAX_AGE {
            return Ok(frame);
        }
        return ctx.capture_fresh_after(frame.captured_at, timeout);
    }
    ctx.wait_frame_after_seq(0, timeout)
}

/// Sleep for `settle` (interruptible) and capture a causal frame whose verified timestamp is
/// strictly AFTER `action_done_at + settle` (not merely `action_done_at`), preventing frames
/// captured during the render-settle window from masquerading as settled post-action state.
pub(crate) fn sleep_and_capture_settled_after(
    ctx: &TaskContext,
    action_done_at: Instant,
    settle: Duration,
    timeout: Duration,
) -> Result<Arc<Frame>, RuntimeError> {
    let min_captured_at = action_done_at + settle;
    let sleep_dur = min_captured_at.saturating_duration_since(ctx.now());
    if !sleep_dur.is_zero() {
        ctx.sleep_interruptible(sleep_dur)?;
    }
    ctx.capture_fresh_after(min_captured_at, timeout)
}

/// Emit a pure 3D pointer-lock-safe left-mouse pulse (`>= MIN_KEY_PULSE_MS`) with ZERO `MoveAbs`.
pub(crate) fn tap_mouse_left_3d(
    ctx: &TaskContext,
    source_frame: &Frame,
    hold_ms: u64,
) -> Result<(), RuntimeError> {
    let hold = Duration::from_millis(hold_ms.max(MIN_KEY_PULSE_MS));
    ctx.with_mouse_left_held(source_frame, || ctx.sleep_interruptible(hold))
}

/// Retract an active cast line using a pure 3D left-mouse pulse (ZERO `MoveAbs`) and wait
/// for the idle HUD to return on settled causal frames.
///
/// **Hook-free convenience wrapper**: if a [`FishingPreEmitGuard`] is registered on `ctx`,
/// callers MUST use [`retract_cast_and_wait_with_guard`] so transient stamina alerts consume the
/// shared [`crate::tasks::fishing::guard::StaminaAlertEvent`] latch with its exact triggering
/// frame instead of falling back to `latest_frame()`.
pub fn retract_cast_and_wait(
    ctx: &TaskContext,
    vision: &FishingVision,
    timeout: Duration,
    retries: usize,
) -> Result<bool, RuntimeError> {
    retract_cast_and_wait_with_guard(ctx, vision, None, None, timeout, retries)
}

/// Guarded variant of [`retract_cast_and_wait`] sharing the consumable stamina alert context
/// (`guard` / `pre_emit_guard`) so any hook-caught stamina alert during retraction converts cleanly
/// into unified `SafetyStop` with its triggering-frame UID-masked diagnostic.
///
/// Always checks the latest HUD BEFORE every attempt (including attempt 0) so an already-idle rod
/// never receives a stray left-mouse pulse that would re-enter aiming/casting. During secondary
/// `Tab` fade-in settle verification, separates the settle window from the frame-capture budget
/// (`frame_timeout`) so normal ~30 FPS frame intervals never false-trigger `FrozenFrame`, while
/// still propagating real stop/capture/`FrameView` errors and rejecting re-activated rods.
pub fn retract_cast_and_wait_with_guard(
    ctx: &TaskContext,
    vision: &FishingVision,
    guard: Option<&FishingStopGuard>,
    pre_emit_guard: Option<&FishingPreEmitGuard>,
    timeout: Duration,
    retries: usize,
) -> Result<bool, RuntimeError> {
    let effective_pre = pre_emit_guard.or_else(|| guard.and_then(FishingStopGuard::pre_emit_guard));
    let attempts = retries.max(1);
    let frame_timeout = Duration::from_millis(DEFAULT_FISHING_FRAME_TIMEOUT_MS)
        .min(timeout.max(Duration::from_millis(100)));

    for _attempt in 0..attempts {
        if ctx.is_stopped() {
            return Err(RuntimeError::Stopped(ctx.stop_reason()));
        }
        if let Some(pre_hook) = effective_pre {
            if pre_hook.has_latched_stamina_alert() {
                pre_hook.check_latched_stamina_optional(ctx, guard)?;
            }
        }
        let mut pre = current_or_fresh_frame(ctx, frame_timeout)?;
        let pre_view =
            FrameView::new(&pre).map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;
        // Check idle HUD on EVERY attempt (including attempt 0) to prevent accidentally casting
        // from an already-idle rod.
        if is_settled_idle_hud(vision, &pre_view) {
            return Ok(true);
        }

        if let Some(pre_hook) = effective_pre.filter(|g| g.is_in_auto_eat_recovery()) {
            // During active `auto_eat` recovery, align to `latest_frame()` before binding the
            // single-use frame-bound retract permit and retry benign 1-frame live-capture seq
            // ticks (up to 3 times). If the hook rejects on the SAME seq (e.g. a newly appeared
            // dialogue), abort immediately without spinning so `auto_eat` converges to SafetyStop.
            const MAX_RETRACT_PERMIT_FRAME_RETRIES: usize = 3;
            let mut retracted_pulse_sent = false;
            let mut last_block_err: Option<RuntimeError> = None;
            for _retry in 0..MAX_RETRACT_PERMIT_FRAME_RETRIES {
                if ctx.is_stopped() {
                    return Err(RuntimeError::Stopped(ctx.stop_reason()));
                }
                if let Some(latest) = ctx.latest_frame() {
                    if latest.seq > pre.seq {
                        let latest_view = FrameView::new(&latest)
                            .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;
                        if is_settled_idle_hud(vision, &latest_view) {
                            return Ok(true);
                        }
                        pre = latest;
                    }
                }
                let retract_permit = pre_hook.allow_stamina_recovery_retract_for_frame(pre.seq);
                let tap_res = tap_mouse_left_3d(ctx, &pre, 80);
                drop(retract_permit);
                match tap_res {
                    Ok(()) => {
                        retracted_pulse_sent = true;
                        break;
                    }
                    Err(RuntimeError::EmitBlocked(EmitBlockReason::Other(ref msg)))
                        if msg == "fishing_retract_permit_mismatch" =>
                    {
                        let ticked = ctx.latest_frame().is_some_and(|f| f.seq > pre.seq);
                        last_block_err = Some(RuntimeError::EmitBlocked(EmitBlockReason::Other(
                            msg.clone(),
                        )));
                        if ticked {
                            continue;
                        }
                        break;
                    }
                    Err(err) => {
                        return Err(resolve_stamina_emit_block(
                            ctx,
                            guard,
                            effective_pre,
                            &pre,
                            err,
                        ));
                    }
                }
            }
            if !retracted_pulse_sent {
                return Err(last_block_err.unwrap_or_else(|| {
                    RuntimeError::EmitBlocked(EmitBlockReason::Other(
                        "fishing_retract_permit_mismatch".into(),
                    ))
                }));
            }
        } else if let Err(err) = tap_mouse_left_3d(ctx, &pre, 80) {
            return Err(resolve_stamina_emit_block(
                ctx,
                guard,
                effective_pre,
                &pre,
                err,
            ));
        }

        let retract_done_at = ctx.now();
        let deadline = retract_done_at + timeout;
        let mut poll_anchor = retract_done_at;
        while ctx.now() < deadline {
            if ctx.is_stopped() {
                return Err(RuntimeError::Stopped(ctx.stop_reason()));
            }
            let remain_before_sleep = deadline.saturating_duration_since(ctx.now());
            if remain_before_sleep.is_zero() {
                break;
            }
            let poll_settle = remain_before_sleep.min(Duration::from_millis(120));
            let min_captured_at = poll_anchor + poll_settle;
            let sleep_dur = min_captured_at.saturating_duration_since(ctx.now());
            if !sleep_dur.is_zero() {
                ctx.sleep_interruptible(sleep_dur)?;
            }
            let remain = deadline.saturating_duration_since(ctx.now());
            if remain.is_zero() {
                break;
            }
            let wait = remain.min(frame_timeout);
            let frame = match ctx.capture_fresh_after(min_captured_at, wait) {
                Ok(f) => f,
                Err(RuntimeError::Stopped(r)) => return Err(RuntimeError::Stopped(r)),
                Err(RuntimeError::Platform(PlatformError::FrozenFrame(_)))
                    if ctx.now() >= deadline =>
                {
                    break;
                }
                Err(err) => return Err(err),
            };
            poll_anchor = frame.captured_at;
            let view = FrameView::new(&frame)
                .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;
            if is_settled_idle_hud(vision, &view) {
                if vision.is_tool_visible(&view) {
                    if ctx.is_stopped() {
                        return Err(RuntimeError::Stopped(ctx.stop_reason()));
                    }
                    return Ok(true);
                }
                // Secondary settle verification while waiting for `Tab` badge to finish fading in:
                // separate the settle window (`settle_until`) from the capture budget
                // (`frame_timeout`) so normal ~30 FPS capture (~32 ms/frame) never false-triggers
                // `FrozenFrame` near window end, while still propagating real stop/device/capture
                // errors and rejecting re-activated rods.
                let settle_until = deadline.min(ctx.now() + Duration::from_millis(300));
                let mut still_idle = true;
                let mut settle_anchor = frame.captured_at;
                while ctx.now() < settle_until {
                    if ctx.is_stopped() {
                        return Err(RuntimeError::Stopped(ctx.stop_reason()));
                    }
                    let rem = settle_until.saturating_duration_since(ctx.now());
                    // Remaining tail is too short for another settle step; accept the already-
                    // verified idle HUD frames rather than starving capture_fresh_after.
                    if rem < Duration::from_millis(40) {
                        break;
                    }
                    let step = rem.min(Duration::from_millis(80));
                    let sf =
                        sleep_and_capture_settled_after(ctx, settle_anchor, step, frame_timeout)?;
                    if ctx.is_stopped() {
                        return Err(RuntimeError::Stopped(ctx.stop_reason()));
                    }
                    settle_anchor = sf.captured_at;
                    let sv = FrameView::new(&sf)
                        .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;
                    if !is_settled_idle_hud(vision, &sv) {
                        still_idle = false;
                        poll_anchor = sf.captured_at;
                        break;
                    }
                    if vision.is_tool_visible(&sv) {
                        if ctx.is_stopped() {
                            return Err(RuntimeError::Stopped(ctx.stop_reason()));
                        }
                        return Ok(true);
                    }
                }
                if still_idle {
                    if ctx.is_stopped() {
                        return Err(RuntimeError::Stopped(ctx.stop_reason()));
                    }
                    return Ok(true);
                }
            }
        }
    }
    Ok(false)
}

/// Safely reset a fishing rod left in active aiming or cast-in-water state back to idle equipped
/// state without emitting any `MoveAbs`.
///
/// **Hook-free convenience wrapper**: if a [`FishingPreEmitGuard`] is registered on `ctx`,
/// callers MUST use [`reset_active_rod_with_guard`] so transient stamina alerts consume the shared
/// latch with their exact triggering frame.
pub fn reset_active_rod(
    ctx: &TaskContext,
    vision: &FishingVision,
    cfg: &RodEquipConfig,
) -> Result<bool, RuntimeError> {
    reset_active_rod_with_guard(ctx, vision, None, None, cfg)
}

/// Guarded variant of [`reset_active_rod`] routing hook-caught stamina alerts through the shared
/// consumable safety context.
pub fn reset_active_rod_with_guard(
    ctx: &TaskContext,
    vision: &FishingVision,
    guard: Option<&FishingStopGuard>,
    pre_emit_guard: Option<&FishingPreEmitGuard>,
    cfg: &RodEquipConfig,
) -> Result<bool, RuntimeError> {
    if ctx.is_stopped() {
        return Err(RuntimeError::Stopped(ctx.stop_reason()));
    }
    let effective_pre = pre_emit_guard.or_else(|| guard.and_then(FishingStopGuard::pre_emit_guard));
    if let Some(pre_hook) = effective_pre {
        if pre_hook.has_latched_stamina_alert() {
            pre_hook.check_latched_stamina_optional(ctx, guard)?;
        }
    }
    let frame_timeout = Duration::from_millis(cfg.frame_timeout_ms.max(50));
    let cur = current_or_fresh_frame(ctx, frame_timeout)?;

    // Step 1: Pure TTL-exempt release of all held inputs (cancels held LMB aiming if active).
    ctx.set_held_inputs(&HeldInputs::empty(), &cur)?;
    let released_at = ctx.now();
    let chk = sleep_and_capture_settled_after(
        ctx,
        released_at,
        Duration::from_millis(cfg.active_reset_wait_ms),
        frame_timeout,
    )?;
    let chk_view =
        FrameView::new(&chk).map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;
    if vision.is_fishing_rod_equipped(&chk_view) && !vision.is_fishing_rod_active(&chk_view) {
        return Ok(true);
    }

    // Step 2: If the line is still cast in water (active rod or Tab hidden), retract with pure 3D pulse.
    if vision.is_fishing_rod_active(&chk_view) || !vision.is_tool_visible(&chk_view) {
        let retracted = retract_cast_and_wait_with_guard(
            ctx,
            vision,
            guard,
            pre_emit_guard,
            Duration::from_millis(cfg.retract_timeout_ms),
            cfg.retract_retries,
        )?;
        if !retracted {
            return Ok(false);
        }
        let retracted_at = ctx.now();
        let after = ctx.capture_fresh_after(retracted_at, frame_timeout)?;
        let after_view =
            FrameView::new(&after).map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;
        if vision.is_fishing_rod_equipped(&after_view) && !vision.is_fishing_rod_active(&after_view)
        {
            return Ok(true);
        }
    }

    Ok(false)
}

/// Ensure the fishing rod is equipped in idle state using zero-OCR vision and the `Tab` tool wheel.
///
/// **Hook-free convenience wrapper**: if a [`FishingPreEmitGuard`] is registered on `ctx`,
/// callers MUST use [`ensure_fishing_rod_equipped_with_guard`] so transient stamina alerts consume
/// the shared latch with their exact triggering frame.
pub fn ensure_fishing_rod_equipped(
    ctx: &TaskContext,
    vision: &FishingVision,
    cfg: &RodEquipConfig,
) -> Result<RodEquipOutcome, RuntimeError> {
    ensure_fishing_rod_equipped_with_guard(ctx, vision, None, None, cfg)
}

/// Guarded variant of [`ensure_fishing_rod_equipped`] sharing the consumable stamina alert context
/// (`guard` / `pre_emit_guard`) across `Tab` wheel holds and active-rod resets.
///
/// Uses [`sleep_and_capture_settled_after`] (`action_done_at + settle`) at every post-action check
/// so frames captured during render-settle windows are never accepted as settled state.
pub fn ensure_fishing_rod_equipped_with_guard(
    ctx: &TaskContext,
    vision: &FishingVision,
    guard: Option<&FishingStopGuard>,
    pre_emit_guard: Option<&FishingPreEmitGuard>,
    cfg: &RodEquipConfig,
) -> Result<RodEquipOutcome, RuntimeError> {
    ensure_fishing_rod_equipped_inner(ctx, vision, guard, pre_emit_guard, cfg, false)
}

/// Strict fail-closed variant of [`ensure_fishing_rod_equipped_with_guard`]: if an active rod is
/// observed on the fetched frame and [`reset_active_rod_with_guard`] returns `Ok(false)`, this
/// immediately aborts fail-closed without falling through to `Tab` tool-wheel switching.
pub fn ensure_fishing_rod_equipped_strict_with_guard(
    ctx: &TaskContext,
    vision: &FishingVision,
    guard: Option<&FishingStopGuard>,
    pre_emit_guard: Option<&FishingPreEmitGuard>,
    cfg: &RodEquipConfig,
) -> Result<RodEquipOutcome, RuntimeError> {
    ensure_fishing_rod_equipped_inner(ctx, vision, guard, pre_emit_guard, cfg, true)
}

fn ensure_fishing_rod_equipped_inner(
    ctx: &TaskContext,
    vision: &FishingVision,
    guard: Option<&FishingStopGuard>,
    pre_emit_guard: Option<&FishingPreEmitGuard>,
    cfg: &RodEquipConfig,
    fail_closed_on_active_reset: bool,
) -> Result<RodEquipOutcome, RuntimeError> {
    if ctx.is_stopped() {
        return Err(RuntimeError::Stopped(ctx.stop_reason()));
    }
    let effective_pre = pre_emit_guard.or_else(|| guard.and_then(FishingStopGuard::pre_emit_guard));
    if let Some(pre_hook) = effective_pre {
        if pre_hook.has_latched_stamina_alert() {
            pre_hook.check_latched_stamina_optional(ctx, guard)?;
        }
    }
    let frame_timeout = Duration::from_millis(cfg.frame_timeout_ms.max(50));
    let mut cur = current_or_fresh_frame(ctx, frame_timeout)?;
    let cur_view =
        FrameView::new(&cur).map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;

    if vision.is_fishing_rod_equipped(&cur_view) && !vision.is_fishing_rod_active(&cur_view) {
        return Ok(RodEquipOutcome::AlreadyEquipped);
    }

    if vision.is_fishing_rod_active(&cur_view) {
        if reset_active_rod_with_guard(ctx, vision, guard, effective_pre, cfg)? {
            return Ok(RodEquipOutcome::ResetFromActive);
        }
        if fail_closed_on_active_reset {
            let _ = ctx.set_held_inputs(&HeldInputs::empty(), &cur);
            return Err(RuntimeError::Other(
                "failed to confirm idle fishing rod after active rod reset; aborting fail-closed"
                    .into(),
            ));
        }
        cur = current_or_fresh_frame(ctx, frame_timeout)?;
    }

    let max_attempts = cfg.max_attempts.max(1);
    for attempt in 0..max_attempts {
        if ctx.is_stopped() {
            return Err(RuntimeError::Stopped(ctx.stop_reason()));
        }
        let open_frame = cur.clone();

        // Open tool wheel with RAII `Tab` hold guarantee (`Ok`, `Err`, or panic always releases `Tab`).
        let wheel_res: Result<Option<RefPoint>, RuntimeError> =
            ctx.with_key_held(LogicalKey::ToolWheel, &open_frame, || {
                let tab_down_at = ctx.now();
                let mut wheel_frame = sleep_and_capture_settled_after(
                    ctx,
                    tab_down_at,
                    Duration::from_millis(cfg.wheel_open_wait_ms),
                    frame_timeout,
                )?;
                let mut wheel_view = FrameView::new(&wheel_frame)
                    .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;

                let mut slot = vision.find_wheel_rod_slot(&wheel_view);
                if slot.is_none() {
                    let retry_wait_at = ctx.now();
                    wheel_frame = sleep_and_capture_settled_after(
                        ctx,
                        retry_wait_at,
                        Duration::from_millis(cfg.wheel_retry_wait_ms),
                        frame_timeout,
                    )?;
                    wheel_view = FrameView::new(&wheel_frame)
                        .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;
                    slot = vision.find_wheel_rod_slot(&wheel_view);
                }

                let Some(slot_xy) = slot else {
                    return Ok(None);
                };

                // Select wheel wedge via 3D-safe relative vector from wheel center (ZERO `MoveAbs`).
                let vx = (slot_xy.x as i32) - (WHEEL_CENTER_XY.x as i32);
                let vy = (slot_xy.y as i32) - (WHEEL_CENTER_XY.y as i32);
                ctx.move_rel(vx, vy, &wheel_frame)?;
                let nudge_at = ctx.now();
                let sel_frame = sleep_and_capture_settled_after(
                    ctx,
                    nudge_at,
                    Duration::from_millis(cfg.wheel_nudge_settle_ms),
                    frame_timeout,
                )?;
                let sel_view = FrameView::new(&sel_frame)
                    .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;

                if !vision.is_wheel_slot_highlighted(&sel_view, slot_xy) {
                    let boost_vx = (f64::from(vx) * 1.4).round() as i32;
                    let boost_vy = (f64::from(vy) * 1.4).round() as i32;
                    ctx.move_rel(boost_vx, boost_vy, &sel_frame)?;
                    let boost_at = ctx.now();
                    let sel_frame2 = sleep_and_capture_settled_after(
                        ctx,
                        boost_at,
                        Duration::from_millis(cfg.wheel_nudge_settle_ms),
                        frame_timeout,
                    )?;
                    let _ = FrameView::new(&sel_frame2)
                        .map(|v| vision.is_wheel_slot_highlighted(&v, slot_xy));
                }

                Ok(Some(slot_xy))
            });

        let wheel_selection = match wheel_res {
            Ok(sel) => sel,
            Err(err) => {
                return Err(resolve_stamina_emit_block(
                    ctx,
                    guard,
                    effective_pre,
                    &open_frame,
                    err,
                ));
            }
        };

        // Anchor causal post-release freshness strictly after `Tab` release + settle window.
        let tab_released_at = ctx.now();
        if wheel_selection.is_some() {
            let after_frame = sleep_and_capture_settled_after(
                ctx,
                tab_released_at,
                Duration::from_millis(cfg.release_settle_ms),
                frame_timeout,
            )?;
            let after_view = FrameView::new(&after_frame)
                .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;
            if vision.is_fishing_rod_equipped(&after_view) {
                return Ok(RodEquipOutcome::SwitchedViaWheel {
                    attempts: attempt + 1,
                });
            }
            cur = after_frame;
        } else {
            let settle = if attempt + 1 < max_attempts {
                Duration::from_millis(cfg.retry_cooldown_ms)
            } else {
                Duration::ZERO
            };
            let retry_frame =
                sleep_and_capture_settled_after(ctx, tab_released_at, settle, frame_timeout)?;
            let retry_view = FrameView::new(&retry_frame)
                .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;
            if vision.is_fishing_rod_equipped(&retry_view) {
                return Ok(RodEquipOutcome::SwitchedViaWheel {
                    attempts: attempt + 1,
                });
            }
            cur = retry_frame;
        }
    }

    // Fail-closed: guarantee zero residual held inputs before returning error.
    let _ = ctx.set_held_inputs(&HeldInputs::empty(), &cur);
    Err(RuntimeError::Other(format!(
        "failed to equip fishing rod via Tab tool wheel after {max_attempts} attempt(s)"
    )))
}

/// Push the 3D third-person camera pitch smoothly downward to the top-down fishing angle using
/// strictly relative [`TaskContext::move_rel`] steps (ZERO `MoveAbs`).
///
/// Checks `ctx.is_stopped()` before every step and uses [`TaskContext::sleep_interruptible`] so
/// emergency stops interrupt immediately. Returns the number of relative pitch steps emitted.
pub fn pitch_to_top_down(
    ctx: &TaskContext,
    source_frame: &Frame,
    cfg: &PitchConfig,
) -> Result<usize, RuntimeError> {
    if ctx.is_stopped() {
        return Err(RuntimeError::Stopped(ctx.stop_reason()));
    }
    let mut emitted = 0usize;
    for _ in 0..cfg.steps {
        if ctx.is_stopped() {
            return Err(RuntimeError::Stopped(ctx.stop_reason()));
        }
        ctx.move_rel(0, cfg.dy_step, source_frame)?;
        emitted += 1;
        if cfg.step_delay_ms > 0 {
            ctx.sleep_interruptible(Duration::from_millis(cfg.step_delay_ms))?;
        }
    }
    if cfg.settle_ms > 0 {
        ctx.sleep_interruptible(Duration::from_millis(cfg.settle_ms))?;
    }
    Ok(emitted)
}

//! Zero-OCR fishing rod detection, active-rod reset, `Tab` tool-wheel switching,
//! 3D-safe line retraction, and top-down camera pitch reset.
//!
//! ## Hard 3D Pointer-Lock Invariant
//! Every helper in this module operates strictly in 3D pointer-lock mode and NEVER emits
//! `MoveAbs`, `click_left`, `drag_left`, or `MouseLeftDown(pt)`. All camera/wheel nudges use
//! [`TaskContext::move_rel`] and all button holds/taps use [`TaskContext::with_key_held`],
//! [`TaskContext::with_mouse_left_held`], and [`TaskContext::set_held_inputs`].

use crate::game::{LogicalKey, RefPoint};
use crate::platform::{Frame, HeldInputs, MIN_KEY_PULSE_MS};
use crate::runtime::{RuntimeError, TaskContext};
use crate::tasks::fishing::vision::FishingVision;
use crate::vision::cv::FrameView;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::time::Duration;

/// Canonical `1280×720` center of the radial `Tab` tool wheel.
pub const WHEEL_CENTER_XY: RefPoint = RefPoint::new(640, 360);

/// Default `1280×720` fishing-rod slot position on the radial tool wheel.
pub const WHEEL_ROD_DEFAULT_XY: RefPoint = RefPoint::new(642, 206);

/// Default maximum attempts to switch to the fishing rod via the `Tab` tool wheel.
pub const DEFAULT_ROD_EQUIP_MAX_ATTEMPTS: usize = 3;

/// Default top-down camera pitch step count (aligned with MaaPetit `FishingModeConfig`).
pub const DEFAULT_PITCH_STEPS: usize = 12;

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
            frame_timeout_ms: 600,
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

/// Returns `true` when the bottom-right HUD shows the idle overworld state (idle rod or `Tab`).
pub(crate) fn is_idle_hud(vision: &FishingVision, view: &FrameView<'_>) -> bool {
    vision.is_fishing_rod_equipped(view) || vision.is_tool_visible(view)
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
/// for the idle HUD to return on fresh frames.
pub fn retract_cast_and_wait(
    ctx: &TaskContext,
    vision: &FishingVision,
    timeout: Duration,
    retries: usize,
) -> Result<bool, RuntimeError> {
    let attempts = retries.max(1);
    let frame_timeout = Duration::from_millis(600).min(timeout.max(Duration::from_millis(100)));

    for attempt in 0..attempts {
        if ctx.is_stopped() {
            return Err(RuntimeError::Stopped(ctx.stop_reason()));
        }
        let pre = current_or_fresh_frame(ctx, frame_timeout)?;
        if attempt > 0 {
            let pre_view =
                FrameView::new(&pre).map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;
            if is_idle_hud(vision, &pre_view) {
                return Ok(true);
            }
        }

        tap_mouse_left_3d(ctx, &pre, 80)?;
        let mut min_fresh_after = ctx.now();

        let deadline = min_fresh_after + timeout;
        while ctx.now() < deadline {
            if ctx.is_stopped() {
                return Err(RuntimeError::Stopped(ctx.stop_reason()));
            }
            ctx.sleep_interruptible(Duration::from_millis(120))?;
            let remain = deadline.saturating_duration_since(ctx.now());
            if remain.is_zero() {
                break;
            }
            let wait = remain.min(frame_timeout).max(Duration::from_millis(1));
            let frame = ctx.capture_fresh_after(min_fresh_after, wait)?;
            min_fresh_after = frame.captured_at;
            let view = FrameView::new(&frame)
                .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;
            if is_idle_hud(vision, &view) {
                if !vision.is_tool_visible(&view) {
                    let settle_until = deadline.min(ctx.now() + Duration::from_millis(300));
                    while ctx.now() < settle_until {
                        ctx.sleep_interruptible(Duration::from_millis(80))?;
                        let remain_s = settle_until.saturating_duration_since(ctx.now());
                        if remain_s.is_zero() {
                            break;
                        }
                        if let Ok(sf) =
                            ctx.capture_fresh_after(min_fresh_after, remain_s.min(frame_timeout))
                        {
                            min_fresh_after = sf.captured_at;
                            if let Ok(sv) = FrameView::new(&sf) {
                                if vision.is_tool_visible(&sv) {
                                    break;
                                }
                            }
                        } else {
                            break;
                        }
                    }
                }
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// Safely reset a fishing rod left in active aiming or cast-in-water state back to idle equipped
/// state without emitting any `MoveAbs`.
///
/// Returns `Ok(true)` once `is_fishing_rod_equipped` is confirmed on a fresh post-action frame.
pub fn reset_active_rod(
    ctx: &TaskContext,
    vision: &FishingVision,
    cfg: &RodEquipConfig,
) -> Result<bool, RuntimeError> {
    if ctx.is_stopped() {
        return Err(RuntimeError::Stopped(ctx.stop_reason()));
    }
    let frame_timeout = Duration::from_millis(cfg.frame_timeout_ms.max(50));
    let cur = current_or_fresh_frame(ctx, frame_timeout)?;

    // Step 1: Pure TTL-exempt release of all held inputs (cancels held LMB aiming if active).
    ctx.set_held_inputs(&HeldInputs::empty(), &cur)?;
    let released_at = ctx.now();
    if cfg.active_reset_wait_ms > 0 {
        ctx.sleep_interruptible(Duration::from_millis(cfg.active_reset_wait_ms))?;
    }

    let chk = ctx.capture_fresh_after(released_at, frame_timeout)?;
    let chk_view =
        FrameView::new(&chk).map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;
    if vision.is_fishing_rod_equipped(&chk_view) {
        return Ok(true);
    }

    // Step 2: If the line is still cast in water (active rod or Tab hidden), retract with pure 3D pulse.
    if vision.is_fishing_rod_active(&chk_view) || !vision.is_tool_visible(&chk_view) {
        let _ = retract_cast_and_wait(
            ctx,
            vision,
            Duration::from_millis(cfg.retract_timeout_ms),
            cfg.retract_retries,
        )?;
        let retracted_at = ctx.now();
        let after = ctx.capture_fresh_after(retracted_at, frame_timeout)?;
        let after_view =
            FrameView::new(&after).map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;
        if vision.is_fishing_rod_equipped(&after_view) {
            return Ok(true);
        }
    }

    Ok(false)
}

/// Ensure the fishing rod is equipped in idle state using zero-OCR vision and the `Tab` tool wheel.
///
/// - Returns immediately with [`RodEquipOutcome::AlreadyEquipped`] when already holding the rod.
/// - Calls [`reset_active_rod`] if the rod is stuck in active aiming/cast state.
/// - Otherwise retries up to `cfg.max_attempts` times inside RAII [`TaskContext::with_key_held`]
///   (`LogicalKey::ToolWheel`), locating the rod slot via [`FishingVision::find_wheel_rod_slot`],
///   nudging via 3D-safe [`TaskContext::move_rel`] (ZERO `MoveAbs`), checking highlight via
///   [`FishingVision::is_wheel_slot_highlighted`], releasing `Tab`, and verifying
///   [`FishingVision::is_fishing_rod_equipped`] on a strictly newer post-action frame.
/// - Fails closed with `Err(RuntimeError::Other(_))` and guarantees all inputs are released if the
///   wheel never opens or the rod slot cannot be equipped.
pub fn ensure_fishing_rod_equipped(
    ctx: &TaskContext,
    vision: &FishingVision,
    cfg: &RodEquipConfig,
) -> Result<RodEquipOutcome, RuntimeError> {
    if ctx.is_stopped() {
        return Err(RuntimeError::Stopped(ctx.stop_reason()));
    }
    let frame_timeout = Duration::from_millis(cfg.frame_timeout_ms.max(50));
    let mut cur = current_or_fresh_frame(ctx, frame_timeout)?;
    let cur_view =
        FrameView::new(&cur).map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;

    if vision.is_fishing_rod_equipped(&cur_view) {
        return Ok(RodEquipOutcome::AlreadyEquipped);
    }

    if vision.is_fishing_rod_active(&cur_view) {
        if reset_active_rod(ctx, vision, cfg)? {
            return Ok(RodEquipOutcome::ResetFromActive);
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
        let wheel_selection: Option<RefPoint> =
            ctx.with_key_held(LogicalKey::ToolWheel, &open_frame, || {
                let tab_down_at = ctx.now();
                if cfg.wheel_open_wait_ms > 0 {
                    ctx.sleep_interruptible(Duration::from_millis(cfg.wheel_open_wait_ms))?;
                }
                let mut wheel_frame = ctx.capture_fresh_after(tab_down_at, frame_timeout)?;
                let mut wheel_view = FrameView::new(&wheel_frame)
                    .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;

                let mut slot = vision.find_wheel_rod_slot(&wheel_view);
                if slot.is_none() {
                    let retry_wait_at = ctx.now();
                    if cfg.wheel_retry_wait_ms > 0 {
                        ctx.sleep_interruptible(Duration::from_millis(cfg.wheel_retry_wait_ms))?;
                    }
                    wheel_frame = ctx.capture_fresh_after(retry_wait_at, frame_timeout)?;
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
                if cfg.wheel_nudge_settle_ms > 0 {
                    ctx.sleep_interruptible(Duration::from_millis(cfg.wheel_nudge_settle_ms))?;
                }

                let sel_frame = ctx.capture_fresh_after(nudge_at, frame_timeout)?;
                let sel_view = FrameView::new(&sel_frame)
                    .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;

                if !vision.is_wheel_slot_highlighted(&sel_view, slot_xy) {
                    let boost_vx = (f64::from(vx) * 1.4).round() as i32;
                    let boost_vy = (f64::from(vy) * 1.4).round() as i32;
                    ctx.move_rel(boost_vx, boost_vy, &sel_frame)?;
                    let boost_at = ctx.now();
                    if cfg.wheel_nudge_settle_ms > 0 {
                        ctx.sleep_interruptible(Duration::from_millis(cfg.wheel_nudge_settle_ms))?;
                    }
                    let sel_frame2 = ctx.capture_fresh_after(boost_at, frame_timeout)?;
                    let _ = FrameView::new(&sel_frame2)
                        .map(|v| vision.is_wheel_slot_highlighted(&v, slot_xy));
                }

                Ok(Some(slot_xy))
            })?;

        // Anchor causal post-release freshness strictly after `Tab` release completed.
        let tab_released_at = ctx.now();
        if wheel_selection.is_some() {
            if cfg.release_settle_ms > 0 {
                ctx.sleep_interruptible(Duration::from_millis(cfg.release_settle_ms))?;
            }
            // Verify on a causal frame captured strictly after `Tab` release.
            let after_frame = ctx.capture_fresh_after(tab_released_at, frame_timeout)?;
            let after_view = FrameView::new(&after_frame)
                .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;
            if vision.is_fishing_rod_equipped(&after_view) {
                return Ok(RodEquipOutcome::SwitchedViaWheel {
                    attempts: attempt + 1,
                });
            }
            cur = after_frame;
        } else {
            if attempt + 1 < max_attempts && cfg.retry_cooldown_ms > 0 {
                ctx.sleep_interruptible(Duration::from_millis(cfg.retry_cooldown_ms))?;
            }
            let retry_frame = ctx.capture_fresh_after(tab_released_at, frame_timeout)?;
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

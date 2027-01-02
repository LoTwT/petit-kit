//! Shared zero-OCR portable quick-food (`[Z]`) automatic stamina recovery loop for
//! `pond_fishing` and `coastal_fishing`.
//!
//! ## Hard Invariants Enforced Throughout
//! - **Zero OCR & Zero `MoveAbs`**: Never invokes OCR or emits `MoveAbs` / `click_left` /
//!   `drag_left`. Pre-eat dialogue clearing uses `LogicalKey::Interact` (`F`) strictly under
//!   frame- and kind-bound `DialogueDismissPermit`; pre-eat line retraction uses pure 3D
//!   left-mouse pulses (`retract_cast_and_wait_with_guard`); eating uses a single short
//!   `LogicalKey::QuickFood` (`Z`, `MIN_KEY_PULSE_MS = 70`) tap under a single-use frame-bound
//!   `QuickFoodEatPermit` (never long-holding `Z`).
//! - **Zero Blind `F` on Post-Eat Popups**: Any dialogue, confirmation prompt, or UI-blocked
//!   toast appearing after pressing `Z` immediately aborts with a UID-masked diagnostic PNG and
//!   `RuntimeError::SafetyStop` without pressing `F`.
//! - **Causal Freshness & Toast Fade-Out Guard**: Every post-action verification captures
//!   strictly causal frames via `capture_fresh_after`, guards against ~1 s natural fade-out of
//!   the top-center `no_stamina_icon` toast, and enforces a consecutive ineffective-eat cap
//!   (default `2`) converging to `SafetyStop("stamina_eat_ineffective")`.

use crate::game::LogicalKey;
use crate::platform::{Frame, HeldInputs, PlatformError, MIN_KEY_PULSE_MS};
use crate::runtime::{EmitBlockReason, RuntimeError, TaskContext};
use crate::tasks::fishing::guard::{FishingPreEmitGuard, FishingStopGuard};
use crate::tasks::fishing::reel::{
    dismiss_catch_dialogue_with_guard, DialogueDismissConfig, DialogueDismissOutcome,
};
use crate::tasks::fishing::rod::{
    current_or_fresh_frame, is_settled_idle_hud, retract_cast_and_wait_with_guard,
    sleep_and_capture_settled_after, DEFAULT_FISHING_FRAME_TIMEOUT_MS,
};
use crate::tasks::fishing::vision::{
    DialogueDetector, FishingVision, StaminaVision, EMPTY_SLOT_GRAY_CC_THRESHOLD,
};
use crate::vision::cv::FrameView;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::time::Duration;

/// Default bounded post-`Z` causal settle window (~4.2 s, aligned with MaaPetit
/// `EAT_SETTLE_TIMEOUT_S = 4.2`).
pub const DEFAULT_AUTO_EAT_SETTLE_TIMEOUT_MS: u64 = 4_200;

/// Default polling interval while waiting for eating animation & stamina HUD to settle (ms).
pub const DEFAULT_AUTO_EAT_POLL_INTERVAL_MS: u64 = 180;

/// Default maximum wait for settled idle HUD & `[Z]` keycap visibility before pressing `Z` (ms).
pub const DEFAULT_AUTO_EAT_PRE_IDLE_TIMEOUT_MS: u64 = 1_200;

/// Default settle delay after clearing dialogue or retracting active rod before checking `[Z]` (ms).
pub const DEFAULT_AUTO_EAT_PRE_SETTLE_MS: u64 = 200;

/// Default guard window (ms) preventing ~1 s natural fade-out of `no_stamina_icon` toast from
/// being falsely accepted as immediate eating recovery when no animation or hunger transition was
/// observed.
pub const DEFAULT_AUTO_EAT_TOAST_FADE_GUARD_MS: u64 = 1_200;

/// Default consecutive clean settled frames required to confirm recovery after pressing `Z`.
pub const DEFAULT_AUTO_EAT_RECOVERY_CONFIRM_FRAMES: usize = 2;

/// Default maximum consecutive auto-eat recoveries without fishing progress before converging to
/// `SafetyStop("stamina_eat_ineffective")`.
pub const DEFAULT_MAX_CONSECUTIVE_INEFFECTIVE_EATS: usize = 2;

/// Timing and safety configuration for [`recover_stamina_via_auto_eat`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AutoEatConfig {
    /// Bounded causal window (ms) after pressing `Z` to observe settled restored stamina (~4.2 s).
    pub settle_timeout_ms: u64,
    /// Polling step (ms) inside pre-eat and post-eat causal wait loops.
    pub poll_interval_ms: u64,
    /// Maximum wait (ms) for settled idle HUD and `[Z]` keycap visibility before pressing `Z`.
    pub pre_eat_idle_timeout_ms: u64,
    /// Settle delay (ms) after pre-eat dialogue dismissal or active rod retraction.
    pub pre_eat_settle_ms: u64,
    /// Minimum post-press duration (ms) before accepting recovery from a toast-only trigger
    /// without observed eating animation or `zero_hunger` clearing.
    pub toast_fade_guard_ms: u64,
    /// Consecutive clean settled frames (`is_settled_idle_hud && !zero_hunger && !no_stamina_icon`,
    /// plus `!has_center_toast_pill` when `stop_on_center_toast_pill` is enabled) required to
    /// confirm recovery.
    pub recovery_confirm_frames: usize,
    /// Consecutive recoveries without fishing progress before converging to
    /// `SafetyStop("stamina_eat_ineffective")`.
    pub max_consecutive_ineffective_eats: usize,
    /// Timeout (ms) for retracting an active fishing rod before eating.
    pub retract_timeout_ms: u64,
    /// Retries for retracting an active fishing rod before eating.
    pub retract_retries: usize,
    /// Per-frame capture timeout (ms).
    pub frame_timeout_ms: u64,
    /// Pre-eat catch dialogue dismissal settings.
    pub dialogue: DialogueDismissConfig,
}

impl Default for AutoEatConfig {
    fn default() -> Self {
        Self {
            settle_timeout_ms: DEFAULT_AUTO_EAT_SETTLE_TIMEOUT_MS,
            poll_interval_ms: DEFAULT_AUTO_EAT_POLL_INTERVAL_MS,
            pre_eat_idle_timeout_ms: DEFAULT_AUTO_EAT_PRE_IDLE_TIMEOUT_MS,
            pre_eat_settle_ms: DEFAULT_AUTO_EAT_PRE_SETTLE_MS,
            toast_fade_guard_ms: DEFAULT_AUTO_EAT_TOAST_FADE_GUARD_MS,
            recovery_confirm_frames: DEFAULT_AUTO_EAT_RECOVERY_CONFIRM_FRAMES,
            max_consecutive_ineffective_eats: DEFAULT_MAX_CONSECUTIVE_INEFFECTIVE_EATS,
            retract_timeout_ms: 2_400,
            retract_retries: 2,
            frame_timeout_ms: DEFAULT_FISHING_FRAME_TIMEOUT_MS,
            dialogue: DialogueDismissConfig::default(),
        }
    }
}

/// Session tracker counting total portable-food recoveries and bounding consecutive ineffective
/// eats when no fishing progress occurs between low-stamina alerts.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AutoEatTracker {
    total_eats: u32,
    consecutive_ineffective_eats: usize,
}

impl AutoEatTracker {
    pub fn new() -> Self {
        Self::default()
    }

    /// Call whenever real fishing progress occurs (e.g. a confirmed catch) to reset the
    /// consecutive ineffective-eat streak.
    pub fn note_fishing_progress(&mut self) {
        self.consecutive_ineffective_eats = 0;
    }

    /// Record one completed portable-food recovery attempt.
    pub fn record_recovery(&mut self) {
        self.total_eats = self.total_eats.saturating_add(1);
        self.consecutive_ineffective_eats = self.consecutive_ineffective_eats.saturating_add(1);
    }

    pub const fn total_eats(&self) -> u32 {
        self.total_eats
    }

    pub const fn consecutive_ineffective_eats(&self) -> usize {
        self.consecutive_ineffective_eats
    }
}

/// Successful recovery outcome returned by [`recover_stamina_via_auto_eat`].
#[derive(Debug, Clone)]
pub struct AutoEatOutcome {
    /// Latest confirmed settled idle frame after eating completed.
    pub frame: Arc<Frame>,
    /// Whether the idle HUD visibly disappeared during the eating animation before returning.
    pub saw_animation: bool,
    /// Cumulative successful auto-eat count in this session.
    pub total_eats: u32,
    /// Current consecutive recoveries since the last confirmed fishing progress.
    pub consecutive_ineffective_eats: usize,
}

fn release_all_best_effort(ctx: &TaskContext, fallback: &Arc<Frame>) {
    let f = ctx.latest_frame().unwrap_or_else(|| Arc::clone(fallback));
    let _ = ctx.set_held_inputs(&HeldInputs::empty(), &f);
}

fn fail_with_safety_stop(
    ctx: &TaskContext,
    stop_guard: &FishingStopGuard,
    pre_emit_guard: &FishingPreEmitGuard,
    frame: &Arc<Frame>,
    code: &str,
    message: impl Into<String>,
) -> RuntimeError {
    release_all_best_effort(ctx, frame);
    let _ = pre_emit_guard.take_latched_stamina_alert();
    stop_guard.save_safety_diagnostic_png(ctx, code, frame);
    let msg = message.into();
    tracing::warn!(code, frame_seq = frame.seq, %msg, "auto-eat recovery converged to SafetyStop");
    RuntimeError::SafetyStop {
        code: code.to_string(),
        message: msg,
    }
}

/// Execute the shared zero-OCR portable quick-food (`[Z]`) recovery loop:
/// 1. Pure-release all held inputs & consume any latched stamina alert.
/// 2. Enforce `max_consecutive_ineffective_eats` cap -> `SafetyStop("stamina_eat_ineffective")`.
/// 3. Under scoped [`crate::tasks::fishing::guard::AutoEatRecoveryGuard`]:
///    - Clear any active catch dialogue safely via `dismiss_catch_dialogue_with_guard`.
///    - Retract any active cast line safely via 3D-only `retract_cast_and_wait_with_guard`.
/// 4. Verify on a causal fresh settled idle frame that `[Z]` keycap is visible, UI is not
///    blocked, no dialogue is visible, and the quick-food slot is non-empty.
/// 5. Emit a single short-press `LogicalKey::QuickFood` (`MIN_KEY_PULSE_MS = 70`) under a
///    single-use frame-bound `QuickFoodEatPermit`.
/// 6. Poll strictly causal frames up to `cfg.settle_timeout_ms` (~4.2 s) until confirming
///    `is_settled_idle_hud && !zero_hunger && !no_stamina_icon` (and `!has_center_toast_pill`
///    when `stop_guard.policy().stamina_policy.stop_on_center_toast_pill` is enabled) with toast
///    fade-out protection; never press `F` on unexpected post-eat dialogues/modals.
#[allow(clippy::too_many_arguments)]
pub fn recover_stamina_via_auto_eat(
    ctx: &TaskContext,
    vision: &FishingVision,
    dialogue: &DialogueDetector,
    stamina: &StaminaVision,
    stop_guard: &mut FishingStopGuard,
    pre_emit_guard: &FishingPreEmitGuard,
    tracker: &mut AutoEatTracker,
    cfg: &AutoEatConfig,
    fallback_frame: &Arc<Frame>,
    trigger_code: &str,
) -> Result<AutoEatOutcome, RuntimeError> {
    if ctx.is_stopped() {
        return Err(RuntimeError::Stopped(ctx.stop_reason()));
    }

    // Step 1: Pure-release all keys/mouse & clear any latched stamina alert BEFORE entering recovery.
    release_all_best_effort(ctx, fallback_frame);
    let _ = pre_emit_guard.take_latched_stamina_alert();
    stop_guard.clear_active_cast_target();
    stop_guard.publish_telemetry(ctx, "auto_eat", false, "自动进食恢复体力", true);

    let frame_timeout = Duration::from_millis(cfg.frame_timeout_ms.max(50));
    let mut cur_frame = ctx
        .latest_frame()
        .unwrap_or_else(|| Arc::clone(fallback_frame));

    // Step 2: Consecutive ineffective-eat circuit breaker (prevents infinite loops when a ~1 s
    // `no_stamina_icon` toast fades naturally without actually restoring stamina).
    if cfg.max_consecutive_ineffective_eats > 0
        && tracker.consecutive_ineffective_eats() >= cfg.max_consecutive_ineffective_eats
    {
        return Err(fail_with_safety_stop(
            ctx,
            stop_guard,
            pre_emit_guard,
            &cur_frame,
            "stamina_eat_ineffective",
            format!(
                "auto-eat recovered {} consecutive time(s) without fishing progress before low stamina recurred ({trigger_code}); stopping safely",
                tracker.consecutive_ineffective_eats()
            ),
        ));
    }

    // Enter RAII recovery scope: exempts controlled pre-eat DialogueDismissPermit (`F`) and
    // StaminaRecoveryRetractPermit (3D LMB retract) from `stamina_alert` deadlocks.
    let _recovery_scope = pre_emit_guard.enter_auto_eat_recovery();

    // Refresh to a fresh frame before pre-eat checks.
    cur_frame = current_or_fresh_frame(ctx, frame_timeout)?;

    // Step 3a: Clear any pending catch dialogue cleanly before attempting to eat.
    let init_view =
        FrameView::new(&cur_frame).map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;
    if dialogue.detect_dialogue(&init_view).is_some() {
        let dismiss_outcome = match dismiss_catch_dialogue_with_guard(
            ctx,
            vision,
            dialogue,
            Some(stop_guard),
            Some(pre_emit_guard),
            Some(Arc::clone(&cur_frame)),
            &cfg.dialogue,
        ) {
            Ok(out) => out,
            Err(RuntimeError::EmitBlocked(reason)) => {
                cur_frame = ctx.latest_frame().unwrap_or(cur_frame);
                return Err(fail_with_safety_stop(
                    ctx,
                    stop_guard,
                    pre_emit_guard,
                    &cur_frame,
                    "stamina_eat_blocked",
                    format!("pre-eat dialogue dismissal blocked ({reason:?}); stopping safely"),
                ));
            }
            Err(err) => return Err(err),
        };
        match dismiss_outcome {
            DialogueDismissOutcome::Dismissed { steps } => {
                if steps > 0 {
                    stop_guard.note_dialogue_dismissed();
                }
                cur_frame = sleep_and_capture_settled_after(
                    ctx,
                    ctx.now(),
                    Duration::from_millis(cfg.pre_eat_settle_ms),
                    frame_timeout,
                )?;
            }
            other => {
                cur_frame = ctx.latest_frame().unwrap_or(cur_frame);
                return Err(fail_with_safety_stop(
                    ctx,
                    stop_guard,
                    pre_emit_guard,
                    &cur_frame,
                    "stamina_eat_blocked",
                    format!(
                        "pre-eat dialogue could not be dismissed ({other:?}); refusing to press Z"
                    ),
                ));
            }
        }
    }

    // Shared bounded helper for controlled 3D line retraction during pre-eat (used in both Step 3b
    // and Step 4 if an active rod settles after a cast-release transition frame). Never leaks raw
    // `RuntimeError::EmitBlocked`; always converges to UID-masked `SafetyStop("stamina_eat_blocked")`.
    let retract_active_rod_for_eat =
        |cur_frame: &mut Arc<Frame>, stop_guard: &FishingStopGuard| -> Result<(), RuntimeError> {
            match retract_cast_and_wait_with_guard(
                ctx,
                vision,
                Some(stop_guard),
                Some(pre_emit_guard),
                Duration::from_millis(cfg.retract_timeout_ms.max(100)),
                cfg.retract_retries.max(1),
            ) {
                Ok(true) => {
                    *cur_frame = sleep_and_capture_settled_after(
                        ctx,
                        ctx.now(),
                        Duration::from_millis(cfg.pre_eat_settle_ms),
                        frame_timeout,
                    )?;
                    Ok(())
                }
                Ok(false) => {
                    if let Some(latest) = ctx.latest_frame() {
                        *cur_frame = latest;
                    }
                    Err(fail_with_safety_stop(
                        ctx,
                        stop_guard,
                        pre_emit_guard,
                        cur_frame,
                        "stamina_eat_blocked",
                        "active fishing rod could not be retracted to idle HUD before auto-eat",
                    ))
                }
                Err(RuntimeError::EmitBlocked(reason)) => {
                    if let Some(latest) = ctx.latest_frame() {
                        *cur_frame = latest;
                    }
                    Err(fail_with_safety_stop(
                        ctx,
                        stop_guard,
                        pre_emit_guard,
                        cur_frame,
                        "stamina_eat_blocked",
                        format!("pre-eat rod retraction blocked ({reason:?}); stopping safely"),
                    ))
                }
                Err(err) => Err(err),
            }
        };

    // Step 3b: If fishing line is still cast / rod is active, safely retract via 3D LMB pulse.
    let mut pre_eat_retract_done = false;
    let post_dlg_view =
        FrameView::new(&cur_frame).map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;
    if vision.is_fishing_rod_active(&post_dlg_view) {
        pre_eat_retract_done = true;
        retract_active_rod_for_eat(&mut cur_frame, stop_guard)?;
    }

    // Step 4: Verify on a causal fresh settled idle frame that `[Z]` keycap is visible,
    // UI is not blocked, no dialogue is open, and the quick-food slot is non-empty.
    let check_center_pill = stop_guard.policy().stamina_policy.stop_on_center_toast_pill;
    let mut pre_idle_deadline =
        ctx.now() + Duration::from_millis(cfg.pre_eat_idle_timeout_ms.max(50));
    let poll_step = Duration::from_millis(cfg.poll_interval_ms.clamp(25, 400));
    let (pre_zero_hunger, pre_no_stamina) = loop {
        if ctx.is_stopped() {
            return Err(RuntimeError::Stopped(ctx.stop_reason()));
        }
        let view = FrameView::new(&cur_frame)
            .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;

        if dialogue.detect_dialogue(&view).is_some() {
            return Err(fail_with_safety_stop(
                ctx,
                stop_guard,
                pre_emit_guard,
                &cur_frame,
                "stamina_eat_blocked",
                "unexpected dialogue visible before auto-eat; stopping safely without blind F",
            ));
        }
        if stamina.is_food_ui_blocked(&view) {
            return Err(fail_with_safety_stop(
                ctx,
                stop_guard,
                pre_emit_guard,
                &cur_frame,
                "stamina_eat_blocked",
                "game reported quick-food UI blocked before auto-eat; stopping safely",
            ));
        }
        if !pre_eat_retract_done && vision.is_fishing_rod_active(&view) {
            pre_eat_retract_done = true;
            retract_active_rod_for_eat(&mut cur_frame, stop_guard)?;
            pre_idle_deadline =
                ctx.now() + Duration::from_millis(cfg.pre_eat_idle_timeout_ms.max(50));
            continue;
        }

        if is_settled_idle_hud(vision, &view) {
            if let Some(z_xy) = stamina.locate_z_keycap(&view) {
                if stamina.empty_slot_score_above(&view, z_xy) >= EMPTY_SLOT_GRAY_CC_THRESHOLD {
                    return Err(fail_with_safety_stop(
                        ctx,
                        stop_guard,
                        pre_emit_guard,
                        &cur_frame,
                        "stamina_food_slot_empty",
                        "quick food slot is empty (with [Z] keycap visible); stopping safely",
                    ));
                }
                break (
                    stamina.is_zero_hunger(&view),
                    stamina.has_no_stamina_icon(&view)
                        || (check_center_pill && stamina.has_center_toast_pill(&view)),
                );
            }
        }

        let now = ctx.now();
        if now >= pre_idle_deadline {
            let reason = if !is_settled_idle_hud(vision, &view) {
                "idle HUD did not settle before auto-eat; stopping safely"
            } else {
                "quick food [Z] keycap is not visible; refusing to assume food is equipped"
            };
            return Err(fail_with_safety_stop(
                ctx,
                stop_guard,
                pre_emit_guard,
                &cur_frame,
                "stamina_eat_blocked",
                reason,
            ));
        }
        let remain = pre_idle_deadline.saturating_duration_since(now);
        let wait = poll_step.min(remain);
        cur_frame = match sleep_and_capture_settled_after(ctx, now, wait, frame_timeout) {
            Ok(f) => f,
            Err(RuntimeError::Stopped(r)) => return Err(RuntimeError::Stopped(r)),
            Err(RuntimeError::Platform(PlatformError::FrozenFrame(_)))
                if ctx.now() >= pre_idle_deadline =>
            {
                return Err(fail_with_safety_stop(
                    ctx,
                    stop_guard,
                    pre_emit_guard,
                    &cur_frame,
                    "stamina_eat_blocked",
                    "timed out waiting for fresh settled idle HUD with [Z] keycap before auto-eat",
                ));
            }
            Err(err) => return Err(err),
        };
    };

    let started_from_toast = !pre_zero_hunger
        && (pre_no_stamina
            || trigger_code == "stamina_no_stamina_icon"
            || trigger_code == "stamina_center_toast");

    // Step 5: Emit a single short-press `LogicalKey::QuickFood` (`MIN_KEY_PULSE_MS = 70`, NEVER
    // long hold) under a frame-bound single-use `QuickFoodEatPermit`.
    // Up to 3 attempts handle benign 1-frame WGC seq ticks before `KeyDown` (re-verifying `[Z]`
    // visible, non-empty, no dialogue, and not blocked before each permit).
    const MAX_PERMIT_FRAME_RETRIES: usize = 3;
    let mut pressed = false;
    for _retry in 0..MAX_PERMIT_FRAME_RETRIES {
        if ctx.is_stopped() {
            return Err(RuntimeError::Stopped(ctx.stop_reason()));
        }
        let eat_frame = current_or_fresh_frame(ctx, frame_timeout)?;
        cur_frame = Arc::clone(&eat_frame);
        let eat_view = FrameView::new(&eat_frame)
            .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;

        if dialogue.detect_dialogue(&eat_view).is_some() || stamina.is_food_ui_blocked(&eat_view) {
            return Err(fail_with_safety_stop(
                ctx,
                stop_guard,
                pre_emit_guard,
                &eat_frame,
                "stamina_eat_blocked",
                "dialogue or UI block appeared right before pressing Z; stopping safely",
            ));
        }
        let Some(z_xy) = stamina.locate_z_keycap(&eat_view) else {
            return Err(fail_with_safety_stop(
                ctx,
                stop_guard,
                pre_emit_guard,
                &eat_frame,
                "stamina_eat_blocked",
                "quick food [Z] keycap disappeared right before pressing Z; stopping safely",
            ));
        };
        if stamina.empty_slot_score_above(&eat_view, z_xy) >= EMPTY_SLOT_GRAY_CC_THRESHOLD {
            return Err(fail_with_safety_stop(
                ctx,
                stop_guard,
                pre_emit_guard,
                &eat_frame,
                "stamina_food_slot_empty",
                "quick food slot became empty right before pressing Z; stopping safely",
            ));
        }

        let eat_permit = pre_emit_guard.allow_quick_food_eat_for_frame(eat_frame.seq);
        let tap_res = ctx.key_tap(LogicalKey::QuickFood, MIN_KEY_PULSE_MS, &eat_frame);
        drop(eat_permit);

        match tap_res {
            Ok(()) => {
                pressed = true;
                break;
            }
            Err(RuntimeError::EmitBlocked(EmitBlockReason::Other(ref msg)))
                if msg == "fishing_quick_food_permit_required" =>
            {
                // Live capture ticked to a newer frame between latest_frame() and hook check;
                // no Z press was emitted, so re-verify on the newest frame.
                continue;
            }
            Err(RuntimeError::Stopped(reason)) => return Err(RuntimeError::Stopped(reason)),
            Err(err) => {
                return Err(fail_with_safety_stop(
                    ctx,
                    stop_guard,
                    pre_emit_guard,
                    &eat_frame,
                    "stamina_eat_blocked",
                    format!("failed to emit short Z press for auto-eat: {err}"),
                ));
            }
        }
    }

    if !pressed {
        return Err(fail_with_safety_stop(
            ctx,
            stop_guard,
            pre_emit_guard,
            &cur_frame,
            "stamina_eat_blocked",
            "could not acquire matching frame permit to short-press Z; stopping safely",
        ));
    }

    // Step 6: Bounded causal post-eat settle window (~4.2 s) verifying
    // `is_settled_idle_hud && !zero_hunger && !no_stamina_icon` with toast fade-out guard and
    // zero blind `F` presses on unexpected dialogs/modals.
    let press_done_at = ctx.now();
    let settle_deadline = press_done_at + Duration::from_millis(cfg.settle_timeout_ms.max(200));
    let toast_fade_guard = Duration::from_millis(cfg.toast_fade_guard_ms);
    let confirm_needed = cfg.recovery_confirm_frames.max(1);
    let mut saw_animation = false;
    let mut clean_streak = 0usize;
    let mut poll_anchor = press_done_at;

    while ctx.now() < settle_deadline {
        if ctx.is_stopped() {
            return Err(RuntimeError::Stopped(ctx.stop_reason()));
        }
        let remain = settle_deadline.saturating_duration_since(ctx.now());
        if remain.is_zero() {
            break;
        }
        let step = poll_step.min(remain);
        let next_frame = match sleep_and_capture_settled_after(
            ctx,
            poll_anchor,
            step,
            remain.min(frame_timeout).max(Duration::from_millis(50)),
        ) {
            Ok(f) => f,
            Err(RuntimeError::Stopped(r)) => return Err(RuntimeError::Stopped(r)),
            Err(RuntimeError::Platform(PlatformError::FrozenFrame(_)))
                if ctx.now() >= settle_deadline =>
            {
                break;
            }
            Err(err) => return Err(err),
        };
        poll_anchor = next_frame.captured_at;
        cur_frame = next_frame;

        let view = FrameView::new(&cur_frame)
            .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;

        if stamina.is_food_ui_blocked(&view) {
            return Err(fail_with_safety_stop(
                ctx,
                stop_guard,
                pre_emit_guard,
                &cur_frame,
                "stamina_eat_blocked",
                "game rejected portable food press (UI blocked toast); stopping safely",
            ));
        }

        // Strict zero-OCR safety: NEVER press `F` blindly if a confirmation/overeat/unknown
        // dialogue appears after pressing `Z`.
        if dialogue.detect_dialogue(&view).is_some() {
            return Err(fail_with_safety_stop(
                ctx,
                stop_guard,
                pre_emit_guard,
                &cur_frame,
                "stamina_eat_blocked",
                "unexpected dialogue/confirmation prompt appeared after pressing Z; refusing to press F blindly",
            ));
        }

        let idle_ok = is_settled_idle_hud(vision, &view);
        if !idle_ok {
            saw_animation = true;
            clean_streak = 0;
            continue;
        }

        let zero_now = stamina.is_zero_hunger(&view);
        let toast_now = stamina.has_no_stamina_icon(&view)
            || (check_center_pill && stamina.has_center_toast_pill(&view));
        let z_visible = stamina.is_food_hud_visible(&view);
        let visible_change = z_visible && pre_zero_hunger && !zero_now;
        let has_evidence = saw_animation || visible_change;

        if !zero_now && !toast_now {
            // Do not treat a hidden `[Z]` keycap as full-stamina recovery unless we observed
            // either the eating animation hiding the idle HUD or `zero_hunger` clearing.
            if !z_visible && !has_evidence {
                clean_streak = 0;
                continue;
            }
            // Guard against ~1 s natural fade-out of the top-center `no_stamina_icon` toast when
            // no eating animation or hunger transition has been observed.
            if started_from_toast && !has_evidence {
                let elapsed = ctx.now().saturating_duration_since(press_done_at);
                if elapsed < toast_fade_guard {
                    clean_streak = 0;
                    continue;
                }
            }

            clean_streak += 1;
            if clean_streak >= confirm_needed {
                tracker.record_recovery();
                stop_guard.note_auto_eat();
                stop_guard.publish_telemetry(ctx, "auto_eat", false, "体力已恢复", true);
                let _ = pre_emit_guard.take_latched_stamina_alert();
                tracing::info!(
                    trigger_code,
                    saw_animation,
                    total_eats = tracker.total_eats(),
                    consecutive_ineffective_eats = tracker.consecutive_ineffective_eats(),
                    elapsed_ms = ctx.now().saturating_duration_since(press_done_at).as_millis() as u64,
                    "portable quick-food auto-eat recovered cleanly"
                );
                return Ok(AutoEatOutcome {
                    frame: cur_frame,
                    saw_animation,
                    total_eats: tracker.total_eats(),
                    consecutive_ineffective_eats: tracker.consecutive_ineffective_eats(),
                });
            }
        } else {
            clean_streak = 0;
        }
    }

    Err(fail_with_safety_stop(
        ctx,
        stop_guard,
        pre_emit_guard,
        &cur_frame,
        "stamina_eat_failed",
        format!(
            "portable food auto-eat did not confirm settled restored stamina within {} ms; stopping safely",
            cfg.settle_timeout_ms
        ),
    ))
}

/// Outcome of a zero-OCR proactive low-stamina (`1..=5`) quick-food attempt.
#[derive(Debug, Clone)]
pub enum ProactiveEatOutcome {
    /// Pre-press check found food unavailable/blocked/not settled; NO `[Z]` key was emitted,
    /// NO diagnostic PNG was written, and the passive `0`-hunger budget was untouched.
    Skipped { reason: &'static str },
    /// `[Z]` was emitted and idle HUD settled cleanly without popups or zero-hunger; does NOT
    /// consume `AutoEatTracker::consecutive_ineffective_eats`.
    Eaten { frame: Arc<Frame> },
}

/// Proactive low-stamina (`1..=5`) quick-food helper:
/// - **Pre-press**: strictly silent skip (`Ok(ProactiveEatOutcome::Skipped)`) if HUD is unsettled,
///   dialogue/UI-block is visible, `[Z]` is hidden, or food slot is empty — writes ZERO diagnostics
///   and NEVER touches `AutoEatTracker::consecutive_ineffective_eats`.
/// - **Post-press**: once `[Z]` is emitted under a frame-bound `QuickFoodEatPermit`, any unexpected
///   dialogue/confirmation popup or UI-blocked toast remains **strictly fail-closed**
///   (`Err(RuntimeError::SafetyStop { code: "stamina_eat_blocked", .. })`) so the runner NEVER
///   blind-presses `F` on an unknown popup!
#[allow(clippy::too_many_arguments)]
pub fn try_proactive_eat_portable_food(
    ctx: &TaskContext,
    vision: &FishingVision,
    dialogue: &DialogueDetector,
    stamina: &StaminaVision,
    stop_guard: &mut FishingStopGuard,
    pre_emit_guard: &Arc<FishingPreEmitGuard>,
    cfg: &AutoEatConfig,
    initial_frame: &Arc<Frame>,
    low_digit: u8,
) -> Result<ProactiveEatOutcome, RuntimeError> {
    if ctx.is_stopped() {
        return Err(RuntimeError::Stopped(ctx.stop_reason()));
    }
    let frame_timeout = Duration::from_millis(cfg.frame_timeout_ms.max(100));
    let poll_step = Duration::from_millis(cfg.poll_interval_ms.max(25));
    let mut cur_frame = Arc::clone(initial_frame);

    let _recovery_scope = pre_emit_guard.enter_auto_eat_recovery();
    let _ = ctx.set_held_inputs(&HeldInputs::empty(), &cur_frame);

    // Pre-press verification & permit acquisition (strictly silent skip on any precondition miss).
    const MAX_PERMIT_FRAME_RETRIES: usize = 3;
    let mut pressed = false;
    for _ in 0..MAX_PERMIT_FRAME_RETRIES {
        if ctx.is_stopped() {
            return Err(RuntimeError::Stopped(ctx.stop_reason()));
        }
        let eat_frame = current_or_fresh_frame(ctx, frame_timeout)?;
        cur_frame = Arc::clone(&eat_frame);
        let eat_view = FrameView::new(&eat_frame)
            .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;

        if !is_settled_idle_hud(vision, &eat_view) {
            return Ok(ProactiveEatOutcome::Skipped {
                reason: "hud_not_settled",
            });
        }
        if dialogue.detect_dialogue(&eat_view).is_some() || stamina.is_food_ui_blocked(&eat_view) {
            return Ok(ProactiveEatOutcome::Skipped {
                reason: "dialogue_or_ui_blocked",
            });
        }
        let Some(z_xy) = stamina.locate_z_keycap(&eat_view) else {
            return Ok(ProactiveEatOutcome::Skipped {
                reason: "z_key_not_visible",
            });
        };
        if stamina.empty_slot_score_above(&eat_view, z_xy) >= EMPTY_SLOT_GRAY_CC_THRESHOLD {
            return Ok(ProactiveEatOutcome::Skipped {
                reason: "food_slot_empty",
            });
        }

        let eat_permit = pre_emit_guard.allow_quick_food_eat_for_frame(eat_frame.seq);
        let tap_res = ctx.key_tap(LogicalKey::QuickFood, MIN_KEY_PULSE_MS, &eat_frame);
        drop(eat_permit);

        match tap_res {
            Ok(()) => {
                pressed = true;
                break;
            }
            Err(RuntimeError::EmitBlocked(EmitBlockReason::Other(ref msg)))
                if msg == "fishing_quick_food_permit_required" =>
            {
                continue;
            }
            Err(RuntimeError::Stopped(reason)) => return Err(RuntimeError::Stopped(reason)),
            Err(_) => {
                return Ok(ProactiveEatOutcome::Skipped {
                    reason: "emit_blocked_pre_press",
                });
            }
        }
    }

    if !pressed {
        return Ok(ProactiveEatOutcome::Skipped {
            reason: "permit_frame_mismatch",
        });
    }

    // Post-press settle verification: once `[Z]` was emitted, unexpected dialogue/UI block MUST
    // fail closed (NEVER swallowed or dismissed with blind `F`).
    let press_done_at = ctx.now();
    let settle_deadline = press_done_at + Duration::from_millis(cfg.settle_timeout_ms.max(200));
    let confirm_needed = cfg.recovery_confirm_frames.max(1);
    let mut clean_streak = 0usize;
    let mut poll_anchor = press_done_at;

    while ctx.now() < settle_deadline {
        if ctx.is_stopped() {
            return Err(RuntimeError::Stopped(ctx.stop_reason()));
        }
        let remain = settle_deadline.saturating_duration_since(ctx.now());
        if remain.is_zero() {
            break;
        }
        let step = poll_step.min(remain);
        let next_frame = match sleep_and_capture_settled_after(
            ctx,
            poll_anchor,
            step,
            remain.min(frame_timeout).max(Duration::from_millis(50)),
        ) {
            Ok(f) => f,
            Err(RuntimeError::Stopped(r)) => return Err(RuntimeError::Stopped(r)),
            Err(RuntimeError::Platform(PlatformError::FrozenFrame(_)))
                if ctx.now() >= settle_deadline =>
            {
                break;
            }
            Err(err) => return Err(err),
        };
        poll_anchor = next_frame.captured_at;
        cur_frame = next_frame;

        let view = FrameView::new(&cur_frame)
            .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;

        if stamina.is_food_ui_blocked(&view) {
            return Err(fail_with_safety_stop(
                ctx,
                stop_guard,
                pre_emit_guard,
                &cur_frame,
                "stamina_eat_blocked",
                "game rejected proactive portable food press (UI blocked toast); stopping safely",
            ));
        }
        if dialogue.detect_dialogue(&view).is_some() {
            return Err(fail_with_safety_stop(
                ctx,
                stop_guard,
                pre_emit_guard,
                &cur_frame,
                "stamina_eat_blocked",
                "unexpected dialogue/confirmation prompt appeared after proactive Z press; refusing to press F blindly",
            ));
        }

        if !is_settled_idle_hud(vision, &view) {
            clean_streak = 0;
            continue;
        }
        if !stamina.is_zero_hunger(&view) && !stamina.has_no_stamina_icon(&view) {
            clean_streak += 1;
            if clean_streak >= confirm_needed {
                stop_guard.note_auto_eat();
                stop_guard.publish_telemetry(ctx, "auto_eat", false, "提前补充体力", true);
                let _ = pre_emit_guard.take_latched_stamina_alert();
                tracing::info!(
                    low_digit,
                    elapsed_ms = ctx.now().saturating_duration_since(press_done_at).as_millis() as u64,
                    "proactive low-stamina portable food eat completed cleanly"
                );
                return Ok(ProactiveEatOutcome::Eaten { frame: cur_frame });
            }
        } else {
            clean_streak = 0;
        }
    }

    Err(fail_with_safety_stop(
        ctx,
        stop_guard,
        pre_emit_guard,
        &cur_frame,
        "stamina_eat_failed",
        format!(
            "proactive portable food eat did not confirm settled idle HUD within {} ms; stopping safely",
            cfg.settle_timeout_ms
        ),
    ))
}

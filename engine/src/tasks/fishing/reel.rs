//! Shared bite-waiting (`wait_for_bite`), red-line-guarded reeling (`run_reel_loop` with Q5
//! 45 ms / `>= 2` frame fast release), and zero-OCR catch dialogue dismissal (`dismiss_catch_dialogue`).
//!
//! ## Hard 3D Pointer-Lock & Q5 Fast-Release Invariants
//! 1. **Zero `MoveAbs`**: `wait_for_bite`, `run_reel_loop`, and `dismiss_catch_dialogue` NEVER emit
//!    `MoveAbs`, `click_left`, `drag_left`, or `MouseLeftDown(pt)`. Reeling holds/releases LMB
//!    exclusively via [`TaskContext::with_mouse_left_held`] + [`TaskContext::set_held_inputs`];
//!    dialogue advancement uses [`TaskContext::key_tap`] (`LogicalKey::Interact`).
//! 2. **Q5 45 ms red-line fast release**: When `>= 2` consecutive frames (~45 ms) detect a taut red
//!    fishing line, LMB is released immediately via [`TaskContext::set_held_inputs`] with an empty
//!    [`HeldInputs`] set — taking the atomic pure-release path exempt from both
//!    `MIN_KEY_PULSE_MS = 70` and `DEFAULT_INTENT_TTL = 250 ms` so tension snap never waits on a
//!    70 ms pulse floor or expires on frame age.

use crate::game::{LogicalKey, RefPoint, RefRect};
use crate::platform::{Frame, HeldInputs, MIN_KEY_PULSE_MS};
use crate::runtime::{RuntimeError, StopReason, TaskContext};
use crate::tasks::fishing::guard::{FishingPreEmitGuard, FishingStopGuard, FishingStopTrigger};
use crate::tasks::fishing::rod::{current_or_fresh_frame, is_idle_hud, retract_cast_and_wait};
use crate::tasks::fishing::vision::{
    BiteHit, DialogueDetector, DialogueHit, DialogueKind, FishingVision, ReelBackgroundModel,
    RoundLineLock, StaminaVision, RED_LINE_ROI,
};
use crate::vision::cv::FrameView;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Default bite wait timeout (25 seconds).
pub const DEFAULT_BITE_TIMEOUT_MS: u64 = 25_000;

/// Default reel timeout (45 seconds).
pub const DEFAULT_REEL_TIMEOUT_MS: u64 = 45_000;

/// Default initial hookset lift protection window (1.10 s, aligned with MaaPetit).
pub const DEFAULT_INITIAL_LIFT_MS: u64 = 1_100;

/// Q5: consecutive red-line frames required to trigger immediate LMB release (`>= 2` frames ≈ 45 ms).
pub const DEFAULT_RED_TRIGGER_FRAMES: usize = 2;

/// Q5: minimum safe cooldown after a red-line fast release before resuming LMB pull (45 ms).
pub const DEFAULT_RED_COOLDOWN_MS: u64 = 45;

/// Default consecutive non-red frames required before resuming pull after a red-line release.
pub const DEFAULT_RED_CLEAR_CONFIRM_FRAMES: usize = 2;

// ===========================================================================
// 1. `wait_for_bite` & Optional Inland Bobber Escape Monitor
// ===========================================================================

/// Configuration for [`wait_for_bite`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct WaitBiteConfig {
    /// Maximum wait duration before retracting and returning [`BiteOutcome::TimedOut`].
    pub timeout_ms: u64,
    /// Polling sleep between fresh frames while waiting for bite.
    pub poll_interval_ms: u64,
    /// Grace window before bottom-right `Tab` reappearance counts as a cancelled cast.
    pub tab_return_grace_ms: u64,
    /// Consecutive `Tab`-visible frames required after grace period to report cancellation.
    pub tab_return_confirm_frames: usize,
    /// Timeout when retracting the line on escape/timeout/limit.
    pub retract_timeout_ms: u64,
    /// Retries when retracting the line.
    pub retract_retries: usize,
    /// Timeout waiting for each fresh frame.
    pub frame_timeout_ms: u64,
}

impl Default for WaitBiteConfig {
    fn default() -> Self {
        Self {
            timeout_ms: DEFAULT_BITE_TIMEOUT_MS,
            poll_interval_ms: 60,
            tab_return_grace_ms: 1_800,
            tab_return_confirm_frames: 3,
            retract_timeout_ms: 2_400,
            retract_retries: 2,
            frame_timeout_ms: 600,
        }
    }
}

/// Typed result of [`wait_for_bite`].
#[derive(Debug, Clone)]
pub enum BiteOutcome {
    /// Golden hook bite icon detected; caller should immediately enter [`run_reel_loop`].
    Bitten { hit: BiteHit, frame: Arc<Frame> },
    /// Catch/new-fish dialogue appeared early before bite icon was sampled.
    EarlyDialogue { hit: DialogueHit, frame: Arc<Frame> },
    /// Escape monitor detected fish departure / bobber loss and retracted early.
    Escaped { retracted: bool },
    /// Bite timeout expired; line was retracted safely.
    TimedOut { retracted: bool },
    /// Bottom-right idle `Tab` returned unexpectedly (cast was cancelled or never landed).
    CastCancelled,
    /// External stop signal triggered.
    Stopped(Option<StopReason>),
    /// Session stop limit (`max_catches` / `max_duration_min` / `no_catch_timeout_min`) reached.
    LimitReached(FishingStopTrigger),
}

/// Optional built-in inland bobber/ripple escape monitor backed by
/// [`FishingVision::detect_inland_bobber`] and [`FishingVision::detect_inland_bobber_ripple`].
///
/// Tracks whether the bobber was ever seen in the water mask and triggers early escape when the
/// bobber disappears for `missing_confirm_frames` consecutive frames (without an active ripple)
/// after `grace_ms` has elapsed since cast entry.
pub struct InlandBobberEscapeMonitor<'a> {
    vision: &'a FishingVision,
    water_mask: &'a [u8],
    grace: Duration,
    missing_confirm_frames: usize,
    last_bobber: Option<RefPoint>,
    missing_streak: usize,
    ripple_seen: bool,
}

impl<'a> InlandBobberEscapeMonitor<'a> {
    pub fn new(
        vision: &'a FishingVision,
        water_mask: &'a [u8],
        grace_ms: u64,
        missing_confirm_frames: usize,
    ) -> Self {
        Self {
            vision,
            water_mask,
            grace: Duration::from_millis(grace_ms),
            missing_confirm_frames: missing_confirm_frames.max(1),
            last_bobber: None,
            missing_streak: 0,
            ripple_seen: false,
        }
    }

    pub fn last_bobber(&self) -> Option<RefPoint> {
        self.last_bobber
    }

    pub fn ripple_seen(&self) -> bool {
        self.ripple_seen
    }

    /// Evaluate a fresh frame during [`wait_for_bite`]. Returns `true` when early retract is advised.
    pub fn check_escaped(&mut self, view: &FrameView<'_>, now: Instant, started_at: Instant) -> bool {
        if let Some(pos) = self.vision.detect_inland_bobber(view, self.water_mask) {
            self.last_bobber = Some(pos);
            self.missing_streak = 0;
            if self
                .vision
                .detect_inland_bobber_ripple(view, self.water_mask, pos)
            {
                self.ripple_seen = true;
            }
            return false;
        }

        if now.saturating_duration_since(started_at) < self.grace {
            return false;
        }

        // If a ripple is still active around the last known bobber position, keep waiting for bite.
        if let Some(prev) = self.last_bobber {
            if self
                .vision
                .detect_inland_bobber_ripple(view, self.water_mask, prev)
            {
                self.ripple_seen = true;
                self.missing_streak = 0;
                return false;
            }
        }

        self.missing_streak += 1;
        self.missing_streak >= self.missing_confirm_frames
    }
}

/// Poll fresh frames waiting for [`FishingVision::detect_bite`] (zero WASAPI audio) while
/// monitoring stop signals, session limits, zero-OCR stamina safety, unexpected dialogues,
/// cancelled casts, and optional bobber/fish escape callbacks.
///
/// Retracts safely using pure 3D left-mouse pulses (ZERO `MoveAbs`) on escape, timeout, or
/// session limit expiration.
#[allow(clippy::too_many_arguments)]
pub fn wait_for_bite<F>(
    ctx: &TaskContext,
    vision: &FishingVision,
    dialogue: &DialogueDetector,
    stamina: &StaminaVision,
    guard: &mut FishingStopGuard,
    cfg: &WaitBiteConfig,
    mut escape_check: Option<F>,
) -> Result<BiteOutcome, RuntimeError>
where
    F: FnMut(&FrameView<'_>, Instant, Instant) -> bool,
{
    if ctx.is_stopped() {
        return Ok(BiteOutcome::Stopped(ctx.stop_reason()));
    }

    let frame_timeout = Duration::from_millis(cfg.frame_timeout_ms.max(50));
    let retract_timeout = Duration::from_millis(cfg.retract_timeout_ms.max(100));
    let tab_grace = Duration::from_millis(cfg.tab_return_grace_ms);
    let tab_confirm = cfg.tab_return_confirm_frames.max(1);

    let start_frame = current_or_fresh_frame(ctx, frame_timeout)?;
    let started_at = ctx.now();
    let deadline = started_at + Duration::from_millis(cfg.timeout_ms.max(1));
    let mut last_seq = start_frame.seq;
    let mut tab_return_streak = 0usize;

    while ctx.now() < deadline {
        if ctx.is_stopped() {
            return Ok(BiteOutcome::Stopped(ctx.stop_reason()));
        }
        let now = ctx.now();
        if let Some(trigger) = guard.check_limits(now) {
            let _ = retract_cast_and_wait(ctx, vision, retract_timeout, cfg.retract_retries)?;
            return Ok(BiteOutcome::LimitReached(trigger));
        }

        let frame = ctx.wait_frame_after_seq(last_seq, frame_timeout)?;
        last_seq = frame.seq;
        let now = ctx.now();
        let view =
            FrameView::new(&frame).map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;

        guard.check_stamina(ctx, stamina, &frame, &view)?;

        if let Some(hit) = vision.detect_bite(&view) {
            if ctx.is_stopped() {
                return Ok(BiteOutcome::Stopped(ctx.stop_reason()));
            }
            return Ok(BiteOutcome::Bitten { hit, frame });
        }

        if let Some(hit) = dialogue.detect_dialogue(&view) {
            if ctx.is_stopped() {
                return Ok(BiteOutcome::Stopped(ctx.stop_reason()));
            }
            return Ok(BiteOutcome::EarlyDialogue { hit, frame });
        }

        if now.saturating_duration_since(started_at) >= tab_grace {
            if vision.is_tool_visible(&view) {
                tab_return_streak += 1;
                if tab_return_streak >= tab_confirm {
                    guard.note_cancelled();
                    return Ok(BiteOutcome::CastCancelled);
                }
            } else {
                tab_return_streak = 0;
            }
        }

        if let Some(ref mut check_fn) = escape_check {
            if check_fn(&view, now, started_at) {
                if ctx.is_stopped() {
                    return Ok(BiteOutcome::Stopped(ctx.stop_reason()));
                }
                let retracted =
                    retract_cast_and_wait(ctx, vision, retract_timeout, cfg.retract_retries)?;
                guard.note_escaped();
                return Ok(BiteOutcome::Escaped { retracted });
            }
        }

        if cfg.poll_interval_ms > 0 {
            ctx.sleep_interruptible(Duration::from_millis(cfg.poll_interval_ms))?;
        }
    }

    if ctx.is_stopped() {
        return Ok(BiteOutcome::Stopped(ctx.stop_reason()));
    }
    let retracted = retract_cast_and_wait(ctx, vision, retract_timeout, cfg.retract_retries)?;
    guard.note_timed_out();
    Ok(BiteOutcome::TimedOut { retracted })
}

// ===========================================================================
// 2. Zero-OCR Catch Dialogue Dismissal (`dismiss_catch_dialogue`)
// ===========================================================================

/// Configuration for [`dismiss_catch_dialogue`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DialogueDismissConfig {
    /// Maximum key-tap advance steps before aborting (prevents infinite loops).
    pub max_steps: usize,
    /// Maximum total waiting polls (`DialogueKind::Waiting`) before aborting.
    pub max_wait_polls: usize,
    /// Overall wall/mock timeout in milliseconds.
    pub timeout_ms: u64,
    /// Delay after tapping `LogicalKey::Interact` (`F`) before reading the next frame.
    pub advance_settle_ms: u64,
    /// Delay while observing `DialogueKind::Waiting` dots animation.
    pub waiting_poll_ms: u64,
    /// Brief confirmation wait when dialogue disappears while idle HUD is still fading in.
    pub clear_confirm_ms: u64,
    /// Timeout waiting for each fresh frame.
    pub frame_timeout_ms: u64,
}

impl Default for DialogueDismissConfig {
    fn default() -> Self {
        Self {
            max_steps: 12,
            max_wait_polls: 30,
            timeout_ms: 8_000,
            advance_settle_ms: 250,
            waiting_poll_ms: 120,
            clear_confirm_ms: 200,
            frame_timeout_ms: 600,
        }
    }
}

/// Outcome of [`dismiss_catch_dialogue`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DialogueDismissOutcome {
    /// Dialogue disappeared cleanly (or was never present).
    Dismissed { steps: usize },
    /// Reached `max_steps` without dialogue clearing.
    StepLimitReached { steps: usize },
    /// Reached `timeout_ms` or `max_wait_polls` without dialogue clearing.
    TimedOut { steps: usize },
}

/// Dismiss new-fish / encyclopedia / friendship catch dialogue bubbles via zero-OCR
/// [`DialogueDetector`] (`Choice / Waiting / Teardrop / Typing`, with built-in `[F]` suppression).
///
/// - Acquires an RAII [`crate::tasks::fishing::guard::DialogueDismissPermit`] when `pre_emit_guard`
///   is supplied so the press-only `PreEmitHook` permits `LogicalKey::Interact` (`F`) while
///   continuing to block unrelated movement/cast presses.
/// - Strictly bounded by `cfg.max_steps`, `cfg.max_wait_polls`, and `cfg.timeout_ms`.
/// - Emits ZERO `MoveAbs` actions.
pub fn dismiss_catch_dialogue(
    ctx: &TaskContext,
    vision: &FishingVision,
    dialogue: &DialogueDetector,
    pre_emit_guard: Option<&FishingPreEmitGuard>,
    initial_frame: Option<Arc<Frame>>,
    cfg: &DialogueDismissConfig,
) -> Result<DialogueDismissOutcome, RuntimeError> {
    if ctx.is_stopped() {
        return Err(RuntimeError::Stopped(ctx.stop_reason()));
    }
    let _permit = pre_emit_guard.map(FishingPreEmitGuard::allow_dialogue_dismiss);

    let frame_timeout = Duration::from_millis(cfg.frame_timeout_ms.max(50));
    let deadline = ctx.now() + Duration::from_millis(cfg.timeout_ms.max(1));
    let mut frame = match initial_frame {
        Some(f) => f,
        None => current_or_fresh_frame(ctx, frame_timeout)?,
    };
    let mut steps = 0usize;
    let mut wait_polls = 0usize;

    loop {
        if ctx.is_stopped() {
            return Err(RuntimeError::Stopped(ctx.stop_reason()));
        }
        if ctx.now() >= deadline {
            return Ok(DialogueDismissOutcome::TimedOut { steps });
        }

        let view =
            FrameView::new(&frame).map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;
        let hit = dialogue.detect_dialogue(&view);

        let Some(hit) = hit else {
            if is_idle_hud(vision, &view) {
                return Ok(DialogueDismissOutcome::Dismissed { steps });
            }
            // Brief confirmation frame in case a multi-page dialogue is transitioning between pages.
            if cfg.clear_confirm_ms > 0 {
                ctx.sleep_interruptible(Duration::from_millis(cfg.clear_confirm_ms))?;
            }
            let remain = deadline.saturating_duration_since(ctx.now());
            if remain.is_zero() {
                return Ok(DialogueDismissOutcome::Dismissed { steps });
            }
            match ctx.wait_frame_after_seq(frame.seq, remain.min(frame_timeout)) {
                Ok(next) => {
                    let next_view = FrameView::new(&next)
                        .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;
                    if dialogue.detect_dialogue(&next_view).is_none() {
                        return Ok(DialogueDismissOutcome::Dismissed { steps });
                    }
                    frame = next;
                    continue;
                }
                Err(RuntimeError::Stopped(reason)) => return Err(RuntimeError::Stopped(reason)),
                Err(_) => return Ok(DialogueDismissOutcome::Dismissed { steps }),
            }
        };

        match hit.kind {
            DialogueKind::Waiting => {
                wait_polls += 1;
                if wait_polls > cfg.max_wait_polls {
                    return Ok(DialogueDismissOutcome::TimedOut { steps });
                }
                if cfg.waiting_poll_ms > 0 {
                    ctx.sleep_interruptible(Duration::from_millis(cfg.waiting_poll_ms))?;
                }
                let remain = deadline.saturating_duration_since(ctx.now());
                if remain.is_zero() {
                    return Ok(DialogueDismissOutcome::TimedOut { steps });
                }
                frame = ctx.wait_frame_after_seq(frame.seq, remain.min(frame_timeout))?;
            }
            DialogueKind::Typing | DialogueKind::Teardrop | DialogueKind::Choice => {
                if steps >= cfg.max_steps {
                    return Ok(DialogueDismissOutcome::StepLimitReached { steps });
                }
                ctx.key_tap(LogicalKey::Interact, MIN_KEY_PULSE_MS, &frame)?;
                steps += 1;
                if cfg.advance_settle_ms > 0 {
                    ctx.sleep_interruptible(Duration::from_millis(cfg.advance_settle_ms))?;
                }
                let remain = deadline.saturating_duration_since(ctx.now());
                if remain.is_zero() {
                    return Ok(DialogueDismissOutcome::TimedOut { steps });
                }
                frame = ctx.wait_frame_after_seq(frame.seq, remain.min(frame_timeout))?;
            }
        }
    }
}

// ===========================================================================
// 3. `run_reel_loop` (Q5 45 ms Red-Line Fast Release + Catch Settlement)
// ===========================================================================

/// Configuration for [`run_reel_loop`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReelConfig {
    /// Maximum reeling duration before aborting as [`ReelOutcome::TimedOut`].
    pub timeout_ms: u64,
    /// Initial hookset lift window (ms) during which static red background segments are learned.
    pub initial_lift_ms: u64,
    /// Minimum elapsed time (ms) before bottom-right idle HUD confirms catch completion.
    pub idle_confirm_grace_ms: u64,
    /// Consecutive idle-HUD frames required to confirm normal catch completion.
    pub idle_confirm_frames: usize,
    /// Q5: consecutive red-line frames required to trigger immediate pure LMB release (`>= 2`).
    pub red_trigger_frames: usize,
    /// Q5: minimum safe cooldown duration (ms) after red-line release before resuming LMB pull.
    pub red_cooldown_ms: u64,
    /// Consecutive non-red frames required after cooldown before resuming LMB pull.
    pub red_clear_confirm_frames: usize,
    /// Loop poll interval (ms) between frame captures during reeling.
    pub poll_interval_ms: u64,
    /// Search bounds for [`FishingVision::detect_red_line`] (`RED_LINE_ROI` by default).
    pub red_line_bounds: RefRect,
    /// Timeout waiting for each fresh frame.
    pub frame_timeout_ms: u64,
    /// Configuration for zero-OCR catch dialogue settlement.
    pub dialogue: DialogueDismissConfig,
}

impl Default for ReelConfig {
    fn default() -> Self {
        Self {
            timeout_ms: DEFAULT_REEL_TIMEOUT_MS,
            initial_lift_ms: DEFAULT_INITIAL_LIFT_MS,
            idle_confirm_grace_ms: 800,
            idle_confirm_frames: 2,
            red_trigger_frames: DEFAULT_RED_TRIGGER_FRAMES,
            red_cooldown_ms: DEFAULT_RED_COOLDOWN_MS,
            red_clear_confirm_frames: DEFAULT_RED_CLEAR_CONFIRM_FRAMES,
            poll_interval_ms: 22,
            red_line_bounds: RED_LINE_ROI,
            frame_timeout_ms: 600,
            dialogue: DialogueDismissConfig::default(),
        }
    }
}

/// Result of [`run_reel_loop`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ReelOutcome {
    /// Fish caught and settled (idle HUD returned or catch dialogue dismissed).
    Caught {
        is_new_dialogue: bool,
        red_releases: u32,
        dialogue_steps: usize,
    },
    /// Reeling exceeded `cfg.timeout_ms`.
    TimedOut { red_releases: u32 },
    /// External stop signal triggered.
    Stopped {
        reason: Option<StopReason>,
        red_releases: u32,
    },
}

enum InternalReelExit {
    CaughtIdle {
        red_releases: u32,
    },
    NewCatchDialogue {
        frame: Arc<Frame>,
        red_releases: u32,
    },
    TimedOut {
        red_releases: u32,
    },
    Stopped {
        reason: Option<StopReason>,
        red_releases: u32,
    },
}

/// Run the shared reeling state machine with [`ReelBackgroundModel`], [`RoundLineLock`],
/// Q5 45 ms (`>= 2` frames) TTL-exempt red-line fast release, zero-OCR stamina safety stop,
/// and zero-OCR catch dialogue dismissal.
///
/// - Holds LMB inside RAII [`TaskContext::with_mouse_left_held`] (ZERO `MoveAbs`, leak-proof on
///   `Ok`, `Err`, `SafetyStop`, and panic unwind).
/// - On `>= cfg.red_trigger_frames` consecutive red-line frames, immediately invokes
///   `ctx.set_held_inputs(&HeldInputs::empty(), &frame)` (atomic pure-release path exempt from
///   `MIN_KEY_PULSE_MS = 70` and `DEFAULT_INTENT_TTL = 250 ms`), waits until red clears for
///   `cfg.red_clear_confirm_frames` and at least `cfg.red_cooldown_ms`, then resumes LMB hold.
/// - Automatically dismisses catch dialogues via [`dismiss_catch_dialogue`] after LMB is released
///   and updates [`FishingStopGuard`] statistics (`note_catch`, `note_red_line_releases`,
///   `note_dialogue_dismissed`).
#[allow(clippy::too_many_arguments)]
pub fn run_reel_loop(
    ctx: &TaskContext,
    vision: &FishingVision,
    dialogue: &DialogueDetector,
    stamina: &StaminaVision,
    guard: &mut FishingStopGuard,
    pre_emit_guard: Option<&FishingPreEmitGuard>,
    cfg: &ReelConfig,
) -> Result<ReelOutcome, RuntimeError> {
    if ctx.is_stopped() {
        return Ok(ReelOutcome::Stopped {
            reason: ctx.stop_reason(),
            red_releases: 0,
        });
    }

    let frame_timeout = Duration::from_millis(cfg.frame_timeout_ms.max(50));
    let start_frame = current_or_fresh_frame(ctx, frame_timeout)?;
    let start_view = FrameView::new(&start_frame)
        .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;
    guard.check_stamina(ctx, stamina, &start_frame, &start_view)?;

    // If a catch dialogue is already visible on entry, dismiss directly without pressing LMB.
    if dialogue.detect_dialogue(&start_view).is_some() {
        let dismiss_outcome = dismiss_catch_dialogue(
            ctx,
            vision,
            dialogue,
            pre_emit_guard,
            Some(start_frame),
            &cfg.dialogue,
        )?;
        let dialogue_steps = match dismiss_outcome {
            DialogueDismissOutcome::Dismissed { steps }
            | DialogueDismissOutcome::StepLimitReached { steps }
            | DialogueDismissOutcome::TimedOut { steps } => steps,
        };
        if dialogue_steps > 0 {
            guard.note_dialogue_dismissed();
        }
        guard.note_catch(ctx.now(), true);
        return Ok(ReelOutcome::Caught {
            is_new_dialogue: true,
            red_releases: 0,
            dialogue_steps,
        });
    }

    let initial_lift = Duration::from_millis(cfg.initial_lift_ms);
    let idle_grace = Duration::from_millis(cfg.idle_confirm_grace_ms);
    let idle_confirm_frames = cfg.idle_confirm_frames.max(1);
    let red_trigger_frames = cfg.red_trigger_frames.max(1);
    let red_cooldown = Duration::from_millis(cfg.red_cooldown_ms);
    let red_clear_confirm = cfg.red_clear_confirm_frames.max(1);

    let mut bg_model = ReelBackgroundModel::new(cfg.red_line_bounds);
    let mut line_lock = RoundLineLock::new(cfg.red_line_bounds);

    let reel_exit: InternalReelExit = ctx.with_mouse_left_held(&start_frame, || {
        let reel_start = ctx.now();
        let reel_deadline = reel_start + Duration::from_millis(cfg.timeout_ms.max(1));
        let mut last_seq = start_frame.seq;
        let mut lmb_held = true;
        let mut idle_streak = 0usize;
        let mut red_streak = 0usize;
        let mut red_clear_streak = 0usize;
        let mut red_released_at: Option<Instant> = None;
        let mut red_releases = 0u32;

        while ctx.now() < reel_deadline {
            if ctx.is_stopped() {
                let _ = ctx.set_held_inputs(&HeldInputs::empty(), &start_frame);
                return Ok(InternalReelExit::Stopped {
                    reason: ctx.stop_reason(),
                    red_releases,
                });
            }

            let frame = ctx.wait_frame_after_seq(last_seq, frame_timeout)?;
            last_seq = frame.seq;
            let now = ctx.now();
            let elapsed = now.saturating_duration_since(reel_start);
            let view = FrameView::new(&frame)
                .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;

            // Priority 1: Stamina safety stop (releases all inputs immediately & returns SafetyStop).
            guard.check_stamina(ctx, stamina, &frame, &view)?;

            // Priority 2: New-catch / encyclopedia dialogue bubble -> release immediately.
            if dialogue.detect_dialogue(&view).is_some() {
                if lmb_held {
                    ctx.set_held_inputs(&HeldInputs::empty(), &frame)?;
                }
                return Ok(InternalReelExit::NewCatchDialogue {
                    frame,
                    red_releases,
                });
            }

            // Priority 3: Idle HUD returned -> fish caught.
            if elapsed >= idle_grace {
                if is_idle_hud(vision, &view) {
                    idle_streak += 1;
                    if idle_streak >= idle_confirm_frames {
                        if lmb_held {
                            ctx.set_held_inputs(&HeldInputs::empty(), &frame)?;
                        }
                        return Ok(InternalReelExit::CaughtIdle { red_releases });
                    }
                } else {
                    idle_streak = 0;
                }
            }

            // Priority 4: Initial hookset lift window (train safe background model, keep pulling).
            if elapsed < initial_lift {
                bg_model.observe_safe(elapsed.as_secs_f64(), &view);
                if cfg.poll_interval_ms > 0 {
                    ctx.sleep_interruptible(Duration::from_millis(cfg.poll_interval_ms))?;
                }
                continue;
            }

            // Hold steady for one confirmation frame if idle HUD was just spotted.
            if idle_streak > 0 {
                if cfg.poll_interval_ms > 0 {
                    ctx.sleep_interruptible(Duration::from_millis(cfg.poll_interval_ms))?;
                }
                continue;
            }

            // Priority 5: Red-line tension detection via `ReelBackgroundModel` + `RoundLineLock`.
            // Search locked region first, falling back to full `red_line_bounds` on miss.
            let mut red_hit = vision.detect_red_line(&view, Some(&mut bg_model), Some(&mut line_lock));
            if red_hit.is_none() && line_lock.region().is_some() {
                let fallback = vision.detect_red_line_in_region(
                    &view,
                    cfg.red_line_bounds,
                    &[],
                    Some(&mut bg_model),
                );
                if let Some(hit) = fallback {
                    line_lock.reset();
                    line_lock.observe(Some(hit));
                    red_hit = Some(hit);
                }
            }

            if lmb_held {
                if red_hit.is_some() {
                    red_streak += 1;
                    red_clear_streak = 0;
                    if red_streak >= red_trigger_frames {
                        // Q5: Immediate atomic pure-release exempt from MIN_KEY_PULSE_MS (70 ms)
                        // and DEFAULT_INTENT_TTL (250 ms) — zero MoveAbs.
                        ctx.set_held_inputs(&HeldInputs::empty(), &frame)?;
                        lmb_held = false;
                        red_released_at = Some(now);
                        red_releases = red_releases.saturating_add(1);
                    }
                } else {
                    red_streak = 0;
                    bg_model.observe_safe(elapsed.as_secs_f64(), &view);
                }
            } else {
                // Currently released for red-line tension relief: wait until red clears and
                // cooldown elapses before resuming LMB pull.
                if red_hit.is_some() {
                    red_clear_streak = 0;
                } else {
                    red_clear_streak += 1;
                    let cooled_down = red_released_at
                        .map(|t| now.saturating_duration_since(t) >= red_cooldown)
                        .unwrap_or(true);
                    if cooled_down && red_clear_streak >= red_clear_confirm {
                        red_streak = 0;
                        red_clear_streak = 0;
                        red_released_at = None;
                        line_lock.reset();
                        match ctx.set_held_inputs(
                            &HeldInputs::empty().with_left_mouse(true),
                            &frame,
                        ) {
                            Ok(()) => {
                                lmb_held = true;
                            }
                            Err(RuntimeError::EmitBlocked(_)) => {
                                // A dialogue or stamina alert appeared on a fresher frame;
                                // stay released and let the next iteration classify it cleanly.
                                lmb_held = false;
                            }
                            Err(err) => return Err(err),
                        }
                    }
                }
            }

            if cfg.poll_interval_ms > 0 {
                ctx.sleep_interruptible(Duration::from_millis(cfg.poll_interval_ms))?;
            }
        }

        if lmb_held {
            let _ = ctx.set_held_inputs(&HeldInputs::empty(), &start_frame);
        }
        Ok(InternalReelExit::TimedOut { red_releases })
    })?;

    match reel_exit {
        InternalReelExit::CaughtIdle { red_releases } => {
            guard.note_red_line_releases(red_releases);
            guard.note_catch(ctx.now(), false);
            Ok(ReelOutcome::Caught {
                is_new_dialogue: false,
                red_releases,
                dialogue_steps: 0,
            })
        }
        InternalReelExit::NewCatchDialogue {
            frame,
            red_releases,
        } => {
            let dismiss_outcome = dismiss_catch_dialogue(
                ctx,
                vision,
                dialogue,
                pre_emit_guard,
                Some(frame),
                &cfg.dialogue,
            )?;
            let dialogue_steps = match dismiss_outcome {
                DialogueDismissOutcome::Dismissed { steps }
                | DialogueDismissOutcome::StepLimitReached { steps }
                | DialogueDismissOutcome::TimedOut { steps } => steps,
            };
            guard.note_red_line_releases(red_releases);
            if dialogue_steps > 0 {
                guard.note_dialogue_dismissed();
            }
            guard.note_catch(ctx.now(), true);
            Ok(ReelOutcome::Caught {
                is_new_dialogue: true,
                red_releases,
                dialogue_steps,
            })
        }
        InternalReelExit::TimedOut { red_releases } => {
            guard.note_red_line_releases(red_releases);
            guard.note_timed_out();
            Ok(ReelOutcome::TimedOut { red_releases })
        }
        InternalReelExit::Stopped {
            reason,
            red_releases,
        } => {
            guard.note_red_line_releases(red_releases);
            Ok(ReelOutcome::Stopped {
                reason,
                red_releases,
            })
        }
    }
}

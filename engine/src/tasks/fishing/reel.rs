//! Shared bite-waiting (`wait_for_bite`), red-line-guarded reeling (`run_reel_loop` with Q5
//! 45 ms / `>= 2` frame fast release), and zero-OCR catch dialogue dismissal (`dismiss_catch_dialogue`).
//!
//! ## Hard 3D Pointer-Lock & Q5 Fast-Release Invariants
//! 1. **Zero `MoveAbs`**: `wait_for_bite`, `run_reel_loop`, and `dismiss_catch_dialogue` NEVER emit
//!    `MoveAbs`, `click_left`, `drag_left`, or `MouseLeftDown(pt)`. Reeling holds/releases LMB
//!    exclusively via [`TaskContext::with_mouse_left_held`] + [`TaskContext::set_held_inputs`];
//!    dialogue advancement uses [`TaskContext::key_tap`] (`LogicalKey::Interact`).
//! 2. **Q5 45 ms red-line fast release**: Under default configuration (`DEFAULT_INITIAL_LIFT_MS = 0`),
//!    every reeling frame runs red-line tension detection immediately from lift start (and frames
//!    with red lines are NEVER fed into `ReelBackgroundModel::observe_safe`). When `>= 2`
//!    consecutive frames (~45 ms) detect a taut red fishing line, LMB is released immediately via
//!    [`TaskContext::set_held_inputs`] with an empty [`HeldInputs`] set — taking the atomic
//!    pure-release path exempt from both `MIN_KEY_PULSE_MS = 70` and `DEFAULT_INTENT_TTL = 250 ms`.
//!    Cooldown timing starts AFTER pure release completes (`ctx.now()`).

use crate::game::{LogicalKey, RefPoint, RefRect};
use crate::platform::{Frame, HeldInputs, PlatformError, MIN_KEY_PULSE_MS};
use crate::runtime::{RuntimeError, StopReason, TaskContext};
use crate::tasks::fishing::audio::KnockGate;
use crate::tasks::fishing::guard::{
    is_recoverable_stamina_stop_code, resolve_stamina_emit_block, stamina_code_from_emit_block,
    FishingPreEmitGuard, FishingStopGuard, FishingStopTrigger,
};
use crate::tasks::fishing::rod::{
    current_or_fresh_frame, is_idle_hud, retract_cast_and_wait_with_guard,
    DEFAULT_FISHING_FRAME_TIMEOUT_MS,
};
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

/// Default initial hookset lift protection window (`0 ms`: Q5 red-line protection is active
/// from frame 1 under default configuration so early real red lines always trigger release).
pub const DEFAULT_INITIAL_LIFT_MS: u64 = 0;

/// Q5: consecutive red-line frames required to trigger immediate LMB release (`>= 2` frames ≈ 45 ms).
pub const DEFAULT_RED_TRIGGER_FRAMES: usize = 2;

/// Q5: minimum safe cooldown after a red-line fast release before resuming LMB pull (45 ms).
pub const DEFAULT_RED_COOLDOWN_MS: u64 = 45;

/// Default consecutive non-red frames required before resuming pull after a red-line release.
pub const DEFAULT_RED_CLEAR_CONFIRM_FRAMES: usize = 2;

/// Default post-idle catch evidence confirmation window (ms) sampled after bottom-right idle HUD
/// returns to distinguish true catches (left catch toast pill or delayed catch dialogue) from
/// line snaps / mid-reel hook losses.
pub const DEFAULT_CATCH_EVIDENCE_WINDOW_MS: u64 = 900;

/// Maximum recency age (ms) for a late-reel (`elapsed >= idle_grace`) catch-toast observation to
/// immediately confirm `CaughtIdle` when idle HUD returns. Older/early-reel hits (such as a
/// previous cast's lingering toast) are NOT permanently latched and must be re-confirmed.
pub const DEFAULT_CATCH_TOAST_RECENCY_MS: u64 = 1_500;

fn default_catch_evidence_window_ms() -> u64 {
    DEFAULT_CATCH_EVIDENCE_WINDOW_MS
}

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
            frame_timeout_ms: DEFAULT_FISHING_FRAME_TIMEOUT_MS,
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

/// Periodic full-`BITE_SEARCH_ROI` fallback interval when `fast_bite` local hint scanning is active.
const FAST_BITE_FULL_FALLBACK_INTERVAL: Duration = Duration::from_millis(200);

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
    escape_check: Option<F>,
) -> Result<BiteOutcome, RuntimeError>
where
    F: FnMut(&FrameView<'_>, Instant, Instant) -> bool,
{
    wait_for_bite_with_hint(ctx, vision, dialogue, stamina, guard, cfg, None, escape_check)
}

/// Variant of [`wait_for_bite`] accepting an optional `bite_hint` (e.g. bobber drop coordinates)
/// for fast local `240×220` bite-icon scanning with a `200 ms` periodic full-ROI fallback.
#[allow(clippy::too_many_arguments)]
pub fn wait_for_bite_with_hint<F>(
    ctx: &TaskContext,
    vision: &FishingVision,
    dialogue: &DialogueDetector,
    stamina: &StaminaVision,
    guard: &mut FishingStopGuard,
    cfg: &WaitBiteConfig,
    bite_hint: Option<RefPoint>,
    escape_check: Option<F>,
) -> Result<BiteOutcome, RuntimeError>
where
    F: FnMut(&FrameView<'_>, Instant, Instant) -> bool,
{
    wait_for_bite_with_hint_and_audio(
        ctx,
        vision,
        dialogue,
        stamina,
        guard,
        cfg,
        bite_hint,
        None,
        escape_check,
    )
}

/// Full variant of [`wait_for_bite`] accepting both a local `bite_hint` and an optional
/// best-effort [`KnockGate`] (Windows WASAPI loopback audio silence early-retract gate;
/// transparent pure-vision fallback whenever `knock_gate` is `None` or `available() == false`).
#[allow(clippy::too_many_arguments)]
pub fn wait_for_bite_with_hint_and_audio<F>(
    ctx: &TaskContext,
    vision: &FishingVision,
    dialogue: &DialogueDetector,
    stamina: &StaminaVision,
    guard: &mut FishingStopGuard,
    cfg: &WaitBiteConfig,
    bite_hint: Option<RefPoint>,
    knock_gate: Option<&dyn KnockGate>,
    mut escape_check: Option<F>,
) -> Result<BiteOutcome, RuntimeError>
where
    F: FnMut(&FrameView<'_>, Instant, Instant) -> bool,
{
    if ctx.is_stopped() {
        return Ok(BiteOutcome::Stopped(ctx.stop_reason()));
    }
    if let Some(pre) = guard.pre_emit_guard() {
        pre.check_latched_stamina(ctx, guard)?;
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
    let mut last_full_bite_scan: Option<Instant> = None;

    let detect_bite_adaptive =
        |view: &FrameView<'_>, now: Instant, last_full: &mut Option<Instant>| -> Option<BiteHit> {
            if let Some(hint) = bite_hint {
                if let Some(hit) = vision.detect_bite_with_hint(view, Some(hint)) {
                    return Some(hit);
                }
                let full_due = last_full.is_none_or(|prev| {
                    now.saturating_duration_since(prev) >= FAST_BITE_FULL_FALLBACK_INTERVAL
                });
                if full_due {
                    *last_full = Some(now);
                    return vision.detect_bite(view);
                }
                None
            } else {
                vision.detect_bite(view)
            }
        };

    while ctx.now() < deadline {
        if ctx.is_stopped() {
            return Ok(BiteOutcome::Stopped(ctx.stop_reason()));
        }
        let now = ctx.now();
        if let Some(trigger) = guard.check_limits(now) {
            let retracted = retract_cast_and_wait_with_guard(
                ctx,
                vision,
                Some(guard),
                None,
                retract_timeout,
                cfg.retract_retries,
            )?;
            if !retracted {
                let fallback = ctx
                    .latest_frame()
                    .unwrap_or_else(|| Arc::clone(&start_frame));
                let _ = ctx.set_held_inputs(&HeldInputs::empty(), &fallback);
                return Err(RuntimeError::Other(format!(
                    "wait_for_bite reached limit ({trigger:?}) but failed to confirm idle rod retraction"
                )));
            }
            return Ok(BiteOutcome::LimitReached(trigger));
        }

        let frame = ctx.wait_frame_after_seq(last_seq, frame_timeout)?;
        last_seq = frame.seq;
        let now = ctx.now();
        let view =
            FrameView::new(&frame).map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;

        if guard.policy().auto_eat {
            // Under `auto_eat`, prioritize early catch dialogue settlement before low-stamina
            // recovery so a catch that just depleted stamina is recorded and checked against
            // `max_catches` before eating.
            if let Some(hit) = dialogue.detect_dialogue(&view) {
                if ctx.is_stopped() {
                    return Ok(BiteOutcome::Stopped(ctx.stop_reason()));
                }
                tracing::info!(
                    wait_ms = now.saturating_duration_since(started_at).as_millis() as u64,
                    "bite_result: early_dialogue"
                );
                return Ok(BiteOutcome::EarlyDialogue { hit, frame });
            }
            guard.check_stamina(ctx, stamina, &frame, &view)?;
            if let Some(hit) = detect_bite_adaptive(&view, now, &mut last_full_bite_scan) {
                if ctx.is_stopped() {
                    return Ok(BiteOutcome::Stopped(ctx.stop_reason()));
                }
                tracing::info!(
                    wait_ms = now.saturating_duration_since(started_at).as_millis() as u64,
                    "bite_result: bitten"
                );
                return Ok(BiteOutcome::Bitten { hit, frame });
            }
        } else {
            guard.check_stamina(ctx, stamina, &frame, &view)?;

            if let Some(hit) = detect_bite_adaptive(&view, now, &mut last_full_bite_scan) {
                if ctx.is_stopped() {
                    return Ok(BiteOutcome::Stopped(ctx.stop_reason()));
                }
                tracing::info!(
                    wait_ms = now.saturating_duration_since(started_at).as_millis() as u64,
                    "bite_result: bitten"
                );
                return Ok(BiteOutcome::Bitten { hit, frame });
            }

            if let Some(hit) = dialogue.detect_dialogue(&view) {
                if ctx.is_stopped() {
                    return Ok(BiteOutcome::Stopped(ctx.stop_reason()));
                }
                tracing::info!(
                    wait_ms = now.saturating_duration_since(started_at).as_millis() as u64,
                    "bite_result: early_dialogue"
                );
                return Ok(BiteOutcome::EarlyDialogue { hit, frame });
            }
        }

        if now.saturating_duration_since(started_at) >= tab_grace {
            if vision.is_tool_visible(&view) {
                tab_return_streak += 1;
                if tab_return_streak >= tab_confirm {
                    guard.note_cancelled_reason("cast_cancelled_idle");
                    tracing::info!(
                        wait_ms = now.saturating_duration_since(started_at).as_millis() as u64,
                        "bite_result: cast_cancelled"
                    );
                    return Ok(BiteOutcome::CastCancelled);
                }
            } else {
                tab_return_streak = 0;
            }
        }

        if let Some(gate) = knock_gate {
            if gate.available(now)
                && gate.knocks() == 0
                && gate.silent_secs(now) >= gate.silence_timeout_secs()
            {
                if ctx.is_stopped() {
                    return Ok(BiteOutcome::Stopped(ctx.stop_reason()));
                }
                let retracted = retract_cast_and_wait_with_guard(
                    ctx,
                    vision,
                    Some(guard),
                    None,
                    retract_timeout,
                    cfg.retract_retries,
                )?;
                guard.note_escaped();
                tracing::info!(
                    wait_ms = now.saturating_duration_since(started_at).as_millis() as u64,
                    silent_secs = format!("{:.2}", gate.silent_secs(now)),
                    retracted,
                    "bite_result: knock_audio_silence_retract"
                );
                return Ok(BiteOutcome::Escaped { retracted });
            }
        }

        if let Some(ref mut check_fn) = escape_check {
            if check_fn(&view, now, started_at) {
                if ctx.is_stopped() {
                    return Ok(BiteOutcome::Stopped(ctx.stop_reason()));
                }
                let retracted = retract_cast_and_wait_with_guard(
                    ctx,
                    vision,
                    Some(guard),
                    None,
                    retract_timeout,
                    cfg.retract_retries,
                )?;
                guard.note_escaped();
                tracing::info!(
                    wait_ms = now.saturating_duration_since(started_at).as_millis() as u64,
                    retracted,
                    "bite_result: escaped"
                );
                return Ok(BiteOutcome::Escaped { retracted });
            }
        }

        guard.publish_telemetry(ctx, "wait_bite", false, "等待咬钩", false);

        if cfg.poll_interval_ms > 0 {
            ctx.sleep_interruptible(Duration::from_millis(cfg.poll_interval_ms))?;
        }
    }

    if ctx.is_stopped() {
        return Ok(BiteOutcome::Stopped(ctx.stop_reason()));
    }
    let retracted = retract_cast_and_wait_with_guard(
        ctx,
        vision,
        Some(guard),
        None,
        retract_timeout,
        cfg.retract_retries,
    )?;
    guard.note_timed_out();
    tracing::info!(
        wait_ms = ctx.now().saturating_duration_since(started_at).as_millis() as u64,
        retracted,
        "bite_result: timed_out"
    );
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
            frame_timeout_ms: DEFAULT_FISHING_FRAME_TIMEOUT_MS,
        }
    }
}

/// Outcome of [`dismiss_catch_dialogue`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DialogueDismissOutcome {
    /// Dialogue disappeared cleanly and was verified absent on a fresh confirmation frame.
    Dismissed { steps: usize },
    /// Reached `max_steps` without dialogue clearing.
    StepLimitReached { steps: usize },
    /// Reached `timeout_ms` or `max_wait_polls` without dialogue clearing.
    TimedOut { steps: usize },
}

/// Dismiss new-fish / encyclopedia / friendship catch dialogue bubbles via zero-OCR
/// [`DialogueDetector`] (`Choice / Waiting / Teardrop / Typing`, with built-in `[F]` suppression).
///
/// - Scopes [`crate::tasks::fishing::guard::DialogueDismissPermit`] strictly to a single
///   advanceable `(frame.seq, hit.kind)` press (never `Waiting`, never across frame changes, and
///   never after the dialogue clears).
/// - Strictly bounded by `cfg.max_steps`, `cfg.max_wait_polls`, and `cfg.timeout_ms`.
/// - Propagates confirmation capture failures and returns `TimedOut` (never false `Dismissed`)
///   when the confirmation window expires before clear verification completes.
/// - Consumes any hook-caught stamina alert from `pre_emit_guard` into unified
///   `RuntimeError::SafetyStop` (with triggering-frame UID-masked diagnostic) rather than leaking
///   raw `RuntimeError::EmitBlocked`.
/// - Emits ZERO `MoveAbs` actions.
pub fn dismiss_catch_dialogue(
    ctx: &TaskContext,
    vision: &FishingVision,
    dialogue: &DialogueDetector,
    pre_emit_guard: Option<&FishingPreEmitGuard>,
    initial_frame: Option<Arc<Frame>>,
    cfg: &DialogueDismissConfig,
) -> Result<DialogueDismissOutcome, RuntimeError> {
    dismiss_catch_dialogue_with_guard(ctx, vision, dialogue, None, pre_emit_guard, initial_frame, cfg)
}

/// Guarded variant of [`dismiss_catch_dialogue`] sharing the full [`FishingStopGuard`] +
/// [`FishingPreEmitGuard`] stamina safety context (used by `run_reel_loop` and standalone
/// `BiteOutcome::EarlyDialogue` handlers).
#[allow(clippy::too_many_arguments)]
pub fn dismiss_catch_dialogue_with_guard(
    ctx: &TaskContext,
    vision: &FishingVision,
    dialogue: &DialogueDetector,
    guard: Option<&FishingStopGuard>,
    pre_emit_guard: Option<&FishingPreEmitGuard>,
    initial_frame: Option<Arc<Frame>>,
    cfg: &DialogueDismissConfig,
) -> Result<DialogueDismissOutcome, RuntimeError> {
    if ctx.is_stopped() {
        return Err(RuntimeError::Stopped(ctx.stop_reason()));
    }

    let auto_eat = guard.is_some_and(|g| g.policy().auto_eat);
    let effective_pre = pre_emit_guard.or_else(|| guard.and_then(FishingStopGuard::pre_emit_guard));
    if !auto_eat {
        if let Some(pre) = effective_pre {
            if pre.has_latched_stamina_alert() {
                pre.check_latched_stamina_optional(ctx, guard)?;
            }
        }
    }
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
            // Brief settled confirmation frame strictly after `clear_check_at + clear_confirm_ms`
            // so a transition frame captured milliseconds after dialogue flickers cannot fake clear.
            let clear_check_at = ctx.now();
            let clear_settle = Duration::from_millis(cfg.clear_confirm_ms);
            let clear_settled_at = clear_check_at + clear_settle;
            if !clear_settle.is_zero() {
                ctx.sleep_interruptible(clear_settle)?;
            }
            let remain = deadline.saturating_duration_since(ctx.now());
            if remain.is_zero() {
                return Ok(DialogueDismissOutcome::TimedOut { steps });
            }
            match ctx.capture_fresh_after(clear_settled_at, remain.min(frame_timeout)) {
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
                Err(RuntimeError::Platform(PlatformError::FrozenFrame(_)))
                    if ctx.now() >= deadline =>
                {
                    return Ok(DialogueDismissOutcome::TimedOut { steps });
                }
                Err(err) => return Err(err),
            }
        };

        match hit.kind {
            DialogueKind::Waiting => {
                wait_polls += 1;
                if wait_polls > cfg.max_wait_polls {
                    return Ok(DialogueDismissOutcome::TimedOut { steps });
                }
                let wait_at = ctx.now();
                let wait_settle = Duration::from_millis(cfg.waiting_poll_ms);
                let wait_settled_at = wait_at + wait_settle;
                if !wait_settle.is_zero() {
                    ctx.sleep_interruptible(wait_settle)?;
                }
                let remain = deadline.saturating_duration_since(ctx.now());
                if remain.is_zero() {
                    return Ok(DialogueDismissOutcome::TimedOut { steps });
                }
                frame = match ctx.capture_fresh_after(wait_settled_at, remain.min(frame_timeout)) {
                    Ok(f) => f,
                    Err(RuntimeError::Platform(PlatformError::FrozenFrame(_)))
                        if ctx.now() >= deadline =>
                    {
                        return Ok(DialogueDismissOutcome::TimedOut { steps });
                    }
                    Err(err) => return Err(err),
                };
            }
            DialogueKind::Typing | DialogueKind::Teardrop | DialogueKind::Choice => {
                if steps >= cfg.max_steps {
                    return Ok(DialogueDismissOutcome::StepLimitReached { steps });
                }
                // Single-press permit bound strictly to `(frame.seq, hit.kind)`.
                // Under `auto_eat == true`, exempt recoverable low-stamina alerts so a catch that
                // just depleted stamina finishes dismissing its dialogue and recording the catch
                // before `auto_eat` runs.
                let permit = effective_pre.and_then(|g| {
                    g.allow_dialogue_advance_for_frame_with_stamina_exempt(
                        frame.seq, hit.kind, auto_eat,
                    )
                });
                let tap_res = ctx.key_tap(LogicalKey::Interact, MIN_KEY_PULSE_MS, &frame);
                drop(permit);

                match tap_res {
                    Ok(()) => {
                        let tap_done_at = ctx.now();
                        steps += 1;
                        let adv_settle = Duration::from_millis(cfg.advance_settle_ms);
                        let tap_settled_at = tap_done_at + adv_settle;
                        if !adv_settle.is_zero() {
                            ctx.sleep_interruptible(adv_settle)?;
                        }
                        let remain = deadline.saturating_duration_since(ctx.now());
                        if remain.is_zero() {
                            return Ok(DialogueDismissOutcome::TimedOut { steps });
                        }
                        frame = match ctx
                            .capture_fresh_after(tap_settled_at, remain.min(frame_timeout))
                        {
                            Ok(f) => f,
                            Err(RuntimeError::Platform(PlatformError::FrozenFrame(_)))
                                if ctx.now() >= deadline =>
                            {
                                return Ok(DialogueDismissOutcome::TimedOut { steps });
                            }
                            Err(err) => return Err(err),
                        };
                    }
                    Err(RuntimeError::EmitBlocked(reason)) => {
                        // Never swallow or leak a stamina alert captured by the PreEmitHook:
                        // resolve immediately into unified SafetyStop + triggering-frame diagnostic
                        // (when `auto_eat == false`, or if a non-recoverable stamina block occurred).
                        let blocked_by_stamina = stamina_code_from_emit_block(&reason).is_some()
                            || (!auto_eat
                                && effective_pre
                                    .is_some_and(FishingPreEmitGuard::has_latched_stamina_alert));
                        if blocked_by_stamina {
                            return Err(resolve_stamina_emit_block(
                                ctx,
                                guard,
                                effective_pre,
                                &frame,
                                RuntimeError::EmitBlocked(reason),
                            ));
                        }
                        // Live frame transitioned (e.g. Teardrop -> Waiting or dialogue vanished)
                        // before key press; re-inspect the fresher live frame without advancing.
                        let remain = deadline.saturating_duration_since(ctx.now());
                        if remain.is_zero() {
                            return Ok(DialogueDismissOutcome::TimedOut { steps });
                        }
                        frame = match ctx.latest_frame() {
                            Some(latest) if latest.seq > frame.seq => latest,
                            _ => ctx.wait_frame_after_seq(frame.seq, remain.min(frame_timeout))?,
                        };
                    }
                    Err(err) => return Err(err),
                }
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
    /// Optional initial hookset lift window (ms). Defaults to `0 ms` so Q5 red-line detection
    /// and release are active immediately from frame 1; even when configured `> 0`, frames with
    /// detected red lines are NEVER fed into `ReelBackgroundModel::observe_safe`.
    pub initial_lift_ms: u64,
    /// Minimum elapsed time (ms) before bottom-right idle HUD confirms catch completion.
    pub idle_confirm_grace_ms: u64,
    /// Consecutive idle-HUD frames required to confirm reel exit into idle state.
    pub idle_confirm_frames: usize,
    /// Post-idle confirmation window (ms) to sample left catch-toast pill or delayed catch
    /// dialogue evidence before declaring a snapped line (`ReelOutcome::LineSnapped`).
    #[serde(default = "default_catch_evidence_window_ms")]
    pub catch_evidence_window_ms: u64,
    /// Q5: consecutive red-line frames required to trigger immediate pure LMB release (`>= 2`).
    pub red_trigger_frames: usize,
    /// Q5: minimum safe cooldown duration (ms) measured strictly AFTER pure LMB release completes
    /// before resuming LMB pull.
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
            catch_evidence_window_ms: DEFAULT_CATCH_EVIDENCE_WINDOW_MS,
            red_trigger_frames: DEFAULT_RED_TRIGGER_FRAMES,
            red_cooldown_ms: DEFAULT_RED_COOLDOWN_MS,
            red_clear_confirm_frames: DEFAULT_RED_CLEAR_CONFIRM_FRAMES,
            poll_interval_ms: 22,
            red_line_bounds: RED_LINE_ROI,
            frame_timeout_ms: DEFAULT_FISHING_FRAME_TIMEOUT_MS,
            dialogue: DialogueDismissConfig::default(),
        }
    }
}

/// Result of [`run_reel_loop`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ReelOutcome {
    /// Fish caught and fully settled (verified by left catch toast pill or confirmed catch dialogue).
    Caught {
        is_new_dialogue: bool,
        red_releases: u32,
        dialogue_steps: usize,
    },
    /// Idle HUD returned after reeling with NEITHER left catch-toast pill NOR catch dialogue
    /// (line snapped / fish escaped mid-reel); catch counter and `last_catch_at` are NOT updated.
    LineSnapped { red_releases: u32 },
    /// Catch dialogue appeared but failed to clear within step/time bounds; catch counter and
    /// no-catch timer are intentionally NOT updated.
    DialogueUnsettled {
        outcome: DialogueDismissOutcome,
        red_releases: u32,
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
    LineSnapped {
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

fn settle_reel_dialogue(
    ctx: &TaskContext,
    vision: &FishingVision,
    dialogue: &DialogueDetector,
    guard: &mut FishingStopGuard,
    pre_emit_guard: Option<&FishingPreEmitGuard>,
    dialogue_frame: Arc<Frame>,
    red_releases: u32,
    cfg: &DialogueDismissConfig,
) -> Result<ReelOutcome, RuntimeError> {
    let effective_pre = pre_emit_guard.or_else(|| guard.pre_emit_guard());
    let dismiss_outcome = dismiss_catch_dialogue_with_guard(
        ctx,
        vision,
        dialogue,
        Some(guard),
        effective_pre,
        Some(dialogue_frame),
        cfg,
    )?;
    if !guard.policy().auto_eat {
        if let Some(pre) = effective_pre {
            pre.check_latched_stamina(ctx, guard)?;
        }
    }

    guard.note_red_line_releases(red_releases);
    match dismiss_outcome {
        DialogueDismissOutcome::Dismissed { steps } => {
            if steps > 0 {
                guard.note_dialogue_dismissed();
            }
            guard.note_catch(ctx.now(), true);
            guard.publish_telemetry(ctx, "reel", false, "钓获新鱼种", true);
            tracing::info!(
                is_new_dialogue = true,
                red_releases,
                dialogue_steps = steps,
                catches = guard.stats().catches,
                "reel_result: caught"
            );
            Ok(ReelOutcome::Caught {
                is_new_dialogue: true,
                red_releases,
                dialogue_steps: steps,
            })
        }
        unsettled @ (DialogueDismissOutcome::StepLimitReached { .. }
        | DialogueDismissOutcome::TimedOut { .. }) => {
            guard.clear_active_cast_target();
            guard.publish_telemetry(ctx, "reel", false, "收获对话未结算", true);
            Ok(ReelOutcome::DialogueUnsettled {
                outcome: unsettled,
                red_releases,
            })
        }
    }
}

/// Run the shared reeling state machine with [`ReelBackgroundModel`], [`RoundLineLock`],
/// Q5 45 ms (`>= 2` frames) TTL-exempt red-line fast release, zero-OCR stamina safety stop,
/// and zero-OCR catch dialogue dismissal.
///
/// - Holds LMB inside RAII [`TaskContext::with_mouse_left_held`] (ZERO `MoveAbs`, leak-proof on
///   `Ok`, `Err`, `SafetyStop`, and panic unwind).
/// - Under default config (`DEFAULT_INITIAL_LIFT_MS = 0`), every frame runs red-line detection
///   immediately and never feeds red-line frames into `ReelBackgroundModel::observe_safe`.
/// - On `>= cfg.red_trigger_frames` consecutive red-line frames, immediately invokes
///   `ctx.set_held_inputs(&HeldInputs::empty(), &frame)` (atomic pure-release path exempt from
///   `MIN_KEY_PULSE_MS = 70` and `DEFAULT_INTENT_TTL = 250 ms`), records cooldown start via
///   `ctx.now()` AFTER release completes, waits until red clears for `cfg.red_clear_confirm_frames`
///   and at least `cfg.red_cooldown_ms`, then resumes LMB hold.
/// - Routes any hook-caught stamina alert into the unified [`FishingStopGuard::trigger_stamina_safety_stop`]
///   path (preserving the triggering frame & UID-masked diagnostic) rather than swallowing `EmitBlocked`.
/// - Increments catch statistics ONLY when catch settlement completes (`CaughtIdle` or
///   `DialogueDismissOutcome::Dismissed`).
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
    let auto_eat = guard.policy().auto_eat;
    let owned_pre = if pre_emit_guard.is_none() {
        guard.pre_emit_guard_arc()
    } else {
        None
    };
    let effective_pre = pre_emit_guard.or(owned_pre.as_deref());
    let frame_timeout = Duration::from_millis(cfg.frame_timeout_ms.max(50));
    let start_frame = current_or_fresh_frame(ctx, frame_timeout)?;
    let start_view = FrameView::new(&start_frame)
        .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;

    if auto_eat {
        // Under `auto_eat`, if a catch dialogue is already visible on entry, finish dismissing and
        // recording the catch BEFORE low-stamina recovery (so `catches`, `note_fishing_progress`,
        // and `max_catches` stay accurate).
        if dialogue.detect_dialogue(&start_view).is_some() {
            return settle_reel_dialogue(
                ctx,
                vision,
                dialogue,
                guard,
                pre_emit_guard,
                start_frame,
                0,
                &cfg.dialogue,
            );
        }
        if let Some(pre) = effective_pre {
            pre.check_latched_stamina(ctx, guard)?;
        }
        guard.check_stamina(ctx, stamina, &start_frame, &start_view)?;
    } else {
        if let Some(pre) = effective_pre {
            pre.check_latched_stamina(ctx, guard)?;
        }
        guard.check_stamina(ctx, stamina, &start_frame, &start_view)?;

        // If a catch dialogue is already visible on entry, dismiss directly without pressing LMB.
        if dialogue.detect_dialogue(&start_view).is_some() {
            return settle_reel_dialogue(
                ctx,
                vision,
                dialogue,
                guard,
                pre_emit_guard,
                start_frame,
                0,
                &cfg.dialogue,
            );
        }
    }

    let initial_lift = Duration::from_millis(cfg.initial_lift_ms);
    let idle_grace = Duration::from_millis(cfg.idle_confirm_grace_ms);
    let idle_confirm_frames = cfg.idle_confirm_frames.max(1);
    let red_trigger_frames = cfg.red_trigger_frames.max(1);
    let red_cooldown = Duration::from_millis(cfg.red_cooldown_ms);
    let red_clear_confirm = cfg.red_clear_confirm_frames.max(1);

    let mut bg_model = ReelBackgroundModel::new(cfg.red_line_bounds);
    let mut line_lock = RoundLineLock::new(cfg.red_line_bounds);

    let mut entered_reel_loop = false;
    let reel_res: Result<InternalReelExit, RuntimeError> =
        ctx.with_mouse_left_held(&start_frame, || {
            entered_reel_loop = true;
            let reel_start = ctx.now();
            let reel_deadline = reel_start + Duration::from_millis(cfg.timeout_ms.max(1));
            let mut last_seq = start_frame.seq;
            let mut lmb_held = true;
            let mut idle_streak = 0usize;
            let mut last_catch_toast_at: Option<Instant> = None;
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
                let elapsed = ctx.now().saturating_duration_since(reel_start);
                let view = FrameView::new(&frame)
                    .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;

                // Priority 1 (when `auto_eat == false`): Stamina safety stop immediately interrupts.
                // When `auto_eat == true`, fish landing simultaneously deducts stamina and restores
                // idle HUD (with catch toast or catch dialogue), so finish catch verification /
                // settlement first and check stamina only on non-landing reel frames.
                if !auto_eat {
                    guard.check_stamina(ctx, stamina, &frame, &view)?;
                }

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

                // Priority 2b: Sample zero-OCR left catch-toast pill evidence ONLY after
                // `idle_grace` and record its timestamp (never permanently latching early-reel
                // leftover toasts from a previous rapid cast).
                if elapsed >= idle_grace && vision.detect_catch_toast(&view).is_some() {
                    last_catch_toast_at = Some(ctx.now());
                }

                // Priority 3: Idle HUD returned -> verify true catch vs snapped line.
                if elapsed >= idle_grace {
                    if is_idle_hud(vision, &view) {
                        idle_streak += 1;
                        if idle_streak >= idle_confirm_frames {
                            if lmb_held {
                                ctx.set_held_inputs(&HeldInputs::empty(), &frame)?;
                            }
                            let recent_toast = last_catch_toast_at.is_some_and(|t| {
                                ctx.now().saturating_duration_since(t)
                                    <= Duration::from_millis(DEFAULT_CATCH_TOAST_RECENCY_MS)
                            });
                            if recent_toast {
                                return Ok(InternalReelExit::CaughtIdle { red_releases });
                            }
                            // Independent post-idle evidence settlement window (NOT truncated by
                            // `reel_deadline`, since LMB is already released and reeling ended).
                            let evidence_deadline =
                                ctx.now() + Duration::from_millis(cfg.catch_evidence_window_ms);
                            while ctx.now() < evidence_deadline {
                                if ctx.is_stopped() {
                                    return Ok(InternalReelExit::Stopped {
                                        reason: ctx.stop_reason(),
                                        red_releases,
                                    });
                                }
                                if cfg.poll_interval_ms > 0 {
                                    let remain =
                                        evidence_deadline.saturating_duration_since(ctx.now());
                                    let wait_dur =
                                        Duration::from_millis(cfg.poll_interval_ms).min(remain);
                                    if !wait_dur.is_zero() {
                                        ctx.sleep_interruptible(wait_dur)?;
                                    }
                                }
                                if ctx.now() >= evidence_deadline {
                                    break;
                                }
                                let remain =
                                    evidence_deadline.saturating_duration_since(ctx.now());
                                let ev_frame = match ctx
                                    .wait_frame_after_seq(last_seq, remain.min(frame_timeout))
                                {
                                    Ok(f) => f,
                                    Err(RuntimeError::Stopped(reason)) => {
                                        return Ok(InternalReelExit::Stopped {
                                            reason,
                                            red_releases,
                                        });
                                    }
                                    Err(RuntimeError::Platform(PlatformError::FrozenFrame(_)))
                                        if ctx.now() >= evidence_deadline =>
                                    {
                                        break;
                                    }
                                    Err(err) => return Err(err),
                                };
                                last_seq = ev_frame.seq;
                                let ev_view = FrameView::new(&ev_frame)
                                    .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;
                                if !auto_eat {
                                    guard.check_stamina(ctx, stamina, &ev_frame, &ev_view)?;
                                }
                                if dialogue.detect_dialogue(&ev_view).is_some() {
                                    return Ok(InternalReelExit::NewCatchDialogue {
                                        frame: ev_frame,
                                        red_releases,
                                    });
                                }
                                if vision.detect_catch_toast(&ev_view).is_some() {
                                    return Ok(InternalReelExit::CaughtIdle { red_releases });
                                }
                            }
                            return Ok(InternalReelExit::LineSnapped { red_releases });
                        }
                    } else {
                        idle_streak = 0;
                    }
                }

                // Hold steady for one confirmation frame if idle HUD was just spotted.
                if idle_streak > 0 {
                    if cfg.poll_interval_ms > 0 {
                        ctx.sleep_interruptible(Duration::from_millis(cfg.poll_interval_ms))?;
                    }
                    continue;
                }

                // R2-1: If idle HUD is already visible during `idle_grace` (fast landing), hold
                // steady without preempting stamina or falling through into Priority 4 LMB
                // re-press until `elapsed >= idle_grace` settles `CaughtIdle` / `LineSnapped`.
                if elapsed < idle_grace && is_idle_hud(vision, &view) {
                    if cfg.poll_interval_ms > 0 {
                        ctx.sleep_interruptible(Duration::from_millis(cfg.poll_interval_ms))?;
                    }
                    continue;
                }

                // Under `auto_eat == true`, check stamina only on active non-landing reel frames.
                if auto_eat {
                    guard.check_stamina(ctx, stamina, &frame, &view)?;
                }

                // Priority 4: Red-line tension detection via `ReelBackgroundModel` + `RoundLineLock`.
                // Always run BEFORE feeding `bg_model.observe_safe` so real danger red lines can
                // never pollute the safe background model (including when `initial_lift_ms > 0`).
                // Use `cfg.red_line_bounds` on unlocked frames as well as locked-region fallback
                // so custom bounds are respected consistently before and after lock acquisition.
                let search_region = line_lock.region().unwrap_or(cfg.red_line_bounds);
                let mut red_hit = vision.detect_red_line_in_region(
                    &view,
                    search_region,
                    &[],
                    Some(&mut bg_model),
                );
                line_lock.observe(red_hit);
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

                // Optional explicit initial lift window: only learn truly red-free frames.
                if elapsed < initial_lift {
                    if red_hit.is_none() {
                        bg_model.observe_safe(elapsed.as_secs_f64(), &view);
                    }
                    let danger = red_hit.is_some();
                    guard.publish_telemetry(
                        ctx,
                        "reel",
                        danger,
                        if danger { "红线预警" } else { "起竿拉线中" },
                        false,
                    );
                    if cfg.poll_interval_ms > 0 {
                        ctx.sleep_interruptible(Duration::from_millis(cfg.poll_interval_ms))?;
                    }
                    continue;
                }

                if lmb_held {
                    if red_hit.is_some() {
                        red_streak += 1;
                        red_clear_streak = 0;
                        if red_streak >= red_trigger_frames {
                            // Q5: Immediate atomic pure-release exempt from MIN_KEY_PULSE_MS (70 ms)
                            // and DEFAULT_INTENT_TTL (250 ms) — zero MoveAbs.
                            ctx.set_held_inputs(&HeldInputs::empty(), &frame)?;
                            // Anchor cooldown start strictly AFTER pure release completed.
                            red_released_at = Some(ctx.now());
                            lmb_held = false;
                            red_releases = red_releases.saturating_add(1);
                        }
                    } else {
                        red_streak = 0;
                        bg_model.observe_safe(elapsed.as_secs_f64(), &view);
                    }
                } else {
                    // Currently released for red-line tension relief: wait until red clears and
                    // full `red_cooldown` has elapsed AFTER release before resuming LMB pull.
                    if red_hit.is_some() {
                        red_clear_streak = 0;
                    } else {
                        red_clear_streak += 1;
                        let cooled_down = red_released_at
                            .map(|t| ctx.now().saturating_duration_since(t) >= red_cooldown)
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
                                Err(RuntimeError::EmitBlocked(reason)) => {
                                    // Never swallow a hook-caught stamina alert: route immediately
                                    // into unified SafetyStop with the triggering frame & diagnostic,
                                    // EXCEPT under `auto_eat == true` when a recoverable stamina
                                    // block coincides with a landed catch dialogue / idle HUD on
                                    // the live frame (settle the catch first before eating).
                                    let stamina_code = stamina_code_from_emit_block(&reason);
                                    if stamina_code.is_some()
                                        || effective_pre
                                            .is_some_and(FishingPreEmitGuard::has_latched_stamina_alert)
                                    {
                                        if auto_eat
                                            && stamina_code
                                                .is_some_and(is_recoverable_stamina_stop_code)
                                        {
                                            if let Some(live) = ctx.latest_frame() {
                                                if let Ok(live_view) = FrameView::new(&live) {
                                                    if dialogue.detect_dialogue(&live_view).is_some()
                                                    {
                                                        if let Some(pre) = effective_pre {
                                                            let _ = pre.take_latched_stamina_alert();
                                                        }
                                                        return Ok(
                                                            InternalReelExit::NewCatchDialogue {
                                                                frame: live,
                                                                red_releases,
                                                            },
                                                        );
                                                    }
                                                    if is_idle_hud(vision, &live_view) {
                                                        if let Some(pre) = effective_pre {
                                                            let _ = pre.take_latched_stamina_alert();
                                                        }
                                                        lmb_held = false;
                                                        if cfg.poll_interval_ms > 0 {
                                                            ctx.sleep_interruptible(
                                                                Duration::from_millis(
                                                                    cfg.poll_interval_ms,
                                                                ),
                                                            )?;
                                                        }
                                                        continue;
                                                    }
                                                }
                                            }
                                        }
                                        return Err(resolve_stamina_emit_block(
                                            ctx,
                                            Some(guard),
                                            effective_pre,
                                            &frame,
                                            RuntimeError::EmitBlocked(reason),
                                        ));
                                    }
                                    // Dialogue appeared on a fresher frame: stay released and
                                    // let the next iteration classify/dismiss it cleanly.
                                    lmb_held = false;
                                }
                                Err(err) => return Err(err),
                            }
                        }
                    }
                }

                // Throttled live telemetry: zero heap allocations on unchanged 22 ms ticks,
                // immediate emit on red-line `danger` toggle.
                let danger = !lmb_held || red_streak > 0;
                guard.publish_telemetry(
                    ctx,
                    "reel",
                    danger,
                    if danger { "红线松手避险" } else { "拉线中" },
                    false,
                );

                if cfg.poll_interval_ms > 0 {
                    ctx.sleep_interruptible(Duration::from_millis(cfg.poll_interval_ms))?;
                }
            }

            if lmb_held {
                let _ = ctx.set_held_inputs(&HeldInputs::empty(), &start_frame);
            }
            Ok(InternalReelExit::TimedOut { red_releases })
        });

    let reel_exit = match reel_res {
        Ok(exit) => exit,
        Err(RuntimeError::EmitBlocked(reason)) if !entered_reel_loop && auto_eat => {
            if stamina_code_from_emit_block(&reason).is_some_and(is_recoverable_stamina_stop_code) {
                if let Some(live) = ctx.latest_frame() {
                    if let Ok(live_view) = FrameView::new(&live) {
                        if dialogue.detect_dialogue(&live_view).is_some() {
                            if let Some(pre) = effective_pre {
                                let _ = pre.take_latched_stamina_alert();
                            }
                            return settle_reel_dialogue(
                                ctx,
                                vision,
                                dialogue,
                                guard,
                                pre_emit_guard,
                                live,
                                0,
                                &cfg.dialogue,
                            );
                        }
                    }
                }
            }
            return Err(resolve_stamina_emit_block(
                ctx,
                Some(guard),
                effective_pre,
                &start_frame,
                RuntimeError::EmitBlocked(reason),
            ));
        }
        Err(err) => {
            return Err(resolve_stamina_emit_block(
                ctx,
                Some(guard),
                effective_pre,
                &start_frame,
                err,
            ));
        }
    };

    match reel_exit {
        InternalReelExit::CaughtIdle { red_releases } => {
            guard.note_red_line_releases(red_releases);
            guard.note_catch(ctx.now(), false);
            guard.publish_telemetry(ctx, "reel", false, "钓获成功", true);
            tracing::info!(
                is_new_dialogue = false,
                red_releases,
                catches = guard.stats().catches,
                "reel_result: caught"
            );
            Ok(ReelOutcome::Caught {
                is_new_dialogue: false,
                red_releases,
                dialogue_steps: 0,
            })
        }
        InternalReelExit::LineSnapped { red_releases } => {
            guard.note_red_line_releases(red_releases);
            guard.note_escaped();
            guard.publish_telemetry(ctx, "reel", false, "脱钩/断线", true);
            tracing::info!(red_releases, "reel_result: line_snapped");
            Ok(ReelOutcome::LineSnapped { red_releases })
        }
        InternalReelExit::NewCatchDialogue {
            frame,
            red_releases,
        } => settle_reel_dialogue(
            ctx,
            vision,
            dialogue,
            guard,
            pre_emit_guard,
            frame,
            red_releases,
            &cfg.dialogue,
        ),
        InternalReelExit::TimedOut { red_releases } => {
            guard.note_red_line_releases(red_releases);
            guard.note_timed_out();
            guard.publish_telemetry(ctx, "reel", false, "收线超时", true);
            tracing::info!(red_releases, "reel_result: timed_out");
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

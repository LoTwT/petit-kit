//! Stage 1: Automatic cooking (`cooking`) safety-critical vision & UI state machine.
//!
//! Design invariants:
//! - Dual-frame independent causal ingredient quality verification (`>= 140 ms`, fail-closed)
//! - Optional per-round batch maximization (`auto_max_batch`, default `true`) via orange slider
//!   knob drag + cursor-parked `+` fallback clicks, always followed by a fresh dual-frame
//!   `>= 140 ms` quality re-verification before clicking `开始烹饪`
//! - Press-only `PreEmitHook` + one-time `frame.seq`-bound confirm permit for HQ modal protection
//! - Two-layer backpack-full safety fallback when optional `cook_bag_full.png` is absent
//! - Zero ONNX model loading (enforced at runtime in both debug and release builds)

pub mod vision;
#[cfg(test)]
mod tests;

use crate::game::{ClientPoint, LogicalKey, RefPoint, RefRect, REF_HEIGHT, REF_WIDTH};
use crate::platform::{Clock, Frame, InputAction, PlatformError, MIN_KEY_PULSE_MS};
use crate::runtime::{
    compute_rate_per_hour, is_press_action, AssetPaths, CookingLiveTelemetry, DiagBox,
    EmitBlockReason, EmitGuardDecision, RuntimeError, TaskContext, TaskTelemetry,
    DEFAULT_INTENT_TTL,
};
use crate::vision::cv::FrameView;
use serde::de::{self, Deserializer, IgnoredAny, MapAccess, Visitor};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use vision::{
    CookButtonKind, CookMaxQuality, CookStartButton, CookingSkipController, CookingSkipOptions,
    CookingVision, HighQualityWarningHit, SkipAction, SkipDecisionKind, SkipPhase,
    SlotBlockReason, SlotRarity, SlotSafetyReport, SAFE_CONTINUE_CLICK, SLOT_PATCH_RADIUS,
};

/// Post-return settle wait after returning from reward/cutscene back to the cooking menu.
pub const POST_RETURN_SETTLE: Duration = Duration::from_millis(350);
/// Minimum causal timestamp separation between the two pre-fire ingredient-slot verification frames.
pub const DOUBLE_CHECK_INTERVAL: Duration = Duration::from_millis(140);
/// Maximum retries for transient `unknown_slot` / `no_slots` during UI redraw.
pub const SLOT_MAX_RETRIES: u32 = 2;
/// Row-alignment tolerance (in 720p reference pixels; adjacent rows are ~93 px apart).
pub const SLOT_ROW_TOLERANCE: u32 = 12;
/// Standard polling interval after clicking `开始烹饪`.
pub const POST_CLICK_POLL_INTERVAL: Duration = Duration::from_millis(100);
/// Polling interval during Stage 2 cutscene advancement or reward fade-in.
pub const STAGE2_POLL_INTERVAL: Duration = Duration::from_millis(80);
/// Maximum wait for leaving the cooking main screen after clicking `开始烹饪`.
pub const POST_CLICK_MODAL_WAIT: Duration = Duration::from_millis(4500);
/// Delay before issuing a single re-verified retry click if still on the cooking menu.
pub const POST_CLICK_RETRY_AFTER: Duration = Duration::from_millis(1800);
/// Consecutive `insufficient` frames required to conclude ingredients are exhausted.
pub const POST_CLICK_INSUFFICIENT_CONFIRM_FRAMES: u32 = 2;
/// Consecutive desaturated disabled frames required to conclude ingredients are exhausted.
pub const POST_CLICK_DISABLED_CONFIRM_FRAMES: u32 = 3;
/// Minimum continuous disabled duration before concluding desaturated button means exhaustion.
pub const POST_CLICK_DISABLED_CONFIRM_DURATION: Duration = Duration::from_millis(800);
/// Consecutive button-absent frames required (without cutscene/reward evidence) to confirm
/// leaving the cooking menu so a 1-frame UI redraw flicker never counts as a completed round.
pub const LEFT_MAIN_SCREEN_CONFIRM_FRAMES: u32 = 2;
/// Cooldown between automatic HQ modal confirm clicks (`Purple` / `Gold` tiers only).
pub const HQ_CONFIRM_RETRY: Duration = Duration::from_millis(500);
/// Maximum automatic HQ modal confirm clicks per round before cancelling and safety-stopping.
pub const HQ_CONFIRM_MAX_ATTEMPTS: u32 = 2;
/// Single-round total timeout waiting for cutscene/reward/menu return.
pub const ROUND_CLEAR_TIMEOUT: Duration = Duration::from_secs(22);
/// Hard cap extension added to dynamic deadline extensions during startup and round playback.
pub const HARD_TIMEOUT_EXTRA: Duration = Duration::from_secs(12);
/// Initial wait budget for finding the cooking UI (or clearing residual cutscene).
pub const START_UI_WAIT_TIMEOUT: Duration = Duration::from_secs(3);
/// Skip controller cooldowns & Stage 2 human-pacing bounds (seconds).
pub const SKIP_COOLDOWN_SEC: f64 = 0.35;
pub const STAGE2_COOLDOWN_SEC: f64 = 0.35;
pub const STAGE2_BACKOFF_STEP_SEC: f64 = 0.10;
pub const STAGE2_MAX_COOLDOWN_SEC: f64 = 0.85;
pub const STAGE2_MAX_PRESSES: u32 = 6;
pub const REWARD_COOLDOWN_SEC: f64 = 0.48;

/// Bounded human-like timing jitter (milliseconds, additive on top of base cooldown/settle).
pub const SKIP_COOLDOWN_JITTER_MS: (u64, u64) = (0, 140);
pub const STAGE2_COOLDOWN_JITTER_MS: (u64, u64) = (40, 200);
pub const REWARD_COOLDOWN_JITTER_MS: (u64, u64) = (40, 180);
pub const POST_RETURN_SETTLE_JITTER_MS: (u64, u64) = (40, 200);
pub const QUANTITY_STEP_JITTER_MS: (u64, u64) = (30, 110);
pub const ESC_HOLD_JITTER_MS: u64 = 35;
pub const SLIDER_DRAG_END_HOLD_JITTER_MS: u64 = 30;

/// Bounded human-like click micro-jitter (in 1280×720 reference pixels).
pub const SAFE_CONTINUE_JITTER_DX: i32 = 6;
pub const SAFE_CONTINUE_JITTER_DY: i32 = 5;
pub const START_BTN_JITTER_DX: i32 = 6;
pub const START_BTN_JITTER_DY: i32 = 3;
pub const QUANTITY_PLUS_JITTER_PX: i32 = 2;
/// Backpack-full toast polling cadence and watch window after clicking `开始烹饪`.
pub const BACKPACK_POLL_INTERVAL: Duration = Duration::from_millis(250);
pub const BACKPACK_WATCH_WINDOW: Duration = Duration::from_secs(2);
/// Consecutive rounds without observing any cutscene skip/Stage 2 activity OR Stage 3 reward
/// before safety-stopping when `cook_bag_full.png` is unavailable (catches abnormal rapid
/// menu leave-and-return without falsely halting healthy rounds whose Stage 2 clicks dismissed
/// the reward popup before a readable frame).
pub const CONSECUTIVE_NO_REWARD_LIMIT: u32 = 2;

/// Maximum quantity-adjustment actions (slider drag + fallback `+` clicks) per cooking round.
pub const QUANTITY_MAX_ACTIONS: u32 = 6;
/// Pre-park settle delay before parking the cursor left of `+` (`50 ms` of the `120 ms` step).
pub const QUANTITY_PRE_PARK_DELAY: Duration = Duration::from_millis(50);
/// Post-park settle delay before capturing the post-action frame (`70 ms` of the `120 ms` step).
pub const QUANTITY_REMAINING_DELAY: Duration = Duration::from_millis(70);
/// Pre-park wait after `MouseLeftUp` on `开始烹饪` before moving the cursor away (`65 ms`),
/// ensuring Unity UGUI processes `OnPointerUp` -> `OnPointerClick` while the pointer stays on button.
pub const POST_CLICK_PRE_PARK: Duration = Duration::from_millis(65);
/// Post-park settle wait after parking cursor at `SAFE_CONTINUE_CLICK` (`55 ms`), allowing button
/// hover highlight to fade before reading post-click button state (`65 + 55 = 120 ms` total).
pub const POST_CLICK_POST_PARK: Duration = Duration::from_millis(55);
/// Horizontal cursor-park offset left of `+` (`park_x = plus_cx - 84`) so hover/cursor never obscures `+`.
pub const QUANTITY_PLUS_CURSOR_PARK_DX: u32 = 84;
/// Slider knob drag duration (ms) for fast-path batch maximization.
pub const QUANTITY_SLIDER_DRAG_DURATION_MS: u64 = 180;
/// Terminal hold duration (ms) at `drag_end` before releasing left mouse button.
pub const QUANTITY_SLIDER_DRAG_END_HOLD_MS: u64 = 80;
/// Minimum horizontal distance (720p ref px) required to attempt fast-path slider drag.
pub const QUANTITY_SLIDER_MIN_DRAG_PX: u32 = 12;

const FRAME_WAIT_SLICE: Duration = Duration::from_millis(250);
const SLOT_CAPTURE_TIMEOUT: Duration = Duration::from_secs(2);
const HQ_DISMISS_SETTLE: Duration = Duration::from_millis(350);
const HQ_CONFIRM_POST_SETTLE: Duration = Duration::from_millis(180);
const HQ_RACE_RETRY_BACKOFF: Duration = Duration::from_millis(20);

// Half-extents (in 1280×720 reference pixels) around HQ modal Cancel/Confirm centers.
// Cancel (~531, 588) and Confirm (~753, 588) are ~222 px apart, so ±55 px never overlaps.
const HQ_BUTTON_TOL_HALF_W_REF: u32 = 55;
const HQ_BUTTON_TOL_HALF_H_REF: u32 = 28;

static PACER_SEED_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Lightweight zero-dependency PRNG providing bounded human-like timing and click-coordinate
/// micro-jitter without ever weakening safety cooldown minimums or target bounds.
struct HumanPacer {
    state: u64,
}

impl HumanPacer {
    fn new() -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x9E37_79B9_7F4A_7C15);
        let seq = PACER_SEED_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = u64::from(std::process::id());
        let seed = nanos
            ^ pid.rotate_left(17)
            ^ seq.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        Self::with_seed(seed)
    }

    fn with_seed(seed: u64) -> Self {
        Self {
            state: seed ^ 0xA076_1D64_78BD_642F,
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn range_u64(&mut self, min: u64, max: u64) -> u64 {
        if max <= min {
            return min;
        }
        let span = max - min + 1;
        min + (self.next_u64() % span)
    }

    fn range_i32(&mut self, min: i32, max: i32) -> i32 {
        if max <= min {
            return min;
        }
        let span = (i64::from(max) - i64::from(min) + 1) as u64;
        (i64::from(min) + (self.next_u64() % span) as i64) as i32
    }

    fn duration_with_jitter(&mut self, base: Duration, jitter_ms: (u64, u64)) -> Duration {
        base + Duration::from_millis(self.range_u64(jitter_ms.0, jitter_ms.1))
    }

    fn cooldown_for_decision(&mut self, decision: &vision::CookingStepDecision) -> Duration {
        let base = Duration::from_secs_f64(decision.cooldown.max(0.0));
        let jitter = match decision.kind {
            SkipDecisionKind::Skip => SKIP_COOLDOWN_JITTER_MS,
            SkipDecisionKind::Stage2 => STAGE2_COOLDOWN_JITTER_MS,
            SkipDecisionKind::Reward => REWARD_COOLDOWN_JITTER_MS,
            _ => (0, 0),
        };
        self.duration_with_jitter(base, jitter)
    }

    fn esc_hold_ms(&mut self) -> u64 {
        MIN_KEY_PULSE_MS + self.range_u64(0, ESC_HOLD_JITTER_MS)
    }

    fn continue_click_point(&mut self) -> RefPoint {
        let dx = self.range_i32(-SAFE_CONTINUE_JITTER_DX, SAFE_CONTINUE_JITTER_DX);
        let dy = self.range_i32(-SAFE_CONTINUE_JITTER_DY, SAFE_CONTINUE_JITTER_DY);
        RefPoint::new(
            (i64::from(SAFE_CONTINUE_CLICK.x) + i64::from(dx))
                .clamp(0, i64::from(REF_WIDTH - 1)) as u32,
            (i64::from(SAFE_CONTINUE_CLICK.y) + i64::from(dy))
                .clamp(0, i64::from(REF_HEIGHT - 1)) as u32,
        )
    }

    fn jitter_point_in_rect(
        &mut self,
        center: RefPoint,
        max_dx: i32,
        max_dy: i32,
        bounds: RefRect,
        inset: u32,
    ) -> RefPoint {
        let min_x = bounds.x.saturating_add(inset).min(center.x).min(REF_WIDTH - 1);
        let max_x = bounds
            .x
            .saturating_add(bounds.w.saturating_sub(1))
            .saturating_sub(inset)
            .max(center.x)
            .min(REF_WIDTH - 1)
            .max(min_x);
        let min_y = bounds.y.saturating_add(inset).min(center.y).min(REF_HEIGHT - 1);
        let max_y = bounds
            .y
            .saturating_add(bounds.h.saturating_sub(1))
            .saturating_sub(inset)
            .max(center.y)
            .min(REF_HEIGHT - 1)
            .max(min_y);
        let dx = self.range_i32(-max_dx, max_dx);
        let dy = self.range_i32(-max_dy, max_dy);
        RefPoint::new(
            (i64::from(center.x) + i64::from(dx)).clamp(i64::from(min_x), i64::from(max_x)) as u32,
            (i64::from(center.y) + i64::from(dy)).clamp(i64::from(min_y), i64::from(max_y)) as u32,
        )
    }

    fn start_click_point(&mut self, btn: &CookStartButton) -> RefPoint {
        self.jitter_point_in_rect(
            btn.click_point,
            START_BTN_JITTER_DX,
            START_BTN_JITTER_DY,
            btn.box_rect,
            4,
        )
    }

    fn quantity_plus_click_point(&mut self, plus: &vision::QuantityPlusButton) -> RefPoint {
        self.jitter_point_in_rect(
            plus.click_point,
            QUANTITY_PLUS_JITTER_PX,
            QUANTITY_PLUS_JITTER_PX,
            plus.box_rect,
            2,
        )
    }
}

fn configure_skip_controller(ctrl: &mut CookingSkipController) {
    ctrl.require_menu_gate = false;
    ctrl.skip_cooldown = SKIP_COOLDOWN_SEC;
    ctrl.stage2_cooldown = STAGE2_COOLDOWN_SEC;
    ctrl.stage2_backoff_step = STAGE2_BACKOFF_STEP_SEC;
    ctrl.stage2_max_cooldown = STAGE2_MAX_COOLDOWN_SEC;
    ctrl.max_stage2_presses = STAGE2_MAX_PRESSES;
    ctrl.reward_cooldown = REWARD_COOLDOWN_SEC;
}

/// Default maximum cooking rounds (`20`; `0` = cook until ingredients are exhausted).
pub const DEFAULT_COOK_MAX_ROUNDS: u32 = 20;

/// Strongly-typed configuration for the Stage 1 automatic cooking task (`petit-kit.json`).
///
/// Missing fields default via `CookingConfig::default()`, while deprecated legacy fields
/// (`max_batches`, `block_high_quality_ingredients`) and unknown fields are explicitly rejected
/// fail-closed during deserialization.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CookingConfig {
    /// Maximum cooking rounds (`20` by default; `0` = cook until ingredients are exhausted or stopped).
    pub max_rounds: u32,
    /// Maximum ingredient quality tier allowed (`white` | `blue` | `purple` | `gold`; default `blue`).
    pub max_quality: CookMaxQuality,
    /// Automatically maximize batch quantity per round via slider drag / `+` clicks (default `true`).
    pub auto_max_batch: bool,
}

impl Default for CookingConfig {
    fn default() -> Self {
        Self {
            max_rounds: DEFAULT_COOK_MAX_ROUNDS,
            max_quality: CookMaxQuality::Blue,
            auto_max_batch: true,
        }
    }
}

impl<'de> Deserialize<'de> for CookingConfig {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        const EXPECTED_FIELDS: &[&str] = &["max_rounds", "max_quality", "auto_max_batch"];

        struct CookingConfigVisitor;

        impl<'de> Visitor<'de> for CookingConfigVisitor {
            type Value = CookingConfig;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("struct CookingConfig")
            }

            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut max_rounds: Option<u32> = None;
                let mut max_quality: Option<CookMaxQuality> = None;
                let mut auto_max_batch: Option<bool> = None;

                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "max_rounds" => {
                            if max_rounds.is_some() {
                                return Err(de::Error::duplicate_field("max_rounds"));
                            }
                            max_rounds = Some(map.next_value()?);
                        }
                        "max_quality" => {
                            if max_quality.is_some() {
                                return Err(de::Error::duplicate_field("max_quality"));
                            }
                            max_quality = Some(map.next_value()?);
                        }
                        "auto_max_batch" => {
                            if auto_max_batch.is_some() {
                                return Err(de::Error::duplicate_field("auto_max_batch"));
                            }
                            auto_max_batch = Some(map.next_value()?);
                        }
                        "max_batches" => {
                            let _: IgnoredAny = map.next_value()?;
                            return Err(de::Error::custom(
                                "deprecated CookingConfig field 'max_batches' is no longer supported; please migrate to 'max_rounds'",
                            ));
                        }
                        "block_high_quality_ingredients" => {
                            let _: IgnoredAny = map.next_value()?;
                            return Err(de::Error::custom(
                                "deprecated CookingConfig field 'block_high_quality_ingredients' is no longer supported; please migrate to 'max_quality'",
                            ));
                        }
                        unknown => {
                            let _: IgnoredAny = map.next_value()?;
                            return Err(de::Error::unknown_field(unknown, EXPECTED_FIELDS));
                        }
                    }
                }

                let defaults = CookingConfig::default();
                Ok(CookingConfig {
                    max_rounds: max_rounds.unwrap_or(defaults.max_rounds),
                    max_quality: max_quality.unwrap_or(defaults.max_quality),
                    auto_max_batch: auto_max_batch.unwrap_or(defaults.auto_max_batch),
                })
            }
        }

        deserializer.deserialize_struct("CookingConfig", EXPECTED_FIELDS, CookingConfigVisitor)
    }
}

/// Capture-independent cooking pre-start validation executed at the entry of `Engine::start`
/// BEFORE residual-input release, window preflight, focus handover, capture startup, or input arming.
///
/// Returns the validated `Arc<CookingVision>` so `Engine` and `default_task_runner` reuse the
/// exact same loaded template set with zero TOCTOU window between validation and execution.
pub fn validate_prestart(
    _cfg: &CookingConfig,
    assets: &AssetPaths,
) -> Result<Arc<CookingVision>, RuntimeError> {
    let vision = CookingVision::from_templates_dir(&assets.templates_dir)
        .map_err(|e| RuntimeError::Internal(format!("load cooking vision templates: {e}")))?;

    Ok(Arc::new(vision))
}

/// One-time confirmation permit bound strictly to a verified `frame.seq` and short deadline.
#[derive(Debug, Clone, Copy)]
struct HqConfirmPermit {
    frame_seq: u64,
    expires_at: Instant,
}

struct HqGuardState {
    cached: Option<(u64, Option<HighQualityWarningHit>)>,
    permit: Option<HqConfirmPermit>,
    round_confirm_count: u32,
}

/// Race-mitigation press-only `PreEmitHook` guarding against late-arriving HQ confirmation modals.
///
/// Note on safety layering:
/// This hook is a **race-mitigation layer** (live capture + game rendering still carry ~31 ms WGC
/// capture cadence + ~90 ms render pipeline latency). The **primary defense** remains waiting for
/// a fresh post-action frame and running Priority 1 HQ modal handling in the state machine loop.
struct HqPreEmitGuard {
    vision: Arc<CookingVision>,
    clock: Arc<dyn Clock>,
    allow_hq_modal: bool,
    state: Mutex<HqGuardState>,
}

impl HqPreEmitGuard {
    fn new(vision: Arc<CookingVision>, clock: Arc<dyn Clock>, allow_hq_modal: bool) -> Arc<Self> {
        Arc::new(Self {
            vision,
            clock,
            allow_hq_modal,
            state: Mutex::new(HqGuardState {
                cached: None,
                permit: None,
                round_confirm_count: 0,
            }),
        })
    }

    fn reset_round_confirms(&self) {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.permit = None;
        guard.round_confirm_count = 0;
    }

    fn grant_confirm_permit(&self, frame_seq: u64, expires_at: Instant) {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.permit = Some(HqConfirmPermit {
            frame_seq,
            expires_at,
        });
    }

    fn revoke_confirm_permit(&self) {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.permit = None;
    }

    fn evaluate(&self, frame: &Frame, action: &InputAction) -> EmitGuardDecision {
        // Defense-in-depth: releases and cursor moves never get blocked.
        if !is_press_action(action) {
            return EmitGuardDecision::Allow;
        }

        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        let hq_hit = if let Some((cached_seq, ref cached_hit)) = guard.cached {
            if cached_seq == frame.seq {
                cached_hit.clone()
            } else {
                let detected = FrameView::new(frame)
                    .ok()
                    .and_then(|view| self.vision.detect_high_quality_warning(&view, true));
                guard.cached = Some((frame.seq, detected.clone()));
                detected
            }
        } else {
            let detected = FrameView::new(frame)
                .ok()
                .and_then(|view| self.vision.detect_high_quality_warning(&view, true));
            guard.cached = Some((frame.seq, detected.clone()));
            detected
        };

        // R1: Whenever an HQ confirm permit is pending, validate ALL confirm invariants BEFORE
        // the ordinary no-modal allow path. If the newest frame switched away from `permit.frame_seq`
        // or dropped HQ detection, refuse the click so it can never land on an unverified frame or
        // bypass `round_confirm_count`.
        if let Some(permit) = guard.permit.take() {
            let now = self.clock.now();
            let confirm_ok = self.allow_hq_modal
                && permit.frame_seq == frame.seq
                && now <= permit.expires_at
                && guard.round_confirm_count < HQ_CONFIRM_MAX_ATTEMPTS
                && hq_hit.as_ref().is_some_and(|hq| {
                    hq.template_confirmed()
                        && matches!(
                            action,
                            InputAction::MouseLeftDown(cp)
                                if point_in_ref_tolerance(
                                    *cp,
                                    hq.confirm_point,
                                    frame.width,
                                    frame.height,
                                    HQ_BUTTON_TOL_HALF_W_REF,
                                    HQ_BUTTON_TOL_HALF_H_REF,
                                )
                        )
                });
            if confirm_ok {
                guard.round_confirm_count += 1;
                return EmitGuardDecision::Allow;
            }
            return EmitGuardDecision::Abort(EmitBlockReason::HighQualityModal {
                detail: format!(
                    "blocked pending HQ confirm {action:?} on frame seq={} (permit_seq={}, hq_present={}, template_confirmed={}, expired={}, confirms={}/{})",
                    frame.seq,
                    permit.frame_seq,
                    hq_hit.is_some(),
                    hq_hit.as_ref().is_some_and(HighQualityWarningHit::template_confirmed),
                    now > permit.expires_at,
                    guard.round_confirm_count,
                    HQ_CONFIRM_MAX_ATTEMPTS,
                ),
            });
        }

        let Some(hq) = hq_hit else {
            return EmitGuardDecision::Allow;
        };

        if let InputAction::MouseLeftDown(cp) = action {
            if point_in_ref_tolerance(
                *cp,
                hq.cancel_point,
                frame.width,
                frame.height,
                HQ_BUTTON_TOL_HALF_W_REF,
                HQ_BUTTON_TOL_HALF_H_REF,
            ) {
                return EmitGuardDecision::Allow;
            }
        }

        EmitGuardDecision::Abort(EmitBlockReason::HighQualityModal {
            detail: format!(
                "blocked {action:?} on frame seq={} while HQ warning modal visible (template_confirmed={}, title={:.3}, cancel={:.3})",
                frame.seq,
                hq.template_confirmed(),
                hq.title_score,
                hq.cancel_score
            ),
        })
    }
}

fn point_in_ref_tolerance(
    pt: ClientPoint,
    target: RefPoint,
    frame_w: u32,
    frame_h: u32,
    half_w_ref: u32,
    half_h_ref: u32,
) -> bool {
    let center = target.to_client(frame_w, frame_h);
    let tol_x = (((u64::from(half_w_ref) * u64::from(frame_w)) + u64::from(REF_WIDTH / 2))
        / u64::from(REF_WIDTH))
    .max(1) as i32;
    let tol_y = (((u64::from(half_h_ref) * u64::from(frame_h)) + u64::from(REF_HEIGHT / 2))
        / u64::from(REF_HEIGHT))
    .max(1) as i32;
    (pt.x - center.x).abs() <= tol_x && (pt.y - center.y).abs() <= tol_y
}

fn quality_short_label(q: CookMaxQuality) -> &'static str {
    match q {
        CookMaxQuality::White => "仅白色（普通）",
        CookMaxQuality::Blue => "蓝色及以下",
        CookMaxQuality::Purple => "紫色及以下",
        CookMaxQuality::Gold => "金色及以下",
    }
}

fn quality_detail_label(q: CookMaxQuality) -> &'static str {
    match q {
        CookMaxQuality::White => "仅普通（白色）",
        CookMaxQuality::Blue => "普通/蓝色",
        CookMaxQuality::Purple => "普通/蓝/紫色",
        CookMaxQuality::Gold => "普通/蓝/紫/金色",
    }
}

fn slot_block_message(reason: SlotBlockReason, max_quality: CookMaxQuality, rounds: u32) -> String {
    let scope_short = quality_short_label(max_quality);
    let scope_detail = quality_detail_label(max_quality);
    let base = match reason {
        SlotBlockReason::BlueSlot => format!(
            "检测到蓝色（优质）食材已进入右侧槽位，超出所选品质范围（{scope_short}），已自动停机。"
        ),
        SlotBlockReason::PurpleSlot => format!(
            "检测到紫色（特优）食材已进入右侧槽位，超出所选品质范围（{scope_short}），已自动停机。"
        ),
        SlotBlockReason::GoldSlot => format!(
            "检测到金色（顶级）食材已进入右侧槽位，超出所选品质范围（{scope_short}），已自动停机。"
        ),
        SlotBlockReason::NoSlots => "未检测到右侧食材槽位，已自动停机。".to_string(),
        SlotBlockReason::UnknownSlot => format!(
            "右侧食材槽位底色未能确认为允许的品质（{scope_detail}，可能材料不足或槽位遮挡），已自动停机。"
        ),
    };
    format!("{base}（已完成 {rounds} 轮）")
}

fn safety_stop(code: &'static str, message: impl Into<String>) -> RuntimeError {
    RuntimeError::SafetyStop {
        code: code.to_string(),
        message: message.into(),
    }
}

/// Queue an asynchronous UID-masked diagnostic screenshot for a blocked slot inspection.
/// All 1280×720 slot and cook-button rectangles are scaled to the raw frame resolution before drawing.
fn save_slot_block_diagnostic(
    ctx: &TaskContext,
    frame: &Arc<Frame>,
    report: &SlotSafetyReport,
    button: Option<&CookStartButton>,
    reason: SlotBlockReason,
) {
    let mut boxes = Vec::with_capacity(report.slots.len() + usize::from(button.is_some()));
    let r = SLOT_PATCH_RADIUS as u32;
    let diam = r * 2;
    for slot in &report.slots {
        let x0 = slot.center.x.saturating_sub(r);
        let y0 = slot.center.y.saturating_sub(r);
        let w = diam.min(REF_WIDTH.saturating_sub(x0));
        let h = diam.min(REF_HEIGHT.saturating_sub(y0));
        let bgr = match slot.rarity {
            SlotRarity::Normal => [220, 220, 220],
            SlotRarity::Blue => [235, 175, 70],
            SlotRarity::Purple => [215, 90, 215],
            SlotRarity::Gold => [40, 200, 255],
            SlotRarity::Unknown => [40, 40, 245],
        };
        boxes.push(DiagBox::from_ref(
            RefRect::new(x0, y0, w, h),
            frame.width,
            frame.height,
            bgr,
            2,
        ));
    }
    if let Some(btn) = button {
        boxes.push(DiagBox::from_ref(
            btn.box_rect,
            frame.width,
            frame.height,
            [0, 220, 255],
            2,
        ));
    }

    let filename = format!("cooking_slot_{}_seq{}.png", reason.as_str(), frame.seq);
    let queued = ctx.save_diagnostic(filename.clone(), Arc::clone(frame), boxes, None);
    if !queued {
        tracing::warn!("diagnostic queue full; skipped saving {filename}");
    }
}

fn capture_next_frame(
    ctx: &TaskContext,
    last_seq: &mut u64,
    deadline: Option<Instant>,
) -> Result<Option<Arc<Frame>>, RuntimeError> {
    loop {
        if ctx.is_stopped() {
            return Err(RuntimeError::Stopped(ctx.stop_reason()));
        }
        let slice = match deadline {
            Some(dl) => {
                let now = ctx.now();
                if now >= dl {
                    return Ok(None);
                }
                dl.saturating_duration_since(now).min(FRAME_WAIT_SLICE)
            }
            None => FRAME_WAIT_SLICE,
        };
        match ctx.wait_frame_after_seq(*last_seq, slice) {
            Ok(frame) => {
                *last_seq = frame.seq;
                return Ok(Some(frame));
            }
            Err(RuntimeError::Stopped(reason)) => return Err(RuntimeError::Stopped(reason)),
            Err(RuntimeError::Platform(PlatformError::FrozenFrame(_))) => {
                if ctx.is_stopped() {
                    return Err(RuntimeError::Stopped(ctx.stop_reason()));
                }
                if deadline.is_some_and(|dl| ctx.now() >= dl) {
                    return Ok(None);
                }
                ctx.sleep_interruptible(Duration::from_millis(16))?;
            }
            Err(err) => return Err(err),
        }
    }
}

fn capture_fresh_after_until(
    ctx: &TaskContext,
    last_seq: &mut u64,
    after: Instant,
    deadline: Instant,
) -> Result<Arc<Frame>, RuntimeError> {
    loop {
        if ctx.is_stopped() {
            return Err(RuntimeError::Stopped(ctx.stop_reason()));
        }
        let now = ctx.now();
        if now >= deadline {
            return Err(RuntimeError::Platform(PlatformError::FrozenFrame(
                deadline.saturating_duration_since(after),
            )));
        }
        let slice = deadline.saturating_duration_since(now).min(FRAME_WAIT_SLICE);
        match ctx.capture_fresh_after(after, slice) {
            Ok(frame) => {
                *last_seq = (*last_seq).max(frame.seq);
                return Ok(frame);
            }
            Err(RuntimeError::Stopped(reason)) => return Err(RuntimeError::Stopped(reason)),
            Err(RuntimeError::Platform(PlatformError::FrozenFrame(_))) => {
                if ctx.is_stopped() {
                    return Err(RuntimeError::Stopped(ctx.stop_reason()));
                }
                if ctx.now() >= deadline {
                    return Err(RuntimeError::Platform(PlatformError::FrozenFrame(
                        deadline.saturating_duration_since(after),
                    )));
                }
                ctx.sleep_interruptible(Duration::from_millis(16))?;
            }
            Err(err) => return Err(err),
        }
    }
}

fn dismiss_hq_warning(
    ctx: &TaskContext,
    vision: &CookingVision,
    last_seq: &mut u64,
    cancel_point: RefPoint,
    source_frame: &Frame,
) -> Result<(), RuntimeError> {
    ctx.click_left(cancel_point, source_frame)?;
    ctx.sleep_interruptible(HQ_DISMISS_SETTLE)?;
    let check_deadline = ctx.now() + Duration::from_secs(1);
    if let Some(check_frame) = capture_next_frame(ctx, last_seq, Some(check_deadline))? {
        if let Ok(view) = FrameView::new(&check_frame) {
            if let Some(still_open) = vision.detect_high_quality_warning(&view, true) {
                ctx.click_left(still_open.cancel_point, &check_frame)?;
                ctx.sleep_interruptible(HQ_DISMISS_SETTLE)?;
            }
        }
    }
    Ok(())
}

/// Unified HQ modal cancellation & safety-stop mapping shared across startup, menu, dual-frame
/// verification, and post-click paths:
/// - Always clicks `取消` (never confirms).
/// - Returns `hq_structural_only_block` whenever `!hq.template_confirmed()`, and `hq_warning_modal`
///   when template-confirmed.
fn cancel_hq_and_safety_stop(
    ctx: &TaskContext,
    vision: &CookingVision,
    last_seq: &mut u64,
    hq: &HighQualityWarningHit,
    source_frame: &Frame,
    phase_desc: &str,
    rounds: u32,
) -> RuntimeError {
    if let Err(err) = dismiss_hq_warning(ctx, vision, last_seq, hq.cancel_point, source_frame) {
        return err;
    }
    if !hq.template_confirmed() {
        tracing::warn!(
            "{phase_desc}检测到疑似高品质弹窗但仅命中结构兜底（title={:.3}, cancel={:.3}），严禁确认，已点击「取消」并安全停机（已完成 {rounds} 轮）。",
            hq.title_score,
            hq.cancel_score
        );
        safety_stop(
            "hq_structural_only_block",
            format!(
                "{phase_desc}检测到疑似高品质弹窗但仅命中结构兜底（title={:.3}, cancel={:.3}），严禁确认，已点击「取消」并安全停机（已完成 {rounds} 轮）。",
                hq.title_score, hq.cancel_score
            ),
        )
    } else {
        tracing::warn!(
            "{phase_desc}检测到高品质食材确认弹窗（已完成 {rounds} 轮），已点击「取消」并安全停机。"
        );
        safety_stop(
            "hq_warning_modal",
            format!("{phase_desc}检测到高品质食材确认弹窗，已点击「取消」并安全停机（已完成 {rounds} 轮）。"),
        )
    }
}

enum SettledMenu {
    Button {
        frame: Arc<Frame>,
        button: CookStartButton,
    },
    HqWarning {
        frame: Arc<Frame>,
        hit: HighQualityWarningHit,
    },
    Closed,
}

/// Tolerate single-frame redraw flicker and transient `dimmed` frames when reading the cooking menu.
fn read_settled_menu(
    ctx: &TaskContext,
    vision: &CookingVision,
    last_seq: &mut u64,
) -> Result<SettledMenu, RuntimeError> {
    let read_once = |last_seq: &mut u64| -> Result<SettledMenu, RuntimeError> {
        let dl = ctx.now() + SLOT_CAPTURE_TIMEOUT;
        let Some(frame) = capture_next_frame(ctx, last_seq, Some(dl))? else {
            return Ok(SettledMenu::Closed);
        };
        let view = FrameView::new(&frame)
            .map_err(|e| RuntimeError::Internal(format!("invalid frame view: {e}")))?;
        if let Some(hit) = vision.detect_high_quality_warning(&view, true) {
            return Ok(SettledMenu::HqWarning { frame, hit });
        }
        if let Some(button) = vision.detect_cook_button(&view) {
            return Ok(SettledMenu::Button { frame, button });
        }
        Ok(SettledMenu::Closed)
    };

    let mut menu = read_once(last_seq)?;
    if matches!(menu, SettledMenu::Closed) {
        ctx.sleep_interruptible(DOUBLE_CHECK_INTERVAL)?;
        menu = read_once(last_seq)?;
    }
    if matches!(menu, SettledMenu::Button { ref button, .. } if button.dimmed()) {
        ctx.sleep_interruptible(DOUBLE_CHECK_INTERVAL)?;
        menu = read_once(last_seq)?;
    }
    Ok(menu)
}

enum DualCheckOutcome {
    Ready {
        frame: Arc<Frame>,
        button: CookStartButton,
    },
    IngredientsExhausted,
}

enum MaximizeOutcome {
    Ready {
        frame: Arc<Frame>,
        button: CookStartButton,
        actions_done: u32,
    },
    IngredientsExhausted,
}

fn handle_qty_hq_emit_blocked(
    ctx: &TaskContext,
    vision: &CookingVision,
    last_seq: &mut u64,
    cur_frame: &Arc<Frame>,
    detail: &str,
    rounds: u32,
) -> RuntimeError {
    tracing::warn!(
        "batch quantity action intercepted by HQ modal pre-emit hook ({detail}); checking latest frame"
    );
    let latest = ctx.latest_frame().unwrap_or_else(|| Arc::clone(cur_frame));
    *last_seq = (*last_seq).max(latest.seq);
    if let Ok(view) = FrameView::new(&latest) {
        if let Some(hq) = vision.detect_high_quality_warning(&view, true) {
            return cancel_hq_and_safety_stop(
                ctx,
                vision,
                last_seq,
                &hq,
                &latest,
                "调整数量阶段",
                rounds,
            );
        }
    }
    if let Ok(view) = FrameView::new(cur_frame) {
        if let Some(hq) = vision.detect_high_quality_warning(&view, true) {
            return cancel_hq_and_safety_stop(
                ctx,
                vision,
                last_seq,
                &hq,
                cur_frame,
                "调整数量阶段",
                rounds,
            );
        }
    }
    safety_stop(
        "hq_warning_modal",
        format!(
            "调整数量阶段触发高品质弹窗前置拦截（{detail}），已安全停机（已完成 {rounds} 轮）。"
        ),
    )
}

/// Park the cursor safely left of `+` (`plus_cx - 84`) so hover/cursor sprite never obscures `+`.
/// Prefers the latest frame matching `geometry_epoch`, extending TTL strictly by the preceding
/// gesture's known elapsed budget so a `260 ms` slider drag never falsely trips `DEFAULT_INTENT_TTL`.
fn park_cursor_left_of_plus(
    ctx: &TaskContext,
    plus_pt: RefPoint,
    source_frame: &Arc<Frame>,
    elapsed_budget: Duration,
) -> Result<(), RuntimeError> {
    let park_pt = RefPoint::new(
        plus_pt.x.saturating_sub(QUANTITY_PLUS_CURSOR_PARK_DX),
        plus_pt.y,
    );
    let move_frame = match ctx.latest_frame() {
        Some(latest) if latest.geometry_epoch == source_frame.geometry_epoch => latest,
        _ => Arc::clone(source_frame),
    };
    if ctx.now() <= move_frame.captured_at + DEFAULT_INTENT_TTL {
        ctx.move_ref(park_pt, &move_frame)
    } else {
        let cp = park_pt.to_client(move_frame.width, move_frame.height);
        ctx.emit(
            InputAction::MoveAbs(cp),
            &move_frame,
            DEFAULT_INTENT_TTL + elapsed_budget,
        )
    }
}

/// Wait `POST_CLICK_PRE_PARK` (65 ms) after `MouseLeftUp` on `开始烹饪` so Unity UGUI commits
/// `OnPointerClick` before the pointer leaves the button, then park cursor at `SAFE_CONTINUE_CLICK`
/// and wait `POST_CLICK_POST_PARK` (55 ms) for hover highlight to fade.
fn park_cursor_after_start_click(
    ctx: &TaskContext,
    source_frame: &Arc<Frame>,
) -> Result<(), RuntimeError> {
    ctx.sleep_interruptible(POST_CLICK_PRE_PARK)?;
    let move_frame = match ctx.latest_frame() {
        Some(latest) if latest.geometry_epoch == source_frame.geometry_epoch => latest,
        _ => Arc::clone(source_frame),
    };
    if ctx.now() <= move_frame.captured_at + DEFAULT_INTENT_TTL {
        ctx.move_ref(SAFE_CONTINUE_CLICK, &move_frame)?;
    } else {
        let cp = SAFE_CONTINUE_CLICK.to_client(move_frame.width, move_frame.height);
        let elapsed = ctx.now().saturating_duration_since(move_frame.captured_at);
        ctx.emit(
            InputAction::MoveAbs(cp),
            &move_frame,
            elapsed + DEFAULT_INTENT_TTL,
        )?;
    }
    ctx.sleep_interruptible(POST_CLICK_POST_PARK)
}

#[allow(clippy::too_many_arguments)]
fn settle_park_and_recheck_qty(
    ctx: &TaskContext,
    vision: &CookingVision,
    last_seq: &mut u64,
    plus_pt: RefPoint,
    source_frame: &Arc<Frame>,
    gesture_elapsed_budget: Duration,
    extra_post_park: Duration,
    rounds: u32,
) -> Result<Option<(Arc<Frame>, CookStartButton, Option<vision::QuantityPlusButton>)>, RuntimeError>
{
    ctx.sleep_interruptible(QUANTITY_PRE_PARK_DELAY)?;
    park_cursor_left_of_plus(
        ctx,
        plus_pt,
        source_frame,
        gesture_elapsed_budget + QUANTITY_PRE_PARK_DELAY,
    )?;
    ctx.sleep_interruptible(QUANTITY_REMAINING_DELAY + extra_post_park)?;
    let settle_done = ctx.now();

    let deadline = settle_done + SLOT_CAPTURE_TIMEOUT;
    let next_frame = capture_fresh_after_until(ctx, last_seq, settle_done, deadline)?;
    let next_view = FrameView::new(&next_frame)
        .map_err(|e| RuntimeError::Internal(format!("invalid frame view: {e}")))?;

    if let Some(hq) = vision.detect_high_quality_warning(&next_view, true) {
        return Err(cancel_hq_and_safety_stop(
            ctx,
            vision,
            last_seq,
            &hq,
            &next_frame,
            "调整数量阶段",
            rounds,
        ));
    }

    match vision.detect_cook_button(&next_view) {
        None => Err(safety_stop(
            "cooking_ui_closed",
            format!("调整数量后检测到烹饪界面已关闭或离开（已完成 {rounds} 轮），自动做菜已安全停机。"),
        )),
        Some(btn) if !btn.enabled => {
            if btn.dimmed() {
                return Err(safety_stop(
                    "cook_button_dimmed",
                    format!("调整数量后检测到「开始烹饪」按钮处于变暗过渡态（已完成 {rounds} 轮），自动做菜已安全停机。"),
                ));
            }
            tracing::info!(
                "cooking button became disabled ({:?}) after quantity adjustment after {rounds} rounds; ingredients exhausted",
                btn.kind
            );
            Ok(None)
        }
        Some(btn) => {
            let next_plus = vision.detect_quantity_plus_button(&next_view, Some(&btn));
            Ok(Some((next_frame, btn, next_plus)))
        }
    }
}

/// Raise cooking batch quantity to MAX via one fast-path slider drag, falling back to
/// cursor-parked `+` clicks (bounded by `QUANTITY_MAX_ACTIONS = 6`).
fn maximize_batch_quantity(
    ctx: &TaskContext,
    vision: &CookingVision,
    pacer: &mut HumanPacer,
    last_seq: &mut u64,
    initial_frame: Arc<Frame>,
    initial_btn: CookStartButton,
    rounds: u32,
) -> Result<MaximizeOutcome, RuntimeError> {
    if ctx.is_stopped() {
        return Err(RuntimeError::Stopped(ctx.stop_reason()));
    }
    let mut cur_frame = initial_frame;
    let mut cur_btn = initial_btn;
    if !cur_btn.enabled {
        return Ok(MaximizeOutcome::Ready {
            frame: cur_frame,
            button: cur_btn,
            actions_done: 0,
        });
    }

    let initial_view = FrameView::new(&cur_frame)
        .map_err(|e| RuntimeError::Internal(format!("invalid frame view: {e}")))?;
    let mut plus_btn = vision.detect_quantity_plus_button(&initial_view, Some(&cur_btn));
    if plus_btn.is_none() {
        return Ok(MaximizeOutcome::Ready {
            frame: cur_frame,
            button: cur_btn,
            actions_done: 0,
        });
    }

    let mut actions_done: u32 = 0;

    // Fast path: drag the orange circular slider knob straight to `drag_end` (`plus_cx - 32`).
    if let Some(ref plus) = plus_btn {
        if let Some(knob) =
            vision.detect_quantity_slider_knob(&initial_view, Some(&cur_btn), Some(plus))
        {
            if knob.drag_end.x.saturating_sub(knob.center.x) >= QUANTITY_SLIDER_MIN_DRAG_PX {
                let drag_end_hold_ms = QUANTITY_SLIDER_DRAG_END_HOLD_MS
                    + pacer.range_u64(0, SLIDER_DRAG_END_HOLD_JITTER_MS);
                match ctx.drag_left(
                    knob.center,
                    knob.drag_end,
                    QUANTITY_SLIDER_DRAG_DURATION_MS,
                    drag_end_hold_ms,
                    &cur_frame,
                ) {
                    Ok(()) => {
                        actions_done += 1;
                        let drag_budget = Duration::from_millis(
                            QUANTITY_SLIDER_DRAG_DURATION_MS + drag_end_hold_ms,
                        );
                        match settle_park_and_recheck_qty(
                            ctx,
                            vision,
                            last_seq,
                            plus.click_point,
                            &cur_frame,
                            drag_budget,
                            Duration::ZERO,
                            rounds,
                        )? {
                            None => return Ok(MaximizeOutcome::IngredientsExhausted),
                            Some((nf, nb, np)) => {
                                cur_frame = nf;
                                cur_btn = nb;
                                plus_btn = np;
                            }
                        }
                    }
                    Err(RuntimeError::EmitBlocked(EmitBlockReason::HighQualityModal {
                        detail,
                    })) => {
                        return Err(handle_qty_hq_emit_blocked(
                            ctx, vision, last_seq, &cur_frame, &detail, rounds,
                        ));
                    }
                    Err(err) => return Err(err),
                }
            }
        }
    }

    // Fallback / verification loop: click `+` if slider was invisible or drag stopped short of MAX.
    while actions_done < QUANTITY_MAX_ACTIONS {
        let Some(plus) = plus_btn else {
            break;
        };
        if ctx.is_stopped() {
            return Err(RuntimeError::Stopped(ctx.stop_reason()));
        }
        if !cur_btn.enabled {
            break;
        }
        let plus_target = pacer.quantity_plus_click_point(&plus);
        match ctx.click_left(plus_target, &cur_frame) {
            Ok(()) => {
                actions_done += 1;
                let click_budget = Duration::from_millis(MIN_KEY_PULSE_MS);
                let step_jitter = Duration::from_millis(
                    pacer.range_u64(QUANTITY_STEP_JITTER_MS.0, QUANTITY_STEP_JITTER_MS.1),
                );
                match settle_park_and_recheck_qty(
                    ctx,
                    vision,
                    last_seq,
                    plus.click_point,
                    &cur_frame,
                    click_budget,
                    step_jitter,
                    rounds,
                )? {
                    None => return Ok(MaximizeOutcome::IngredientsExhausted),
                    Some((nf, nb, np)) => {
                        cur_frame = nf;
                        cur_btn = nb;
                        plus_btn = np;
                    }
                }
            }
            Err(RuntimeError::EmitBlocked(EmitBlockReason::HighQualityModal { detail })) => {
                return Err(handle_qty_hq_emit_blocked(
                    ctx, vision, last_seq, &cur_frame, &detail, rounds,
                ));
            }
            Err(err) => return Err(err),
        }
    }

    Ok(MaximizeOutcome::Ready {
        frame: cur_frame,
        button: cur_btn,
        actions_done,
    })
}

/// Pre-fire (and pre-retry) dual-frame independent causal slot verification (`>= 140 ms` apart),
/// optionally maximizing batch quantity after the initial slot check passes and then restarting a
/// full dual-frame `>= 140 ms` quality re-verification whenever quantity was raised.
///
/// Guarantees:
/// - Persists `expected_rows` across initial verification, batch maximization, internal retries,
///   AND the 1.8 s no-response retry within the same round (`±12 px` tolerance) so a disappearing
///   slot can never turn a retry into a pass.
/// - Obtains the second frame strictly via `ctx.capture_fresh_after(frame1.captured_at + 140 ms)`
///   and re-verifies HQ modal (including structural fallback) + cook button on that second frame.
/// - Returns the second frame so the caller uses it as `source_frame` when clicking `开始烹饪`.
/// - Saves an asynchronous UID-masked diagnostic screenshot with raw-resolution `DiagBox`es on
///   any slot rejection before returning `RuntimeError::SafetyStop`.
#[allow(clippy::too_many_arguments)]
fn verify_slots_dual_frame(
    ctx: &TaskContext,
    vision: &CookingVision,
    cfg: &CookingConfig,
    pacer: &mut HumanPacer,
    last_seq: &mut u64,
    expected_rows: &mut Vec<u32>,
    initial_frame: Arc<Frame>,
    initial_btn: CookStartButton,
    rounds: u32,
    allow_batch_adjust: bool,
) -> Result<DualCheckOutcome, RuntimeError> {
    let mut retries: u32 = 0;
    let mut clear_frames: u32 = 0;
    let mut adjust_batch = allow_batch_adjust;
    let mut cur_frame = initial_frame;
    let mut cur_btn = initial_btn;

    loop {
        if ctx.is_stopped() {
            return Err(RuntimeError::Stopped(ctx.stop_reason()));
        }

        let view = FrameView::new(&cur_frame)
            .map_err(|e| RuntimeError::Internal(format!("invalid frame view: {e}")))?;
        let report = vision.inspect_slots(&view, cfg.max_quality);
        let rows: Vec<u32> = report.slots.iter().map(|s| s.center.y).collect();
        for &y in &rows {
            if !expected_rows
                .iter()
                .any(|&prev| y.abs_diff(prev) <= SLOT_ROW_TOLERANCE)
            {
                expected_rows.push(y);
            }
        }

        let mut reason = report.blocked_reason;
        if report.allowed && rows.len() != expected_rows.len() {
            reason = Some(SlotBlockReason::UnknownSlot);
        }

        if let Some(block_reason) = reason {
            let retryable = matches!(
                block_reason,
                SlotBlockReason::UnknownSlot | SlotBlockReason::NoSlots
            ) && retries < SLOT_MAX_RETRIES;
            if !retryable {
                save_slot_block_diagnostic(ctx, &cur_frame, &report, Some(&cur_btn), block_reason);
                return Err(safety_stop(
                    block_reason.as_str(),
                    slot_block_message(block_reason, cfg.max_quality, rounds),
                ));
            }
            clear_frames = 0;
            retries += 1;
            tracing::debug!(
                "slot verification retry {retries}/{SLOT_MAX_RETRIES} (reason={}, expected_rows={expected_rows:?})",
                block_reason.as_str()
            );
        } else {
            if adjust_batch {
                adjust_batch = false;
                match maximize_batch_quantity(
                    ctx, vision, pacer, last_seq, cur_frame, cur_btn, rounds,
                )? {
                    MaximizeOutcome::IngredientsExhausted => {
                        return Ok(DualCheckOutcome::IngredientsExhausted);
                    }
                    MaximizeOutcome::Ready {
                        frame,
                        button,
                        actions_done,
                    } => {
                        cur_frame = frame;
                        cur_btn = button;
                        if actions_done > 0 {
                            tracing::debug!(
                                "本轮已自动拉满烹饪数量（执行 {actions_done} 次调量操作），重启双帧 140 ms 品质校验。"
                            );
                            clear_frames = 0;
                            retries = 0;
                            continue;
                        }
                    }
                }
            }

            clear_frames += 1;
            if clear_frames == 2 {
                // `cook_start_btn_hq.png` (pale yellow + orange text) appears in-game when purple
                // or gold ingredients are present (verified against MaaPetit `ee869f81` and
                // `recipe_explore.py:377`, never for blue). Because `detect_cook_button` chooses
                // `Start` vs `StartHq` via affine-invariant grayscale ZNCC argmax, we do NOT
                // hard-block solely on `StartHq` (avoiding false blocks on normal/blue recipes
                // under hover/gamma shifts); Layer 1 dual-frame slot checks + Layer 2/PreEmitHook
                // HQ modal cancellation remain authoritative and never consume purple/gold items.
                if cur_btn.kind == CookButtonKind::StartHq
                    && matches!(cfg.max_quality, CookMaxQuality::White | CookMaxQuality::Blue)
                {
                    tracing::warn!(
                        "cook button matched start_hq while slots passed {:?} verification; relying on HQ modal guard if mixed stack triggers prompt",
                        cfg.max_quality
                    );
                }
                return Ok(DualCheckOutcome::Ready {
                    frame: cur_frame,
                    button: cur_btn,
                });
            }
        }

        // Capture a genuinely fresh subsequent frame strictly after `cur_frame.captured_at + 140 ms`.
        let target_after = cur_frame.captured_at + DOUBLE_CHECK_INTERVAL;
        ctx.sleep_interruptible(DOUBLE_CHECK_INTERVAL)?;
        let deadline = ctx.now() + SLOT_CAPTURE_TIMEOUT;
        cur_frame = capture_fresh_after_until(ctx, last_seq, target_after, deadline)?;

        let next_view = FrameView::new(&cur_frame)
            .map_err(|e| RuntimeError::Internal(format!("invalid frame view: {e}")))?;
        if let Some(hq) = vision.detect_high_quality_warning(&next_view, true) {
            return Err(cancel_hq_and_safety_stop(
                ctx,
                vision,
                last_seq,
                &hq,
                &cur_frame,
                "开火前确认帧",
                rounds,
            ));
        }

        match vision.detect_cook_button(&next_view) {
            None => {
                return Err(safety_stop(
                    "cooking_ui_closed",
                    format!("确认帧检测到烹饪界面已关闭或离开（已完成 {rounds} 轮），自动做菜已安全停机。"),
                ));
            }
            Some(btn) if !btn.enabled => {
                if btn.dimmed() {
                    return Err(safety_stop(
                        "cook_button_dimmed",
                        format!("确认帧检测到「开始烹饪」按钮处于变暗过渡态（已完成 {rounds} 轮），自动做菜已安全停机。"),
                    ));
                }
                tracing::info!(
                    "cooking button became disabled ({:?}) during pre-fire confirmation after {rounds} rounds; ingredients exhausted",
                    btn.kind
                );
                return Ok(DualCheckOutcome::IngredientsExhausted);
            }
            Some(btn) => {
                cur_btn = btn;
            }
        }
    }
}

/// Execute the Stage 1b automatic cooking safety state machine, loading `CookingVision` once
/// from `assets.templates_dir` and enforcing all pre-input hard checks on that exact instance.
pub fn run(
    cfg: &CookingConfig,
    ctx: &TaskContext,
    assets: &AssetPaths,
) -> Result<(), RuntimeError> {
    let vision = validate_prestart(cfg, assets)?;
    run_with_vision(cfg, ctx, vision)
}

/// Execute the Stage 1 automatic cooking safety state machine using an already-loaded
/// `Arc<CookingVision>` (reused from `Engine::start` pre-start validation so check and use share
/// the exact same instance with zero TOCTOU gap).
pub fn run_with_vision(
    cfg: &CookingConfig,
    ctx: &TaskContext,
    vision: Arc<CookingVision>,
) -> Result<(), RuntimeError> {
    let allow_hq_modal = matches!(cfg.max_quality, CookMaxQuality::Purple | CookMaxQuality::Gold);
    let batch_mode_desc = if cfg.auto_max_batch {
        "每轮自动拉满数量"
    } else {
        "保持当前数量"
    };
    let limit_desc = if cfg.max_rounds > 0 {
        format!("上限 {} 轮", cfg.max_rounds)
    } else {
        "一直做到材料不足".to_string()
    };
    tracing::info!(
        "自动做菜已启动（数量模式：{batch_mode_desc}；{limit_desc}；品质档位：{}；bag_full_template_loaded={}）。",
        quality_short_label(cfg.max_quality),
        vision.has_bag_full_template()
    );

    // Non-blocking warning when optional `cook_bag_full.png` is missing.
    if !vision.has_bag_full_template() {
        if cfg.max_rounds == 0 {
            tracing::warn!(
                "未检测到 cook_bag_full.png 模板，将持续烹饪至材料耗尽或手动停机；已启用异常瞬回兜底保护（连续 {} 轮既未见烹饪过场也未见 Stage 3 奖励即停机）。",
                CONSECUTIVE_NO_REWARD_LIMIT
            );
        } else {
            tracing::warn!(
                "未检测到 cook_bag_full.png 模板，存在背包满时继续播放过场动画的风险；已启用异常瞬回兜底保护（连续 {} 轮既未见烹饪过场也未见 Stage 3 奖励即停机）。",
                CONSECUTIVE_NO_REWARD_LIMIT
            );
        }
    }

    // 4. Register press-only HQ modal race-mitigation hook with one-time confirm permit protocol.
    let hq_guard = HqPreEmitGuard::new(
        Arc::clone(&vision),
        Arc::clone(ctx.clock()),
        allow_hq_modal,
    );
    {
        let guard_hook = Arc::clone(&hq_guard);
        ctx.register_pre_emit_hook(Arc::new(move |frame, action| {
            guard_hook.evaluate(frame, action)
        }));
    }

    let run_started = ctx.now();
    let mut last_seq: u64 = 0;
    let mut pacer = HumanPacer::new();
    let mut rounds: u32 = 0;
    let mut total_hq_confirmed: u32 = 0;
    let mut last_phase: &'static str = "preflight";
    let mut exit_detail: Option<&'static str> = None;

fn publish_cooking_telemetry(
    ctx: &TaskContext,
    run_started: Instant,
    phase: &str,
    detail: &str,
    rounds_completed: u32,
    max_rounds: u32,
    hq_confirmed: u32,
) {
    let elapsed_secs = ctx.now().saturating_duration_since(run_started).as_secs();
    ctx.update_telemetry(TaskTelemetry::Cooking(CookingLiveTelemetry {
        phase: phase.to_string(),
        detail: detail.to_string(),
        rounds_completed,
        max_rounds,
        hq_confirmed,
        elapsed_secs,
        rounds_per_hour: compute_rate_per_hour(rounds_completed, elapsed_secs),
    }));
}

    // 5. Startup wait & leftover cutscene cleanup (3.0 s base, +12.0 s hard cap).
    ctx.set_phase_label("cooking_preflight");
    publish_cooking_telemetry(ctx, run_started, "preflight", "等待烹饪界面", 0, cfg.max_rounds, 0);

    let run_res: Result<(), RuntimeError> = (|| {
    let mut start_deadline = ctx.now() + START_UI_WAIT_TIMEOUT;
    let hard_start_deadline = start_deadline + HARD_TIMEOUT_EXTRA;
    let mut preflight_ctrl = CookingSkipController::new();
    configure_skip_controller(&mut preflight_ctrl);
    let mut next_esc_at = ctx.now();

    loop {
        if ctx.is_stopped() {
            return Err(RuntimeError::Stopped(ctx.stop_reason()));
        }
        if ctx.now() >= start_deadline {
            return Err(safety_stop(
                "cooking_ui_not_found",
                "未检测到烹饪界面与「开始烹饪」按钮，请先在灶台打开烹饪界面并选好菜谱后再启动。",
            ));
        }
        let Some(frame) = capture_next_frame(ctx, &mut last_seq, Some(start_deadline))? else {
            return Err(safety_stop(
                "cooking_ui_not_found",
                "未检测到烹饪界面与「开始烹饪」按钮，请先在灶台打开烹饪界面并选好菜谱后再启动。",
            ));
        };
        let view = FrameView::new(&frame)
            .map_err(|e| RuntimeError::Internal(format!("invalid frame view: {e}")))?;

        if let Some(hq) = vision.detect_high_quality_warning(&view, true) {
            return Err(cancel_hq_and_safety_stop(
                ctx,
                &vision,
                &mut last_seq,
                &hq,
                &frame,
                "启动阶段",
                0,
            ));
        }

        if vision.detect_cook_button(&view).is_some() {
            break;
        }

        let now = ctx.now();
        let now_sec = now.saturating_duration_since(run_started).as_secs_f64();
        let decision = preflight_ctrl.step_with_options(
            &vision,
            &view,
            now_sec,
            CookingSkipOptions {
                tab_visible: false,
                foreground: true,
                dialogue_active: false,
                allow_standalone_reward: true,
                check_menu_guards: false,
            },
        );
        let mut step_sleep = POST_CLICK_POLL_INTERVAL;
        let mut deadline_now = now;

        if decision.action == SkipAction::Esc {
            if now >= next_esc_at {
                // R3: Always check backpack-full toast right before sending `[Esc]` in startup cleanup too.
                if decision.kind == SkipDecisionKind::Skip {
                    if let Some(bag_hit) = vision.detect_backpack_full(&view) {
                        tracing::warn!(
                            "启动清场阶段在发送 [Esc] 前检测到背包已满提示（score={:.3}, std={:.1}），立即安全停机。",
                            bag_hit.score,
                            bag_hit.contrast_std
                        );
                        return Err(safety_stop(
                            "backpack_full",
                            "启动清场阶段检测到背包已满，请先清理背包，自动做菜已安全停机。",
                        ));
                    }
                }
                let act_res = if decision.kind == SkipDecisionKind::Skip {
                    ctx.key_tap(LogicalKey::Cancel, pacer.esc_hold_ms(), &frame)
                } else {
                    ctx.click_left(pacer.continue_click_point(), &frame)
                };
                match act_res {
                    Ok(()) => {
                        let now_done = ctx.now();
                        let now_done_sec =
                            now_done.saturating_duration_since(run_started).as_secs_f64();
                        preflight_ctrl.on_acted(&decision, now_done_sec);
                        next_esc_at = now_done + pacer.cooldown_for_decision(&decision);
                        if decision.kind != SkipDecisionKind::Stage2 {
                            start_deadline = hard_start_deadline
                                .min(start_deadline.max(now_done + Duration::from_secs(10)));
                        }
                        deadline_now = now_done;
                    }
                    Err(RuntimeError::EmitBlocked(EmitBlockReason::HighQualityModal {
                        detail,
                    })) => {
                        tracing::warn!(
                            "preflight input intercepted by HQ modal hook: {detail}; checking latest frame"
                        );
                        if let Some(latest) = ctx.latest_frame() {
                            if let Ok(lv) = FrameView::new(&latest) {
                                if let Some(hq) = vision.detect_high_quality_warning(&lv, true) {
                                    return Err(cancel_hq_and_safety_stop(
                                        ctx,
                                        &vision,
                                        &mut last_seq,
                                        &hq,
                                        &latest,
                                        "启动清场阶段",
                                        0,
                                    ));
                                }
                            }
                        }
                        ctx.sleep_interruptible(HQ_RACE_RETRY_BACKOFF)?;
                        continue;
                    }
                    Err(err) => return Err(err),
                }
            }
            step_sleep = if preflight_ctrl.phase() == SkipPhase::Stage2 {
                POST_CLICK_POLL_INTERVAL.min(STAGE2_POLL_INTERVAL)
            } else {
                POST_CLICK_POLL_INTERVAL
            };
        } else if matches!(
            decision.kind,
            SkipDecisionKind::RewardFade | SkipDecisionKind::RewardClosing
        ) {
            step_sleep = if decision.kind == SkipDecisionKind::RewardFade {
                POST_CLICK_POLL_INTERVAL.min(STAGE2_POLL_INTERVAL)
            } else {
                POST_CLICK_POLL_INTERVAL
            };
        }

        if deadline_now >= start_deadline {
            return Err(safety_stop(
                "cooking_ui_not_found",
                "未检测到烹饪界面与「开始烹饪」按钮，请先在灶台打开烹饪界面并选好菜谱后再启动。",
            ));
        }
        ctx.sleep_interruptible(step_sleep)?;
    }

    // 6. Main per-round loop.
    let mut consecutive_no_reward_rounds: u32 = 0;

    while !ctx.is_stopped() {
        if cfg.max_rounds > 0 && rounds >= cfg.max_rounds {
            last_phase = "menu";
            exit_detail = Some("已完成设定轮次");
            tracing::info!("已完成设定的 {rounds} 轮自动做菜，任务正常结束。");
            return Ok(());
        }

        hq_guard.reset_round_confirms();
        // R5: Persist expected slot rows across initial pre-fire check AND 1.8 s retry within this round.
        let mut round_expected_rows: Vec<u32> = Vec::new();
        ctx.set_phase_label("cooking_menu");
        last_phase = "menu";
        publish_cooking_telemetry(
            ctx,
            run_started,
            "menu",
            "核验食材品质",
            rounds,
            cfg.max_rounds,
            total_hq_confirmed,
        );

        let (frame1, btn1) = match read_settled_menu(ctx, &vision, &mut last_seq)? {
            SettledMenu::HqWarning { frame, hit } => {
                return Err(cancel_hq_and_safety_stop(
                    ctx,
                    &vision,
                    &mut last_seq,
                    &hit,
                    &frame,
                    "菜单阶段",
                    rounds,
                ));
            }
            SettledMenu::Closed => {
                return Err(safety_stop(
                    "cooking_ui_closed",
                    format!("烹饪界面已关闭或离开（已完成 {rounds} 轮），自动做菜已安全停机。"),
                ));
            }
            SettledMenu::Button { frame, button } => {
                if !button.enabled {
                    if button.dimmed() {
                        return Err(safety_stop(
                            "cook_button_dimmed",
                            format!("「开始烹饪」按钮持续处于变暗过渡态（已完成 {rounds} 轮），自动做菜已安全停机。"),
                        ));
                    }
                    tracing::info!(
                        "「开始烹饪」按钮当前不可用（{:?}，材料已耗尽，共完成 {rounds} 轮），自动做菜正常结束。",
                        button.kind
                    );
                    last_phase = "menu";
                    exit_detail = Some("材料已耗尽");
                    return Ok(());
                }
                (frame, button)
            }
        };

        // Pre-fire dual-frame causal slot verification (140 ms separation; maximizes batch after
        // initial check when `cfg.auto_max_batch` is enabled and restarts dual-frame check).
        let (frame2, btn2) = match verify_slots_dual_frame(
            ctx,
            &vision,
            cfg,
            &mut pacer,
            &mut last_seq,
            &mut round_expected_rows,
            frame1,
            btn1,
            rounds,
            cfg.auto_max_batch,
        )? {
            DualCheckOutcome::Ready { frame, button } => (frame, button),
            DualCheckOutcome::IngredientsExhausted => {
                last_phase = "menu";
                exit_detail = Some("材料已耗尽");
                return Ok(());
            }
        };

        // Click `开始烹饪` using `frame2` as `source_frame`, wait `POST_CLICK_PRE_PARK`,
        // then park cursor away from button and wait `POST_CLICK_POST_PARK`.
        ctx.set_phase_label("cooking_fire");
        last_phase = "fire";
        publish_cooking_telemetry(
            ctx,
            run_started,
            "fire",
            "点击开始烹饪",
            rounds,
            cfg.max_rounds,
            total_hq_confirmed,
        );
        let mut use_latest_once = false;
        let start_pt = pacer.start_click_point(&btn2);
        match ctx.click_left(start_pt, &frame2) {
            Ok(()) => {
                park_cursor_after_start_click(ctx, &frame2)?;
            }
            Err(RuntimeError::EmitBlocked(EmitBlockReason::HighQualityModal { detail })) => {
                tracing::info!(
                    "pre-emit hook intercepted start click due to HQ modal ({detail}); delegating to Priority 1 handler"
                );
                use_latest_once = true;
            }
            Err(err) => return Err(err),
        }

        // Layer 2: Post-click state machine (strict priority order).
        let mut click_started = ctx.now();
        let round_budget = ROUND_CLEAR_TIMEOUT.max(POST_CLICK_MODAL_WAIT);
        let mut round_deadline = click_started + round_budget;
        let mut hard_round_deadline = round_deadline + HARD_TIMEOUT_EXTRA;
        let mut click_retries: u32 = 0;
        let mut hq_confirm_attempts: u32 = 0;
        let mut next_hq_confirm_at = click_started;
        // R9: Separate streaks for `Insufficient` vs desaturated non-insufficient disabled states.
        let mut insufficient_streak: u32 = 0;
        let mut gray_disabled_streak: u32 = 0;
        let mut gray_disabled_since: Option<Instant> = None;
        // R8: Require cutscene/reward evidence or >= 2 consecutive missing-button frames.
        let mut missing_btn_streak: u32 = 0;
        let mut left_main_screen = false;
        let mut saw_cutscene_stage = false;
        let mut saw_reward_this_round = false;
        let mut next_backpack_check = click_started;

        let mut skip_ctrl = CookingSkipController::new();
        configure_skip_controller(&mut skip_ctrl);
        let mut next_esc_at = click_started;

        loop {
            if ctx.is_stopped() {
                return Err(RuntimeError::Stopped(ctx.stop_reason()));
            }

            // R7: Uniformly enforce round_deadline & post_click_timeout at the entry of EVERY
            // iteration so `continue` / `use_latest_once` retry paths can never bypass timeouts.
            let loop_now = ctx.now();
            if loop_now >= round_deadline {
                return Err(safety_stop(
                    "round_timeout",
                    format!("等待本轮烹饪结算超时（已完成 {rounds} 轮），自动做菜已安全停机。"),
                ));
            }
            if !left_main_screen
                && loop_now.saturating_duration_since(click_started) >= POST_CLICK_MODAL_WAIT
            {
                return Err(safety_stop(
                    "cook_start_no_response",
                    format!("等待进入烹饪超时（已完成 {rounds} 轮），自动做菜已安全停机。"),
                ));
            }

            let frame = if use_latest_once {
                use_latest_once = false;
                if let Some(latest) = ctx.latest_frame() {
                    last_seq = last_seq.max(latest.seq);
                    latest
                } else {
                    match capture_next_frame(ctx, &mut last_seq, Some(round_deadline))? {
                        Some(f) => f,
                        None => {
                            return Err(safety_stop(
                                "round_timeout",
                                format!("等待本轮烹饪结算超时（已完成 {rounds} 轮），自动做菜已安全停机。"),
                            ));
                        }
                    }
                }
            } else {
                match capture_next_frame(ctx, &mut last_seq, Some(round_deadline))? {
                    Some(f) => f,
                    None => {
                        return Err(safety_stop(
                            "round_timeout",
                            format!("等待本轮烹饪结算超时（已完成 {rounds} 轮），自动做菜已安全停机。"),
                        ));
                    }
                }
            };

            let now = ctx.now();
            let view = FrameView::new(&frame)
                .map_err(|e| RuntimeError::Internal(format!("invalid frame view: {e}")))?;

            // Priority 1: High-quality confirmation modal (allow_structural_fallback = true).
            if let Some(hq) = vision.detect_high_quality_warning(&view, true) {
                insufficient_streak = 0;
                gray_disabled_streak = 0;
                gray_disabled_since = None;
                missing_btn_streak = 0;

                // R10: Any structural-only HQ modal (under ANY quality tier) or any HQ modal under
                // White/Blue ALWAYS cancels and returns the unified safety stop code.
                if !hq.template_confirmed() || !allow_hq_modal {
                    return Err(cancel_hq_and_safety_stop(
                        ctx,
                        &vision,
                        &mut last_seq,
                        &hq,
                        &frame,
                        "点击后阶段",
                        rounds,
                    ));
                }

                if now < next_hq_confirm_at {
                    ctx.sleep_interruptible(POST_CLICK_POLL_INTERVAL)?;
                    continue;
                }

                if hq_confirm_attempts < HQ_CONFIRM_MAX_ATTEMPTS {
                    let permit_expires = ctx.now() + DEFAULT_INTENT_TTL + Duration::from_millis(50);
                    hq_guard.grant_confirm_permit(frame.seq, permit_expires);
                    let confirm_res = ctx.click_left(hq.confirm_point, &frame);
                    hq_guard.revoke_confirm_permit();
                    match confirm_res {
                        Ok(()) => {
                            hq_confirm_attempts += 1;
                            total_hq_confirmed = total_hq_confirmed.saturating_add(1);
                            publish_cooking_telemetry(
                                ctx,
                                run_started,
                                "fire",
                                "确认高品质食材",
                                rounds,
                                cfg.max_rounds,
                                total_hq_confirmed,
                            );
                            tracing::info!(
                                "检测到双模板确认的高品质食材弹窗，当前品质档位 {:?} 允许使用，已点击确认（{hq_confirm_attempts}/{HQ_CONFIRM_MAX_ATTEMPTS}）。",
                                cfg.max_quality
                            );
                            ctx.sleep_interruptible(HQ_CONFIRM_POST_SETTLE)?;
                            let now_done = ctx.now();
                            click_started = now_done;
                            next_backpack_check = now_done;
                            round_deadline = round_deadline.max(now_done + round_budget);
                            hard_round_deadline =
                                hard_round_deadline.max(round_deadline + HARD_TIMEOUT_EXTRA);
                            next_hq_confirm_at = now_done + HQ_CONFIRM_RETRY;
                            continue;
                        }
                        Err(RuntimeError::EmitBlocked(EmitBlockReason::HighQualityModal {
                            ..
                        })) => {
                            // Newer frame arrived before click reached HAL; brief interruptible
                            // backoff before re-evaluating latest frame (bounded by top-of-loop deadlines).
                            use_latest_once = true;
                            ctx.sleep_interruptible(HQ_RACE_RETRY_BACKOFF)?;
                            continue;
                        }
                        Err(err) => return Err(err),
                    }
                }

                tracing::warn!(
                    "点击高品质弹窗确认 {HQ_CONFIRM_MAX_ATTEMPTS} 次后仍未进入烹饪（已完成 {rounds} 轮），点击「取消」并停机。"
                );
                dismiss_hq_warning(ctx, &vision, &mut last_seq, hq.cancel_point, &frame)?;
                return Err(safety_stop(
                    "hq_confirm_no_response",
                    format!("点击高品质弹窗「开始烹饪」{HQ_CONFIRM_MAX_ATTEMPTS} 次后仍未进入烹饪（已完成 {rounds} 轮），已点击「取消」并安全停机。"),
                ));
            }

            let btn = vision.detect_cook_button(&view);

            // Priority 2: Backpack-full toast in BACKPACK_TOAST_ROI (regular throttled check here;
            // R3 additionally enforces a mandatory check on the current frame before every `[Esc]`).
            let returned = btn.is_some() && left_main_screen;
            let check_due = now >= next_backpack_check
                && now.saturating_duration_since(click_started) <= BACKPACK_WATCH_WINDOW;
            let mut checked_bag_this_frame = false;
            if returned || check_due {
                checked_bag_this_frame = true;
                next_backpack_check = now + BACKPACK_POLL_INTERVAL;
                if let Some(bag_hit) = vision.detect_backpack_full(&view) {
                    tracing::warn!(
                        "检测到背包已满提示（score={:.3}, std={:.1}，已完成 {rounds} 轮，本轮未计入），立即安全停机。",
                        bag_hit.score,
                        bag_hit.contrast_std
                    );
                    return Err(safety_stop(
                        "backpack_full",
                        format!("检测到背包已满，请先清理背包（已完成 {rounds} 轮，本轮未计入），自动做菜已安全停机。"),
                    ));
                }
            }

            // Returned to cooking menu after confirmed departure -> round complete.
            if returned {
                rounds += 1;
                publish_cooking_telemetry(
                    ctx,
                    run_started,
                    "menu",
                    "完成本轮烹饪",
                    rounds,
                    cfg.max_rounds,
                    total_hq_confirmed,
                );
                // Stage 2 rapid clicks can dismiss the Stage 3 reward banner before a readable
                // frame arrives (aligned with MaaPetit cooking.py:660). Reset the abnormal-return
                // counter whenever this round observed either Stage 3 reward OR genuine cutscene
                // skip/Stage 2 activity; only trigger `consecutive_no_reward` when consecutive
                // rounds leave and return with neither cutscene nor reward evidence.
                if saw_reward_this_round || saw_cutscene_stage {
                    consecutive_no_reward_rounds = 0;
                } else {
                    consecutive_no_reward_rounds += 1;
                    if !vision.has_bag_full_template()
                        && consecutive_no_reward_rounds >= CONSECUTIVE_NO_REWARD_LIMIT
                    {
                        return Err(safety_stop(
                            "consecutive_no_reward",
                            format!(
                                "未加载 cook_bag_full.png 且连续 {consecutive_no_reward_rounds} 轮既未观察到烹饪过场也未观察到 Stage 3 奖励界面（疑似异常瞬回或背包已满，已完成 {rounds} 轮），自动做菜已安全停机。"
                            ),
                        ));
                    }
                }
                tracing::info!(
                    "已完成第 {rounds} 轮烹饪（saw_reward={saw_reward_this_round}, saw_cutscene={saw_cutscene_stage}）。"
                );
                let settle =
                    pacer.duration_with_jitter(POST_RETURN_SETTLE, POST_RETURN_SETTLE_JITTER_MS);
                ctx.sleep_interruptible(settle)?;
                break;
            }

            let mut step_sleep = POST_CLICK_POLL_INTERVAL;
            let mut deadline_now = now;

            if btn.is_none() {
                // Cutscene & reward progression.
                insufficient_streak = 0;
                gray_disabled_streak = 0;
                gray_disabled_since = None;
                missing_btn_streak += 1;

                let now_sec = now.saturating_duration_since(run_started).as_secs_f64();
                let decision = skip_ctrl.step_with_options(
                    &vision,
                    &view,
                    now_sec,
                    CookingSkipOptions {
                        tab_visible: false,
                        foreground: true,
                        dialogue_active: false,
                        allow_standalone_reward: true,
                        check_menu_guards: false,
                    },
                );
                let has_cutscene_or_reward_evidence = matches!(
                    decision.kind,
                    SkipDecisionKind::Skip
                        | SkipDecisionKind::Stage2
                        | SkipDecisionKind::Reward
                        | SkipDecisionKind::RewardFade
                        | SkipDecisionKind::RewardClosing
                );
                // R8: Confirm departure only on explicit cutscene/reward evidence OR >= 2
                // consecutive button-absent frames so a 1-frame redraw flicker never counts a round.
                if has_cutscene_or_reward_evidence
                    || missing_btn_streak >= LEFT_MAIN_SCREEN_CONFIRM_FRAMES
                {
                    if !left_main_screen {
                        left_main_screen = true;
                        ctx.set_phase_label("cooking_cutscene");
                        last_phase = "cutscene";
                        publish_cooking_telemetry(
                            ctx,
                            run_started,
                            "cutscene",
                            "跳过过场/结算",
                            rounds,
                            cfg.max_rounds,
                            total_hq_confirmed,
                        );
                    }
                }
                if matches!(
                    decision.kind,
                    SkipDecisionKind::Skip | SkipDecisionKind::Stage2
                ) {
                    saw_cutscene_stage = true;
                }
                if matches!(
                    decision.kind,
                    SkipDecisionKind::Reward
                        | SkipDecisionKind::RewardFade
                        | SkipDecisionKind::RewardClosing
                ) {
                    saw_reward_this_round = true;
                }

                if decision.action == SkipAction::Esc {
                    if now >= next_esc_at {
                        // R3: Never emit `[Esc]` skip without checking `BACKPACK_TOAST_ROI` on
                        // this exact frame, closing the 250 ms polling throttle race window.
                        if decision.kind == SkipDecisionKind::Skip && !checked_bag_this_frame {
                            if let Some(bag_hit) = vision.detect_backpack_full(&view) {
                                tracing::warn!(
                                    "发送 [Esc] 前强制复检命中背包已满提示（score={:.3}, std={:.1}，已完成 {rounds} 轮，本轮未计入），立即安全停机。",
                                    bag_hit.score,
                                    bag_hit.contrast_std
                                );
                                return Err(safety_stop(
                                    "backpack_full",
                                    format!("检测到背包已满，请先清理背包（已完成 {rounds} 轮，本轮未计入），自动做菜已安全停机。"),
                                ));
                            }
                        }

                        let act_res = if decision.kind == SkipDecisionKind::Skip {
                            ctx.key_tap(LogicalKey::Cancel, pacer.esc_hold_ms(), &frame)
                        } else {
                            ctx.click_left(pacer.continue_click_point(), &frame)
                        };
                        match act_res {
                            Ok(()) => {
                                let now_done = ctx.now();
                                let now_done_sec = now_done
                                    .saturating_duration_since(run_started)
                                    .as_secs_f64();
                                skip_ctrl.on_acted(&decision, now_done_sec);
                                next_esc_at = now_done + pacer.cooldown_for_decision(&decision);
                                if decision.kind != SkipDecisionKind::Stage2 {
                                    round_deadline = hard_round_deadline.min(
                                        round_deadline.max(now_done + Duration::from_secs(10)),
                                    );
                                }
                                deadline_now = now_done;
                            }
                            Err(RuntimeError::EmitBlocked(
                                EmitBlockReason::HighQualityModal { .. },
                            )) => {
                                use_latest_once = true;
                                ctx.sleep_interruptible(HQ_RACE_RETRY_BACKOFF)?;
                                continue;
                            }
                            Err(err) => return Err(err),
                        }
                    }
                    step_sleep = if skip_ctrl.phase() == SkipPhase::Stage2 {
                        POST_CLICK_POLL_INTERVAL.min(STAGE2_POLL_INTERVAL)
                    } else {
                        POST_CLICK_POLL_INTERVAL
                    };
                } else if matches!(
                    decision.kind,
                    SkipDecisionKind::RewardFade | SkipDecisionKind::RewardClosing
                ) {
                    step_sleep = if decision.kind == SkipDecisionKind::RewardFade {
                        POST_CLICK_POLL_INTERVAL.min(STAGE2_POLL_INTERVAL)
                    } else {
                        POST_CLICK_POLL_INTERVAL
                    };
                }
            } else if let Some(cur_btn) = btn {
                // Still on the main screen without leaving (`!left_main_screen`).
                missing_btn_streak = 0;

                if !cur_btn.enabled {
                    if cur_btn.dimmed() {
                        // Dimmed yellow button during modal scrim or transition fade:
                        // never misclassify as ingredients exhausted.
                        insufficient_streak = 0;
                        gray_disabled_streak = 0;
                        gray_disabled_since = None;
                    } else if cur_btn.kind == CookButtonKind::Insufficient {
                        // R9: Track `Insufficient` strictly independently from desaturated `Start`.
                        gray_disabled_streak = 0;
                        gray_disabled_since = None;
                        insufficient_streak += 1;
                        if insufficient_streak >= POST_CLICK_INSUFFICIENT_CONFIRM_FRAMES {
                            tracing::info!(
                                "「开始烹饪」按钮连续 {insufficient_streak} 帧显示食材不足（已完成 {rounds} 轮），自动做菜正常结束。"
                            );
                            last_phase = "menu";
                            exit_detail = Some("材料已耗尽");
                            return Ok(());
                        }
                    } else {
                        insufficient_streak = 0;
                        gray_disabled_streak += 1;
                        let since = *gray_disabled_since.get_or_insert(now);
                        if gray_disabled_streak >= POST_CLICK_DISABLED_CONFIRM_FRAMES
                            && now.saturating_duration_since(since)
                                >= POST_CLICK_DISABLED_CONFIRM_DURATION
                        {
                            tracing::info!(
                                "「开始烹饪」按钮变为灰态不可用（{:?}，已完成 {rounds} 轮），材料已耗尽，自动做菜正常结束。",
                                cur_btn.kind
                            );
                            last_phase = "menu";
                            exit_detail = Some("材料已耗尽");
                            return Ok(());
                        }
                    }
                } else {
                    insufficient_streak = 0;
                    gray_disabled_streak = 0;
                    gray_disabled_since = None;
                    if now.saturating_duration_since(click_started) >= POST_CLICK_RETRY_AFTER {
                        if click_retries < 1 {
                            // Sunna #2 & R5: retry MUST run the exact same dual-frame 140 ms slot
                            // check reusing `round_expected_rows` from the initial fire, without
                            // repeating batch maximization.
                            match verify_slots_dual_frame(
                                ctx,
                                &vision,
                                cfg,
                                &mut pacer,
                                &mut last_seq,
                                &mut round_expected_rows,
                                frame,
                                cur_btn,
                                rounds,
                                false,
                            )? {
                                DualCheckOutcome::Ready {
                                    frame: retry_frame,
                                    button: retry_btn,
                                } => {
                                    click_retries += 1;
                                    let retry_pt = pacer.start_click_point(&retry_btn);
                                    match ctx.click_left(retry_pt, &retry_frame) {
                                        Ok(()) => {
                                            park_cursor_after_start_click(ctx, &retry_frame)?;
                                            let now_done = ctx.now();
                                            click_started = now_done;
                                            next_backpack_check = now_done;
                                            continue;
                                        }
                                        Err(RuntimeError::EmitBlocked(
                                            EmitBlockReason::HighQualityModal { .. },
                                        )) => {
                                            use_latest_once = true;
                                            ctx.sleep_interruptible(HQ_RACE_RETRY_BACKOFF)?;
                                            continue;
                                        }
                                        Err(err) => return Err(err),
                                    }
                                }
                                DualCheckOutcome::IngredientsExhausted => {
                                    last_phase = "menu";
                                    exit_detail = Some("材料已耗尽");
                                    return Ok(());
                                }
                            }
                        }

                        return Err(safety_stop(
                            "cook_start_no_response",
                            format!("点击「开始烹饪」后未进入烹饪（已完成 {rounds} 轮），自动做菜已安全停机。"),
                        ));
                    }
                }
            }

            if deadline_now >= round_deadline {
                return Err(safety_stop(
                    "round_timeout",
                    format!("等待本轮烹饪结算超时（已完成 {rounds} 轮），自动做菜已安全停机。"),
                ));
            }
            if !left_main_screen
                && now.saturating_duration_since(click_started) >= POST_CLICK_MODAL_WAIT
            {
                return Err(safety_stop(
                    "cook_start_no_response",
                    format!("等待进入烹饪超时（已完成 {rounds} 轮），自动做菜已安全停机。"),
                ));
            }

            ctx.sleep_interruptible(step_sleep)?;
        }
    }

    Err(RuntimeError::Stopped(ctx.stop_reason()))
    })();

    let final_detail = match (&run_res, exit_detail) {
        (Ok(()), Some(detail)) => detail,
        (Ok(()), None) => "烹饪完成",
        (Err(_), _) => "任务结束",
    };
    let final_phase = if run_res.is_ok() { "menu" } else { last_phase };
    publish_cooking_telemetry(
        ctx,
        run_started,
        final_phase,
        final_detail,
        rounds,
        cfg.max_rounds,
        total_hq_confirmed,
    );
    run_res
}

//! Direct `flick_cast` aiming servo with injectable [`ReticleClassifier`], online adaptive
//! calibration, and safe out-of-range `Red` / timeout cancellation.
//!
//! ## Hard 3D Pointer-Lock Invariant
//! The entire aiming charge runs inside [`TaskContext::with_mouse_left_held`] and steers strictly
//! via [`TaskContext::move_rel`] (ZERO `MoveAbs`, ZERO `click_left`, ZERO `drag_left`). Exiting
//! the RAII guard naturally releases the left mouse button to cast (when `Solid` is within
//! tolerance) or cancel safely (on `Red` land or after shoreward pull).

use crate::game::RefPoint;
use crate::runtime::{RuntimeError, TaskContext, MAX_MOVE_REL_DX, MAX_MOVE_REL_DY};
use crate::tasks::fishing::ai::{run_reticle_cls, ReticleClass, ReticleClassification};
use crate::tasks::fishing::calibration::AdaptiveFlickTracker;
use crate::tasks::fishing::guard::FishingStopGuard;
use crate::tasks::fishing::rod::{current_or_fresh_frame, is_idle_hud, retract_cast_and_wait};
use crate::tasks::fishing::vision::{FishingVision, StaminaVision};
use crate::vision::cv::{BgrImage, FrameView};
use crate::vision::onnx_pool::LoadedModel;
use crate::vision::VisionError;
use serde::{Deserialize, Serialize};
use std::time::Duration;

/// Injectable 4-class reticle classifier (`None / Miss / Solid / Red`) around `(cx, cy)` in 720p.
///
/// Production code wraps `LoadedModel` (`reticle_cls.onnx`) via [`OnnxReticleClassifier`];
/// offline tests and responsive state-machine mocks inject deterministic implementations without
/// requiring `.onnx` model weights.
pub trait ReticleClassifier {
    fn classify(
        &mut self,
        bgr_720: &BgrImage,
        cx: i32,
        cy: i32,
    ) -> Result<ReticleClassification, VisionError>;
}

/// Production [`ReticleClassifier`] backed by `LoadedModel` (`reticle_cls.onnx`) via
/// [`crate::tasks::fishing::ai::run_reticle_cls`].
pub struct OnnxReticleClassifier<'a> {
    model: &'a mut LoadedModel,
}

impl<'a> OnnxReticleClassifier<'a> {
    pub fn new(model: &'a mut LoadedModel) -> Self {
        Self { model }
    }
}

impl ReticleClassifier for OnnxReticleClassifier<'_> {
    fn classify(
        &mut self,
        bgr_720: &BgrImage,
        cx: i32,
        cy: i32,
    ) -> Result<ReticleClassification, VisionError> {
        run_reticle_cls(self.model, bgr_720, cx, cy)
    }
}

impl<F> ReticleClassifier for F
where
    F: FnMut(&BgrImage, i32, i32) -> Result<ReticleClassification, VisionError>,
{
    fn classify(
        &mut self,
        bgr_720: &BgrImage,
        cx: i32,
        cy: i32,
    ) -> Result<ReticleClassification, VisionError> {
        self(bgr_720, cx, cy)
    }
}

/// Configuration for [`flick_cast`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FlickCastConfig {
    /// Target landing coordinates in canonical `1280×720` space.
    pub target: RefPoint,
    /// Acceptable Euclidean radius (in 720p pixels) around `target` to release cast on `Solid`.
    pub tolerance_px: f64,
    /// Maximum relative aiming servo steps before cancelling.
    pub max_steps: usize,
    /// Overall aiming timeout in milliseconds before cancelling.
    pub timeout_ms: u64,
    /// Initial wait after pressing left mouse for the cast reticle to appear.
    pub initial_appear_wait_ms: u64,
    /// Settle delay after each relative steering step.
    pub step_settle_ms: u64,
    /// Maximum per-step horizontal relative mickey delta (clamped to `MAX_MOVE_REL_DX`).
    pub max_dx_per_step: i32,
    /// Maximum per-step vertical relative mickey delta (clamped to `MAX_MOVE_REL_DY`).
    pub max_dy_per_step: i32,
    /// Consecutive `Red` (land / out-of-range) frames required to cancel immediately.
    pub red_cancel_streak: usize,
    /// Consecutive missing-reticle (`None`) frames required to cancel.
    pub missing_cancel_streak: usize,
    /// Number of downward/shoreward pull steps when cancelling from water/timeout.
    pub cancel_pull_steps: usize,
    /// Relative vertical pull delta per cancel-pull step (`dy > 0` pulls toward player).
    pub cancel_pull_dy: i32,
    /// Post-release settle wait after a cancelled release.
    pub cancel_settle_ms: u64,
    /// Minimum classifier confidence for `ReticleClass::Solid`.
    pub min_solid_confidence: f32,
    /// Timeout waiting for each fresh post-move frame.
    pub frame_timeout_ms: u64,
    /// Optional initial `1280×720` search hint for frame 0 (accelerates reticle discovery when
    /// caller knows the approximate starting position; `None` performs a full-frame search).
    pub initial_hint: Option<RefPoint>,
    /// Retract timeout if a non-red cancelled release accidentally cast into water.
    pub retract_timeout_ms: u64,
}

impl Default for FlickCastConfig {
    fn default() -> Self {
        Self {
            target: RefPoint::new(640, 320),
            tolerance_px: 28.0,
            max_steps: 12,
            timeout_ms: 3500,
            initial_appear_wait_ms: 160,
            step_settle_ms: 70,
            max_dx_per_step: 460,
            max_dy_per_step: 260,
            red_cancel_streak: 2,
            missing_cancel_streak: 4,
            cancel_pull_steps: 4,
            cancel_pull_dy: 240,
            cancel_settle_ms: 150,
            min_solid_confidence: 0.45,
            frame_timeout_ms: 600,
            initial_hint: None,
            retract_timeout_ms: 2200,
        }
    }
}

/// Reason a [`flick_cast`] attempt was safely cancelled instead of releasing onto water.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FlickCancelReason {
    /// Reticle hit dry land or out-of-range (`ReticleClass::Red`).
    OutOfRangeRed,
    /// Overall aiming timeout expired before locking onto target water.
    Timeout,
    /// Maximum relative steering steps exhausted without `Solid` lock.
    StepLimitReached,
    /// Reticle disappeared or remained `None` for too many consecutive frames.
    ReticleLost,
    /// Reticle reached target coordinates but remained `Miss` (non-fish / edge).
    OnTargetMiss,
}

/// Outcome of a single [`flick_cast`] attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum FlickCastOutcome {
    /// Reticle locked `Solid` within target tolerance and left mouse released to cast.
    CastReleased {
        drop_xy: RefPoint,
        steps: usize,
        calibration_saved: bool,
    },
    /// Attempt safely cancelled with zero residual held buttons and discarded working calibration.
    Cancelled {
        reason: FlickCancelReason,
        on_red: bool,
        steps: usize,
    },
}

enum InternalAimExit {
    CastReleased {
        drop_xy: RefPoint,
        steps: usize,
    },
    Cancelled {
        reason: FlickCancelReason,
        on_red: bool,
        steps: usize,
        last_seq: u64,
    },
}

/// Execute a direct 3D `flick_cast` aiming servo toward `cfg.target`.
///
/// - Holds left mouse exclusively via RAII [`TaskContext::with_mouse_left_held`] (ZERO `MoveAbs`).
/// - Each step captures a strictly newer frame, checks stamina safety via [`FishingStopGuard`],
///   locates the reticle via [`FishingVision::detect_cast_reticle_template_with_hint`], classifies
///   it via `classifier` (`None / Miss / Solid / Red`), feeds observed displacement into
///   [`AdaptiveFlickTracker`], and steers via [`TaskContext::move_rel`].
/// - On `Solid` within `cfg.tolerance_px`: exits the RAII guard to release LMB naturally and
///   commits calibration according to `CalibrationStoreMode` (`ReadOnly` / `MemoryOnly` write 0 bytes).
/// - On consecutive `Red`, timeout, step limit, or lost reticle: cancels safely (releasing directly
///   when already on `Red`, or pulling shoreward onto `Red` first, plus retracting if an accidental
///   water cast occurred) and discards unverified working calibration updates.
pub fn flick_cast(
    ctx: &TaskContext,
    vision: &FishingVision,
    stamina: &StaminaVision,
    guard: &mut FishingStopGuard,
    classifier: &mut dyn ReticleClassifier,
    tracker: &mut AdaptiveFlickTracker,
    cfg: &FlickCastConfig,
) -> Result<FlickCastOutcome, RuntimeError> {
    if ctx.is_stopped() {
        return Err(RuntimeError::Stopped(ctx.stop_reason()));
    }
    let frame_timeout = Duration::from_millis(cfg.frame_timeout_ms.max(50));
    let start_frame = current_or_fresh_frame(ctx, frame_timeout)?;
    let start_view = FrameView::new(&start_frame)
        .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;
    guard.check_stamina(ctx, stamina, &start_frame, &start_view)?;

    let max_dx = cfg.max_dx_per_step.abs().clamp(1, MAX_MOVE_REL_DX);
    let max_dy = cfg.max_dy_per_step.abs().clamp(1, MAX_MOVE_REL_DY);
    let red_limit = cfg.red_cancel_streak.max(1);
    let missing_limit = cfg.missing_cancel_streak.max(1);

    tracker.begin_attempt();

    let aim_res: Result<InternalAimExit, RuntimeError> =
        ctx.with_mouse_left_held(&start_frame, || {
            if cfg.initial_appear_wait_ms > 0 {
                ctx.sleep_interruptible(Duration::from_millis(cfg.initial_appear_wait_ms))?;
            }

            let deadline = ctx.now() + Duration::from_millis(cfg.timeout_ms.max(1));
            let mut last_seq = start_frame.seq;
            let mut last_frame = start_frame.clone();
            let mut hint: Option<RefPoint> = cfg.initial_hint;
            let mut prev_center: Option<RefPoint> = None;
            let mut last_sent: Option<(i32, i32)> = None;
            let mut steps = 0usize;
            let mut red_streak = 0usize;
            let mut missing_streak = 0usize;
            let mut on_target_miss_streak = 0usize;
            let mut already_on_red = false;

            let max_polls = cfg.max_steps.saturating_mul(4).saturating_add(16);
            let mut polls = 0usize;

            let reason: FlickCancelReason = loop {
                if ctx.is_stopped() {
                    return Err(RuntimeError::Stopped(ctx.stop_reason()));
                }
                if ctx.now() >= deadline {
                    break FlickCancelReason::Timeout;
                }
                if polls >= max_polls {
                    break FlickCancelReason::StepLimitReached;
                }
                polls += 1;

                let frame = ctx.wait_frame_after_seq(last_seq, frame_timeout)?;
                last_seq = frame.seq;
                last_frame = frame.clone();
                let view = FrameView::new(&frame)
                    .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;
                guard.check_stamina(ctx, stamina, &frame, &view)?;

                let tpl_hit = vision.detect_cast_reticle_template_with_hint(&view, hint);
                let probe_pt = tpl_hit
                    .map(|h| h.center)
                    .or(hint)
                    .unwrap_or(cfg.target);
                let cls = classifier
                    .classify(view.frame_720(), probe_pt.x as i32, probe_pt.y as i32)
                    .map_err(|e| RuntimeError::Other(format!("reticle_cls failed: {e}")))?;

                match cls.label {
                    ReticleClass::Red => {
                        red_streak += 1;
                        missing_streak = 0;
                        on_target_miss_streak = 0;
                        if let Some(hit) = tpl_hit {
                            hint = Some(hit.center);
                        }
                        if red_streak >= red_limit {
                            already_on_red = true;
                            break FlickCancelReason::OutOfRangeRed;
                        }
                        if cfg.step_settle_ms > 0 {
                            ctx.sleep_interruptible(Duration::from_millis(cfg.step_settle_ms))?;
                        }
                    }
                    ReticleClass::Solid | ReticleClass::Miss => {
                        red_streak = 0;
                        let Some(hit) = tpl_hit else {
                            missing_streak += 1;
                            if missing_streak >= missing_limit {
                                break FlickCancelReason::ReticleLost;
                            }
                            if cfg.step_settle_ms > 0 {
                                ctx.sleep_interruptible(Duration::from_millis(cfg.step_settle_ms))?;
                            }
                            continue;
                        };

                        missing_streak = 0;
                        let center = hit.center;
                        if let (Some(prev), Some((sdx, sdy))) = (prev_center, last_sent) {
                            let travel_x = f64::from(center.x) - f64::from(prev.x);
                            let travel_y = f64::from(center.y) - f64::from(prev.y);
                            let _ = tracker.observe_move(sdx, sdy, travel_x, travel_y);
                        }

                        let err_x = f64::from(cfg.target.x) - f64::from(center.x);
                        let err_y = f64::from(cfg.target.y) - f64::from(center.y);
                        let dist = err_x.hypot(err_y);
                        let solid_ok =
                            cls.label == ReticleClass::Solid && cls.confidence >= cfg.min_solid_confidence;

                        if solid_ok && dist <= cfg.tolerance_px {
                            return Ok(InternalAimExit::CastReleased {
                                drop_xy: center,
                                steps,
                            });
                        }

                        if steps >= cfg.max_steps {
                            break FlickCancelReason::StepLimitReached;
                        }

                        let (dx, dy) = tracker.plan_move(err_x, err_y, max_dx, max_dy);
                        if dx == 0 && dy == 0 {
                            if solid_ok {
                                return Ok(InternalAimExit::CastReleased {
                                    drop_xy: center,
                                    steps,
                                });
                            }
                            on_target_miss_streak += 1;
                            if on_target_miss_streak >= 2 {
                                break FlickCancelReason::OnTargetMiss;
                            }
                            if cfg.step_settle_ms > 0 {
                                ctx.sleep_interruptible(Duration::from_millis(cfg.step_settle_ms))?;
                            }
                            continue;
                        }

                        on_target_miss_streak = 0;
                        ctx.move_rel(dx, dy, &frame)?;
                        prev_center = Some(center);
                        last_sent = Some((dx, dy));
                        hint = Some(center);
                        steps += 1;
                        if cfg.step_settle_ms > 0 {
                            ctx.sleep_interruptible(Duration::from_millis(cfg.step_settle_ms))?;
                        }
                    }
                    ReticleClass::None => {
                        red_streak = 0;
                        on_target_miss_streak = 0;
                        missing_streak += 1;
                        if missing_streak >= missing_limit {
                            break FlickCancelReason::ReticleLost;
                        }
                        if cfg.step_settle_ms > 0 {
                            ctx.sleep_interruptible(Duration::from_millis(cfg.step_settle_ms))?;
                        }
                    }
                }
            };

            let mut on_red = already_on_red;

            // If cancelling while still over water (not yet `Red`), pull reticle back toward
            // player/dry land via `move_rel` before releasing LMB so we don't waste an empty cast.
            if !on_red && cfg.cancel_pull_steps > 0 {
                let pull_dy = cfg.cancel_pull_dy.clamp(1, MAX_MOVE_REL_DY);
                for _ in 0..cfg.cancel_pull_steps {
                    if ctx.is_stopped() {
                        return Err(RuntimeError::Stopped(ctx.stop_reason()));
                    }
                    ctx.move_rel(0, pull_dy, &last_frame)?;
                    if cfg.step_settle_ms > 0 {
                        ctx.sleep_interruptible(Duration::from_millis(cfg.step_settle_ms))?;
                    }
                    let chk = ctx.wait_frame_after_seq(last_seq, frame_timeout)?;
                    last_seq = chk.seq;
                    last_frame = chk.clone();
                    let chk_view = FrameView::new(&chk)
                        .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;
                    let probe = vision
                        .detect_cast_reticle_template_with_hint(&chk_view, hint)
                        .map(|h| h.center)
                        .or(hint)
                        .unwrap_or(cfg.target);
                    if let Ok(cls) =
                        classifier.classify(chk_view.frame_720(), probe.x as i32, probe.y as i32)
                    {
                        if cls.label == ReticleClass::Red {
                            on_red = true;
                            break;
                        }
                    }
                }
            }

            Ok(InternalAimExit::Cancelled {
                reason,
                on_red,
                steps,
                last_seq,
            })
        });

    match aim_res {
        Ok(InternalAimExit::CastReleased { drop_xy, steps }) => {
            let calibration_saved = tracker.commit()?;
            guard.note_cast();
            Ok(FlickCastOutcome::CastReleased {
                drop_xy,
                steps,
                calibration_saved,
            })
        }
        Ok(InternalAimExit::Cancelled {
            reason,
            on_red,
            steps,
            last_seq,
        }) => {
            tracker.discard_attempt();
            guard.note_cancelled();

            if cfg.cancel_settle_ms > 0 {
                ctx.sleep_interruptible(Duration::from_millis(cfg.cancel_settle_ms))?;
            }
            if !on_red {
                // Verify idle HUD returned; if an accidental cast landed in water, retract safely.
                if let Ok(chk) = ctx.wait_frame_after_seq(last_seq, frame_timeout) {
                    if let Ok(chk_view) = FrameView::new(&chk) {
                        if !is_idle_hud(vision, &chk_view) {
                            let _ = retract_cast_and_wait(
                                ctx,
                                vision,
                                Duration::from_millis(cfg.retract_timeout_ms),
                                2,
                            )?;
                        }
                    }
                }
            }

            Ok(FlickCastOutcome::Cancelled {
                reason,
                on_red,
                steps,
            })
        }
        Err(err) => {
            tracker.discard_attempt();
            Err(err)
        }
    }
}

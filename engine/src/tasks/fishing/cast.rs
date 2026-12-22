//! Direct `flick_cast` aiming servo with injectable [`ReticleClassifier`], online adaptive
//! calibration, and safe out-of-range `Red` / timeout cancellation.
//!
//! ## Hard 3D Pointer-Lock Invariant
//! The entire aiming charge runs inside [`TaskContext::with_mouse_left_held`] and steers strictly
//! via [`TaskContext::move_rel`] (ZERO `MoveAbs`, ZERO `click_left`, ZERO `drag_left`). Exiting
//! the RAII guard naturally releases the left mouse button to cast (when `Solid` is within
//! tolerance) or cancel safely (on `Red` land or after shoreward pull).

use crate::game::RefPoint;
use crate::platform::PlatformError;
use crate::runtime::{RuntimeError, TaskContext, MAX_MOVE_REL_DX, MAX_MOVE_REL_DY};
use crate::tasks::fishing::ai::{run_reticle_cls, ReticleClass, ReticleClassification};
use crate::tasks::fishing::calibration::AdaptiveFlickTracker;
use crate::tasks::fishing::guard::{resolve_stamina_emit_block, FishingStopGuard};
use crate::tasks::fishing::rod::{
    current_or_fresh_frame, is_settled_idle_hud, retract_cast_and_wait_with_guard,
    sleep_and_capture_settled_after, DEFAULT_FISHING_FRAME_TIMEOUT_MS,
};
use crate::tasks::fishing::vision::{FishingVision, StaminaVision};
use crate::vision::cv::{BgrImage, FrameView};
use crate::vision::onnx_pool::LoadedModel;
use crate::vision::VisionError;
use serde::{Deserialize, Serialize};
use std::time::Duration;

/// Minimum classifier confidence to accept a red-ring candidate from
/// `detect_red_cast_reticle_candidates`.
pub(crate) const RED_RETICLE_MIN_CONFIDENCE: f32 = 0.70;
/// Minimum observed reticle movement (720p px) after a red-push step to avoid counting as stalled.
pub(crate) const RED_STALL_MIN_MOVE_PX: f64 = 4.0;
/// Minimum distance reduction toward target (720p px) after a red-push step to avoid stall streak.
pub(crate) const RED_STALL_MIN_PROGRESS_PX: f64 = 2.0;

pub(crate) struct ReticleProbeResult {
    pub cls: ReticleClassification,
    /// Detected reticle center (either from white bobber template or confirmed hollow red ring).
    pub detected_center: Option<RefPoint>,
    /// True when `detected_center` came from `detect_cast_reticle_template_with_hint`.
    pub from_white_template: bool,
}

/// Probe the cast reticle on `view`: first try the white bobber template detector; if absent,
/// scan hollow red land-reticle candidates (falling back to a full-frame scan if local `hint`
/// geometric candidates are all rejected by `reticle_cls`) and verify with `reticle_cls`
/// (`Red`, conf >= 0.70); finally fall back to classifying `hint.unwrap_or(fallback_target)`.
pub(crate) fn probe_cast_reticle(
    vision: &FishingVision,
    view: &FrameView<'_>,
    hint: Option<RefPoint>,
    fallback_target: RefPoint,
    classifier: &mut dyn ReticleClassifier,
) -> Result<ReticleProbeResult, RuntimeError> {
    if let Some(hit) = vision.detect_cast_reticle_template_with_hint(view, hint) {
        let cls = classifier
            .classify(view.frame_720(), hit.center.x as i32, hit.center.y as i32)
            .map_err(|e| RuntimeError::Other(format!("reticle_cls failed: {e}")))?;
        return Ok(ReticleProbeResult {
            cls,
            detected_center: Some(hit.center),
            from_white_template: true,
        });
    }

    let initial_cands = vision.detect_red_cast_reticle_candidates(view, hint);
    let mut tested_cands: Vec<RefPoint> = Vec::new();
    for cand in initial_cands.iter().copied().take(4) {
        tested_cands.push(cand);
        let cls = classifier
            .classify(view.frame_720(), cand.x as i32, cand.y as i32)
            .map_err(|e| RuntimeError::Other(format!("reticle_cls failed: {e}")))?;
        if cls.label == ReticleClass::Red && cls.confidence >= RED_RETICLE_MIN_CONFIDENCE {
            return Ok(ReticleProbeResult {
                cls,
                detected_center: Some(cand),
                from_white_template: false,
            });
        }
    }

    // R3: If `hint` returned non-empty local geometric candidates that were all rejected by
    // `reticle_cls` (e.g. red shore clutter near the old hint), `detect_red_cast_reticle_candidates`
    // returned early without scanning the full frame. Perform a full-frame fallback scan so a
    // real red reticle outside the local hint window is never masked by local clutter.
    if hint.is_some() && !initial_cands.is_empty() {
        let full_cands = vision.detect_red_cast_reticle_candidates(view, None);
        let mut full_tested = 0usize;
        for cand in full_cands {
            if tested_cands
                .iter()
                .any(|prev| prev.x.abs_diff(cand.x) <= 4 && prev.y.abs_diff(cand.y) <= 4)
            {
                continue;
            }
            let cls = classifier
                .classify(view.frame_720(), cand.x as i32, cand.y as i32)
                .map_err(|e| RuntimeError::Other(format!("reticle_cls failed: {e}")))?;
            if cls.label == ReticleClass::Red && cls.confidence >= RED_RETICLE_MIN_CONFIDENCE {
                return Ok(ReticleProbeResult {
                    cls,
                    detected_center: Some(cand),
                    from_white_template: false,
                });
            }
            full_tested += 1;
            if full_tested >= 4 {
                break;
            }
        }
    }

    let probe_pt = hint.unwrap_or(fallback_target);
    let cls = classifier
        .classify(view.frame_720(), probe_pt.x as i32, probe_pt.y as i32)
        .map_err(|e| RuntimeError::Other(format!("reticle_cls failed: {e}")))?;
    Ok(ReticleProbeResult {
        cls,
        detected_center: None,
        from_white_template: false,
    })
}

/// Evaluate whether a red-reticle push step made meaningful progress toward `target_xy`.
///
/// `prev_red_aligned` must already be expressed in the current frame's screen coordinates (with
/// any camera background shift `bg_shift` applied by callers that track camera translation).
/// Returns `true` when the reticle appears stuck/stalled at an edge or did not advance toward target.
pub(crate) fn red_push_stalled(
    prev_red_aligned: (f64, f64),
    cur_red: RefPoint,
    target_xy: (f64, f64),
) -> bool {
    let moved = (f64::from(cur_red.x) - prev_red_aligned.0)
        .hypot(f64::from(cur_red.y) - prev_red_aligned.1);
    let prev_dist = (target_xy.0 - prev_red_aligned.0)
        .hypot(target_xy.1 - prev_red_aligned.1);
    let cur_dist = (target_xy.0 - f64::from(cur_red.x))
        .hypot(target_xy.1 - f64::from(cur_red.y));
    let progress = prev_dist - cur_dist;
    moved < RED_STALL_MIN_MOVE_PX || progress < RED_STALL_MIN_PROGRESS_PX
}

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
    /// Post-release settle wait after cancelling directly on `Red` dry land.
    pub cancel_settle_ms: u64,
    /// Post-release settle window when cancelling without confirmed `Red` (allows an accidental
    /// water cast bobber to finish flying so retraction succeeds, aligned with ~1.05 s reference).
    pub water_cancel_settle_ms: u64,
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
            water_cancel_settle_ms: 1050,
            min_solid_confidence: 0.45,
            frame_timeout_ms: DEFAULT_FISHING_FRAME_TIMEOUT_MS,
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
    /// Attempt safely cancelled with verified idle/reset HUD, zero residual held buttons,
    /// and discarded working calibration.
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
    },
}

/// Execute a direct 3D `flick_cast` aiming servo toward `cfg.target`.
///
/// - Holds left mouse exclusively via RAII [`TaskContext::with_mouse_left_held`] (ZERO `MoveAbs`).
/// - Uses causal [`TaskContext::capture_fresh_after`] anchored to each action completion timestamp
///   so pre-move cached frames can never trigger false `Solid` casts, false `Red` cancels, or
///   corrupted calibration samples.
/// - Consumes each `(prev_center, last_sent)` displacement at most once (`Option::take`) so
///   stationary frames (`Miss -> Solid`) never double-count a single mouse move.
/// - Re-checks `ctx.is_stopped()` and `deadline` AFTER frame capture and classification before
///   accepting `CastReleased` or committing calibration.
/// - On cancellation, explicitly verifies idle HUD on causal post-release frames (allowing
///   `water_cancel_settle_ms` on non-`Red` water releases) and propagates any capture, view, stop,
///   or retraction failure instead of silently returning `Cancelled` with a line still in water.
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
    if let Some(pre) = guard.pre_emit_guard() {
        pre.check_latched_stamina(ctx, guard)?;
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
            let hold_at = ctx.now();
            let initial_settle = Duration::from_millis(cfg.initial_appear_wait_ms);
            let mut min_fresh_after = hold_at + initial_settle;
            if !initial_settle.is_zero() {
                ctx.sleep_interruptible(initial_settle)?;
            }

            let deadline = ctx.now() + Duration::from_millis(cfg.timeout_ms.max(1));
            let mut last_frame = start_frame.clone();
            let mut hint: Option<RefPoint> = cfg.initial_hint;
            let mut prev_center: Option<RefPoint> = None;
            let mut prev_red_center: Option<RefPoint> = None;
            let mut moved_since_red_center = false;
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
                let remain = deadline.saturating_duration_since(ctx.now());
                if remain.is_zero() {
                    break FlickCancelReason::Timeout;
                }
                if polls >= max_polls {
                    break FlickCancelReason::StepLimitReached;
                }
                polls += 1;

                let wait_budget = remain.min(frame_timeout);
                let frame = match ctx.capture_fresh_after(min_fresh_after, wait_budget) {
                    Ok(f) => f,
                    Err(RuntimeError::Stopped(r)) => return Err(RuntimeError::Stopped(r)),
                    Err(RuntimeError::Platform(PlatformError::FrozenFrame(_)))
                        if ctx.now() >= deadline =>
                    {
                        break FlickCancelReason::Timeout;
                    }
                    Err(err) => return Err(err),
                };
                min_fresh_after = frame.captured_at;
                last_frame = frame.clone();

                let view = FrameView::new(&frame)
                    .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;
                guard.check_stamina(ctx, stamina, &frame, &view)?;

                let probe = probe_cast_reticle(vision, &view, hint, cfg.target, classifier)?;
                let cls = probe.cls;

                // Re-check stop & deadline AFTER capture + vision + classification before
                // acting on the result or committing a cast release.
                if ctx.is_stopped() {
                    return Err(RuntimeError::Stopped(ctx.stop_reason()));
                }
                let trustworthy_red_for_release = cls.label == ReticleClass::Red
                    && cls.confidence >= RED_RETICLE_MIN_CONFIDENCE
                    && (probe.detected_center.is_some() || !moved_since_red_center);
                if ctx.now() >= deadline {
                    if trustworthy_red_for_release {
                        already_on_red = true;
                    }
                    break FlickCancelReason::Timeout;
                }

                match cls.label {
                    ReticleClass::Red => {
                        prev_center = None;
                        last_sent = None;
                        on_target_miss_streak = 0;

                        if let Some(center) = probe.detected_center {
                            missing_streak = 0;
                            moved_since_red_center = false;
                            let target_xy = (f64::from(cfg.target.x), f64::from(cfg.target.y));
                            if let Some(prev_red) = prev_red_center {
                                if red_push_stalled(
                                    (f64::from(prev_red.x), f64::from(prev_red.y)),
                                    center,
                                    target_xy,
                                ) {
                                    red_streak += 1;
                                } else {
                                    red_streak = 0;
                                }
                            }
                            if red_streak >= red_limit {
                                already_on_red = true;
                                break FlickCancelReason::OutOfRangeRed;
                            }
                            if steps >= cfg.max_steps {
                                already_on_red = true;
                                break FlickCancelReason::StepLimitReached;
                            }

                            let err_x = target_xy.0 - f64::from(center.x);
                            let err_y = target_xy.1 - f64::from(center.y);
                            let (dx, dy) = tracker.plan_move(err_x, err_y, max_dx, max_dy);
                            if dx == 0 && dy == 0 {
                                red_streak += 1;
                                hint = Some(center);
                                prev_red_center = Some(center);
                                if red_streak >= red_limit {
                                    already_on_red = true;
                                    break FlickCancelReason::OutOfRangeRed;
                                }
                                if cfg.step_settle_ms > 0 {
                                    let settle = Duration::from_millis(cfg.step_settle_ms);
                                    min_fresh_after = ctx.now() + settle;
                                    ctx.sleep_interruptible(settle)?;
                                }
                                continue;
                            }

                            // Push red land reticle toward target water via 3D relative move
                            // (ZERO MoveAbs; never release on Red, never feed into calibration).
                            ctx.move_rel(dx, dy, &frame)?;
                            let move_at = ctx.now();
                            let settle = Duration::from_millis(cfg.step_settle_ms);
                            min_fresh_after = move_at + settle;
                            prev_red_center = Some(center);
                            moved_since_red_center = true;
                            hint = Some(center);
                            steps += 1;
                            if !settle.is_zero() {
                                ctx.sleep_interruptible(settle)?;
                            }
                        } else if cls.confidence < RED_RETICLE_MIN_CONFIDENCE {
                            // R3: Low-confidence centerless fallback is not trusted as Red;
                            // preserve `prev_red_center` across occlusion and treat as missing.
                            missing_streak += 1;
                            if missing_streak >= missing_limit {
                                break FlickCancelReason::ReticleLost;
                            }
                            if cfg.step_settle_ms > 0 {
                                let settle = Duration::from_millis(cfg.step_settle_ms);
                                min_fresh_after = ctx.now() + settle;
                                ctx.sleep_interruptible(settle)?;
                            }
                        } else {
                            // R3: High-confidence centerless Red keeps `prev_red_center` intact
                            // across transient occlusions (`Some(pos) -> None -> Some(pos)`) and
                            // refuses to trust stale pre-push `hint` as `already_on_red = true`.
                            missing_streak = 0;
                            red_streak += 1;
                            if red_streak >= red_limit {
                                already_on_red = !moved_since_red_center;
                                break FlickCancelReason::OutOfRangeRed;
                            }
                            if cfg.step_settle_ms > 0 {
                                let settle = Duration::from_millis(cfg.step_settle_ms);
                                min_fresh_after = ctx.now() + settle;
                                ctx.sleep_interruptible(settle)?;
                            }
                        }
                    }
                    ReticleClass::Solid | ReticleClass::Miss => {
                        red_streak = 0;
                        prev_red_center = None;
                        moved_since_red_center = false;
                        let Some(center) = probe.detected_center.filter(|_| probe.from_white_template) else {
                            prev_center = None;
                            last_sent = None;
                            missing_streak += 1;
                            if missing_streak >= missing_limit {
                                break FlickCancelReason::ReticleLost;
                            }
                            if cfg.step_settle_ms > 0 {
                                let settle = Duration::from_millis(cfg.step_settle_ms);
                                min_fresh_after = ctx.now() + settle;
                                ctx.sleep_interruptible(settle)?;
                            }
                            continue;
                        };

                        missing_streak = 0;
                        // Consume each emitted move AT MOST ONCE so stationary re-polls
                        // (e.g. `Miss -> Solid`) never double-count the same mouse delta.
                        if let (Some(prev), Some((sdx, sdy))) =
                            (prev_center.take(), last_sent.take())
                        {
                            let travel_x = f64::from(center.x) - f64::from(prev.x);
                            let travel_y = f64::from(center.y) - f64::from(prev.y);
                            let _ = tracker.observe_move(sdx, sdy, travel_x, travel_y);
                        }

                        let err_x = f64::from(cfg.target.x) - f64::from(center.x);
                        let err_y = f64::from(cfg.target.y) - f64::from(center.y);
                        let dist = err_x.hypot(err_y);
                        let solid_ok = cls.label == ReticleClass::Solid
                            && cls.confidence >= cfg.min_solid_confidence;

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
                                let settle = Duration::from_millis(cfg.step_settle_ms);
                                min_fresh_after = ctx.now() + settle;
                                ctx.sleep_interruptible(settle)?;
                            }
                            continue;
                        }

                        on_target_miss_streak = 0;
                        ctx.move_rel(dx, dy, &frame)?;
                        let move_at = ctx.now();
                        let settle = Duration::from_millis(cfg.step_settle_ms);
                        min_fresh_after = move_at + settle;
                        prev_center = Some(center);
                        last_sent = Some((dx, dy));
                        hint = Some(center);
                        steps += 1;
                        if !settle.is_zero() {
                            ctx.sleep_interruptible(settle)?;
                        }
                    }
                    ReticleClass::None => {
                        prev_center = None;
                        prev_red_center = None;
                        moved_since_red_center = false;
                        last_sent = None;
                        red_streak = 0;
                        on_target_miss_streak = 0;
                        missing_streak += 1;
                        if missing_streak >= missing_limit {
                            break FlickCancelReason::ReticleLost;
                        }
                        if cfg.step_settle_ms > 0 {
                            let settle = Duration::from_millis(cfg.step_settle_ms);
                            min_fresh_after = ctx.now() + settle;
                            ctx.sleep_interruptible(settle)?;
                        }
                    }
                }
            };

            let mut on_red = already_on_red;

            // If cancelling while still over water (not yet `Red`), pull reticle back toward
            // player/dry land via `move_rel` and require a settled causal frame captured strictly
            // AFTER `pull_at + step_settle_ms` before accepting `Red`.
            if !on_red && cfg.cancel_pull_steps > 0 {
                let pull_dy = cfg.cancel_pull_dy.clamp(1, MAX_MOVE_REL_DY);
                let mut pull_hint = hint;
                for _ in 0..cfg.cancel_pull_steps {
                    if ctx.is_stopped() {
                        return Err(RuntimeError::Stopped(ctx.stop_reason()));
                    }
                    ctx.move_rel(0, pull_dy, &last_frame)?;
                    let pull_at = ctx.now();
                    let chk = sleep_and_capture_settled_after(
                        ctx,
                        pull_at,
                        Duration::from_millis(cfg.step_settle_ms),
                        frame_timeout,
                    )?;
                    last_frame = chk.clone();
                    let chk_view = FrameView::new(&chk)
                        .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;
                    let pull_probe =
                        probe_cast_reticle(vision, &chk_view, pull_hint, cfg.target, classifier)?;
                    pull_hint = pull_probe.detected_center;
                    if pull_probe.detected_center.is_some()
                        && pull_probe.cls.label == ReticleClass::Red
                        && pull_probe.cls.confidence >= RED_RETICLE_MIN_CONFIDENCE
                    {
                        on_red = true;
                        break;
                    }
                }
            }

            Ok(InternalAimExit::Cancelled {
                reason,
                on_red,
                steps,
            })
        });

    match aim_res {
        Ok(InternalAimExit::CastReleased { drop_xy, steps }) => {
            if ctx.is_stopped() {
                tracker.discard_attempt();
                return Err(RuntimeError::Stopped(ctx.stop_reason()));
            }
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
        }) => {
            tracker.discard_attempt();
            guard.note_cancelled();

            let released_at = ctx.now();
            let mut idle_confirmed = false;

            if on_red {
                let chk = sleep_and_capture_settled_after(
                    ctx,
                    released_at,
                    Duration::from_millis(cfg.cancel_settle_ms),
                    frame_timeout,
                )?;
                let chk_view = FrameView::new(&chk)
                    .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;
                idle_confirmed = is_settled_idle_hud(vision, &chk_view);
            } else {
                // Non-red release over water: wait up to `water_cancel_settle_ms` (~1.05 s) so an
                // accidental cast finishes flying and either returns to idle or can be retracted.
                let settle_deadline =
                    released_at + Duration::from_millis(cfg.water_cancel_settle_ms);
                let mut poll_anchor = released_at;
                loop {
                    if ctx.is_stopped() {
                        return Err(RuntimeError::Stopped(ctx.stop_reason()));
                    }
                    let remain = settle_deadline.saturating_duration_since(ctx.now());
                    let step_sleep = remain.min(Duration::from_millis(150));
                    let chk = sleep_and_capture_settled_after(
                        ctx,
                        poll_anchor,
                        step_sleep,
                        frame_timeout,
                    )?;
                    poll_anchor = chk.captured_at;
                    let chk_view = FrameView::new(&chk)
                        .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;
                    if is_settled_idle_hud(vision, &chk_view) {
                        idle_confirmed = true;
                        break;
                    }
                    if ctx.now() >= settle_deadline {
                        break;
                    }
                }
            }

            if !idle_confirmed {
                let retracted = retract_cast_and_wait_with_guard(
                    ctx,
                    vision,
                    Some(guard),
                    None,
                    Duration::from_millis(cfg.retract_timeout_ms),
                    2,
                )?;
                if !retracted {
                    return Err(RuntimeError::Other(format!(
                        "flick_cast cancel ({reason:?}, on_red={on_red}) failed to confirm idle HUD or retract active line"
                    )));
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
            Err(resolve_stamina_emit_block(
                ctx,
                Some(guard),
                None,
                &start_frame,
                err,
            ))
        }
    }
}

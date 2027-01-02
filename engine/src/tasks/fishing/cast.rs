//! Direct `flick_cast` aiming servo with injectable [`ReticleClassifier`], online adaptive
//! calibration, and safe out-of-range `Red` / timeout cancellation.
//!
//! ## Hard 3D Pointer-Lock Invariant
//! The entire aiming charge runs inside [`TaskContext::with_mouse_left_held`] and steers strictly
//! via [`TaskContext::move_rel`] (ZERO `MoveAbs`, ZERO `click_left`, ZERO `drag_left`). Exiting
//! the RAII guard naturally releases the left mouse button to cast (when `Solid` is within
//! tolerance) or cancel safely (on `Red` land or after shoreward pull).

use crate::game::{RefPoint, REF_HEIGHT, REF_WIDTH};
use crate::platform::PlatformError;
use crate::runtime::{RuntimeError, TaskContext, MAX_MOVE_REL_DX, MAX_MOVE_REL_DY};
use crate::tasks::fishing::ai::{run_reticle_cls, ReticleClass, ReticleClassification};
use crate::tasks::fishing::calibration::AdaptiveFlickTracker;
use crate::tasks::fishing::guard::{resolve_stamina_emit_block, FishingStopGuard};
use crate::tasks::fishing::rod::{
    current_or_fresh_frame, is_settled_idle_hud, retract_cast_and_wait_with_guard,
    sleep_and_capture_settled_after, DEFAULT_FISHING_FRAME_TIMEOUT_MS,
};
use crate::tasks::fishing::vision::{
    FishingVision, ReticleTemplateHit, ReticleTemplateMatch, StaminaVision,
};
use crate::tasks::pond::tracker::{estimate_scene_translation_px, HalfGrayScene};
use crate::vision::cv::{BgrImage, FrameView};
use crate::vision::onnx_pool::LoadedModel;
use crate::vision::VisionError;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::time::Duration;

/// Minimum classifier confidence to accept a red-ring candidate from
/// `detect_red_cast_reticle_candidates`.
pub(crate) const RED_RETICLE_MIN_CONFIDENCE: f32 = 0.70;
/// Minimum classifier confidence to confirm `Red` dry land during an active cancel pull
/// (aligned with MaaPetit `aim_and_cast.py:217-235`).
pub(crate) const CANCEL_PULL_RED_MIN_CONFIDENCE: f32 = 0.55;
/// Minimum `reticle_cls` confidence to recover a `Solid`/`Miss` lock from a bright-water bobber
/// template peak whose elliptical ring contrast dropped below geometric threshold
/// (`_refine_white_reticle`, aligned with MaaPetit `coastal_vision.py`).
pub(crate) const BRIGHT_WATER_REFINE_MIN_CONF: f32 = 0.85;
/// `reticle_cls` veto thresholds when white bobber template ring continuity is present
/// (aligned with MaaPetit `coastal_vision.py:4005-4053`).
pub(crate) const RETICLE_VETO_MISS_CONF: f32 = 0.50;
pub(crate) const RETICLE_VETO_NONE_CONF: f32 = 0.80;
pub(crate) const RETICLE_VETO_RED_CONF: f32 = 0.78;
/// Minimum `Solid` confidence when no white bobber template hit is present.
pub(crate) const RETICLE_NO_TEMPLATE_SOLID_CONF: f32 = 0.85;
/// Minimum observed reticle movement (720p px) after a red-push step to avoid counting as stalled.
pub(crate) const RED_STALL_MIN_MOVE_PX: f64 = 4.0;
/// Minimum distance reduction toward target (720p px) after a red-push step to avoid stall streak.
pub(crate) const RED_STALL_MIN_PROGRESS_PX: f64 = 2.0;
/// 6-direction 16 px micro-probing offsets around target center when reticle reaches target
/// (`dist <= 26 px` or zero step) but remains `Miss` on curved/angled fish shadows.
pub(crate) const MICRO_PROBE_OFFSETS_PX: [(f64, f64); 6] = [
    (16.0, 0.0),
    (-16.0, 0.0),
    (0.0, 16.0),
    (0.0, -16.0),
    (12.0, 12.0),
    (-12.0, -12.0),
];
/// Minimum relative mouse step magnitude (`mickeys`) to test for `is_clamped` range-wall stall.
pub(crate) const CLAMPED_CHECK_MIN_MICKEYS: f64 = 55.0;
/// Maximum observed reticle travel (`720p px`) under a large move that counts as clamped.
pub(crate) const CLAMPED_MAX_TRAVEL_PX: f64 = 4.0;
/// Consecutive clamped steering steps required to abort early as `OutOfRangeRed`.
pub(crate) const CLAMPED_ABORT_STREAK: usize = 3;
/// Maximum background-aligned reticle displacement (`720p px`) between frame 1 and frame 2 of
/// an R2 2-frame bright-water / OOD `Solid` confirmation so transient glints across opposite
/// sides of the tolerance circle cannot chain into a release.
pub(crate) const RELAXED_SOLID_MAX_SHIFT_PX: f64 = 18.0;

pub(crate) struct ReticleProbeResult {
    pub cls: ReticleClassification,
    /// Detected reticle center (either from white bobber template or confirmed hollow red ring).
    pub detected_center: Option<RefPoint>,
    /// True when `detected_center` came from the white bobber template (confirmed or bright-water refined).
    pub from_white_template: bool,
    /// White bobber template hit carrying elliptical ring continuity (`is_solid()`), if any.
    pub tpl_hit: Option<ReticleTemplateHit>,
    /// Matched bobber template scale (`0.60..=1.35`), cached to accelerate subsequent Aim polls.
    pub detected_scale: Option<f64>,
    /// Highest raw white-bobber template score observed during this probe (diagnostics only).
    pub best_tpl_score: f64,
    /// Center of the highest raw white-bobber template peak observed (diagnostics only).
    pub best_tpl_xy: Option<RefPoint>,
    /// Number of geometric hollow-red ring candidates tested during this probe (diagnostics only).
    pub red_cands_count: usize,
    /// R1: True when a geometry-confirmed white bobber (`ReticleTemplateMatch::Confirmed`) was
    /// accepted via OOD fallback after `reticle_cls` collapsed to `None` (never set on
    /// `BrightWaterPeak`, and always requires 2-frame `Solid` confirmation before cast release).
    pub ood_white_override: bool,
    /// R3: True when a 6-condition pure-geometry red ring (`RedReticleCandidate::strong_geometry`)
    /// was accepted as `Red` after `reticle_cls` collapsed to `None` (`P(Miss)+P(Solid) < 0.45`).
    pub ood_red_override: bool,
}

/// Returns `true` when `probe` represents a confirmed `Red` reticle (either AI-confirmed at
/// `>= min_conf` or R3 6-condition pure-geometry OOD override).
pub(crate) fn is_trustworthy_red_probe(probe: &ReticleProbeResult, min_conf: f32) -> bool {
    probe.ood_red_override
        || (probe.cls.label == ReticleClass::Red && probe.cls.confidence >= min_conf)
}

/// Returns `true` when a `Solid` lock relies on adaptive bright-water thresholds or OOD white
/// fallback without independent AI `Solid >= min_solid_confidence` confirmation, requiring
/// `>= 2` consecutive confirmed frames before releasing the cast (`R2`).
pub(crate) fn requires_two_frame_solid_confirm(
    probe: &ReticleProbeResult,
    min_solid_confidence: f32,
) -> bool {
    let ai_confirmed_solid =
        probe.cls.label == ReticleClass::Solid && probe.cls.confidence >= min_solid_confidence;
    if ai_confirmed_solid {
        return false;
    }
    probe.ood_white_override || probe.tpl_hit.is_some_and(|h| h.relaxed_bright_water)
}

/// Predict the next local search `hint` center after emitting `(cmd_dx, cmd_dy)` mickeys under
/// working sensitivity `(gx, gy)` mickeys/px, keeping large flicks inside the `360×280` local ROI.
pub(crate) fn predict_reticle_hint(
    center: RefPoint,
    cmd_dx: i32,
    cmd_dy: i32,
    gx: f64,
    gy: f64,
) -> RefPoint {
    let pred_x = if gx.is_finite() && gx > 1e-3 {
        f64::from(center.x) + f64::from(cmd_dx) / gx
    } else {
        f64::from(center.x)
    };
    let pred_y = if gy.is_finite() && gy > 1e-3 {
        f64::from(center.y) + f64::from(cmd_dy) / gy
    } else {
        f64::from(center.y)
    };
    RefPoint::new(
        pred_x.round().clamp(0.0, f64::from(REF_WIDTH - 1)) as u32,
        pred_y.round().clamp(0.0, f64::from(REF_HEIGHT - 1)) as u32,
    )
}

/// Evaluate whether `probe` represents a valid `Solid` lock by combining `reticle_cls` confidence
/// with white bobber template ring continuity (`ReticleTemplateHit::is_solid`, aligned with
/// MaaPetit `coastal_vision.py:4005-4053`).
pub(crate) fn is_reticle_solid_lock(
    probe: &ReticleProbeResult,
    min_solid_confidence: f32,
) -> bool {
    if probe.ood_red_override {
        return false;
    }
    let cls = probe.cls;
    match probe.tpl_hit {
        Some(hit) => {
            if cls.label == ReticleClass::Solid && cls.confidence >= min_solid_confidence {
                return true;
            }
            if !hit.is_solid() {
                return false;
            }
            let vetoed_miss =
                cls.label == ReticleClass::Miss && cls.confidence >= RETICLE_VETO_MISS_CONF;
            let vetoed_none = !probe.ood_white_override
                && cls.label == ReticleClass::None
                && cls.confidence >= RETICLE_VETO_NONE_CONF;
            let vetoed_red =
                cls.label == ReticleClass::Red && cls.confidence >= RETICLE_VETO_RED_CONF;
            !vetoed_miss && !vetoed_none && !vetoed_red
        }
        None => {
            cls.label == ReticleClass::Solid
                && cls.confidence >= min_solid_confidence.max(RETICLE_NO_TEMPLATE_SOLID_CONF)
        }
    }
}

/// Resolve the effective [`ReticleClass`] for state-machine dispatch by combining `reticle_cls`
/// with white bobber template ring continuity (`ReticleTemplateHit::is_solid`) and R1/R3 OOD
/// geometric fallbacks.
pub(crate) fn effective_reticle_label(
    probe: &ReticleProbeResult,
    min_solid_confidence: f32,
) -> ReticleClass {
    if probe.ood_red_override {
        return ReticleClass::Red;
    }
    let cls = probe.cls;
    match probe.tpl_hit {
        Some(hit) => {
            if !probe.ood_white_override
                && cls.label == ReticleClass::None
                && cls.confidence >= RETICLE_VETO_NONE_CONF
            {
                return ReticleClass::None;
            }
            if cls.label == ReticleClass::Solid && cls.confidence >= min_solid_confidence {
                return ReticleClass::Solid;
            }
            if cls.label == ReticleClass::Miss && cls.confidence >= RETICLE_VETO_MISS_CONF {
                return ReticleClass::Miss;
            }
            if cls.label == ReticleClass::Red && cls.confidence >= RETICLE_VETO_RED_CONF {
                return ReticleClass::Red;
            }
            if hit.is_solid() {
                ReticleClass::Solid
            } else {
                ReticleClass::Miss
            }
        }
        None => cls.label,
    }
}

/// Probe the cast reticle on `view`: first try the white bobber template detector; if absent,
/// scan hollow red land-reticle candidates (falling back to a full-frame scan if local `hint`
/// geometric candidates are all rejected by `reticle_cls`) and verify with `reticle_cls`
/// (`Red`, conf >= 0.70); finally fall back to classifying `hint.unwrap_or(fallback_target)`.
#[cfg(test)]
pub(crate) fn probe_cast_reticle<C: ReticleClassifier + ?Sized>(
    vision: &FishingVision,
    view: &FrameView<'_>,
    hint: Option<RefPoint>,
    fallback_target: RefPoint,
    classifier: &mut C,
) -> Result<ReticleProbeResult, RuntimeError> {
    probe_cast_reticle_with_scale(vision, view, hint, fallback_target, classifier, None)
}

/// Variant of [`probe_cast_reticle`] with optional `fast_scale` caching and bright-water
/// `_refine_white_reticle` fallback (`score >= 0.72` + `reticle_cls` `Solid`/`Miss` >= 0.85).
pub(crate) fn probe_cast_reticle_with_scale<C: ReticleClassifier + ?Sized>(
    vision: &FishingVision,
    view: &FrameView<'_>,
    hint: Option<RefPoint>,
    fallback_target: RefPoint,
    classifier: &mut C,
    fast_scale: Option<f64>,
) -> Result<ReticleProbeResult, RuntimeError> {
    probe_cast_reticle_with_options(
        vision,
        view,
        hint,
        fallback_target,
        classifier,
        fast_scale,
        RED_RETICLE_MIN_CONFIDENCE,
    )
}

fn probe_cast_reticle_with_options<C: ReticleClassifier + ?Sized>(
    vision: &FishingVision,
    view: &FrameView<'_>,
    hint: Option<RefPoint>,
    fallback_target: RefPoint,
    classifier: &mut C,
    fast_scale: Option<f64>,
    red_min_confidence: f32,
) -> Result<ReticleProbeResult, RuntimeError> {
    let mut tested_white: Vec<RefPoint> = Vec::new();
    let mut best_tpl_score = 0.0_f64;
    let mut best_tpl_xy: Option<RefPoint> = None;
    let mut ood_white_fallback: Option<(f64, ReticleProbeResult)> = None;

    let evaluate_white_candidates = |cands: Vec<ReticleTemplateMatch>,
                                     tested: &mut Vec<RefPoint>,
                                     ood_fallback: &mut Option<(f64, ReticleProbeResult)>,
                                     classifier: &mut C,
                                     best_tpl_score: f64,
                                     best_tpl_xy: Option<RefPoint>|
     -> Result<Option<ReticleProbeResult>, RuntimeError> {
        for matched in cands {
            let center = match matched {
                ReticleTemplateMatch::Confirmed(hit) => hit.center,
                ReticleTemplateMatch::BrightWaterPeak(peak) => peak.center,
            };
            if tested
                .iter()
                .any(|p| p.x.abs_diff(center.x) <= 6 && p.y.abs_diff(center.y) <= 6)
            {
                continue;
            }
            tested.push(center);
            match matched {
                ReticleTemplateMatch::Confirmed(hit) => {
                    let cls = classifier
                        .classify(view.frame_720(), hit.center.x as i32, hit.center.y as i32)
                        .map_err(|e| RuntimeError::Other(format!("reticle_cls failed: {e}")))?;
                    // If `reticle_cls` strongly vetoes a peak as `None`, keep checking any
                    // remaining white-bobber candidate peaks so an AI-confirmed real reticle always
                    // wins over a vetoed distractor. Only remember geometry-confirmed peaks with
                    // strong score/coverage for R1 OOD fallback if NO AI-confirmed white or Red
                    // reticle exists on the frame.
                    if cls.label == ReticleClass::None && cls.confidence >= RETICLE_VETO_NONE_CONF {
                        // Only engage R1 OOD white fallback under verified bright-water domain
                        // shift (`hit.relaxed_bright_water`, `bg_med > 192.8`) so in-distribution
                        // dark/mid-water `None >= 0.80` vetoes remain strictly authoritative.
                        if hit.relaxed_bright_water
                            && hit.score >= 0.72
                            && hit.coverage >= 0.25
                            && ood_fallback.as_ref().is_none_or(|(sc, _)| hit.score > *sc)
                        {
                            *ood_fallback = Some((
                                hit.score,
                                ReticleProbeResult {
                                    cls,
                                    detected_center: Some(hit.center),
                                    from_white_template: true,
                                    tpl_hit: Some(hit),
                                    detected_scale: Some(hit.scale),
                                    best_tpl_score: best_tpl_score.max(hit.score),
                                    best_tpl_xy: best_tpl_xy.or(Some(hit.center)),
                                    red_cands_count: 0,
                                    ood_white_override: true,
                                    ood_red_override: false,
                                },
                            ));
                        }
                        continue;
                    }
                    return Ok(Some(ReticleProbeResult {
                        cls,
                        detected_center: Some(hit.center),
                        from_white_template: true,
                        tpl_hit: Some(hit),
                        detected_scale: Some(hit.scale),
                        best_tpl_score: best_tpl_score.max(hit.score),
                        best_tpl_xy: best_tpl_xy.or(Some(hit.center)),
                        red_cands_count: 0,
                        ood_white_override: false,
                        ood_red_override: false,
                    }));
                }
                ReticleTemplateMatch::BrightWaterPeak(peak) => {
                    // R1 hard invariant: NEVER bypass `reticle_cls` on `BrightWaterPeak` (which
                    // did not pass elliptical ring continuity).
                    let cls = classifier
                        .classify(view.frame_720(), peak.center.x as i32, peak.center.y as i32)
                        .map_err(|e| RuntimeError::Other(format!("reticle_cls failed: {e}")))?;
                    if matches!(cls.label, ReticleClass::Solid | ReticleClass::Miss)
                        && cls.confidence >= BRIGHT_WATER_REFINE_MIN_CONF
                    {
                        return Ok(Some(ReticleProbeResult {
                            cls,
                            detected_center: Some(peak.center),
                            from_white_template: true,
                            tpl_hit: None,
                            detected_scale: Some(peak.scale),
                            best_tpl_score: best_tpl_score.max(peak.score),
                            best_tpl_xy: best_tpl_xy.or(Some(peak.center)),
                            red_cands_count: 0,
                            ood_white_override: false,
                            ood_red_override: false,
                        }));
                    }
                }
            }
        }
        Ok(None)
    };

    let initial_scan = vision.detect_cast_reticle_template_candidates(view, hint, fast_scale);
    if let Some((sc, pt)) = initial_scan.best_raw {
        if sc > best_tpl_score {
            best_tpl_score = sc;
            best_tpl_xy = Some(pt);
        }
    }
    if let Some(found) = evaluate_white_candidates(
        initial_scan.matches,
        &mut tested_white,
        &mut ood_white_fallback,
        classifier,
        best_tpl_score,
        best_tpl_xy,
    )? {
        return Ok(found);
    }

    // If a local hint returned only rejected/vetoed peaks (and did NOT already fall through to a
    // full-frame scan AND did not already confirm a strong bright-water white bobber at `hint`),
    // perform one full-frame multi-peak scan so a moved reticle outside the hint ROI is found.
    if hint.is_some()
        && !initial_scan.searched_full_frame
        && !tested_white.is_empty()
        && ood_white_fallback.is_none()
    {
        let full_scan = vision.detect_cast_reticle_template_candidates(view, None, fast_scale);
        if let Some((sc, pt)) = full_scan.best_raw {
            if sc > best_tpl_score {
                best_tpl_score = sc;
                best_tpl_xy = Some(pt);
            }
        }
        if let Some(found) = evaluate_white_candidates(
            full_scan.matches,
            &mut tested_white,
            &mut ood_white_fallback,
            classifier,
            best_tpl_score,
            best_tpl_xy,
        )? {
            return Ok(found);
        }
    }

    // Fast path under OOD bright-water tracking: ONLY when `hint` locally matched a confirmed
    // bright-water white bobber (`!initial_scan.searched_full_frame`) check local red candidates
    // around `hint` instead of cascading into a redundant full-frame 1280×720 red top-hat scan
    // (~80 ms). Report `red_searched_full_frame = false` truthfully so open water (empty local
    // red candidates) still incurs zero full-frame scan while local shore red clutter retains the
    // R3 full-frame fallback below.
    let (initial_red_cands, red_searched_full_frame) =
        match (hint, !initial_scan.searched_full_frame && ood_white_fallback.is_some()) {
            (Some(hpt), true) => (vision.detect_red_cast_reticle_local_hint(view, hpt), false),
            _ => {
                let scan = vision.detect_red_cast_reticle_scan(view, hint);
                (scan.candidates, scan.searched_full_frame)
            }
        };
    let mut tested_cands: Vec<RefPoint> = Vec::new();
    let mut ood_red_fallback: Option<ReticleProbeResult> = None;

    let eval_red_cand = |cand: crate::tasks::fishing::vision::RedReticleCandidate,
                         tested_cands: &mut Vec<RefPoint>,
                         ood_red_fallback: &mut Option<ReticleProbeResult>,
                         classifier: &mut C|
     -> Result<Option<ReticleProbeResult>, RuntimeError> {
        tested_cands.push(cand.center);
        let cls = classifier
            .classify(view.frame_720(), cand.center.x as i32, cand.center.y as i32)
            .map_err(|e| RuntimeError::Other(format!("reticle_cls failed: {e}")))?;
        if cls.label == ReticleClass::Red && cls.confidence >= red_min_confidence {
            return Ok(Some(ReticleProbeResult {
                cls,
                detected_center: Some(cand.center),
                from_white_template: false,
                tpl_hit: None,
                detected_scale: None,
                best_tpl_score,
                best_tpl_xy,
                red_cands_count: tested_cands.len(),
                ood_white_override: false,
                ood_red_override: false,
            }));
        }
        // R3 Condition 1: Accept 6-condition pure-geometry red ring when `reticle_cls` did NOT
        // classify a white bobber (`P(Miss) + P(Solid) < 0.45`, e.g. OOD collapse to `None`).
        let white_prob =
            cls.probs[ReticleClass::Miss as usize] + cls.probs[ReticleClass::Solid as usize];
        if cand.strong_geometry && white_prob < 0.45 && ood_red_fallback.is_none() {
            *ood_red_fallback = Some(ReticleProbeResult {
                cls,
                detected_center: Some(cand.center),
                from_white_template: false,
                tpl_hit: None,
                detected_scale: None,
                best_tpl_score,
                best_tpl_xy,
                red_cands_count: tested_cands.len(),
                ood_white_override: false,
                ood_red_override: true,
            });
        }
        Ok(None)
    };

    for cand in initial_red_cands.iter().copied().take(4) {
        if let Some(found) = eval_red_cand(cand, &mut tested_cands, &mut ood_red_fallback, classifier)? {
            return Ok(found);
        }
    }

    // R3: If `hint` returned non-empty local geometric candidates (without already scanning the
    // full frame) that were not AI-confirmed, perform one full-frame fallback scan so a real red
    // reticle outside the local hint window is never masked by local shore clutter.
    if hint.is_some() && !red_searched_full_frame && !initial_red_cands.is_empty() {
        let full_cands = vision.detect_red_cast_reticle_scan(view, None).candidates;
        let mut full_tested = 0usize;
        for cand in full_cands {
            if tested_cands
                .iter()
                .any(|prev| prev.x.abs_diff(cand.center.x) <= 4 && prev.y.abs_diff(cand.center.y) <= 4)
            {
                continue;
            }
            if let Some(found) =
                eval_red_cand(cand, &mut tested_cands, &mut ood_red_fallback, classifier)?
            {
                return Ok(found);
            }
            full_tested += 1;
            if full_tested >= 4 {
                break;
            }
        }
    }

    // Priority order when `reticle_cls` collapsed to OOD `None` on all candidates:
    // 1) Pure-geometry `Red` (6 interlocked conditions) takes precedence so we NEVER risk
    //    mistaking a bright reflection for white when a real hollow red ring is present on land.
    // 2) Geometry-confirmed white bobber (`ReticleTemplateMatch::Confirmed`, never
    //    `BrightWaterPeak`) with 2-frame `Solid` confirmation guard (`R1`/`R2`).
    if let Some(mut red_res) = ood_red_fallback {
        red_res.red_cands_count = tested_cands.len();
        return Ok(red_res);
    }
    if let Some((_, mut white_res)) = ood_white_fallback {
        white_res.best_tpl_score = white_res.best_tpl_score.max(best_tpl_score);
        white_res.best_tpl_xy = white_res.best_tpl_xy.or(best_tpl_xy);
        white_res.red_cands_count = tested_cands.len();
        return Ok(white_res);
    }

    let probe_pt = hint.unwrap_or(fallback_target);
    let cls = classifier
        .classify(view.frame_720(), probe_pt.x as i32, probe_pt.y as i32)
        .map_err(|e| RuntimeError::Other(format!("reticle_cls failed: {e}")))?;
    Ok(ReticleProbeResult {
        cls,
        detected_center: None,
        from_white_template: false,
        tpl_hit: None,
        detected_scale: None,
        best_tpl_score,
        best_tpl_xy,
        red_cands_count: tested_cands.len(),
        ood_white_override: false,
        ood_red_override: false,
    })
}

/// Shared sensitivity-scaled dry-land cancel pull executed while LMB is still held.
///
/// - When `explicit_pull_dx != 0` (e.g. coastal's known `ocean_side.inland_sign() * 240`),
///   emits exact `(explicit_pull_dx, explicit_pull_dy)` steps.
/// - When `explicit_pull_dx == 0` (e.g. pond's arbitrary bank side), pulls toward 3-stage
///   bank-aware dry-land waypoints (opposite `water_side_x` relative to screen center `640`),
///   scaled by working `(gx, gy)` and clamped to `±360` mickeys per step.
/// - Stops early as soon as `probe_cast_reticle_with_scale` confirms `Red` (`conf >= 0.55`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn execute_scaled_cancel_pull<C: ReticleClassifier + ?Sized>(
    ctx: &TaskContext,
    vision: &FishingVision,
    classifier: &mut C,
    last_frame: &mut Arc<crate::platform::Frame>,
    mut pull_hint: Option<RefPoint>,
    fallback_target: RefPoint,
    water_side_x: f64,
    explicit_pull_dx: i32,
    explicit_pull_dy: i32,
    gx: f64,
    gy: f64,
    max_steps: usize,
    step_settle_ms: u64,
    min_solid_confidence: f32,
    frame_timeout: Duration,
    fast_scale: Option<f64>,
) -> Result<bool, RuntimeError> {
    if max_steps == 0 {
        return Ok(false);
    }

    let safe_gx = if gx.is_finite() { gx.clamp(0.8, 6.0) } else { 2.2 };
    let safe_gy = if gy.is_finite() { gy.clamp(0.8, 6.0) } else { 2.2 };
    let waypoints: [(f64, f64); 3] = if water_side_x < 560.0 {
        // Water on left -> dry bank on right, then player feet, then opposite side.
        [(980.0, 570.0), (640.0, 490.0), (300.0, 570.0)]
    } else if water_side_x > 720.0 {
        // Water on right -> dry bank on left, then player feet, then opposite side.
        [(300.0, 570.0), (640.0, 490.0), (980.0, 570.0)]
    } else {
        // Water in front/center -> pull straight toward player feet, then right/left bank.
        [(640.0, 620.0), (980.0, 570.0), (300.0, 570.0)]
    };
    let step_cap_x = 360_i32.min(MAX_MOVE_REL_DX);
    let step_cap_y = 360_i32.min(MAX_MOVE_REL_DY);
    let mut est_xy = pull_hint
        .map(|p| (f64::from(p.x), f64::from(p.y)))
        .unwrap_or((water_side_x.clamp(220.0, 1060.0), 340.0));

    for step_idx in 0..max_steps {
        if ctx.is_stopped() {
            return Err(RuntimeError::Stopped(ctx.stop_reason()));
        }

        let (dx, dy) = if explicit_pull_dx != 0 {
            (
                explicit_pull_dx.clamp(-MAX_MOVE_REL_DX, MAX_MOVE_REL_DX),
                explicit_pull_dy.clamp(1, MAX_MOVE_REL_DY),
            )
        } else {
            let wp_idx = (step_idx / 2).min(waypoints.len() - 1);
            let wp = waypoints[wp_idx];
            let mut ex = if wp_idx == 0
                && (560.0..=720.0).contains(&water_side_x)
                && (500.0..=780.0).contains(&est_xy.0)
            {
                // Already centered horizontally in front of player: pull straight down
                // toward player's feet without horizontal jitter.
                0.0
            } else {
                wp.0 - est_xy.0
            };
            let mut ey = wp.1 - est_xy.1;
            if ex.hypot(ey) < 40.0 {
                // Already near waypoint without seeing Red: push deeper into the bank corner.
                ex = if wp.0 > 640.0 {
                    180.0
                } else if wp.0 < 640.0 {
                    -180.0
                } else {
                    0.0
                };
                ey = 140.0;
            }
            let raw_dx = (ex * safe_gx).round() as i32;
            let raw_dy = (ey * safe_gy).round() as i32;
            (
                raw_dx.clamp(-step_cap_x, step_cap_x),
                raw_dy.clamp(-step_cap_y, step_cap_y),
            )
        };

        ctx.move_rel(dx, dy, last_frame)?;
        let pull_at = ctx.now();
        let chk = sleep_and_capture_settled_after(
            ctx,
            pull_at,
            Duration::from_millis(step_settle_ms),
            frame_timeout,
        )?;
        *last_frame = chk.clone();
        let chk_view = FrameView::new(&chk)
            .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;
        let search_hint = pull_hint.map(|h| predict_reticle_hint(h, dx, dy, safe_gx, safe_gy));
        let pull_probe = probe_cast_reticle_with_options(
            vision,
            &chk_view,
            search_hint,
            fallback_target,
            classifier,
            fast_scale,
            CANCEL_PULL_RED_MIN_CONFIDENCE,
        )?;
        if let Some(c) = pull_probe.detected_center {
            pull_hint = Some(c);
            est_xy = (f64::from(c.x), f64::from(c.y));
        } else {
            est_xy = (
                (est_xy.0 + f64::from(dx) / safe_gx).clamp(0.0, f64::from(REF_WIDTH - 1)),
                (est_xy.1 + f64::from(dy) / safe_gy).clamp(0.0, f64::from(REF_HEIGHT - 1)),
            );
            pull_hint = None;
        }
        let eff = effective_reticle_label(&pull_probe, min_solid_confidence);
        let confirmed_red = pull_probe.detected_center.is_some()
            && eff == ReticleClass::Red
            && is_trustworthy_red_probe(&pull_probe, CANCEL_PULL_RED_MIN_CONFIDENCE);
        if confirmed_red {
            return Ok(true);
        }
    }
    Ok(false)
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
    /// Relative horizontal shoreward pull delta per cancel-pull step (`0` = vertical only;
    /// coastal sets `ocean_side.inland_sign() * 240` to pull onto dry shore before release).
    #[serde(default)]
    pub cancel_pull_dx: i32,
    /// Relative vertical pull delta per cancel-pull step (`dy > 0` pulls toward player).
    pub cancel_pull_dy: i32,
    /// Post-release settle wait after cancelling directly on `Red` dry land.
    pub cancel_settle_ms: u64,
    /// Post-release settle window when cancelling without confirmed `Red` (allows an accidental
    /// water cast bobber to finish flying so retraction succeeds, aligned with ~1.05 s reference).
    pub water_cancel_settle_ms: u64,
    /// Minimum classifier confidence for `ReticleClass::Solid` (aligned with MaaPetit `0.72`).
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
            cancel_pull_steps: 5,
            cancel_pull_dx: 0,
            cancel_pull_dy: 240,
            cancel_settle_ms: 150,
            water_cancel_settle_ms: 1050,
            min_solid_confidence: 0.72,
            frame_timeout_ms: DEFAULT_FISHING_FRAME_TIMEOUT_MS,
            initial_hint: None,
            retract_timeout_ms: 2200,
        }
    }
}

/// Combined reticle classifier and optional live target tracker used by [`flick_cast_with_provider`].
///
/// Allows backends that own both `reticle_cls` and `fish_det` / segmentation (such as
/// `CoastalAiBackend`) to update the aiming target on every aiming frame without split-borrow
/// conflicts.
pub trait AimVisionProvider: ReticleClassifier {
    /// Optionally snap the aiming target onto a live detected fish on `view`, given the current
    /// detected reticle center (to mask bright bobber glow from fish detection) and the
    /// background-shift-compensated target anchor `anchor_xy`.
    fn track_target(
        &mut self,
        _view: &FrameView<'_>,
        _reticle_center: Option<RefPoint>,
        _anchor_xy: (f64, f64),
    ) -> Result<Option<RefPoint>, RuntimeError> {
        Ok(None)
    }
}

struct ClassifierOnlyProvider<'a>(&'a mut dyn ReticleClassifier);

impl ReticleClassifier for ClassifierOnlyProvider<'_> {
    fn classify(
        &mut self,
        bgr_720: &BgrImage,
        cx: i32,
        cy: i32,
    ) -> Result<ReticleClassification, VisionError> {
        self.0.classify(bgr_720, cx, cy)
    }
}

impl AimVisionProvider for ClassifierOnlyProvider<'_> {}

struct ClosureAimProvider<'a, F> {
    classifier: &'a mut dyn ReticleClassifier,
    tracker_fn: F,
}

impl<F> ReticleClassifier for ClosureAimProvider<'_, F> {
    fn classify(
        &mut self,
        bgr_720: &BgrImage,
        cx: i32,
        cy: i32,
    ) -> Result<ReticleClassification, VisionError> {
        self.classifier.classify(bgr_720, cx, cy)
    }
}

impl<F> AimVisionProvider for ClosureAimProvider<'_, F>
where
    F: FnMut(&FrameView<'_>, Option<RefPoint>, (f64, f64)) -> Result<Option<RefPoint>, RuntimeError>,
{
    fn track_target(
        &mut self,
        view: &FrameView<'_>,
        reticle_center: Option<RefPoint>,
        anchor_xy: (f64, f64),
    ) -> Result<Option<RefPoint>, RuntimeError> {
        (self.tracker_fn)(view, reticle_center, anchor_xy)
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

impl FlickCancelReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::OutOfRangeRed => "out_of_range_red",
            Self::Timeout => "timeout",
            Self::StepLimitReached => "step_limit_reached",
            Self::ReticleLost => "reticle_lost",
            Self::OnTargetMiss => "on_target_miss",
        }
    }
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
    let mut provider = ClassifierOnlyProvider(classifier);
    flick_cast_with_provider(ctx, vision, stamina, guard, &mut provider, tracker, cfg)
}

/// Variant of [`flick_cast`] accepting a live per-frame target-tracking callback
/// `FnMut(&FrameView<'_>, Option<RefPoint>, (f64, f64)) -> Result<Option<RefPoint>, RuntimeError>`.
#[allow(clippy::too_many_arguments)]
pub fn flick_cast_with_tracker<F>(
    ctx: &TaskContext,
    vision: &FishingVision,
    stamina: &StaminaVision,
    guard: &mut FishingStopGuard,
    classifier: &mut dyn ReticleClassifier,
    tracker: &mut AdaptiveFlickTracker,
    cfg: &FlickCastConfig,
    target_tracker: F,
) -> Result<FlickCastOutcome, RuntimeError>
where
    F: FnMut(&FrameView<'_>, Option<RefPoint>, (f64, f64)) -> Result<Option<RefPoint>, RuntimeError>,
{
    let mut provider = ClosureAimProvider {
        classifier,
        tracker_fn: target_tracker,
    };
    flick_cast_with_provider(ctx, vision, stamina, guard, &mut provider, tracker, cfg)
}

/// Full 3D `flick_cast` aiming servo backed by an [`AimVisionProvider`] with pure-Rust background
/// camera translation compensation (`HalfGrayScene` + `estimate_scene_translation_px`), live
/// target re-acquisition, ring-continuity-aware `Solid` locking, and shoreward cancel pull.
pub fn flick_cast_with_provider(
    ctx: &TaskContext,
    vision: &FishingVision,
    stamina: &StaminaVision,
    guard: &mut FishingStopGuard,
    provider: &mut dyn AimVisionProvider,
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
    let start_scene = HalfGrayScene::from_bgr_720(start_view.frame_720());

    let max_dx = cfg.max_dx_per_step.abs().clamp(1, MAX_MOVE_REL_DX);
    let max_dy = cfg.max_dy_per_step.abs().clamp(1, MAX_MOVE_REL_DY);
    let red_limit = cfg.red_cancel_streak.max(1);
    let missing_limit = cfg.missing_cancel_streak.max(1);

    tracker.set_cold_start_client_width(start_frame.width);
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
            let mut prev_aim_scene = start_scene;
            let mut target_xy = (f64::from(cfg.target.x), f64::from(cfg.target.y));
            let mut hint: Option<RefPoint> = cfg.initial_hint;
            let mut last_bobber_scale: Option<f64> = None;
            let mut prev_center: Option<RefPoint> = None;
            let mut prev_red_center: Option<(f64, f64)> = None;
            let mut moved_since_red_center = false;
            let mut last_sent: Option<(i32, i32)> = None;
            let mut steps = 0usize;
            let mut red_streak = 0usize;
            let mut missing_streak = 0usize;
            let mut on_target_miss_streak = 0usize;
            let mut micro_probe_idx = 0usize;
            let mut clamped_streak = 0usize;
            let mut prev_dist_before_move: Option<f64> = None;
            let mut relaxed_solid_confirm: Option<(usize, (f64, f64))> = None;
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

                // Measure pure-Rust frame-to-frame camera translation (compensates the 70-190 px
                // LMB-hold camera pan and subsequent reticle-follow camera motion).
                let cur_scene = HalfGrayScene::from_bgr_720(view.frame_720());
                let mut excl = [target_xy; 2];
                let excl_slice: &[(f64, f64)] = if let Some(h) = hint {
                    excl[1] = (f64::from(h.x), f64::from(h.y));
                    &excl[..]
                } else {
                    &excl[..1]
                };
                let bg_shift =
                    estimate_scene_translation_px(&prev_aim_scene, &cur_scene, excl_slice, false);
                prev_aim_scene = cur_scene;

                if let Some((sx, sy)) = bg_shift {
                    target_xy = (
                        (target_xy.0 + sx).clamp(0.0, f64::from(REF_WIDTH - 1)),
                        (target_xy.1 + sy).clamp(0.0, f64::from(REF_HEIGHT - 1)),
                    );
                    if let Some(prev_red) = &mut prev_red_center {
                        prev_red.0 += sx;
                        prev_red.1 += sy;
                    }
                    if let Some((_, ref mut prev_solid_xy)) = relaxed_solid_confirm {
                        prev_solid_xy.0 += sx;
                        prev_solid_xy.1 += sy;
                    }
                }

                let fallback_target = RefPoint::new(
                    target_xy.0.round().clamp(0.0, f64::from(REF_WIDTH - 1)) as u32,
                    target_xy.1.round().clamp(0.0, f64::from(REF_HEIGHT - 1)) as u32,
                );
                let probe = probe_cast_reticle_with_scale(
                    vision,
                    &view,
                    hint,
                    fallback_target,
                    provider,
                    last_bobber_scale,
                )?;
                if let Some(sc) = probe.detected_scale {
                    last_bobber_scale = Some(sc);
                }
                let cls = probe.cls;
                let effective_label = effective_reticle_label(&probe, cfg.min_solid_confidence);

                // When the white bobber reticle has already locked `Solid` within `cfg.tolerance_px`
                // of the current target anchor, skip `provider.track_target` so masking the reticle
                // glow around `center` cannot hide the locked fish and hijack `target_xy` onto an
                // adjacent fish before release.
                let locked_solid_on_target = probe.from_white_template
                    && probe.detected_center.is_some_and(|center| {
                        is_reticle_solid_lock(&probe, cfg.min_solid_confidence)
                            && (target_xy.0 - f64::from(center.x))
                                .hypot(target_xy.1 - f64::from(center.y))
                                <= cfg.tolerance_px
                    });

                // Live target tracking (e.g. coastal fish re-detection masking reticle glow).
                if !locked_solid_on_target {
                    if let Some(updated_target) =
                        provider.track_target(&view, probe.detected_center, target_xy)?
                    {
                        target_xy = (f64::from(updated_target.x), f64::from(updated_target.y));
                    }
                }

                // Re-check stop & deadline AFTER capture + vision + classification before
                // acting on the result or committing a cast release.
                if ctx.is_stopped() {
                    return Err(RuntimeError::Stopped(ctx.stop_reason()));
                }
                let trustworthy_red_for_release = effective_label == ReticleClass::Red
                    && is_trustworthy_red_probe(&probe, RED_RETICLE_MIN_CONFIDENCE)
                    && (probe.detected_center.is_some() || !moved_since_red_center);
                if ctx.now() >= deadline {
                    if trustworthy_red_for_release {
                        already_on_red = true;
                    }
                    break FlickCancelReason::Timeout;
                }

                match effective_label {
                    ReticleClass::Red => {
                        prev_center = None;
                        last_sent = None;
                        on_target_miss_streak = 0;
                        relaxed_solid_confirm = None;

                        if let Some(center) = probe.detected_center {
                            missing_streak = 0;
                            moved_since_red_center = false;
                            if let Some(prev_red_aligned) = prev_red_center {
                                if red_push_stalled(prev_red_aligned, center, target_xy) {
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
                                prev_red_center =
                                    Some((f64::from(center.x), f64::from(center.y)));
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
                            prev_red_center = Some((f64::from(center.x), f64::from(center.y)));
                            moved_since_red_center = true;
                            hint = Some(predict_reticle_hint(
                                center,
                                dx,
                                dy,
                                tracker.working().x.working_mickeys_per_px(),
                                tracker.working().y.working_mickeys_per_px(),
                            ));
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
                            relaxed_solid_confirm = None;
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
                        let err_x = target_xy.0 - f64::from(center.x);
                        let err_y = target_xy.1 - f64::from(center.y);
                        let dist = err_x.hypot(err_y);

                        // Consume each emitted move AT MOST ONCE so stationary re-polls
                        // (e.g. `Miss -> Solid`) never double-count the same mouse delta,
                        // deducting background camera pan `bg_shift` from observed travel.
                        if let (Some(prev), Some((sdx, sdy))) =
                            (prev_center.take(), last_sent.take())
                        {
                            let shift = bg_shift.unwrap_or((0.0, 0.0));
                            let travel_x = f64::from(center.x) - f64::from(prev.x) - shift.0;
                            let travel_y = f64::from(center.y) - f64::from(prev.y) - shift.1;
                            let _ = tracker.observe_move_at(sdx, sdy, travel_x, travel_y, prev);

                            let sent_mag = f64::from(sdx).hypot(f64::from(sdy));
                            let travel_mag = travel_x.hypot(travel_y);
                            let no_progress = prev_dist_before_move
                                .take()
                                .is_some_and(|pd| dist >= pd - 2.0);
                            if sent_mag >= CLAMPED_CHECK_MIN_MICKEYS
                                && travel_mag < CLAMPED_MAX_TRAVEL_PX
                                && no_progress
                            {
                                clamped_streak += 1;
                                if clamped_streak >= CLAMPED_ABORT_STREAK {
                                    break FlickCancelReason::OutOfRangeRed;
                                }
                            } else {
                                clamped_streak = 0;
                            }
                        } else {
                            prev_dist_before_move = None;
                        }

                        let solid_ok = is_reticle_solid_lock(&probe, cfg.min_solid_confidence);
                        let needs_two_frame =
                            requires_two_frame_solid_confirm(&probe, cfg.min_solid_confidence);

                        let advance_relaxed_solid =
                            |slot: &mut Option<(usize, (f64, f64))>, c: RefPoint| -> bool {
                                if !needs_two_frame {
                                    *slot = None;
                                    return true;
                                }
                                let next_streak = match *slot {
                                    Some((prev_s, (px, py)))
                                        if (f64::from(c.x) - px).hypot(f64::from(c.y) - py)
                                            <= RELAXED_SOLID_MAX_SHIFT_PX =>
                                    {
                                        prev_s.saturating_add(1)
                                    }
                                    _ => 1,
                                };
                                *slot = Some((next_streak, (f64::from(c.x), f64::from(c.y))));
                                next_streak >= 2
                            };

                        if solid_ok && dist <= cfg.tolerance_px {
                            if advance_relaxed_solid(&mut relaxed_solid_confirm, center) {
                                return Ok(InternalAimExit::CastReleased {
                                    drop_xy: center,
                                    steps,
                                });
                            }
                            // R2: Bright-water / OOD geometric `Solid` requires 2 consecutive
                            // spatially consistent frames (`<= 18 px` bg-aligned) before release.
                            hint = Some(center);
                            if cfg.step_settle_ms > 0 {
                                let settle = Duration::from_millis(cfg.step_settle_ms);
                                min_fresh_after = ctx.now() + settle;
                                ctx.sleep_interruptible(settle)?;
                            }
                            continue;
                        }
                        if !solid_ok {
                            relaxed_solid_confirm = None;
                        }

                        if steps >= cfg.max_steps {
                            break FlickCancelReason::StepLimitReached;
                        }

                        let (mut dx, mut dy) =
                            tracker.plan_move_damped(err_x, err_y, center, max_dx, max_dy);
                        let in_near_miss_zone = !solid_ok && (dist <= 26.0 || (dx == 0 && dy == 0));
                        if in_near_miss_zone {
                            if micro_probe_idx == 0 {
                                on_target_miss_streak += 1;
                                // First near-target `Miss`: if already at `dx==0 && dy==0`, wait
                                // one stationary settle frame (avoiding premature jump on 1-frame
                                // `Miss -> Solid` transition); otherwise emit the final center step.
                                // On the second consecutive near-target `Miss` (including residual
                                // 1..26 px errors), begin 6-direction 16 px MicroProbing.
                                if on_target_miss_streak >= 2 {
                                    while micro_probe_idx < MICRO_PROBE_OFFSETS_PX.len() {
                                        let (ox, oy) = MICRO_PROBE_OFFSETS_PX[micro_probe_idx];
                                        micro_probe_idx += 1;
                                        let probe_ex = (target_xy.0 + ox) - f64::from(center.x);
                                        let probe_ey = (target_xy.1 + oy) - f64::from(center.y);
                                        let (pdx, pdy) =
                                            tracker.plan_move(probe_ex, probe_ey, max_dx, max_dy);
                                        if pdx != 0 || pdy != 0 {
                                            dx = pdx;
                                            dy = pdy;
                                            break;
                                        }
                                    }
                                }
                            } else if micro_probe_idx < MICRO_PROBE_OFFSETS_PX.len() {
                                while micro_probe_idx < MICRO_PROBE_OFFSETS_PX.len() {
                                    let (ox, oy) = MICRO_PROBE_OFFSETS_PX[micro_probe_idx];
                                    micro_probe_idx += 1;
                                    let probe_ex = (target_xy.0 + ox) - f64::from(center.x);
                                    let probe_ey = (target_xy.1 + oy) - f64::from(center.y);
                                    let (pdx, pdy) =
                                        tracker.plan_move(probe_ex, probe_ey, max_dx, max_dy);
                                    if pdx != 0 || pdy != 0 {
                                        dx = pdx;
                                        dy = pdy;
                                        break;
                                    }
                                }
                            } else {
                                // All 6 probe directions exhausted while still `Miss` near target.
                                break FlickCancelReason::OnTargetMiss;
                            }
                        } else if dist > 32.0 {
                            micro_probe_idx = 0;
                            on_target_miss_streak = 0;
                        }

                        if dx == 0 && dy == 0 {
                            if solid_ok {
                                if advance_relaxed_solid(&mut relaxed_solid_confirm, center) {
                                    return Ok(InternalAimExit::CastReleased {
                                        drop_xy: center,
                                        steps,
                                    });
                                }
                                hint = Some(center);
                                if cfg.step_settle_ms > 0 {
                                    let settle = Duration::from_millis(cfg.step_settle_ms);
                                    min_fresh_after = ctx.now() + settle;
                                    ctx.sleep_interruptible(settle)?;
                                }
                                continue;
                            }
                            if micro_probe_idx >= MICRO_PROBE_OFFSETS_PX.len() {
                                break FlickCancelReason::OnTargetMiss;
                            }
                            if cfg.step_settle_ms > 0 {
                                let settle = Duration::from_millis(cfg.step_settle_ms);
                                min_fresh_after = ctx.now() + settle;
                                ctx.sleep_interruptible(settle)?;
                            }
                            continue;
                        }
                        relaxed_solid_confirm = None;
                        ctx.move_rel(dx, dy, &frame)?;
                        let move_at = ctx.now();
                        let settle = Duration::from_millis(cfg.step_settle_ms);
                        min_fresh_after = move_at + settle;
                        prev_center = Some(center);
                        prev_dist_before_move = Some(dist);
                        last_sent = Some((dx, dy));
                        hint = Some(predict_reticle_hint(
                            center,
                            dx,
                            dy,
                            tracker.working().x.working_mickeys_per_px(),
                            tracker.working().y.working_mickeys_per_px(),
                        ));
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
                        relaxed_solid_confirm = None;
                        missing_streak += 1;
                        if missing_streak >= missing_limit {
                            break FlickCancelReason::ReticleLost;
                        }
                        if steps == 0 && (2..=4).contains(&missing_streak) {
                            // Near-shore grass/eaves can occlude the initial reticle; apply
                            // MaaPetit's 3-step progressive reveal (35, 50, 70 px = 155 px total)
                            // upward into open water before giving up.
                            let reveal_px = match missing_streak {
                                2 => 35.0,
                                3 => 50.0,
                                _ => 70.0,
                            };
                            let gy = tracker.working().y.working_mickeys_per_px();
                            let nudge_dy = -((reveal_px * gy).round() as i32).clamp(20, max_dy);
                            ctx.move_rel(0, nudge_dy, &frame)?;
                            hint = None;
                            let move_at = ctx.now();
                            let settle = Duration::from_millis(cfg.step_settle_ms);
                            min_fresh_after = move_at + settle;
                            if !settle.is_zero() {
                                ctx.sleep_interruptible(settle)?;
                            }
                            continue;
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
            // dry shore via `execute_scaled_cancel_pull` and require a settled causal frame
            // before accepting `Red`.
            if !on_red && cfg.cancel_pull_steps > 0 {
                let pull_fallback = RefPoint::new(
                    target_xy.0.round().clamp(0.0, f64::from(REF_WIDTH - 1)) as u32,
                    target_xy.1.round().clamp(0.0, f64::from(REF_HEIGHT - 1)) as u32,
                );
                on_red = execute_scaled_cancel_pull(
                    ctx,
                    vision,
                    provider,
                    &mut last_frame,
                    hint,
                    pull_fallback,
                    target_xy.0,
                    cfg.cancel_pull_dx,
                    cfg.cancel_pull_dy,
                    tracker.working().x.working_mickeys_per_px(),
                    tracker.working().y.working_mickeys_per_px(),
                    cfg.cancel_pull_steps,
                    cfg.step_settle_ms,
                    cfg.min_solid_confidence,
                    frame_timeout,
                    last_bobber_scale,
                )?;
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
            tracing::info!(
                drop_x = drop_xy.x,
                drop_y = drop_xy.y,
                steps,
                calibration_saved,
                "aim_cast_released (direct_flick)"
            );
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
            guard.note_cancelled_reason(reason.as_str());
            tracing::info!(
                reason = reason.as_str(),
                on_red,
                steps,
                "aim_cancelled (direct_flick)"
            );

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

//! Stage 2 PR-7b `PredictiveFlickAimStrategy` (40 px quick release, predictive lead constrained
//! to 16:9 dual-bank perspective reach & water safety, `PondPatrolTracker` handoff,
//! `PondResponseModel` stepped gain/latency feedback, fail-closed cancel/retract, and post-cast
//! ripple/fish escape monitoring).
//!
//! ## Hard Invariants Enforced
//! - **3D Zero `MoveAbs`**: Runs strictly inside RAII [`TaskContext::with_mouse_left_held`] and
//!   steers exclusively via clamped [`TaskContext::move_rel`] packets.
//! - **Fail-Closed Cancel & Calibration Isolation**: Cancelled / `Red` / timeout attempts discard
//!   working calibration and response updates, verify idle HUD on causal post-release frames, and
//!   fail closed if active line retraction fails.
//! - **Zero Disk Writes in ReadOnly/MemoryOnly**: Persistence flows strictly through PR-6's
//!   [`AdaptiveFlickTracker`] + `CalibrationStore`.

use crate::game::{RefPoint, REF_HEIGHT, REF_WIDTH};
use crate::platform::PlatformError;
use crate::runtime::{
    RuntimeError, TaskContext, DEFAULT_INTENT_TTL, MAX_MOVE_REL_DX, MAX_MOVE_REL_DY,
};
use crate::tasks::fishing::ai::{
    classify_water_lighting, FishDetOptions, FishDetection, InlandSegResult, ReticleClass,
    WaterLighting,
};
use crate::tasks::fishing::calibration::AdaptiveFlickTracker;
use crate::tasks::fishing::cast::{
    effective_reticle_label, execute_scaled_cancel_pull, is_reticle_solid_lock,
    is_trustworthy_red_probe, predict_reticle_hint, probe_cast_reticle_with_scale,
    red_push_stalled, requires_two_frame_solid_confirm, FlickCancelReason, FlickCastConfig,
    FlickCastOutcome, ReticleClassifier, CLAMPED_ABORT_STREAK, CLAMPED_CHECK_MIN_MICKEYS,
    CLAMPED_MAX_TRAVEL_PX, MICRO_PROBE_OFFSETS_PX, RED_RETICLE_MIN_CONFIDENCE,
    RELAXED_SOLID_MAX_SHIFT_PX,
};
use crate::tasks::fishing::guard::{
    resolve_stamina_emit_block, FishingStopGuard, TargetFishQuality,
};
use crate::tasks::fishing::rod::{
    current_or_fresh_frame, is_settled_idle_hud, retract_cast_and_wait_with_guard,
    sleep_and_capture_settled_after,
};
use crate::tasks::fishing::vision::{FishingVision, StaminaVision};
use crate::tasks::pond::response::{PondResponseModel, DEFAULT_RESPONSE_DELAY_S};
use crate::tasks::pond::runner::{
    build_pond_fish_hud_mask, PondAiBackend, PondAimStrategy, POND_FISH_CONF_THRESHOLD,
    POND_GOLD_CONF_THRESHOLD,
};
use crate::tasks::pond::target::{
    bank_offset, clamp_point_to_pond_cast_reach, safe_lead_in_water, within_pond_cast_reach,
    SAFE_LEAD_WATER_MARGIN_PX,
};
use crate::tasks::pond::tracker::{
    estimate_scene_translation_px, HalfGrayScene, PatrolHandoff, PondMotionPredictor,
    PondPatrolTracker, POND_DEFAULT_MAX_LEAD_PX, POND_MIN_SWIM_SPEED_PX_S,
};
use crate::vision::cv::{BgrImage, FrameView};
use serde::{Deserialize, Serialize};
use std::time::{Duration, Instant};

/// PR-7b pond quick-release tolerance radius (`40 px` in canonical `1280×720` space, aligned with
/// `coastal_vision.py::_POND_RELEASE_TOLERANCE_PX`).
pub const POND_QUICK_RELEASE_TOLERANCE_PX: f64 = 40.0;

/// Default snap radius (720p px) for re-associating the tracked target fish on aiming frames.
pub const POND_TARGET_SNAP_RADIUS_PX: f64 = 160.0;

/// Default maximum split packets emitted by [`PondResponseModel::plan_command`] in one servo step.
pub const POND_MAX_SPLIT_PACKETS: usize = 3;

/// Maximum observation frame age permitted when deciding to release a cast (`250 ms`, aligned
/// with `DEFAULT_INTENT_TTL`). Prevents stale `Solid` decisions after slow inference spikes.
pub const MAX_RELEASE_DECISION_FRAME_AGE: Duration = DEFAULT_INTENT_TTL;
/// Maximum observation frame age permitted for intermediate relative steering steps (`600 ms`,
/// well inside `MOVE_REL_CONTINUATION_TTL = 1500 ms`); steering frames older than `250 ms` skip
/// calibration updates and require a fast local-hint fresh re-capture before cast release.
const MAX_STEERING_DECISION_FRAME_AGE: Duration = Duration::from_millis(600);
/// Widened snap radius on Aim poll 1 to absorb the 70–190 px LMB-hold camera pan.
const AIM_FIRST_POLL_SNAP_RADIUS_PX: f64 = 230.0;
/// Maximum distance between a `Solid` white reticle and the background-aligned fish anchor to
/// grant `HiddenLock` exemption when the bright white bobber glow occludes the dark fish shadow.
const HIDDEN_LOCK_ANCHOR_RADIUS_PX: f64 = 32.0;
/// Maximum camera drift allowed under `HiddenLock` (prevents false locks during large camera pans).
const HIDDEN_LOCK_MAX_BG_DRIFT_PX: f64 = 25.0;
/// Aim water-mask cache bounds (refreshes once on Aim poll 1, then reuses while camera is locked).
const AIM_SEG_CACHE_MAX_AGE: Duration = Duration::from_millis(450);
const AIM_SEG_CACHE_MAX_SHIFT_PX: f64 = 6.0;
const AIM_SEG_CACHE_MIN_CLEARANCE_PX: f64 = 28.0;

/// Required continuous water margin (`10.0 px` in 720p space) for predictive lead rays and any
/// predicted landing point carrying a non-zero lead vector.
pub const PREDICTED_LEAD_WATER_MARGIN_PX: f64 = SAFE_LEAD_WATER_MARGIN_PX;

/// Required continuous water margin (`4.0 px` in 720p space) around both the final unled
/// predicted landing point and the actual reticle center at cast release.
pub const RELEASE_WATER_MARGIN_PX: f64 = 4.0;

/// Maximum elapsed time (`250 ms`) a missed fish detection may retain an active predictive velocity
/// before requiring re-association.
const MAX_MISSED_FISH_LEAD_AGE: Duration = Duration::from_millis(250);
/// Maximum accumulated camera shift (`20.0 px`) across missed fish frames before clearing lead.
const MAX_MISSED_FISH_BG_DRIFT_PX: f64 = 20.0;

/// Post-cast escape monitor timing & proximity constants (aligned with `inland_lake_fishing.py`).
pub const RIPPLE_SPLASH_END_MS: u64 = 1_350;
pub const ESCAPE_STALE_CHECK_AFTER_MS: u64 = 7_500;
pub const ESCAPE_FISH_CHECK_INTERVAL_MS: u64 = 350;
pub const ESCAPE_CHECK_RADIUS_PX: f64 = 105.0;
pub const ESCAPE_FLICK_BOBBER_MAX_OFFSET_PX: f64 = 65.0;
pub const ESCAPE_STALE_RADIUS_PX: f64 = 75.0;
pub const ESCAPE_APPROACHING_MAX_RADIUS_PX: f64 = 165.0;
pub const ESCAPE_APPROACHING_MIN_STEP_PX: f64 = 12.0;
/// Weak fish-shadow confidence threshold for single-pass WaitBite escape veto (`0.16`).
pub const WEAK_SHADOW_CONF_THRESHOLD: f32 = 0.16;
/// Extended grace window when a weak (`0.16..0.35`) fish shadow remains near the bobber (`11.5 s`).
pub const WEAK_SHADOW_EMPTY_GRACE_MS: u64 = 11_500;
/// Extended post-ripple grace window when a weak fish shadow remains near the bobber (`12.5 s`).
pub const WEAK_SHADOW_POST_RIPPLE_GRACE_MS: u64 = 12_500;
const ESCAPE_BOBBER_REANCHOR_MAX_JUMP_PX: f64 = 45.0;
/// Minimum camera translation (720p px) during WaitBite that triggers fresh water segmentation (RRR1).
const WAIT_BITE_RESEGMENT_SHIFT_PX: f64 = 6.0;
/// Minimum changed-pixel ratio (outside bobber/HUD/player exclusions) triggering WaitBite
/// re-segmentation when zoom or shoreline shift lacks pure translational texture (RRR1).
const WAIT_BITE_RESEGMENT_CHANGE_RATIO: f64 = 0.015;
/// Per-pixel grayscale delta threshold for WaitBite viewpoint-change detection (RRR1).
const WAIT_BITE_RESEGMENT_PIXEL_DIFF: u8 = 18;

/// Tuning parameters for [`PredictiveFlickAimStrategy`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PredictiveFlickConfig {
    /// Quick-release Euclidean tolerance around the predicted landing point (`40.0 px` default).
    pub quick_release_tolerance_px: f64,
    /// Maximum predictive lead magnitude ahead of the fish center (`55.0 px` default).
    pub max_lead_px: f64,
    /// Minimum fish speed (`720p px/s`) considered active swimming.
    pub min_swim_speed_px_s: f64,
    /// Default session response latency fallback (seconds) before live samples arrive.
    pub default_response_delay_s: f64,
    /// Target fish re-association snap radius during live aiming (720p px).
    pub target_snap_radius_px: f64,
    /// Maximum relative mouse split packets per servo step.
    pub max_split_packets: usize,
    /// Constrain predicted lead strictly inside `seg.water_mask` with a 10 px safety margin.
    pub require_water_safe_lead: bool,
    /// Require reticle center to lie inside [`within_pond_cast_reach`] before releasing cast.
    pub require_reach_on_release: bool,
}

impl Default for PredictiveFlickConfig {
    fn default() -> Self {
        Self {
            quick_release_tolerance_px: POND_QUICK_RELEASE_TOLERANCE_PX,
            max_lead_px: POND_DEFAULT_MAX_LEAD_PX,
            min_swim_speed_px_s: POND_MIN_SWIM_SPEED_PX_S,
            default_response_delay_s: DEFAULT_RESPONSE_DELAY_S,
            target_snap_radius_px: POND_TARGET_SNAP_RADIUS_PX,
            max_split_packets: POND_MAX_SPLIT_PACKETS,
            require_water_safe_lead: true,
            require_reach_on_release: true,
        }
    }
}

/// Metadata synced from a released predictive cast to post-cast `WaitBite` escape monitoring.
#[derive(Debug, Clone, PartialEq)]
pub struct CastEscapeContext {
    pub drop_xy: RefPoint,
    pub predicted_target_xy: (f64, f64),
    pub last_fish_xy: (f64, f64),
    pub fish_velocity: Option<(f64, f64)>,
    pub target_is_gold: bool,
    pub resume_after_ripple: bool,
}

/// Diagnostic summary of the most recent [`PredictiveFlickAimStrategy`] attempt.
#[derive(Debug, Clone, PartialEq)]
pub struct LastPredictiveAimSummary {
    pub handoff: Option<PatrolHandoff>,
    pub predicted_target_xy: (f64, f64),
    pub raw_lead_px: (f64, f64),
    pub safe_lead_px: (f64, f64),
    pub quick_released: bool,
}

/// Stage 2 PR-7b predictive flick aiming strategy implementing [`PondAimStrategy`].
///
/// Maintains a [`PondPatrolTracker`] (with embedded [`PondResponseModel`]) across patrol,
/// approach, and aiming frames, seamlessly handing off tracked fish velocities into a 40 px
/// quick-release servo constrained to 16:9 dual-bank reach and water safety.
#[derive(Debug, Clone)]
pub struct PredictiveFlickAimStrategy {
    cfg: PredictiveFlickConfig,
    patrol_tracker: PondPatrolTracker,
    last_escape_ctx: Option<CastEscapeContext>,
    last_release_seg: Option<InlandSegResult>,
    last_release_scene: Option<HalfGrayScene>,
    last_summary: Option<LastPredictiveAimSummary>,
    saved_reticle_lost_diag: bool,
}

impl Default for PredictiveFlickAimStrategy {
    fn default() -> Self {
        Self::new(PredictiveFlickConfig::default())
    }
}

impl PredictiveFlickAimStrategy {
    pub fn new(cfg: PredictiveFlickConfig) -> Self {
        Self {
            patrol_tracker: PondPatrolTracker::with_default_delay(
                cfg.min_swim_speed_px_s,
                cfg.default_response_delay_s,
            ),
            cfg,
            last_escape_ctx: None,
            last_release_seg: None,
            last_release_scene: None,
            last_summary: None,
            saved_reticle_lost_diag: false,
        }
    }

    pub fn config(&self) -> PredictiveFlickConfig {
        self.cfg
    }

    pub fn patrol_tracker(&self) -> &PondPatrolTracker {
        &self.patrol_tracker
    }

    pub fn patrol_tracker_mut(&mut self) -> &mut PondPatrolTracker {
        &mut self.patrol_tracker
    }

    pub fn response_model(&self) -> &PondResponseModel {
        self.patrol_tracker.response()
    }

    pub fn response_model_mut(&mut self) -> &mut PondResponseModel {
        self.patrol_tracker.response_mut()
    }

    pub fn last_summary(&self) -> Option<&LastPredictiveAimSummary> {
        self.last_summary.as_ref()
    }

    /// Decision-frame water segmentation from the most recent released cast (RRR1).
    pub fn last_release_seg(&self) -> Option<&InlandSegResult> {
        self.last_release_seg.as_ref()
    }

    /// Half-resolution grayscale scene from the most recent released cast (RRR1).
    pub fn last_release_scene(&self) -> Option<&HalfGrayScene> {
        self.last_release_scene.as_ref()
    }
}

enum InternalPredictiveExit {
    CastReleased {
        drop_xy: RefPoint,
        predicted_target_xy: (f64, f64),
        last_fish_xy: (f64, f64),
        fish_velocity: Option<(f64, f64)>,
        raw_lead_px: (f64, f64),
        safe_lead_px: (f64, f64),
        handoff: Option<PatrolHandoff>,
        release_seg: Option<InlandSegResult>,
        release_scene: Option<HalfGrayScene>,
        steps: usize,
        quick_released: bool,
    },
    Cancelled {
        reason: FlickCancelReason,
        on_red: bool,
        steps: usize,
        predicted_target_xy: (f64, f64),
        raw_lead_px: (f64, f64),
        safe_lead_px: (f64, f64),
        handoff: Option<PatrolHandoff>,
    },
}

fn seg_has_valid_water_mask(seg: &InlandSegResult) -> bool {
    if seg.water_px == 0 || seg.width == 0 || seg.height == 0 {
        return false;
    }
    let Some(expected) = (seg.width as usize).checked_mul(seg.height as usize) else {
        return false;
    };
    if seg.water_mask.len() != expected {
        return false;
    }
    seg.water_mask.iter().any(|&v| v > 0)
}

/// Fail-closed check verifying that `(x_ref, y_ref)` in `1280×720` space lies on an observed wet
/// pixel surrounded by a continuous water core of half-width `margin_px` (rejecting missing,
/// malformed, or all-land masks and points within `margin_px` of dry shoreline or frame borders).
fn point_is_safe_water_with_margin(
    seg: &InlandSegResult,
    x_ref: f64,
    y_ref: f64,
    margin_px: f64,
) -> bool {
    if !seg_has_valid_water_mask(seg)
        || !x_ref.is_finite()
        || !y_ref.is_finite()
        || !margin_px.is_finite()
        || margin_px < 0.0
    {
        return false;
    }
    if !(0.0..f64::from(REF_WIDTH)).contains(&x_ref)
        || !(0.0..f64::from(REF_HEIGHT)).contains(&y_ref)
    {
        return false;
    }
    let w = seg.width as usize;
    let h = seg.height as usize;
    let sx = (x_ref * (w as f64) / f64::from(REF_WIDTH)).floor() as isize;
    let sy = (y_ref * (h as f64) / f64::from(REF_HEIGHT)).floor() as isize;
    if sx < 0 || sy < 0 || sx >= w as isize || sy >= h as isize {
        return false;
    }
    if seg.water_mask[(sy as usize) * w + (sx as usize)] == 0 {
        return false;
    }
    let rx = ((margin_px * (w as f64) / f64::from(REF_WIDTH)).round() as isize).max(1);
    let ry = ((margin_px * (h as f64) / f64::from(REF_HEIGHT)).round() as isize).max(1);
    if sx < rx || sy < ry || sx >= (w as isize) - rx || sy >= (h as isize) - ry {
        return false;
    }
    let x0 = (sx - rx) as usize;
    let x1 = (sx + rx + 1) as usize;
    let y0 = (sy - ry) as usize;
    let y1 = (sy + ry + 1) as usize;
    for y in y0..y1 {
        let row = &seg.water_mask[y * w..(y + 1) * w];
        if row[x0..x1].iter().any(|&v| v == 0) {
            return false;
        }
    }
    true
}

/// Compute a safe predicted landing coordinate `(tx, ty)` and applied `(safe_lx, safe_ly)` lead,
/// strictly constrained inside 16:9 dual-bank [`within_pond_cast_reach`] and observed pond water:
/// - Any non-zero predictive lead path and final led landing point must retain a full
///   [`PREDICTED_LEAD_WATER_MARGIN_PX`] (`10.0 px`) continuous water margin (falling back to zero
///   lead if reach clamping reduces water clearance below `10.0 px`).
/// - Stationary / unled landing points must retain at least [`RELEASE_WATER_MARGIN_PX`] (`4.0 px`)
///   continuous water margin around the center pixel.
///
/// Fails closed (`None`) when `require_water_safe_lead` is enabled and `seg` lacks a valid water
/// mask or no final target satisfies both reach and water-margin constraints.
pub fn compute_safe_predicted_target(
    fish_xy: (f64, f64),
    raw_ahead: (f64, f64),
    seg: &InlandSegResult,
    require_water_safe_lead: bool,
) -> Option<((f64, f64), (f64, f64))> {
    if !fish_xy.0.is_finite() || !fish_xy.1.is_finite() {
        return None;
    }
    let has_water_mask = seg_has_valid_water_mask(seg);
    if require_water_safe_lead && !has_water_mask {
        return None;
    }

    let safe_lead = if has_water_mask && require_water_safe_lead {
        safe_lead_in_water(
            Some(&seg.water_mask),
            seg.width,
            seg.height,
            fish_xy.0,
            fish_xy.1,
            raw_ahead,
        )
    } else if raw_ahead.0.is_finite() && raw_ahead.1.is_finite() {
        raw_ahead
    } else {
        (0.0, 0.0)
    };

    let has_lead = safe_lead.0.hypot(safe_lead.1) >= 1e-6;
    if has_lead {
        let clamped =
            clamp_point_to_pond_cast_reach(fish_xy, (fish_xy.0 + safe_lead.0, fish_xy.1 + safe_lead.1));
        let final_x = clamped.0.clamp(0.0, f64::from(REF_WIDTH - 1));
        let final_y = clamped.1.clamp(0.0, f64::from(REF_HEIGHT - 1));
        if within_pond_cast_reach(final_x, final_y)
            && (!require_water_safe_lead
                || point_is_safe_water_with_margin(
                    seg,
                    final_x,
                    final_y,
                    PREDICTED_LEAD_WATER_MARGIN_PX,
                ))
        {
            return Some(((final_x, final_y), (final_x - fish_xy.0, final_y - fish_xy.1)));
        }
    }

    // Zero-lead fallback (stationary fish, bank-clamped lead, or reach-clamped lead that lost
    // full 10 px water clearance): apply optional water-ward bank nudge and verify 4 px margin.
    let mut cand_x = fish_xy.0;
    let mut cand_y = fish_xy.1;
    if has_water_mask {
        if let Some((bdx, bdy)) =
            bank_offset(&seg.water_mask, seg.width, seg.height, fish_xy.0, fish_xy.1)
        {
            let nx = cand_x + f64::from(bdx);
            let ny = cand_y + f64::from(bdy);
            if within_pond_cast_reach(nx, ny)
                && point_is_safe_water_with_margin(seg, nx, ny, RELEASE_WATER_MARGIN_PX)
            {
                cand_x = nx;
                cand_y = ny;
            }
        }
    }

    let clamped = clamp_point_to_pond_cast_reach(fish_xy, (cand_x, cand_y));
    let final_x = clamped.0.clamp(0.0, f64::from(REF_WIDTH - 1));
    let final_y = clamped.1.clamp(0.0, f64::from(REF_HEIGHT - 1));
    if !within_pond_cast_reach(final_x, final_y) {
        return None;
    }
    if require_water_safe_lead
        && !point_is_safe_water_with_margin(seg, final_x, final_y, RELEASE_WATER_MARGIN_PX)
    {
        return None;
    }
    Some(((final_x, final_y), (0.0, 0.0)))
}

fn match_aim_fish(
    fishes: &[FishDetection],
    anchor: (f64, f64),
    is_gold: bool,
    target_quality: TargetFishQuality,
    snap_radius_px: f64,
) -> Option<FishDetection> {
    fishes
        .iter()
        .filter(|f| {
            f.cx.is_finite()
                && f.cy.is_finite()
                && f.is_gold == is_gold
                && target_quality.matches_detection(f)
                && (f.cx - anchor.0).hypot(f.cy - anchor.1) <= snap_radius_px
        })
        .min_by(|a, b| {
            let da = (a.cx - anchor.0).hypot(a.cy - anchor.1);
            let db = (b.cx - anchor.0).hypot(b.cy - anchor.1);
            da.total_cmp(&db)
        })
        .cloned()
}

fn detect_aim_fishes(
    backend: &mut dyn PondAiBackend,
    bgr_720: &BgrImage,
    seg: &InlandSegResult,
    exclude_xy: Option<(f64, f64)>,
    known_lighting: Option<WaterLighting>,
) -> Result<Vec<FishDetection>, RuntimeError> {
    let hud = build_pond_fish_hud_mask(bgr_720);
    let water_opt = if seg.water_px > 0 {
        Some(seg.water_mask.as_slice())
    } else {
        None
    };
    let opts = FishDetOptions {
        conf_fish: POND_FISH_CONF_THRESHOLD,
        conf_gold: POND_GOLD_CONF_THRESHOLD,
        hud_mask: Some(&hud),
        water_mask: water_opt,
        max_water_dist_px: water_opt.map(|_| 28.0),
        exclude_xy,
        // Tight bobber-icon exclusion (`28×24 px`) instead of player-sprite `78×54 px`:
        // masks the 20×28 px bright bobber icon itself while never erasing a real fish shadow
        // sitting `>= 32 px` inside the aiming ring (e.g. `476_1.png` at 34 px).
        exclude_rx: 28.0,
        exclude_ry: 24.0,
        ..FishDetOptions::default()
    };
    match known_lighting {
        Some(lighting) => backend.detect_fish_with_lighting(bgr_720, &opts, lighting),
        None => backend.detect_fish(bgr_720, &opts),
    }
    .map_err(|e| RuntimeError::Internal(format!("aim fish_det failed: {e}")))
}

fn detect_escape_fishes_weak(
    backend: &mut dyn PondAiBackend,
    bgr_720: &BgrImage,
    seg: &InlandSegResult,
) -> Result<Vec<FishDetection>, RuntimeError> {
    let hud = build_pond_fish_hud_mask(bgr_720);
    let water_opt = if seg.water_px > 0 {
        Some(seg.water_mask.as_slice())
    } else {
        None
    };
    let opts = FishDetOptions {
        conf_fish: WEAK_SHADOW_CONF_THRESHOLD,
        conf_gold: WEAK_SHADOW_CONF_THRESHOLD,
        hud_mask: Some(&hud),
        water_mask: water_opt,
        max_water_dist_px: water_opt.map(|_| 28.0),
        ..FishDetOptions::default()
    };
    backend
        .detect_fish(bgr_720, &opts)
        .map_err(|e| RuntimeError::Internal(format!("escape fish_det failed: {e}")))
}

fn emit_split_move_rel(
    ctx: &TaskContext,
    frame: &crate::platform::Frame,
    total_dx: i32,
    total_dy: i32,
    max_dx: i32,
    max_dy: i32,
) -> Result<usize, RuntimeError> {
    let lim_x = max_dx.abs().clamp(1, MAX_MOVE_REL_DX);
    let lim_y = max_dy.abs().clamp(1, MAX_MOVE_REL_DY);
    let splits_x = (f64::from(total_dx).abs() / f64::from(lim_x)).ceil() as usize;
    let splits_y = (f64::from(total_dy).abs() / f64::from(lim_y)).ceil() as usize;
    let splits = splits_x.max(splits_y).max(1);
    let mut rem_x = total_dx;
    let mut rem_y = total_dy;
    for i in 0..splits {
        if ctx.is_stopped() {
            return Err(RuntimeError::Stopped(ctx.stop_reason()));
        }
        let left = (splits - i) as i32;
        let step_x = if left <= 1 {
            rem_x
        } else {
            (f64::from(rem_x) / f64::from(left)).round() as i32
        }
        .clamp(-lim_x, lim_x);
        let step_y = if left <= 1 {
            rem_y
        } else {
            (f64::from(rem_y) / f64::from(left)).round() as i32
        }
        .clamp(-lim_y, lim_y);
        if step_x != 0 || step_y != 0 {
            ctx.move_rel(step_x, step_y, frame)?;
        }
        rem_x -= step_x;
        rem_y -= step_y;
    }
    Ok(splits)
}

impl PredictiveFlickAimStrategy {
    #[allow(clippy::too_many_arguments)]
    fn run_predictive_servo(
        &mut self,
        ctx: &TaskContext,
        vision: &FishingVision,
        stamina: &StaminaVision,
        guard: &mut FishingStopGuard,
        mut backend_opt: Option<&mut dyn PondAiBackend>,
        mut classifier_opt: Option<&mut dyn ReticleClassifier>,
        tracker: &mut AdaptiveFlickTracker,
        target: &FishDetection,
        seg: &InlandSegResult,
        cast_cfg: &FlickCastConfig,
        target_quality: TargetFishQuality,
    ) -> Result<FlickCastOutcome, RuntimeError> {
        if ctx.is_stopped() {
            return Err(RuntimeError::Stopped(ctx.stop_reason()));
        }
        if let Some(pre) = guard.pre_emit_guard() {
            pre.check_latched_stamina(ctx, guard)?;
        }
        let frame_timeout = Duration::from_millis(cast_cfg.frame_timeout_ms.max(50));
        let start_frame = current_or_fresh_frame(ctx, frame_timeout)?;
        let start_view = FrameView::new(&start_frame)
            .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;
        guard.check_stamina(ctx, stamina, &start_frame, &start_view)?;

        // R1: Fail closed before pressing LMB when default water-safety gating has a missing,
        // malformed, or all-land segmentation mask.
        if self.cfg.require_water_safe_lead && !seg_has_valid_water_mask(seg) {
            tracker.discard_attempt();
            guard.note_cancelled_reason(FlickCancelReason::OutOfRangeRed.as_str());
            self.last_escape_ctx = None;
            self.last_release_seg = None;
            self.last_release_scene = None;
            self.last_summary = Some(LastPredictiveAimSummary {
                handoff: None,
                predicted_target_xy: (target.cx, target.cy),
                raw_lead_px: (0.0, 0.0),
                safe_lead_px: (0.0, 0.0),
                quick_released: false,
            });
            tracing::info!(
                reason = FlickCancelReason::OutOfRangeRed.as_str(),
                on_red = false,
                steps = 0usize,
                hidden_lock = false,
                "aim_cancelled (predictive_flick: invalid pre-aim water mask)"
            );
            return Ok(FlickCastOutcome::Cancelled {
                reason: FlickCancelReason::OutOfRangeRed,
                on_red: false,
                steps: 0,
            });
        }

        let pre_aim_lighting = classify_water_lighting(
            start_view.frame_720(),
            if seg.water_px > 0 {
                Some(seg.water_mask.as_slice())
            } else {
                None
            },
        );

        let max_dx = cast_cfg.max_dx_per_step.abs().clamp(1, MAX_MOVE_REL_DX);
        let max_dy = cast_cfg.max_dy_per_step.abs().clamp(1, MAX_MOVE_REL_DY);
        let red_limit = cast_cfg.red_cancel_streak.max(1);
        let missing_limit = cast_cfg.missing_cancel_streak.max(1);
        let quick_tol = if self.cfg.quick_release_tolerance_px.is_finite()
            && self.cfg.quick_release_tolerance_px > 0.0
        {
            self.cfg.quick_release_tolerance_px
        } else {
            POND_QUICK_RELEASE_TOLERANCE_PX
        };

        tracker.set_cold_start_client_width(start_frame.width);
        tracker.begin_attempt();
        // Work on an isolated copy of session PondResponseModel so cancelled/Red attempts never
        // pollute latency or stepped mouse gain curves.
        let mut working_response = self.patrol_tracker.response().clone();
        let patrol_snapshot = &self.patrol_tracker;
        let cfg = self.cfg;

        let working_save_reticle_diag =
            !self.saved_reticle_lost_diag && guard.policy().save_safety_diagnostics;
        let mut did_save_reticle_diag = false;

        let aim_res: Result<InternalPredictiveExit, RuntimeError> =
            ctx.with_mouse_left_held(&start_frame, || {
                let hold_at = ctx.now();
                let initial_settle = Duration::from_millis(cast_cfg.initial_appear_wait_ms);
                let mut min_fresh_after = hold_at + initial_settle;
                if !initial_settle.is_zero() {
                    ctx.sleep_interruptible(initial_settle)?;
                }

                let deadline = ctx.now() + Duration::from_millis(cast_cfg.timeout_ms.max(1));
                let mut last_frame = start_frame.clone();
                let mut hint: Option<RefPoint> = cast_cfg.initial_hint;
                /// RR3: Explicit binding between the first emitted steering move and its direct
                /// feedback frame so a lost first feedback can NEVER be backfilled by Move #2+.
                #[derive(Debug, Clone, Copy)]
                enum FirstMoveLatencyState {
                    Idle,
                    AwaitingFeedback { source_captured_at: Instant },
                    Captured {
                        source_captured_at: Instant,
                        feedback_delay_s: f64,
                    },
                    Invalidated,
                }

                let start_scene = HalfGrayScene::from_bgr_720(start_view.frame_720());
                let mut prev_center: Option<RefPoint> = None;
                let mut last_sent: Option<(i32, i32)> = None;
                let mut last_sent_packet: Option<f64> = None;
                let mut prev_red_center: Option<(f64, f64)> = None;
                let mut moved_since_red_center = false;
                let mut first_latency = FirstMoveLatencyState::Idle;
                let mut last_bobber_scale: Option<f64> = None;
                let mut first_poll = true;

                // Aim water-mask cache: refreshed once on Aim poll 1 (catching LMB-hold zoom /
                // shoreline shift, preserving RR1), then reused while camera stays locked.
                struct AimSegCache {
                    seg: InlandSegResult,
                    captured_at: Instant,
                    cum_shift: (f64, f64),
                    shift_valid: bool,
                }
                let mut aim_seg_cache: Option<AimSegCache> = None;

                let mut motion = PondMotionPredictor::with_default_delay(cfg.default_response_delay_s);
                let mut handoff_record = Some(patrol_snapshot.handoff_for_target(
                    target,
                    start_frame.captured_at,
                    cfg.max_lead_px,
                    &mut motion,
                ));
                let mut did_live_handoff = false;
                let mut active_fish_xy = (target.cx, target.cy);
                // Initialize with pre-LMB `start_scene` so Aim poll 1 compensates the 70-190 px
                // LMB-hold camera pan instead of dropping `bg_shift == None`.
                let mut prev_aim_scene: Option<HalfGrayScene> = Some(start_scene.clone());
                let mut prev_fish_at: Option<Instant> = None;
                let mut prev_fish_xy: Option<(f64, f64)> = None;
                let mut cum_bg_since_fish: Option<(f64, f64)> = None;
                // R1: Monotonic anchors since the last genuinely confirmed fish detection
                // (initialized from pre-LMB `start_frame` and updated unconditionally on every
                // poll). `HiddenLock` requires `cum_bg_since_confirmed_fish` to be `Some` (never
                // broken) and within drift & age limits so broken registration chains or large
                // initial pans can NEVER vacuum-pass `HiddenLock`.
                let mut last_confirmed_fish_at: Instant = start_frame.captured_at;
                let mut cum_bg_since_confirmed_fish: Option<(f64, f64)> = Some((0.0, 0.0));
                let mut fish_missed_streak = 0usize;

                let (mut predicted_xy, mut safe_lead_px) =
                    match compute_safe_predicted_target(
                        active_fish_xy,
                        motion.ahead_px,
                        seg,
                        cfg.require_water_safe_lead,
                    ) {
                        Some((pred, safe_l)) => (pred, safe_l),
                        None => (active_fish_xy, (0.0, 0.0)),
                    };
                let mut predicted_target_safe: bool;
                let mut raw_lead_px = motion.ahead_px;

                let mut steps = 0usize;
                let mut red_streak = 0usize;
                let mut missing_streak = 0usize;
                let mut on_target_miss_streak = 0usize;
                let mut micro_probe_idx = 0usize;
                let mut clamped_streak = 0usize;
                let mut prev_dist_before_move: Option<f64> = None;
                let mut stale_frame_streak = 0usize;
                let mut unsafe_target_streak = 0usize;
                let mut relaxed_solid_confirm: Option<(usize, (f64, f64))> = None;
                let mut hidden_lock_confirm_anchor: Option<Instant> = None;
                let mut already_on_red = false;
                let mut used_hidden_lock = false;
                let mut last_seg_ms = 0u64;
                let mut last_det_ms = 0u64;
                let mut last_probe_ms = 0u64;
                let mut last_frame_age_ms = 0u64;
                let mut last_cls_label: &'static str = "none";
                let mut last_cls_conf: f32 = 0.0;
                let mut last_tpl_score: f64 = 0.0;
                let mut last_tpl_xy: Option<RefPoint> = None;
                let mut last_red_cands: usize = 0;
                let mut reticle_lost_detail: &'static str = "none";
                // F3: Compact per-attempt trajectory summary (`probe_0` + up to 4 move/shift steps)
                // so real-machine logs immediately distinguish vision miss vs zero mouse response.
                let mut first_probe_xy: Option<RefPoint> = None;
                let mut last_bg_shift_px: Option<(f64, f64)> = None;
                let mut move_trace: Vec<String> = Vec::with_capacity(4);

                let max_polls = cast_cfg.max_steps.saturating_mul(4).saturating_add(16);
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

                    let cur_scene = HalfGrayScene::from_bgr_720(view.frame_720());
                    let mut excl_buf = [active_fish_xy; 2];
                    let excl_slice: &[(f64, f64)] = if let Some(h) = hint {
                        excl_buf[1] = (f64::from(h.x), f64::from(h.y));
                        &excl_buf[..]
                    } else {
                        &excl_buf[..1]
                    };
                    let bg_shift = prev_aim_scene.as_ref().and_then(|prev_s| {
                        estimate_scene_translation_px(prev_s, &cur_scene, excl_slice, false)
                    });
                    if bg_shift.is_some() {
                        last_bg_shift_px = bg_shift;
                    }
                    // R5: Accumulate background translation across any missed-fish frames since
                    // the last valid fish detection; drop accumulator on registration failure.
                    if prev_fish_xy.is_some() {
                        cum_bg_since_fish = match (cum_bg_since_fish, bg_shift) {
                            (Some((cx, cy)), Some((sx, sy))) => Some((cx + sx, cy + sy)),
                            _ => None,
                        };
                    }
                    cum_bg_since_confirmed_fish = match (cum_bg_since_confirmed_fish, bg_shift) {
                        (Some((cx, cy)), Some((sx, sy))) => Some((cx + sx, cy + sy)),
                        _ => None,
                    };

                    let expected_anchor = match (prev_fish_xy, cum_bg_since_fish, bg_shift) {
                        (Some(pf), Some((cx, cy)), _) => (
                            (pf.0 + cx).clamp(0.0, f64::from(REF_WIDTH - 1)),
                            (pf.1 + cy).clamp(0.0, f64::from(REF_HEIGHT - 1)),
                        ),
                        (_, _, Some((sx, sy))) => (
                            (active_fish_xy.0 + sx).clamp(0.0, f64::from(REF_WIDTH - 1)),
                            (active_fish_xy.1 + sy).clamp(0.0, f64::from(REF_HEIGHT - 1)),
                        ),
                        _ => active_fish_xy,
                    };

                    // Probe the cast reticle FIRST so its bright white bobber center can be masked
                    // out of `detect_aim_fishes` (`exclude_xy`) and used for `HiddenLock` exemption
                    // when the white ring directly covers the dark fish shadow.
                    let probe_fallback = RefPoint::new(
                        expected_anchor
                            .0
                            .round()
                            .clamp(0.0, f64::from(REF_WIDTH - 1)) as u32,
                        expected_anchor
                            .1
                            .round()
                            .clamp(0.0, f64::from(REF_HEIGHT - 1)) as u32,
                    );
                    let probe_t0 = Instant::now();
                    let probe = match (&mut backend_opt, &mut classifier_opt) {
                        (Some(b), _) => probe_cast_reticle_with_scale(
                            vision,
                            &view,
                            hint,
                            probe_fallback,
                            b.reticle_classifier(),
                            last_bobber_scale,
                        ),
                        (None, Some(c)) => probe_cast_reticle_with_scale(
                            vision,
                            &view,
                            hint,
                            probe_fallback,
                            *c,
                            last_bobber_scale,
                        ),
                        (None, None) => {
                            return Err(RuntimeError::Internal(
                                "predictive aim missing reticle classifier".into(),
                            ));
                        }
                    }?;
                    last_probe_ms = probe_t0.elapsed().as_millis() as u64;
                    last_cls_label = probe.cls.label.as_str();
                    last_cls_conf = probe.cls.confidence;
                    last_tpl_score = probe.best_tpl_score;
                    last_tpl_xy = probe.best_tpl_xy;
                    last_red_cands = probe.red_cands_count;
                    if let Some(sc) = probe.detected_scale {
                        last_bobber_scale = Some(sc);
                    }
                    // Always preserve detected reticle center as next local-window `hint` even if
                    // this poll later skips steering due to a slow-inference frame_age spike.
                    if let Some(c) = probe.detected_center {
                        if first_probe_xy.is_none() {
                            first_probe_xy = Some(c);
                        }
                        hint = Some(c);
                    }
                    let cls = probe.cls;
                    let solid_ok =
                        is_reticle_solid_lock(&probe, cast_cfg.min_solid_confidence);
                    let effective_label =
                        effective_reticle_label(&probe, cast_cfg.min_solid_confidence);

                    // RR1: Align water mask evidence strictly to the current decision frame.
                    // With a full backend attached, segment the live Aim view on poll 1 (water-only,
                    // skipping `refine_white_line_cv`), then reuse the cached Aim water mask while
                    // camera shift <= 6 px, age < 450 ms, and target clearance >= 28 px.
                    let mut live_seg_owned: Option<InlandSegResult> = None;
                    let mut live_seg_shift: (f64, f64) = (0.0, 0.0);
                    let mut standalone_water_shift: Option<(f64, f64)> = None;
                    let mut fish_associated_this_frame = false;
                    let mut target_trustworthy = backend_opt.is_none();

                    if let Some(backend) = backend_opt.as_deref_mut() {
                        // Update cached Aim segmentation shift tracker.
                        let can_reuse_cached = if let Some(ref mut cache) = aim_seg_cache {
                            match bg_shift {
                                Some((sx, sy)) if cache.shift_valid => {
                                    cache.cum_shift.0 += sx;
                                    cache.cum_shift.1 += sy;
                                }
                                _ => {
                                    cache.shift_valid = false;
                                }
                            }
                            let age = frame
                                .captured_at
                                .saturating_duration_since(cache.captured_at);
                            let drift = cache.cum_shift.0.hypot(cache.cum_shift.1);
                            cache.shift_valid
                                && drift <= AIM_SEG_CACHE_MAX_SHIFT_PX
                                && age < AIM_SEG_CACHE_MAX_AGE
                                && point_is_safe_water_with_margin(
                                    &cache.seg,
                                    expected_anchor.0 - cache.cum_shift.0,
                                    expected_anchor.1 - cache.cum_shift.1,
                                    AIM_SEG_CACHE_MIN_CLEARANCE_PX,
                                )
                        } else {
                            false
                        };

                        if can_reuse_cached {
                            last_seg_ms = 0;
                            if let Some(ref cache) = aim_seg_cache {
                                live_seg_shift = cache.cum_shift;
                            }
                        } else {
                            let seg_t0 = Instant::now();
                            let fresh_seg = backend
                                .segment_inland_water_only(view.frame_720())
                                .map_err(|e| {
                                    RuntimeError::Internal(format!("aim inland_seg failed: {e}"))
                                })?;
                            last_seg_ms = seg_t0.elapsed().as_millis() as u64;
                            aim_seg_cache = Some(AimSegCache {
                                seg: fresh_seg,
                                captured_at: frame.captured_at,
                                cum_shift: (0.0, 0.0),
                                shift_valid: true,
                            });
                            live_seg_shift = (0.0, 0.0);
                        }
                        let decision_seg_ref = &aim_seg_cache
                            .as_ref()
                            .expect("aim_seg_cache populated")
                            .seg;

                        let det_exclude = probe
                            .detected_center
                            .filter(|_| probe.from_white_template)
                            .map(|c| (f64::from(c.x), f64::from(c.y)));
                        let det_t0 = Instant::now();
                        let aim_fishes = detect_aim_fishes(
                            backend,
                            view.frame_720(),
                            decision_seg_ref,
                            det_exclude,
                            Some(pre_aim_lighting),
                        )?;
                        last_det_ms = det_t0.elapsed().as_millis() as u64;
                        live_seg_owned = Some(decision_seg_ref.clone());

                        let snap_radius = if first_poll || !did_live_handoff {
                            cfg.target_snap_radius_px.max(AIM_FIRST_POLL_SNAP_RADIUS_PX)
                        } else {
                            cfg.target_snap_radius_px
                        };

                        if let Some(live_fish) = match_aim_fish(
                            &aim_fishes,
                            expected_anchor,
                            target.is_gold,
                            target_quality,
                            snap_radius,
                        ) {
                            fish_associated_this_frame = true;
                            fish_missed_streak = 0;
                            target_trustworthy = true;
                            if !did_live_handoff {
                                let live_handoff = patrol_snapshot.handoff(
                                    view.frame_720(),
                                    &aim_fishes,
                                    target,
                                    &live_fish,
                                    frame.captured_at,
                                    cfg.max_lead_px,
                                    Some(snap_radius),
                                    &mut motion,
                                );
                                if live_handoff.matched {
                                    handoff_record = Some(live_handoff);
                                    did_live_handoff = true;
                                } else if live_handoff.reason != "patrol_interval_too_short" {
                                    // R3: Clear pre-seeded patrol motion on failed/expired handoff
                                    // and stop retrying so subsequent Aim frames independently
                                    // establish velocity from fresh consecutive observations.
                                    motion.clear();
                                    handoff_record = Some(live_handoff);
                                    did_live_handoff = true;
                                }
                            } else if let (Some(pf_xy), Some(pf_at), Some((cum_x, cum_y))) =
                                (prev_fish_xy, prev_fish_at, cum_bg_since_fish)
                            {
                                let origin = (pf_xy.0 + cum_x, pf_xy.1 + cum_y);
                                let dt = frame
                                    .captured_at
                                    .checked_duration_since(pf_at)
                                    .map(|d| d.as_secs_f64())
                                    .unwrap_or(0.0);
                                let pre_vel = motion.pre_hold_velocity.take();
                                motion.advance(
                                    origin,
                                    (live_fish.cx, live_fish.cy),
                                    dt,
                                    cfg.min_swim_speed_px_s,
                                    crate::tasks::pond::tracker::POND_MAX_SWIM_SPEED_PX_S,
                                    cfg.max_lead_px,
                                    pre_vel,
                                    &working_response,
                                    false,
                                );
                            } else if prev_fish_xy.is_some() {
                                // R5: Background registration failed during this or a missed frame:
                                // rebuild velocity baseline rather than fabricating speed with (0,0).
                                motion.clear();
                            }
                            active_fish_xy = (live_fish.cx, live_fish.cy);
                            prev_fish_xy = Some(active_fish_xy);
                            prev_fish_at = Some(frame.captured_at);
                            cum_bg_since_fish = Some((0.0, 0.0));
                            last_confirmed_fish_at = frame.captured_at;
                            cum_bg_since_confirmed_fish = Some((0.0, 0.0));
                            hidden_lock_confirm_anchor = None;
                        } else {
                            let miss_age_exceeded = prev_fish_at.is_some_and(|at| {
                                frame.captured_at.saturating_duration_since(at)
                                    > MAX_MISSED_FISH_LEAD_AGE
                            });
                            let confirmed_age_exceeded = frame
                                .captured_at
                                .saturating_duration_since(last_confirmed_fish_at)
                                > MAX_MISSED_FISH_LEAD_AGE;
                            // R2/HiddenLock coordination: when frame 1 legitimately established
                            // `HiddenLock` within `<= 250 ms` and paused without emitting any
                            // `move_rel` solely to capture frame 2 of a 2-frame bright-water
                            // confirmation, allow a single bounded 350 ms confirmation grace
                            // window while still enforcing strict `<= 25 px` cumulative drift.
                            let confirm_grace_ok = hidden_lock_confirm_anchor.is_some_and(|at| {
                                frame.captured_at.saturating_duration_since(at)
                                    <= Duration::from_millis(350)
                            });
                            let drift_exceeded = cum_bg_since_fish.is_some_and(|(cx, cy)| {
                                cx.hypot(cy) > MAX_MISSED_FISH_BG_DRIFT_PX
                            });
                            let step_shift_ok = bg_shift.is_some_and(|(sx, sy)| {
                                sx.hypot(sy) <= HIDDEN_LOCK_MAX_BG_DRIFT_PX
                            });
                            // R1: Never allow `None` (broken registration chain) to vacuum-pass.
                            let cum_shift_ok = cum_bg_since_confirmed_fish.is_some_and(|(cx, cy)| {
                                cx.hypot(cy) <= HIDDEN_LOCK_MAX_BG_DRIFT_PX
                            });
                            // HiddenLock exemption: when the white bobber reticle is already
                            // `Solid` directly on top of the background-aligned fish anchor
                            // (`<= 32 px`) with unbroken, stable camera registration (`<= 25 px`
                            // cumulative drift since last confirmed fish and `<= 250 ms` age, or
                            // active R2 frame-2 confirmation grace), the bright white ring itself
                            // occludes the dark fish shadow from `fish_det`; allow release instead
                            // of self-deadlocking `ReticleLost`.
                            let hidden_lock = probe.from_white_template
                                && solid_ok
                                && step_shift_ok
                                && cum_shift_ok
                                && (!confirmed_age_exceeded || confirm_grace_ok)
                                && probe.detected_center.is_some_and(|c| {
                                    (f64::from(c.x) - expected_anchor.0)
                                        .hypot(f64::from(c.y) - expected_anchor.1)
                                        <= HIDDEN_LOCK_ANCHOR_RADIUS_PX
                                });

                            if hidden_lock {
                                used_hidden_lock = true;
                                target_trustworthy = true;
                                active_fish_xy = expected_anchor;
                                motion.clear();
                            } else {
                                // RR2: Fish missed on this frame. Shift anchor by verified camera
                                // motion when available; immediately invalidate stale velocity/lead
                                // on registration failure, excessive drift, or expired miss window,
                                // and disallow quick-release / lock-radius recording without live match.
                                fish_missed_streak += 1;
                                target_trustworthy = false;
                                if prev_aim_scene.is_some()
                                    && (bg_shift.is_none()
                                        || (prev_fish_xy.is_some() && cum_bg_since_fish.is_none()))
                                {
                                    motion.clear();
                                } else {
                                    if let Some((sx, sy)) = bg_shift {
                                        active_fish_xy = (
                                            (active_fish_xy.0 + sx)
                                                .clamp(0.0, f64::from(REF_WIDTH - 1)),
                                            (active_fish_xy.1 + sy)
                                                .clamp(0.0, f64::from(REF_HEIGHT - 1)),
                                        );
                                    }
                                    if fish_missed_streak > 1
                                        || miss_age_exceeded
                                        || drift_exceeded
                                    {
                                        motion.clear();
                                    }
                                }
                            }
                        }
                    } else {
                        // Standalone classifier-only path: register against pre-aim `start_scene`
                        // so `seg` water checks stay aligned with the current Aim frame.
                        standalone_water_shift = estimate_scene_translation_px(
                            &start_scene,
                            &cur_scene,
                            &[active_fish_xy],
                            false,
                        );
                    }
                    first_poll = false;
                    prev_aim_scene = Some(cur_scene);

                    let active_seg_ref = live_seg_owned.as_ref().unwrap_or(seg);
                    let water_evidence_aligned =
                        live_seg_owned.is_some() || standalone_water_shift.is_some();

                    raw_lead_px = motion.ahead_px;
                    let safe_pred = if live_seg_owned.is_some() {
                        if live_seg_shift.0.abs() > 1e-6 || live_seg_shift.1.abs() > 1e-6 {
                            let (lsx, lsy) = live_seg_shift;
                            compute_safe_predicted_target(
                                (active_fish_xy.0 - lsx, active_fish_xy.1 - lsy),
                                raw_lead_px,
                                active_seg_ref,
                                cfg.require_water_safe_lead,
                            )
                            .map(|((px, py), sl)| ((px + lsx, py + lsy), sl))
                            .filter(|((px, py), _)| within_pond_cast_reach(*px, *py))
                        } else {
                            compute_safe_predicted_target(
                                active_fish_xy,
                                raw_lead_px,
                                active_seg_ref,
                                cfg.require_water_safe_lead,
                            )
                        }
                    } else if let Some((wsx, wsy)) = standalone_water_shift {
                        compute_safe_predicted_target(
                            (active_fish_xy.0 - wsx, active_fish_xy.1 - wsy),
                            raw_lead_px,
                            seg,
                            cfg.require_water_safe_lead,
                        )
                        .map(|((px, py), sl)| ((px + wsx, py + wsy), sl))
                        .filter(|((px, py), _)| within_pond_cast_reach(*px, *py))
                    } else if !cfg.require_water_safe_lead {
                        compute_safe_predicted_target(active_fish_xy, raw_lead_px, seg, false)
                    } else {
                        None
                    };
                    match safe_pred {
                        Some((pred, safe_l)) => {
                            predicted_xy = pred;
                            safe_lead_px = safe_l;
                            predicted_target_safe = true;
                            unsafe_target_streak = 0;
                        }
                        None => {
                            predicted_xy = active_fish_xy;
                            safe_lead_px = (0.0, 0.0);
                            predicted_target_safe = false;
                            unsafe_target_streak += 1;
                        }
                    }

                    // R2: Keep `prev_red_center` and `relaxed_solid_confirm` aligned to the
                    // current frame's screen coordinates across camera background translations.
                    if let Some((sx, sy)) = bg_shift {
                        if let Some(prev_red) = &mut prev_red_center {
                            prev_red.0 += sx;
                            prev_red.1 += sy;
                        }
                        if let Some((_, ref mut prev_solid_xy)) = relaxed_solid_confirm {
                            prev_solid_xy.0 += sx;
                            prev_solid_xy.1 += sy;
                        }
                    }

                    // Re-check stop, deadline, and decision frame freshness AFTER inference.
                    if ctx.is_stopped() {
                        return Err(RuntimeError::Stopped(ctx.stop_reason()));
                    }
                    let decision_now = ctx.now();
                    let trustworthy_red_for_release = effective_label == ReticleClass::Red
                        && is_trustworthy_red_probe(&probe, RED_RETICLE_MIN_CONFIDENCE)
                        && (probe.detected_center.is_some() || !moved_since_red_center);
                    if decision_now >= deadline {
                        if trustworthy_red_for_release {
                            already_on_red = true;
                        }
                        break FlickCancelReason::Timeout;
                    }
                    // Decoupled frame-age gate:
                    // - `> 600 ms`: drop poll (preserving `hint`!) and break Timeout after 3 streak.
                    // - `250..=600 ms`: allow intermediate steering (`move_rel` has 1500 ms TTL)
                    //   with calibration updates skipped; NEVER release directly — trigger fast
                    //   local-hint fresh re-capture before `CastReleased`.
                    let frame_age = decision_now.saturating_duration_since(frame.captured_at);
                    last_frame_age_ms = frame_age.as_millis() as u64;
                    if frame_age > MAX_STEERING_DECISION_FRAME_AGE
                        && effective_label != ReticleClass::Red
                    {
                        prev_center = None;
                        prev_red_center = None;
                        moved_since_red_center = false;
                        last_sent = None;
                        last_sent_packet = None;
                        relaxed_solid_confirm = None;
                        hidden_lock_confirm_anchor = None;
                        if matches!(first_latency, FirstMoveLatencyState::AwaitingFeedback { .. }) {
                            first_latency = FirstMoveLatencyState::Invalidated;
                        }
                        stale_frame_streak += 1;
                        if stale_frame_streak >= missing_limit.min(3).max(1) {
                            break FlickCancelReason::Timeout;
                        }
                        min_fresh_after = decision_now;
                        continue;
                    }
                    stale_frame_streak = 0;
                    let allow_calibration_update = frame_age <= MAX_RELEASE_DECISION_FRAME_AGE;
                    let release_frame_fresh = frame_age <= MAX_RELEASE_DECISION_FRAME_AGE;

                    match effective_label {
                        ReticleClass::Red => {
                            prev_center = None;
                            relaxed_solid_confirm = None;
                            hidden_lock_confirm_anchor = None;
                            if let Some((sdx, sdy)) = last_sent.take() {
                                if move_trace.len() < 4 {
                                    move_trace.push(format!("({sdx},{sdy})->red"));
                                }
                            }
                            last_sent_packet = None;
                            if matches!(
                                first_latency,
                                FirstMoveLatencyState::AwaitingFeedback { .. }
                            ) {
                                first_latency = FirstMoveLatencyState::Invalidated;
                            }
                            on_target_miss_streak = 0;

                            // Cancel cleanly if the fish target itself is not in safe water.
                            if !predicted_target_safe && unsafe_target_streak >= red_limit {
                                already_on_red = trustworthy_red_for_release;
                                break FlickCancelReason::OutOfRangeRed;
                            }

                            if let Some(center) = probe.detected_center {
                                missing_streak = 0;
                                moved_since_red_center = false;
                                if let Some(prev_red_aligned) = prev_red_center {
                                    if red_push_stalled(prev_red_aligned, center, predicted_xy) {
                                        red_streak += 1;
                                    } else {
                                        red_streak = 0;
                                    }
                                }
                                if red_streak >= red_limit {
                                    already_on_red = true;
                                    break FlickCancelReason::OutOfRangeRed;
                                }
                                if steps >= cast_cfg.max_steps {
                                    already_on_red = true;
                                    break FlickCancelReason::StepLimitReached;
                                }

                                let err_x = predicted_xy.0 - f64::from(center.x);
                                let err_y = predicted_xy.1 - f64::from(center.y);
                                let default_gx = tracker.working().x.working_mickeys_per_px();
                                let default_gy = tracker.working().y.working_mickeys_per_px();
                                let (cmd_dx, cmd_dy) = working_response
                                    .plan_command(
                                        err_x,
                                        err_y,
                                        default_gx,
                                        default_gy,
                                        cfg.max_split_packets,
                                        max_dx,
                                        max_dy,
                                    )
                                    .unwrap_or_else(|| {
                                        tracker.plan_move(err_x, err_y, max_dx, max_dy)
                                    });

                                if cmd_dx == 0 && cmd_dy == 0 {
                                    red_streak += 1;
                                    hint = Some(center);
                                    prev_red_center =
                                        Some((f64::from(center.x), f64::from(center.y)));
                                    if red_streak >= red_limit {
                                        already_on_red = true;
                                        break FlickCancelReason::OutOfRangeRed;
                                    }
                                    if cast_cfg.step_settle_ms > 0 {
                                        let settle = Duration::from_millis(cast_cfg.step_settle_ms);
                                        min_fresh_after = ctx.now() + settle;
                                        ctx.sleep_interruptible(settle)?;
                                    }
                                    continue;
                                }

                                // Push red land reticle into water toward predicted target via 3D
                                // relative move (ZERO MoveAbs; never release on Red, never pollute
                                // lock-radius or calibration stats).
                                let _ = emit_split_move_rel(
                                    ctx, &frame, cmd_dx, cmd_dy, max_dx, max_dy,
                                )?;
                                if move_trace.len() < 4 {
                                    move_trace.push(format!("red({cmd_dx},{cmd_dy})"));
                                }
                                let after_move_at = ctx.now();
                                let settle = Duration::from_millis(cast_cfg.step_settle_ms);
                                min_fresh_after = after_move_at + settle;
                                prev_red_center =
                                    Some((f64::from(center.x), f64::from(center.y)));
                                moved_since_red_center = true;
                                hint = Some(predict_reticle_hint(
                                    center,
                                    cmd_dx,
                                    cmd_dy,
                                    default_gx,
                                    default_gy,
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
                                    reticle_lost_detail = "low_conf_red";
                                    break FlickCancelReason::ReticleLost;
                                }
                                if cast_cfg.step_settle_ms > 0 {
                                    let settle = Duration::from_millis(cast_cfg.step_settle_ms);
                                    min_fresh_after = ctx.now() + settle;
                                    ctx.sleep_interruptible(settle)?;
                                }
                            } else {
                                // R3: High-confidence centerless Red keeps `prev_red_center`
                                // intact across occlusions and refuses to trust stale pre-push
                                // `hint` as `already_on_red = true`.
                                missing_streak = 0;
                                red_streak += 1;
                                if red_streak >= red_limit {
                                    already_on_red = !moved_since_red_center;
                                    break FlickCancelReason::OutOfRangeRed;
                                }
                                if cast_cfg.step_settle_ms > 0 {
                                    let settle = Duration::from_millis(cast_cfg.step_settle_ms);
                                    min_fresh_after = ctx.now() + settle;
                                    ctx.sleep_interruptible(settle)?;
                                }
                            }
                        }
                        ReticleClass::Solid | ReticleClass::Miss => {
                            red_streak = 0;
                            prev_red_center = None;
                            moved_since_red_center = false;
                            // R1 / RR1: Cancel cleanly when no decision-frame-verified safe water
                            // landing target can be obtained.
                            if !predicted_target_safe && unsafe_target_streak >= red_limit {
                                break FlickCancelReason::OutOfRangeRed;
                            }
                            let Some(center) =
                                probe.detected_center.filter(|_| probe.from_white_template)
                            else {
                                prev_center = None;
                                relaxed_solid_confirm = None;
                                hidden_lock_confirm_anchor = None;
                                if let Some((sdx, sdy)) = last_sent.take() {
                                    if move_trace.len() < 4 {
                                        move_trace.push(format!("({sdx},{sdy})->no_tpl"));
                                    }
                                }
                                last_sent_packet = None;
                                if matches!(
                                    first_latency,
                                    FirstMoveLatencyState::AwaitingFeedback { .. }
                                ) {
                                    first_latency = FirstMoveLatencyState::Invalidated;
                                }
                                missing_streak += 1;
                                if missing_streak >= missing_limit {
                                    reticle_lost_detail = "no_white_template";
                                    break FlickCancelReason::ReticleLost;
                                }
                                if cast_cfg.step_settle_ms > 0 {
                                    let settle = Duration::from_millis(cast_cfg.step_settle_ms);
                                    min_fresh_after = ctx.now() + settle;
                                    ctx.sleep_interruptible(settle)?;
                                }
                                continue;
                            };

                            missing_streak = 0;

                            // Consume each emitted steering move AT MOST ONCE (skip calibration
                            // updates when frame_age exceeded 250 ms during a CPU inference spike).
                            let err_x = predicted_xy.0 - f64::from(center.x);
                            let err_y = predicted_xy.1 - f64::from(center.y);
                            let dist_pred = err_x.hypot(err_y);
                            if let (Some(prev), Some((sdx, sdy))) =
                                (prev_center.take(), last_sent.take())
                            {
                                let pkt_opt = last_sent_packet.take();
                                let shift = bg_shift.unwrap_or((0.0, 0.0));
                                let travel_x =
                                    f64::from(center.x) - f64::from(prev.x) - shift.0;
                                let travel_y =
                                    f64::from(center.y) - f64::from(prev.y) - shift.1;
                                if move_trace.len() < 4 {
                                    move_trace.push(format!(
                                        "({sdx},{sdy})->({:.1},{:.1})bg({:.1},{:.1})",
                                        travel_x, travel_y, shift.0, shift.1
                                    ));
                                }
                                if allow_calibration_update {
                                    let _ = tracker
                                        .observe_move_at(sdx, sdy, travel_x, travel_y, prev);

                                    if let Some(pkt) = pkt_opt {
                                        let _ = working_response.observe_axis(0, pkt, sdx, travel_x);
                                        let _ = working_response.observe_axis(1, pkt, sdy, travel_y);
                                    }
                                    // RR3: Bind first feedback strictly to Move #1's direct return.
                                    if let FirstMoveLatencyState::AwaitingFeedback {
                                        source_captured_at,
                                    } = first_latency
                                    {
                                        if let Some(elapsed) = frame
                                            .captured_at
                                            .checked_duration_since(source_captured_at)
                                        {
                                            first_latency = FirstMoveLatencyState::Captured {
                                                source_captured_at,
                                                feedback_delay_s: elapsed.as_secs_f64(),
                                            };
                                        } else {
                                            first_latency = FirstMoveLatencyState::Invalidated;
                                        }
                                    }
                                } else if matches!(
                                    first_latency,
                                    FirstMoveLatencyState::AwaitingFeedback { .. }
                                ) {
                                    first_latency = FirstMoveLatencyState::Invalidated;
                                }

                                let sent_mag = f64::from(sdx).hypot(f64::from(sdy));
                                let travel_mag = travel_x.hypot(travel_y);
                                let no_progress = prev_dist_before_move
                                    .take()
                                    .is_some_and(|pd| dist_pred >= pd - 2.0);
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
                                last_sent_packet = None;
                                prev_dist_before_move = None;
                            }

                            // RR2: Only record lock-radius evidence when a real target fish was
                            // associated on this decision frame (or in standalone mode).
                            if allow_calibration_update
                                && (fish_associated_this_frame || backend_opt.is_none())
                            {
                                let _ = working_response.record_lock(
                                    f64::from(center.x) - active_fish_xy.0,
                                    f64::from(center.y) - active_fish_xy.1,
                                    solid_ok,
                                );
                            }

                            let reach_ok = !cfg.require_reach_on_release
                                || within_pond_cast_reach(
                                    f64::from(center.x),
                                    f64::from(center.y),
                                );
                            // RR1: Verify the actual reticle release coordinate against the
                            // decision-frame-aligned water mask using unified RELEASE_WATER_MARGIN_PX.
                            let water_ok = if !cfg.require_water_safe_lead {
                                true
                            } else if !water_evidence_aligned {
                                false
                            } else if live_seg_owned.is_some() {
                                point_is_safe_water_with_margin(
                                    active_seg_ref,
                                    f64::from(center.x) - live_seg_shift.0,
                                    f64::from(center.y) - live_seg_shift.1,
                                    RELEASE_WATER_MARGIN_PX,
                                )
                            } else if let Some((wsx, wsy)) = standalone_water_shift {
                                point_is_safe_water_with_margin(
                                    seg,
                                    f64::from(center.x) - wsx,
                                    f64::from(center.y) - wsy,
                                    RELEASE_WATER_MARGIN_PX,
                                )
                            } else {
                                false
                            };

                            let record_first_latency =
                                |state: FirstMoveLatencyState,
                                 steps_done: usize,
                                 now_at: Instant,
                                 resp: &mut PondResponseModel| {
                                    if let FirstMoveLatencyState::Captured {
                                        source_captured_at,
                                        feedback_delay_s,
                                    } = state
                                    {
                                        let delay_s = if steps_done == 1 {
                                            now_at
                                                .checked_duration_since(source_captured_at)
                                                .map(|d| d.as_secs_f64())
                                        } else {
                                            Some(feedback_delay_s)
                                        };
                                        if let Some(d) = delay_s {
                                            let _ = resp.observe_latency(d);
                                        }
                                    }
                                };

                            let needs_two_frame_solid = requires_two_frame_solid_confirm(
                                &probe,
                                cast_cfg.min_solid_confidence,
                            );
                            // TargetFishQuality::All solid-ring fallback (aligned with MaaPetit
                            // `aim_and_cast.py:566-576`): after active steering (`steps > 0`, e.g.
                            // pushing from Red land into water) where LMB camera pan shifted the
                            // fish away from stale pre-aim coordinates and the solid white ring
                            // itself now covers the fish, allow verified 2-frame spatially
                            // consistent `Solid` release at `reach_ok && water_ok` provided
                            // camera registration is unbroken (`bg_shift.is_some()`).
                            let ordinary_post_move_solid = target_quality == TargetFishQuality::All
                                && !target_trustworthy
                                && steps > 0
                                && !did_live_handoff
                                && bg_shift.is_some()
                                && cum_bg_since_confirmed_fish.is_some()
                                && (f64::from(center.x) - active_fish_xy.0)
                                    .hypot(f64::from(center.y) - active_fish_xy.1)
                                    <= AIM_FIRST_POLL_SNAP_RADIUS_PX;
                            let release_target_ok =
                                (target_trustworthy && predicted_target_safe && dist_pred <= quick_tol)
                                    || ordinary_post_move_solid;
                            let effective_needs_two_frame =
                                needs_two_frame_solid || ordinary_post_move_solid;

                            let advance_relaxed_solid =
                                |slot: &mut Option<(usize, (f64, f64))>, c: RefPoint| -> bool {
                                    if !effective_needs_two_frame {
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

                            // 40 px Quick-Release: immediately drop LMB once reticle is `Solid`
                            // inside the 40 px tolerance radius around a trustworthy,
                            // decision-frame-verified safe water target (on a fresh <= 250 ms frame).
                            // R2: When adaptive bright-water / OOD white geometry is used without
                            // AI `Solid >= 0.72`, require 2 consecutive spatially consistent frames
                            // (`<= 18 px` bg-aligned) before releasing (on a fresh frame 1, re-poll
                            // after settle; on a 250..600 ms slow frame, the fresh `cframe`
                            // re-capture serves as frame 2).
                            if solid_ok && reach_ok && water_ok && release_target_ok {
                                if release_frame_fresh
                                    && !advance_relaxed_solid(&mut relaxed_solid_confirm, center)
                                {
                                    prev_center = None;
                                    hint = Some(center);
                                    if !fish_associated_this_frame && backend_opt.is_some() {
                                        hidden_lock_confirm_anchor
                                            .get_or_insert(frame.captured_at);
                                    }
                                    if cast_cfg.step_settle_ms > 0 {
                                        let settle = Duration::from_millis(cast_cfg.step_settle_ms);
                                        min_fresh_after = ctx.now() + settle;
                                        ctx.sleep_interruptible(settle)?;
                                    }
                                    continue;
                                }
                                let drop_pred_xy = if ordinary_post_move_solid {
                                    (f64::from(center.x), f64::from(center.y))
                                } else {
                                    predicted_xy
                                };
                                let confirmed_drop: Option<(RefPoint, (f64, f64))> =
                                    if release_frame_fresh {
                                        Some((center, drop_pred_xy))
                                    } else {
                                        let confirm_remain =
                                            deadline.saturating_duration_since(ctx.now());
                                        if confirm_remain.is_zero() {
                                            break FlickCancelReason::Timeout;
                                        }
                                        // R2: Treat deadline-bounded FrozenFrame as Timeout cancel
                                        // rather than bubbling a fatal TaskError.
                                        let cframe = match ctx.capture_fresh_after(
                                            decision_now,
                                            confirm_remain.min(frame_timeout),
                                        ) {
                                            Ok(f) => f,
                                            Err(RuntimeError::Stopped(r)) => {
                                                return Err(RuntimeError::Stopped(r));
                                            }
                                            Err(RuntimeError::Platform(
                                                PlatformError::FrozenFrame(_),
                                            )) if ctx.now() >= deadline => {
                                                break FlickCancelReason::Timeout;
                                            }
                                            Err(err) => return Err(err),
                                        };
                                        min_fresh_after = cframe.captured_at;
                                        last_frame = cframe.clone();
                                        let cview = FrameView::new(&cframe).map_err(|e| {
                                            RuntimeError::Other(format!("frame view: {e}"))
                                        })?;
                                        guard.check_stamina(ctx, stamina, &cframe, &cview)?;

                                        // R2: Register `frame -> cframe` camera shift and keep
                                        // `prev_aim_scene`, `cum_bg_*`, and `aim_seg_cache` in
                                        // strict sync for both CastReleased (`release_scene`) and
                                        // retry-continue paths.
                                        let c_scene = HalfGrayScene::from_bgr_720(cview.frame_720());
                                        let c_excl = [
                                            active_fish_xy,
                                            (f64::from(center.x), f64::from(center.y)),
                                        ];
                                        let c_bg_shift = prev_aim_scene.as_ref().and_then(|ps| {
                                            estimate_scene_translation_px(
                                                ps, &c_scene, &c_excl, false,
                                            )
                                        });
                                        prev_aim_scene = Some(c_scene);
                                        if prev_fish_xy.is_some() {
                                            cum_bg_since_fish = match (cum_bg_since_fish, c_bg_shift)
                                            {
                                                (Some((cx, cy)), Some((sx, sy))) => {
                                                    Some((cx + sx, cy + sy))
                                                }
                                                _ => None,
                                            };
                                        }
                                        cum_bg_since_confirmed_fish =
                                            match (cum_bg_since_confirmed_fish, c_bg_shift) {
                                                (Some((cx, cy)), Some((sx, sy))) => {
                                                    Some((cx + sx, cy + sy))
                                                }
                                                _ => None,
                                            };
                                        if let Some(ref mut cache) = aim_seg_cache {
                                            match c_bg_shift {
                                                Some((sx, sy)) if cache.shift_valid => {
                                                    cache.cum_shift.0 += sx;
                                                    cache.cum_shift.1 += sy;
                                                }
                                                _ => {
                                                    cache.shift_valid = false;
                                                }
                                            }
                                        }
                                        if let Some((csx, csy)) = c_bg_shift {
                                            active_fish_xy = (
                                                (active_fish_xy.0 + csx)
                                                    .clamp(0.0, f64::from(REF_WIDTH - 1)),
                                                (active_fish_xy.1 + csy)
                                                    .clamp(0.0, f64::from(REF_HEIGHT - 1)),
                                            );
                                        }

                                        let c_hint = c_bg_shift.map_or(center, |(csx, csy)| {
                                            RefPoint::new(
                                                (f64::from(center.x) + csx)
                                                    .round()
                                                    .clamp(0.0, f64::from(REF_WIDTH - 1))
                                                    as u32,
                                                (f64::from(center.y) + csy)
                                                    .round()
                                                    .clamp(0.0, f64::from(REF_HEIGHT - 1))
                                                    as u32,
                                            )
                                        });
                                        let cprobe = match (&mut backend_opt, &mut classifier_opt) {
                                            (Some(b), _) => probe_cast_reticle_with_scale(
                                                vision,
                                                &cview,
                                                Some(c_hint),
                                                c_hint,
                                                b.reticle_classifier(),
                                                last_bobber_scale,
                                            ),
                                            (None, Some(c)) => probe_cast_reticle_with_scale(
                                                vision,
                                                &cview,
                                                Some(c_hint),
                                                c_hint,
                                                *c,
                                                last_bobber_scale,
                                            ),
                                            (None, None) => {
                                                return Err(RuntimeError::Internal(
                                                    "predictive aim missing reticle classifier"
                                                        .into(),
                                                ));
                                            }
                                        }?;
                                        let c_now = ctx.now();
                                        let c_age =
                                            c_now.saturating_duration_since(cframe.captured_at);
                                        last_frame_age_ms = c_age.as_millis() as u64;
                                        if let Some(cc) = cprobe.detected_center {
                                            hint = Some(cc);
                                        }
                                        if ctx.is_stopped() {
                                            return Err(RuntimeError::Stopped(ctx.stop_reason()));
                                        }
                                        if c_now >= deadline {
                                            break FlickCancelReason::Timeout;
                                        }

                                        // R2/HiddenLock: `frame` already proved `HiddenLock` within
                                        // `<= 250 ms` of `last_confirmed_fish_at` before entering
                                        // this slow-frame (`250..=600 ms`) fresh re-capture, so
                                        // anchor `cframe`'s freshness check to `frame.captured_at`
                                        // (`<= 700 ms`) while strictly requiring unbroken `<= 25 px`
                                        // cumulative drift (or bounded `frame -> cframe` shift for
                                        // `ordinary_post_move_solid`) and `<= 18 px` reticle
                                        // spatial continuity.
                                        let c_age_from_frame_ok = cframe
                                            .captured_at
                                            .saturating_duration_since(frame.captured_at)
                                            <= Duration::from_millis(700);
                                        let hidden_still_valid = fish_associated_this_frame
                                            || backend_opt.is_none()
                                            || (ordinary_post_move_solid
                                                && c_age_from_frame_ok
                                                && c_bg_shift.is_some_and(|(csx, csy)| {
                                                    csx.hypot(csy) <= HIDDEN_LOCK_MAX_BG_DRIFT_PX
                                                }))
                                            || (c_age_from_frame_ok
                                                && cum_bg_since_confirmed_fish.is_some_and(
                                                    |(cx, cy)| {
                                                        cx.hypot(cy) <= HIDDEN_LOCK_MAX_BG_DRIFT_PX
                                                    },
                                                ));

                                        if let Some((csx, csy)) = c_bg_shift {
                                            let c_pred = (
                                                (drop_pred_xy.0 + csx)
                                                    .clamp(0.0, f64::from(REF_WIDTH - 1)),
                                                (drop_pred_xy.1 + csy)
                                                    .clamp(0.0, f64::from(REF_HEIGHT - 1)),
                                            );
                                            let expected_cc = (
                                                f64::from(center.x) + csx,
                                                f64::from(center.y) + csy,
                                            );
                                            if hidden_still_valid
                                                && c_age <= MAX_RELEASE_DECISION_FRAME_AGE
                                                && cprobe.from_white_template
                                                && is_reticle_solid_lock(
                                                    &cprobe,
                                                    cast_cfg.min_solid_confidence,
                                                )
                                            {
                                                cprobe.detected_center.and_then(|cc| {
                                                    let c_spatial_ok = (f64::from(cc.x)
                                                        - expected_cc.0)
                                                        .hypot(f64::from(cc.y) - expected_cc.1)
                                                        <= RELAXED_SOLID_MAX_SHIFT_PX;
                                                    if !c_spatial_ok {
                                                        return None;
                                                    }
                                                    let cd = (c_pred.0 - f64::from(cc.x))
                                                        .hypot(c_pred.1 - f64::from(cc.y));
                                                    let c_reach = !cfg.require_reach_on_release
                                                        || within_pond_cast_reach(
                                                            f64::from(cc.x),
                                                            f64::from(cc.y),
                                                        );
                                                    let c_water = if !cfg.require_water_safe_lead {
                                                        true
                                                    } else if let Some(ref cache) = aim_seg_cache {
                                                        let cache_age = cframe
                                                            .captured_at
                                                            .saturating_duration_since(
                                                                cache.captured_at,
                                                            );
                                                        let cache_drift = cache
                                                            .cum_shift
                                                            .0
                                                            .hypot(cache.cum_shift.1);
                                                        cache.shift_valid
                                                            && cache_drift
                                                                <= AIM_SEG_CACHE_MAX_SHIFT_PX
                                                            && cache_age < AIM_SEG_CACHE_MAX_AGE
                                                            && point_is_safe_water_with_margin(
                                                                &cache.seg,
                                                                f64::from(cc.x) - cache.cum_shift.0,
                                                                f64::from(cc.y) - cache.cum_shift.1,
                                                                RELEASE_WATER_MARGIN_PX,
                                                            )
                                                    } else if let Some((wsx, wsy)) =
                                                        standalone_water_shift
                                                    {
                                                        point_is_safe_water_with_margin(
                                                            seg,
                                                            f64::from(cc.x) - (wsx + csx),
                                                            f64::from(cc.y) - (wsy + csy),
                                                            RELEASE_WATER_MARGIN_PX,
                                                        )
                                                    } else {
                                                        false
                                                    };
                                                    if cd <= quick_tol && c_reach && c_water {
                                                        Some((cc, c_pred))
                                                    } else {
                                                        None
                                                    }
                                                })
                                            } else {
                                                None
                                            }
                                        } else {
                                            None
                                        }
                                    };

                                if let Some((drop_xy, final_pred)) = confirmed_drop {
                                    record_first_latency(
                                        first_latency,
                                        steps,
                                        ctx.now(),
                                        &mut working_response,
                                    );
                                    let final_fish_xy = if ordinary_post_move_solid {
                                        (f64::from(drop_xy.x), f64::from(drop_xy.y))
                                    } else {
                                        active_fish_xy
                                    };
                                    return Ok(InternalPredictiveExit::CastReleased {
                                        drop_xy,
                                        predicted_target_xy: final_pred,
                                        last_fish_xy: final_fish_xy,
                                        fish_velocity: motion.velocity,
                                        raw_lead_px,
                                        safe_lead_px,
                                        handoff: handoff_record,
                                        release_seg: live_seg_owned,
                                        release_scene: prev_aim_scene.clone(),
                                        steps,
                                        quick_released: true,
                                    });
                                }
                                // Slow-frame re-capture rejected `Solid` -> clear 2-frame state
                                // so a later non-consecutive single frame cannot chain to 2.
                                relaxed_solid_confirm = None;
                                hidden_lock_confirm_anchor = None;
                                continue;
                            }

                            if !solid_ok || !release_target_ok || !reach_ok || !water_ok {
                                relaxed_solid_confirm = None;
                                hidden_lock_confirm_anchor = None;
                            }

                            // RR2: When fish is missed on this frame, wait for re-association
                            // rather than quick-releasing on stale coordinates; cancel if lost.
                            if !target_trustworthy {
                                if fish_missed_streak >= missing_limit {
                                    reticle_lost_detail = "fish_lost";
                                    break FlickCancelReason::ReticleLost;
                                }
                                if cast_cfg.step_settle_ms > 0 {
                                    let settle = Duration::from_millis(cast_cfg.step_settle_ms);
                                    min_fresh_after = ctx.now() + settle;
                                    ctx.sleep_interruptible(settle)?;
                                }
                                continue;
                            }

                            if !predicted_target_safe {
                                if cast_cfg.step_settle_ms > 0 {
                                    let settle = Duration::from_millis(cast_cfg.step_settle_ms);
                                    min_fresh_after = ctx.now() + settle;
                                    ctx.sleep_interruptible(settle)?;
                                }
                                continue;
                            }

                            if steps >= cast_cfg.max_steps {
                                break FlickCancelReason::StepLimitReached;
                            }

                            let default_gx = tracker.working().x.working_mickeys_per_px();
                            let default_gy = tracker.working().y.working_mickeys_per_px();
                            let damp_scale = tracker.damping_scale_for(err_x, err_y, center);
                            let (mut cmd_dx, mut cmd_dy) = working_response
                                .plan_command(
                                    err_x * damp_scale,
                                    err_y * damp_scale,
                                    default_gx,
                                    default_gy,
                                    cfg.max_split_packets,
                                    max_dx,
                                    max_dy,
                                )
                                .unwrap_or_else(|| {
                                    tracker.plan_move_damped(err_x, err_y, center, max_dx, max_dy)
                                });

                            // 6-direction 16 px MicroProbing after confirming at least one
                            // near-target `Miss` frame (handles both exact 0 px and residual
                            // 1..26 px quantization/jitter): test water-safe neighbor offsets
                            // around `predicted_xy` before giving up with `OnTargetMiss`.
                            let in_near_miss_zone =
                                !solid_ok && (dist_pred <= 26.0 || (cmd_dx == 0 && cmd_dy == 0));
                            if in_near_miss_zone {
                                let try_next_probe =
                                    |idx: &mut usize, out_dx: &mut i32, out_dy: &mut i32| -> bool {
                                        while *idx < MICRO_PROBE_OFFSETS_PX.len() {
                                            let (ox, oy) = MICRO_PROBE_OFFSETS_PX[*idx];
                                            *idx += 1;
                                            let px = predicted_xy.0 + ox;
                                            let py = predicted_xy.1 + oy;
                                            let probe_reach = !cfg.require_reach_on_release
                                                || within_pond_cast_reach(px, py);
                                            let probe_water = !cfg.require_water_safe_lead
                                                || (live_seg_owned.is_some()
                                                    && point_is_safe_water_with_margin(
                                                        active_seg_ref,
                                                        px - live_seg_shift.0,
                                                        py - live_seg_shift.1,
                                                        RELEASE_WATER_MARGIN_PX,
                                                    ))
                                                || standalone_water_shift.is_some_and(
                                                    |(wsx, wsy)| {
                                                        point_is_safe_water_with_margin(
                                                            seg,
                                                            px - wsx,
                                                            py - wsy,
                                                            RELEASE_WATER_MARGIN_PX,
                                                        )
                                                    },
                                                );
                                            if probe_reach && probe_water {
                                                let (pdx, pdy) = tracker.plan_move(
                                                    px - f64::from(center.x),
                                                    py - f64::from(center.y),
                                                    max_dx,
                                                    max_dy,
                                                );
                                                if pdx != 0 || pdy != 0 {
                                                    *out_dx = pdx;
                                                    *out_dy = pdy;
                                                    return true;
                                                }
                                            }
                                        }
                                        false
                                    };
                                if micro_probe_idx == 0 {
                                    on_target_miss_streak += 1;
                                    if on_target_miss_streak >= 2
                                        && !try_next_probe(
                                            &mut micro_probe_idx,
                                            &mut cmd_dx,
                                            &mut cmd_dy,
                                        )
                                    {
                                        break FlickCancelReason::OnTargetMiss;
                                    }
                                } else if micro_probe_idx < MICRO_PROBE_OFFSETS_PX.len() {
                                    if !try_next_probe(
                                        &mut micro_probe_idx,
                                        &mut cmd_dx,
                                        &mut cmd_dy,
                                    ) {
                                        break FlickCancelReason::OnTargetMiss;
                                    }
                                } else {
                                    break FlickCancelReason::OnTargetMiss;
                                }
                            } else if dist_pred > 32.0 {
                                micro_probe_idx = 0;
                                on_target_miss_streak = 0;
                            }

                            if cmd_dx == 0 && cmd_dy == 0 {
                                if solid_ok
                                    && release_frame_fresh
                                    && target_trustworthy
                                    && predicted_target_safe
                                    && reach_ok
                                    && water_ok
                                {
                                    if !advance_relaxed_solid(&mut relaxed_solid_confirm, center) {
                                        prev_center = None;
                                        hint = Some(center);
                                        if !fish_associated_this_frame && backend_opt.is_some() {
                                            hidden_lock_confirm_anchor
                                                .get_or_insert(frame.captured_at);
                                        }
                                        if cast_cfg.step_settle_ms > 0 {
                                            let settle =
                                                Duration::from_millis(cast_cfg.step_settle_ms);
                                            min_fresh_after = ctx.now() + settle;
                                            ctx.sleep_interruptible(settle)?;
                                        }
                                        continue;
                                    }
                                    record_first_latency(
                                        first_latency,
                                        steps,
                                        ctx.now(),
                                        &mut working_response,
                                    );
                                    return Ok(InternalPredictiveExit::CastReleased {
                                        drop_xy: center,
                                        predicted_target_xy: predicted_xy,
                                        last_fish_xy: active_fish_xy,
                                        fish_velocity: motion.velocity,
                                        raw_lead_px,
                                        safe_lead_px,
                                        handoff: handoff_record,
                                        release_seg: live_seg_owned,
                                        release_scene: prev_aim_scene.clone(),
                                        steps,
                                        quick_released: dist_pred <= quick_tol,
                                    });
                                }
                                if solid_ok && !release_frame_fresh {
                                    relaxed_solid_confirm = None;
                                    hidden_lock_confirm_anchor = None;
                                    min_fresh_after = decision_now;
                                    continue;
                                }
                                if micro_probe_idx >= MICRO_PROBE_OFFSETS_PX.len() {
                                    break FlickCancelReason::OnTargetMiss;
                                }
                                if cast_cfg.step_settle_ms > 0 {
                                    let settle = Duration::from_millis(cast_cfg.step_settle_ms);
                                    min_fresh_after = ctx.now() + settle;
                                    ctx.sleep_interruptible(settle)?;
                                }
                                continue;
                            }
                            if matches!(first_latency, FirstMoveLatencyState::Idle) {
                                first_latency = FirstMoveLatencyState::AwaitingFeedback {
                                    source_captured_at: frame.captured_at,
                                };
                            }
                            relaxed_solid_confirm = None;
                            hidden_lock_confirm_anchor = None;
                            let _ = emit_split_move_rel(
                                ctx, &frame, cmd_dx, cmd_dy, max_dx, max_dy,
                            )?;
                            let after_move_at = ctx.now();
                            let settle = Duration::from_millis(cast_cfg.step_settle_ms);
                            min_fresh_after = after_move_at + settle;
                            prev_center = Some(center);
                            prev_dist_before_move = Some(dist_pred);
                            last_sent = Some((cmd_dx, cmd_dy));
                            last_sent_packet = Some(PondResponseModel::packet_size(
                                cmd_dx, cmd_dy, max_dx, max_dy,
                            ));
                            hint = Some(predict_reticle_hint(
                                center,
                                cmd_dx,
                                cmd_dy,
                                default_gx,
                                default_gy,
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
                            relaxed_solid_confirm = None;
                            hidden_lock_confirm_anchor = None;
                            if let Some((sdx, sdy)) = last_sent.take() {
                                if move_trace.len() < 4 {
                                    move_trace.push(format!("({sdx},{sdy})->lost"));
                                }
                            }
                            last_sent_packet = None;
                            if matches!(
                                first_latency,
                                FirstMoveLatencyState::AwaitingFeedback { .. }
                            ) {
                                first_latency = FirstMoveLatencyState::Invalidated;
                            }
                            red_streak = 0;
                            on_target_miss_streak = 0;
                            missing_streak += 1;
                            if missing_streak >= missing_limit {
                                reticle_lost_detail = "reticle_none";
                                break FlickCancelReason::ReticleLost;
                            }
                            if steps == 0 && (2..=4).contains(&missing_streak) {
                                // MaaPetit `_ReticleReveal`: 3 progressive upward pushes
                                // (35, 50, 70 px = 155 px total) to expose shore-occluded reticle.
                                let reveal_px = match missing_streak {
                                    2 => 35.0,
                                    3 => 50.0,
                                    _ => 70.0,
                                };
                                let gy = tracker.working().y.working_mickeys_per_px();
                                let nudge_dy = -((reveal_px * gy).round() as i32).clamp(20, max_dy);
                                ctx.move_rel(0, nudge_dy, &frame)?;
                                if move_trace.len() < 4 {
                                    move_trace.push(format!("rev(0,{nudge_dy})"));
                                }
                                hint = None;
                                let after_nudge = ctx.now();
                                let settle = Duration::from_millis(cast_cfg.step_settle_ms);
                                min_fresh_after = after_nudge + settle;
                                if !settle.is_zero() {
                                    ctx.sleep_interruptible(settle)?;
                                }
                                continue;
                            }
                            if cast_cfg.step_settle_ms > 0 {
                                let settle = Duration::from_millis(cast_cfg.step_settle_ms);
                                min_fresh_after = ctx.now() + settle;
                                ctx.sleep_interruptible(settle)?;
                            }
                        }
                    }
                };

                // Save at most ONE UID-masked in-aim diagnostic snapshot per session while LMB is
                // still held (before cancel-pull releases it) whenever `ReticleLost` occurs so
                // live reticle visibility and template/classifier scores are directly inspectable.
                if reason == FlickCancelReason::ReticleLost && working_save_reticle_diag {
                    let meta = serde_json::json!({
                        "mode": "pond",
                        "reason": "reticle_lost",
                        "detail": reticle_lost_detail,
                        "frame_size": [last_frame.width, last_frame.height],
                        "steps": steps,
                        "polls": polls,
                        "missing_streak": missing_streak,
                        "fish_missed_streak": fish_missed_streak,
                        "last_cls_label": last_cls_label,
                        "last_cls_conf": last_cls_conf,
                        "last_tpl_score": last_tpl_score,
                        "last_tpl_xy": last_tpl_xy.map(|p| [p.x, p.y]),
                        "first_probe_xy": first_probe_xy.map(|p| [p.x, p.y]),
                        "last_bg_shift_px": last_bg_shift_px.map(|(x, y)| [x, y]),
                        "move_trace": move_trace,
                        "last_red_cands": last_red_cands,
                        "target_xy": [active_fish_xy.0, active_fish_xy.1],
                        "probe_ms": last_probe_ms,
                        "frame_age_ms": last_frame_age_ms,
                    });
                    let filename = format!("fishing_aim_reticle_lost_{}_1.png", last_frame.seq);
                    let json_str = serde_json::to_string_pretty(&meta).unwrap_or_else(|_| "{}".into());
                    let _ = ctx.save_diagnostic_with_metadata(
                        filename,
                        last_frame.clone(),
                        Vec::new(),
                        None,
                        json_str,
                    );
                    did_save_reticle_diag = true;
                }

                let mut on_red = already_on_red;
                if !on_red && cast_cfg.cancel_pull_steps > 0 {
                    let pull_fallback = RefPoint::new(
                        predicted_xy.0.round().clamp(0.0, f64::from(REF_WIDTH - 1)) as u32,
                        predicted_xy.1.round().clamp(0.0, f64::from(REF_HEIGHT - 1)) as u32,
                    );
                    let gx = tracker.working().x.working_mickeys_per_px();
                    let gy = tracker.working().y.working_mickeys_per_px();
                    on_red = match (&mut backend_opt, &mut classifier_opt) {
                        (Some(b), _) => execute_scaled_cancel_pull(
                            ctx,
                            vision,
                            b.reticle_classifier(),
                            &mut last_frame,
                            hint,
                            pull_fallback,
                            active_fish_xy.0,
                            cast_cfg.cancel_pull_dx,
                            cast_cfg.cancel_pull_dy,
                            gx,
                            gy,
                            cast_cfg.cancel_pull_steps,
                            cast_cfg.step_settle_ms,
                            cast_cfg.min_solid_confidence,
                            frame_timeout,
                            last_bobber_scale,
                        ),
                        (None, Some(c)) => execute_scaled_cancel_pull(
                            ctx,
                            vision,
                            *c,
                            &mut last_frame,
                            hint,
                            pull_fallback,
                            active_fish_xy.0,
                            cast_cfg.cancel_pull_dx,
                            cast_cfg.cancel_pull_dy,
                            gx,
                            gy,
                            cast_cfg.cancel_pull_steps,
                            cast_cfg.step_settle_ms,
                            cast_cfg.min_solid_confidence,
                            frame_timeout,
                            last_bobber_scale,
                        ),
                        (None, None) => {
                            return Err(RuntimeError::Internal(
                                "predictive aim missing reticle classifier".into(),
                            ));
                        }
                    }?;
                }

                tracing::info!(
                    reason = reason.as_str(),
                    detail = reticle_lost_detail,
                    on_red,
                    steps,
                    missing_streak,
                    fish_missed_streak,
                    cls_label = last_cls_label,
                    cls_conf = format!("{:.2}", last_cls_conf),
                    tpl_score = format!("{:.3}", last_tpl_score),
                    tpl_x = last_tpl_xy.map_or(-1, |p| p.x as i32),
                    tpl_y = last_tpl_xy.map_or(-1, |p| p.y as i32),
                    probe0_x = first_probe_xy.map_or(-1, |p| p.x as i32),
                    probe0_y = first_probe_xy.map_or(-1, |p| p.y as i32),
                    bg_dx = format!("{:.1}", last_bg_shift_px.map_or(0.0, |(x, _)| x)),
                    bg_dy = format!("{:.1}", last_bg_shift_px.map_or(0.0, |(_, y)| y)),
                    trace = move_trace.join(";"),
                    red_cands = last_red_cands,
                    hidden_lock = used_hidden_lock,
                    seg_ms = last_seg_ms,
                    det_ms = last_det_ms,
                    probe_ms = last_probe_ms,
                    frame_age_ms = last_frame_age_ms,
                    "aim_cancelled (predictive_flick)"
                );

                Ok(InternalPredictiveExit::Cancelled {
                    reason,
                    on_red,
                    steps,
                    predicted_target_xy: predicted_xy,
                    raw_lead_px,
                    safe_lead_px,
                    handoff: handoff_record,
                })
            });

        if did_save_reticle_diag {
            self.saved_reticle_lost_diag = true;
        }
        match aim_res {
            Ok(InternalPredictiveExit::CastReleased {
                drop_xy,
                predicted_target_xy,
                last_fish_xy,
                fish_velocity,
                raw_lead_px,
                safe_lead_px,
                handoff,
                release_seg,
                release_scene,
                steps,
                quick_released,
            }) => {
                if ctx.is_stopped() {
                    tracker.discard_attempt();
                    self.last_escape_ctx = None;
                    self.last_release_seg = None;
                    self.last_release_scene = None;
                    return Err(RuntimeError::Stopped(ctx.stop_reason()));
                }
                let calibration_saved = tracker.commit()?;
                *self.patrol_tracker.response_mut() = working_response;
                guard.note_cast();
                tracing::info!(
                    drop_x = drop_xy.x,
                    drop_y = drop_xy.y,
                    fish_x = last_fish_xy.0.round() as i32,
                    fish_y = last_fish_xy.1.round() as i32,
                    steps,
                    quick_released,
                    calibration_saved,
                    "aim_cast_released (predictive_flick)"
                );
                self.last_escape_ctx = Some(CastEscapeContext {
                    drop_xy,
                    predicted_target_xy,
                    last_fish_xy,
                    fish_velocity,
                    target_is_gold: target.is_gold,
                    resume_after_ripple: true,
                });
                self.last_release_seg = release_seg;
                self.last_release_scene = release_scene;
                self.last_summary = Some(LastPredictiveAimSummary {
                    handoff,
                    predicted_target_xy,
                    raw_lead_px,
                    safe_lead_px,
                    quick_released,
                });
                Ok(FlickCastOutcome::CastReleased {
                    drop_xy,
                    steps,
                    calibration_saved,
                })
            }
            Ok(InternalPredictiveExit::Cancelled {
                reason,
                on_red,
                steps,
                predicted_target_xy,
                raw_lead_px,
                safe_lead_px,
                handoff,
            }) => {
                tracker.discard_attempt();
                guard.note_cancelled_reason(reason.as_str());
                self.last_escape_ctx = None;
                self.last_release_seg = None;
                self.last_release_scene = None;
                self.last_summary = Some(LastPredictiveAimSummary {
                    handoff,
                    predicted_target_xy,
                    raw_lead_px,
                    safe_lead_px,
                    quick_released: false,
                });

                let released_at = ctx.now();
                let mut idle_confirmed = false;

                if on_red {
                    let chk = sleep_and_capture_settled_after(
                        ctx,
                        released_at,
                        Duration::from_millis(cast_cfg.cancel_settle_ms),
                        frame_timeout,
                    )?;
                    let chk_view = FrameView::new(&chk)
                        .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;
                    idle_confirmed = is_settled_idle_hud(vision, &chk_view);
                } else {
                    let settle_deadline =
                        released_at + Duration::from_millis(cast_cfg.water_cancel_settle_ms);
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
                        Duration::from_millis(cast_cfg.retract_timeout_ms),
                        2,
                    )?;
                    if !retracted {
                        return Err(RuntimeError::Other(format!(
                            "predictive_flick cancel ({reason:?}, on_red={on_red}) failed to confirm idle HUD or retract active line"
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
                self.last_escape_ctx = None;
                self.last_release_seg = None;
                self.last_release_scene = None;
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
}

impl PondAimStrategy for PredictiveFlickAimStrategy {
    fn uses_predictive_reach(&self) -> bool {
        true
    }

    fn observe_patrol_frame(
        &mut self,
        bgr_720: &BgrImage,
        fishes: &[FishDetection],
        now: Instant,
        settled: bool,
    ) {
        self.patrol_tracker.observe(bgr_720, fishes, now, settled);
    }

    fn reset_patrol_tracking(&mut self) {
        self.patrol_tracker.clear_tracks();
    }

    fn aim_and_cast(
        &mut self,
        ctx: &TaskContext,
        vision: &FishingVision,
        stamina: &StaminaVision,
        guard: &mut FishingStopGuard,
        classifier: &mut dyn ReticleClassifier,
        tracker: &mut AdaptiveFlickTracker,
        target: &FishDetection,
        seg: &InlandSegResult,
        cast_cfg: &FlickCastConfig,
    ) -> Result<FlickCastOutcome, RuntimeError> {
        self.run_predictive_servo(
            ctx,
            vision,
            stamina,
            guard,
            None,
            Some(classifier),
            tracker,
            target,
            seg,
            cast_cfg,
            TargetFishQuality::All,
        )
    }

    fn aim_and_cast_with_backend(
        &mut self,
        ctx: &TaskContext,
        vision: &FishingVision,
        stamina: &StaminaVision,
        guard: &mut FishingStopGuard,
        backend: &mut dyn PondAiBackend,
        tracker: &mut AdaptiveFlickTracker,
        target: &FishDetection,
        seg: &InlandSegResult,
        cast_cfg: &FlickCastConfig,
        target_quality: TargetFishQuality,
        _pre_aim_frame: &BgrImage,
    ) -> Result<FlickCastOutcome, RuntimeError> {
        self.run_predictive_servo(
            ctx,
            vision,
            stamina,
            guard,
            Some(backend),
            None,
            tracker,
            target,
            seg,
            cast_cfg,
            target_quality,
        )
    }

    fn last_cast_escape_context(&self) -> Option<CastEscapeContext> {
        self.last_escape_ctx.clone()
    }

    fn last_cast_release_seg(&self) -> Option<&InlandSegResult> {
        self.last_release_seg.as_ref()
    }

    fn last_cast_release_scene(&self) -> Option<&HalfGrayScene> {
        self.last_release_scene.as_ref()
    }

    fn last_aim_target_xy(&self) -> Option<(f64, f64)> {
        self.last_summary.as_ref().map(|s| s.predicted_target_xy)
    }
}

/// Compute the fraction of half-resolution pixels that changed by at least
/// `WAIT_BITE_RESEGMENT_PIXEL_DIFF` outside player sprite, bottom-right HUD, and local bobber
/// neighborhoods (`56 px` in 720p space). Used to detect WaitBite camera zoom/shoreline shifts
/// even when synthetic or low-texture frames cannot yield a translation estimate (RRR1).
fn scene_changed_outside_bobber(
    a: &HalfGrayScene,
    b: &HalfGrayScene,
    exclude_pts_720: &[(f64, f64)],
) -> f64 {
    if a.width != b.width || a.height != b.height || a.data.len() != b.data.len() {
        return 1.0;
    }
    let w = a.width as usize;
    let h = a.height as usize;
    if w == 0 || h == 0 {
        return 0.0;
    }
    let excl_half: Vec<(f64, f64)> = exclude_pts_720
        .iter()
        .map(|&(x, y)| (x * 0.5, y * 0.5))
        .collect();
    let r_sq = 28.0_f64 * 28.0_f64; // 56 px in 720p space
    let mut valid = 0usize;
    let mut changed = 0usize;
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            // Exclude player sprite + rod region and bottom-right action HUD.
            if (257..383).contains(&x) && (110..272).contains(&y) {
                continue;
            }
            if x >= 500 && y >= 265 {
                continue;
            }
            let xf = x as f64;
            let yf = y as f64;
            if excl_half
                .iter()
                .any(|&(ex, ey)| (xf - ex).powi(2) + (yf - ey).powi(2) <= r_sq)
            {
                continue;
            }
            valid += 1;
            if a.data[row + x].abs_diff(b.data[row + x]) >= WAIT_BITE_RESEGMENT_PIXEL_DIFF {
                changed += 1;
            }
        }
    }
    if valid == 0 {
        0.0
    } else {
        (changed as f64) / (valid as f64)
    }
}

// ===========================================================================
// Post-Cast Bobber / Ripple / Fish Escape Monitor (`predictive_flick`)
// ===========================================================================

/// Enhanced post-cast escape monitor combining floating bobber/ripple tracking with live fish
/// proximity checks anchored on the detected bobber (falling back to cast `drop_xy`).
///
/// Honors `resume_after_ripple` (aligned with `inland_lake_fishing.py::_make_inland_escape_checker`):
/// - Ignores the initial landing splash (`< 1.35 s`) as a fish-contact ripple.
/// - Protects active fish-contact ripples while visible before the stale window (`7.5 s`).
/// - Resumes fish/bobber escape checks once the ripple fades or after `7.5 s`, enabling prompt
///   early retraction when a swimming fish leaves the cast area.
/// - Maintains a WaitBite-aligned water mask (seeded from the Aim release decision frame and
///   re-segmented via `backend.segment_inland` whenever camera viewpoint/zoom changes).
pub struct InlandPredictiveEscapeMonitor<'a> {
    vision: &'a FishingVision,
    active_seg: InlandSegResult,
    seg_scene: Option<HalfGrayScene>,
    /// Explicitly tracks whether `active_seg` is aligned with the current camera viewpoint (R4-2).
    /// Set to `false` whenever viewpoint-triggered re-segmentation fails or returns an invalid
    /// mask, pausing mask-dependent escape counting while retaining retry capability.
    seg_aligned: bool,
    /// Set to `true` when a drastic viewpoint change lacked a reliable translation mapping (R4-1)
    /// so stale pre-change `drop_xy` coordinates cannot accumulate false escape streaks or be
    /// revived by subsequent relative translations until fresh absolute bobber localization occurs.
    coords_unmapped: bool,
    escape_ctx: CastEscapeContext,
    /// Sub-pixel continuous coordinates corresponding to `escape_ctx.drop_xy` so repeated small
    /// translations never accumulate rounding drift across re-segmentation commits (R1-2).
    drop_xy_f: (f64, f64),
    target_quality: TargetFishQuality,
    grace: Duration,
    missing_confirm_frames: usize,
    anchored_bobber: Option<RefPoint>,
    /// Sub-pixel continuous coordinates corresponding to `anchored_bobber` (R1-2).
    anchored_bobber_f: Option<(f64, f64)>,
    bobber_missing_streak: usize,
    bobber_confirm_hits: usize,
    fish_away_streak: usize,
    prev_nearest_dist_px: Option<f64>,
    ripple_seen: bool,
    ever_saw_ripple: bool,
    ring_visible: bool,
    landing_ring: bool,
    splash_seen: bool,
    last_fish_check_at: Option<Instant>,
}

fn clamp_f64_to_720(x: f64, y: f64) -> (f64, f64) {
    (
        x.clamp(0.0, f64::from(REF_WIDTH - 1)),
        y.clamp(0.0, f64::from(REF_HEIGHT - 1)),
    )
}

fn f64_to_ref_point_clamped((x, y): (f64, f64)) -> RefPoint {
    let (cx, cy) = clamp_f64_to_720(x, y);
    RefPoint::new(cx.round() as u32, cy.round() as u32)
}

impl<'a> InlandPredictiveEscapeMonitor<'a> {
    pub fn new(
        vision: &'a FishingVision,
        seg: &'a InlandSegResult,
        escape_ctx: CastEscapeContext,
        target_quality: TargetFishQuality,
        grace_ms: u64,
        missing_confirm_frames: usize,
    ) -> Self {
        let seg_aligned = seg_has_valid_water_mask(seg);
        let drop_xy_f = (
            f64::from(escape_ctx.drop_xy.x),
            f64::from(escape_ctx.drop_xy.y),
        );
        Self {
            vision,
            active_seg: seg.clone(),
            seg_scene: None,
            seg_aligned,
            coords_unmapped: false,
            escape_ctx,
            drop_xy_f,
            target_quality,
            grace: Duration::from_millis(grace_ms),
            missing_confirm_frames: missing_confirm_frames.max(1),
            anchored_bobber: None,
            anchored_bobber_f: None,
            bobber_missing_streak: 0,
            bobber_confirm_hits: 0,
            fish_away_streak: 0,
            prev_nearest_dist_px: None,
            ripple_seen: false,
            ever_saw_ripple: false,
            ring_visible: false,
            landing_ring: false,
            splash_seen: false,
            last_fish_check_at: None,
        }
    }

    /// Attach the reference half-resolution scene corresponding to `seg` (typically the Aim
    /// release decision frame) so any subsequent cast-release zoom-out or camera shift during
    /// `WaitBite` triggers immediate re-segmentation (RRR1).
    pub fn with_reference_scene(mut self, scene: Option<HalfGrayScene>) -> Self {
        self.seg_scene = scene;
        self
    }

    pub fn active_seg(&self) -> &InlandSegResult {
        &self.active_seg
    }

    pub fn seg_aligned(&self) -> bool {
        self.seg_aligned
    }

    pub fn coords_unmapped(&self) -> bool {
        self.coords_unmapped
    }

    pub fn drop_xy(&self) -> RefPoint {
        self.escape_ctx.drop_xy
    }

    pub fn anchored_bobber(&self) -> Option<RefPoint> {
        self.anchored_bobber
    }

    pub fn ripple_seen(&self) -> bool {
        self.ripple_seen
    }

    pub fn check_escaped(
        &mut self,
        view: &FrameView<'_>,
        now: Instant,
        started_at: Instant,
        backend: &mut dyn PondAiBackend,
    ) -> bool {
        let elapsed = now.saturating_duration_since(started_at);

        // RRR1 + R4-1 + R4-2 + R1-1/R1-2/R1-3: Keep WaitBite water evidence and reference
        // coordinates aligned with the current camera frame:
        // - Estimate `(dx, dy)` before overwriting `seg_scene`.
        // - Whenever re-segmentation commits a new `seg_scene` and coordinates are currently
        //   mapped (`!coords_unmapped`), apply ANY reliable `detected_shift` (including small
        //   `< 6 px` shifts) in sub-pixel precision so cumulative drift is never dropped (R1-2),
        //   while preserving continuous escape streaks across valid transforms (R1-3).
        // - Once `coords_unmapped` is true after an unmapped drastic viewpoint change, NEVER
        //   revive stale pre-change coordinates with subsequent relative shifts (R1-1); keep
        //   `coords_unmapped = true` until fresh absolute bobber localization re-establishes it.
        let cur_scene = HalfGrayScene::from_bgr_720(view.frame_720());
        let mut excl_pts = Vec::with_capacity(2);
        if !self.coords_unmapped {
            excl_pts.push(self.drop_xy_f);
            if let Some(anc_f) = self.anchored_bobber_f {
                excl_pts.push(anc_f);
            }
        }
        let (need_resegment, detected_shift, drastic_scene_change) =
            if !self.seg_aligned || !seg_has_valid_water_mask(&self.active_seg) {
                let shift = self.seg_scene.as_ref().and_then(|ref_scene| {
                    estimate_scene_translation_px(ref_scene, &cur_scene, &excl_pts, false)
                });
                let changed = self.seg_scene.as_ref().is_some_and(|ref_scene| {
                    scene_changed_outside_bobber(ref_scene, &cur_scene, &excl_pts)
                        >= WAIT_BITE_RESEGMENT_CHANGE_RATIO
                });
                (true, shift, changed)
            } else if let Some(ref ref_scene) = self.seg_scene {
                let shift =
                    estimate_scene_translation_px(ref_scene, &cur_scene, &excl_pts, false);
                let shift_hit = shift
                    .is_some_and(|(sx, sy)| sx.hypot(sy) >= WAIT_BITE_RESEGMENT_SHIFT_PX);
                let changed = scene_changed_outside_bobber(ref_scene, &cur_scene, &excl_pts)
                    >= WAIT_BITE_RESEGMENT_CHANGE_RATIO;
                (shift_hit || changed, shift, changed)
            } else {
                self.seg_scene = Some(cur_scene.clone());
                (false, None, false)
            };

        if need_resegment {
            match backend.segment_inland(view.frame_720()) {
                Ok(fresh_seg) if seg_has_valid_water_mask(&fresh_seg) => {
                    self.active_seg = fresh_seg;
                    self.seg_scene = Some(cur_scene);
                    self.seg_aligned = true;
                }
                _ => {
                    // R4-2: Re-segmentation failed or produced an invalid/empty water mask.
                    // Keep `seg_scene` intact so subsequent frames keep retrying and preserve
                    // translation reference, and pause mask-dependent escape counting.
                    self.seg_aligned = false;
                    return false;
                }
            }

            // R1-1 / R1-2 / R1-3: Only propagate relative translation when existing coordinates
            // are still validly mapped. Apply ANY reliable translation (including `< 6 px` shifts
            // whenever `seg_scene` advances) without resetting continuous escape streaks.
            if !self.coords_unmapped {
                if let Some((sx, sy)) = detected_shift {
                    self.drop_xy_f = clamp_f64_to_720(self.drop_xy_f.0 + sx, self.drop_xy_f.1 + sy);
                    self.escape_ctx.drop_xy = f64_to_ref_point_clamped(self.drop_xy_f);
                    if let Some((ax, ay)) = self.anchored_bobber_f {
                        let next_anc = clamp_f64_to_720(ax + sx, ay + sy);
                        self.anchored_bobber_f = Some(next_anc);
                        self.anchored_bobber = Some(f64_to_ref_point_clamped(next_anc));
                    }
                } else if drastic_scene_change {
                    self.anchored_bobber = None;
                    self.anchored_bobber_f = None;
                    self.bobber_confirm_hits = 0;
                    self.coords_unmapped = true;
                    self.bobber_missing_streak = 0;
                    self.fish_away_streak = 0;
                    self.prev_nearest_dist_px = None;
                }
            }
        }

        if !self.seg_aligned {
            return false;
        }

        let has_water = seg_has_valid_water_mask(&self.active_seg);
        let mut drop = self.escape_ctx.drop_xy;

        // RR4 + R4-1 + R1-1: Distinguish "no bobber detected" from "candidate rejected by
        // anchor/drop distance conflict". When `coords_unmapped` is true (drastic unmapped
        // viewpoint shift), accept a freshly localized bobber directly as the new absolute anchor
        // & drop reference rather than comparing against stale pre-shift coordinates.
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        enum BobberObservation {
            NotDetected,
            Confirmed(RefPoint),
            ConflictRejected,
        }

        let bobber_obs = if has_water {
            match self
                .vision
                .detect_inland_bobber(view, &self.active_seg.water_mask)
            {
                None => BobberObservation::NotDetected,
                Some(pos) => {
                    if self.coords_unmapped {
                        BobberObservation::Confirmed(pos)
                    } else {
                        let dist_drop = (f64::from(pos.x) - f64::from(drop.x))
                            .hypot(f64::from(pos.y) - f64::from(drop.y));
                        let within_drop = dist_drop <= ESCAPE_FLICK_BOBBER_MAX_OFFSET_PX;
                        let within_reanchor = self.anchored_bobber.is_none_or(|prev| {
                            (f64::from(pos.x) - f64::from(prev.x))
                                .hypot(f64::from(pos.y) - f64::from(prev.y))
                                <= ESCAPE_BOBBER_REANCHOR_MAX_JUMP_PX
                        });
                        if within_drop && within_reanchor {
                            BobberObservation::Confirmed(pos)
                        } else {
                            BobberObservation::ConflictRejected
                        }
                    }
                }
            }
        } else {
            BobberObservation::NotDetected
        };
        match bobber_obs {
            BobberObservation::Confirmed(pos) => {
                if self.coords_unmapped {
                    self.drop_xy_f = (f64::from(pos.x), f64::from(pos.y));
                    self.escape_ctx.drop_xy = pos;
                    drop = pos;
                    self.coords_unmapped = false;
                }
                if let Some(prev_anc) = self.anchored_bobber {
                    let jump = (f64::from(pos.x) - f64::from(prev_anc.x))
                        .hypot(f64::from(pos.y) - f64::from(prev_anc.y));
                    if jump <= 24.0 {
                        self.bobber_confirm_hits = self.bobber_confirm_hits.saturating_add(1);
                    } else {
                        self.bobber_confirm_hits = 1;
                    }
                } else {
                    self.bobber_confirm_hits = 1;
                }
                self.anchored_bobber = Some(pos);
                self.anchored_bobber_f = Some((f64::from(pos.x), f64::from(pos.y)));
                self.bobber_missing_streak = 0;
            }
            BobberObservation::ConflictRejected => {
                // RRR2: Re-anchor conflict interrupts consecutive missing-bobber counting while
                // preserving the original anchor and letting fish proximity evidence decide.
                self.bobber_missing_streak = 0;
            }
            BobberObservation::NotDetected => {
                if self.coords_unmapped {
                    // R4-1 + R1-1: Do not accumulate escape streaks using unmapped pre-shift
                    // coordinates before fresh absolute localization is rebuilt on the new view.
                    return false;
                }
            }
        }

        let anchor = self.anchored_bobber.unwrap_or(drop);
        let mut ring = if has_water {
            self.vision
                .detect_inland_bobber_ripple(view, &self.active_seg.water_mask, anchor)
        } else {
            false
        };
        if !ring && has_water {
            if (f64::from(anchor.x) - f64::from(drop.x))
                .hypot(f64::from(anchor.y) - f64::from(drop.y))
                > 45.0
            {
                ring = self
                    .vision
                    .detect_inland_bobber_ripple(view, &self.active_seg.water_mask, drop);
            }
        }

        // R7: Distinguish genuinely new ripples (`new_ring`) from persistent old ripples so a
        // continuous ripple past `ESCAPE_STALE_CHECK_AFTER_MS` (7.5 s) resumes fish checks.
        let new_ring = ring && !self.ring_visible;
        self.ring_visible = ring;

        if ring && !self.splash_seen {
            self.splash_seen = true;
            self.landing_ring = elapsed < Duration::from_millis(RIPPLE_SPLASH_END_MS);
        }
        if self.escape_ctx.resume_after_ripple && self.ripple_seen {
            if ring && elapsed < Duration::from_millis(ESCAPE_STALE_CHECK_AFTER_MS) {
                return false;
            }
            self.ripple_seen = false;
        }
        if !ring {
            self.landing_ring = false;
        } else if !self.landing_ring
            && (!self.escape_ctx.resume_after_ripple
                || new_ring
                || elapsed < Duration::from_millis(ESCAPE_STALE_CHECK_AFTER_MS))
        {
            self.ripple_seen = true;
            self.ever_saw_ripple = true;
            self.bobber_missing_streak = 0;
            self.fish_away_streak = 0;
            self.prev_nearest_dist_px = None;
            return false;
        }

        if elapsed < self.grace {
            return false;
        }

        // R8 + RR4 + P1: Only trigger bobber-disappearance early exit when a previously anchored
        // bobber was confirmed statically across >= 2 frames (`bobber_confirm_hits >= 2`,
        // rejecting single-frame splash/foam noise) and is now genuinely NOT detected.
        if has_water
            && self.anchored_bobber.is_some()
            && self.bobber_confirm_hits >= 2
            && matches!(bobber_obs, BobberObservation::NotDetected)
            && !ring
        {
            self.bobber_missing_streak = self.bobber_missing_streak.saturating_add(1);
            if self.bobber_missing_streak >= self.missing_confirm_frames {
                return true;
            }
        }

        // 2. Periodically verify fish shadow proximity around the bobber / drop point using a
        //    single `conf = 0.16` pass that separates strong (`>= 0.35/0.36`) from weak
        //    (`0.16..0.35`) shadows for the 11.5 s / 12.5 s weak-shadow escape veto.
        let due_for_fish_check = self.last_fish_check_at.is_none_or(|last| {
            now.saturating_duration_since(last) >= Duration::from_millis(ESCAPE_FISH_CHECK_INTERVAL_MS)
        });
        if due_for_fish_check {
            self.last_fish_check_at = Some(now);
            if let Ok(fishes) = detect_escape_fishes_weak(backend, view.frame_720(), &self.active_seg)
            {
                let mut nearest_strong: Option<f64> = None;
                let mut nearest_weak: Option<f64> = None;
                for f in fishes.iter().filter(|f| {
                    f.cx.is_finite()
                        && f.cy.is_finite()
                        && self.target_quality.matches_detection(f)
                }) {
                    let d = (f.cx - f64::from(anchor.x)).hypot(f.cy - f64::from(anchor.y));
                    let strong_thr = if f.is_gold {
                        POND_GOLD_CONF_THRESHOLD
                    } else {
                        POND_FISH_CONF_THRESHOLD
                    };
                    if f.confidence >= strong_thr {
                        nearest_strong = Some(nearest_strong.map_or(d, |cur| cur.min(d)));
                    } else if f.confidence >= WEAK_SHADOW_CONF_THRESHOLD {
                        nearest_weak = Some(nearest_weak.map_or(d, |cur| cur.min(d)));
                    }
                }

                let radius = if elapsed >= Duration::from_millis(ESCAPE_STALE_CHECK_AFTER_MS) {
                    ESCAPE_STALE_RADIUS_PX
                } else {
                    ESCAPE_CHECK_RADIUS_PX
                };
                let approaching = match (nearest_strong, self.prev_nearest_dist_px) {
                    (Some(cur), Some(prev))
                        if cur <= ESCAPE_APPROACHING_MAX_RADIUS_PX
                            && prev - cur >= ESCAPE_APPROACHING_MIN_STEP_PX =>
                    {
                        true
                    }
                    _ => false,
                };
                self.prev_nearest_dist_px = nearest_strong;

                let weak_veto_grace = Duration::from_millis(if self.ever_saw_ripple {
                    WEAK_SHADOW_POST_RIPPLE_GRACE_MS
                } else {
                    WEAK_SHADOW_EMPTY_GRACE_MS
                });
                let weak_shadow_veto = elapsed < weak_veto_grace
                    && nearest_weak.is_some_and(|d| d <= radius);

                if nearest_strong.is_none_or(|d| d > radius) && !approaching && !weak_shadow_veto {
                    self.fish_away_streak = self.fish_away_streak.saturating_add(1);
                    let away_limit = self.missing_confirm_frames.min(3).max(1);
                    if self.fish_away_streak >= away_limit {
                        return true;
                    }
                } else {
                    self.fish_away_streak = 0;
                }
            }
        }

        false
    }
}

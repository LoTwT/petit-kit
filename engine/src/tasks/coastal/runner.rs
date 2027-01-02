//! Single-threaded synchronous coastal fishing state machine
//! (`CoastalPhase::{Patrol, Sidestep, Turnaround, Approach, Aim, WaitBite, Reel}`).
//!
//! ## Hard Invariants Enforced Throughout
//! - **Walk-Only Patrol, Sidestep, Approach & Return (User Decision Q6)**: Strictly pure `WASD`
//!   via [`coastal_walk_only_held_inputs`] — ZERO `LogicalKey::Sprint` (`LShift`) and ZERO
//!   right-mouse sprint.
//! - **3D Zero `MoveAbs`**: Never calls `click_left`, `drag_left`, `move_ref`, or `MouseLeftDown(pt)`.
//! - **Direct PR-6 `flick_cast`**: Coastal fishing uses PR-6 [`flick_cast`] directly (NO
//!   `predictive_flick`, NO SIFT).
//! - **Single Shared `Arc<FishingPreEmitGuard>`**: Built once, registered on `TaskContext`,
//!   attached to `FishingStopGuard::with_pre_emit_guard`, and forwarded to every `*_with_guard`
//!   entry point.
//! - **Causal Post-Action Frames & Fail-Closed Recovery**: Every post-action verification anchors
//!   `TaskContext::capture_fresh_after(action_done_at + settle, ...)`; any rod reset/retract
//!   returning `Ok(false)` aborts fail-closed; RAII exit guard releases all held inputs on every
//!   termination path.
//! - **PR-8b Unified Wooden-Pier Bypass**: [`CoastalContourObstaclePolicy`] defaults to
//!   [`UnifiedPierBypassPolicy`] when `cfg.pier_bypass_enabled == true` (default), merging
//!   `coastal_seg` class 2 (`wooden_pier`) into `contour_2d`'s distance field with 2-frame
//!   debounce and `pier_bottom_y` gating while suppressing fish casting during active bypass.

use crate::game::{LogicalKey, RefPoint, REF_HEIGHT, REF_WIDTH};
use crate::platform::{Frame, HeldInputs, PlatformError};
use crate::runtime::{RuntimeError, TaskContext, MAX_MOVE_REL_DX};
use crate::tasks::coastal::patrol::{
    coastal_walk_keys_unit_vector, coastal_walk_only_held_inputs, evaluate_walk_progress,
    invert_coastal_walk_keys, measure_coastal_ground_shift_px, ocean_band_coverage,
    CoastalContourObstaclePolicy, CoastalContourPlan, CoastalPatrolCommand, CoastalPatrolConfig,
    CoastalPatrolController, MotionAssessment, NoOpPierBypassPolicy, OceanSide,
    COASTAL_DEFAULT_STALL_SHIFT_PX,
};
use crate::tasks::coastal::pier::{UnifiedPierBypassConfig, UnifiedPierBypassPolicy};
use crate::tasks::coastal::target::{
    choose_coastal_approach_keys, filter_castable_coastal_fishes, is_plan_on_coastal_route,
    is_ready_to_cast_coastal, measure_coastal_shore_distance_px, CoastalSkipZoneReason,
    CoastalSkipZoneTracker, COASTAL_FISH_DEFAULT_MIN_CONF, COASTAL_FISH_MAX_OCEAN_DIST_PX,
    COASTAL_FISH_MAX_Y, COASTAL_SHORE_ALREADY_AT_EDGE_PX,
};
use crate::tasks::coastal::{CoastalFishingConfig, CoastalPhase};
use crate::tasks::fishing::ai::{
    build_fish_hud_mask, classify_water_lighting, run_coastal_seg,
    run_fish_det_with_known_lighting, run_fish_det_with_lighting_norm, CoastalSegOptions,
    CoastalSegResult, FishDetOptions, FishDetection, ReticleClassification, WaterLighting,
    DEFAULT_PLAYER_XY, FISH_EXCLUDE_ELLIPSE_RX, FISH_EXCLUDE_ELLIPSE_RY,
};
use crate::tasks::fishing::auto_eat::{
    recover_stamina_via_auto_eat, AutoEatConfig, AutoEatTracker,
};
use crate::tasks::fishing::calibration::{
    AdaptiveFlickTracker, CalibrationStore, CalibrationStoreMode,
};
use crate::tasks::fishing::cast::{
    flick_cast_with_provider, AimVisionProvider, FlickCancelReason, FlickCastConfig,
    FlickCastOutcome, OnnxReticleClassifier, ReticleClassifier,
};
use crate::tasks::fishing::guard::{
    recoverable_stamina_code, resolve_stamina_emit_block, FishingCoreOutcome, FishingPreEmitGuard,
    FishingStopGuard, FishingStopPolicy, FishingStopTrigger, TargetFishQuality,
};
use crate::tasks::fishing::reel::{
    dismiss_catch_dialogue_with_guard, run_reel_loop, wait_for_bite_with_hint, BiteOutcome,
    DialogueDismissOutcome, ReelConfig, ReelOutcome, WaitBiteConfig,
};
use crate::tasks::fishing::rod::{
    ensure_fishing_rod_equipped_strict_with_guard, is_idle_hud, is_settled_idle_hud,
    pitch_to_top_down, reset_active_rod_with_guard, PitchConfig, RodEquipConfig,
    DEFAULT_FISHING_FRAME_TIMEOUT_MS,
};
use crate::tasks::fishing::vision::{FishingVisionBundle, StaminaVision};
use crate::vision::cv::{BgrImage, FrameView};
use crate::vision::onnx_pool::{CoastalModelPool, LoadedModel};
use crate::vision::VisionError;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Maximum Euclidean shift (720p px) to re-match a tracked coastal target fish across steps.
const COASTAL_FISH_CONFIRM_MATCH_PX: f64 = 120.0;

/// Maximum horizontal relative mouse chunk per camera rotation step.
const COASTAL_YAW_CHUNK_DX: i32 = 260;

/// Maximum age of a cached frame allowed to authorize a new press intent (`< DEFAULT_INTENT_TTL`).
const FRESH_ACTION_FRAME_MAX_AGE: Duration = Duration::from_millis(80);

/// Default cumulative visual displacement cap during coastal shore approach (720p px).
pub const DEFAULT_COASTAL_MAX_APPROACH_DISPLACEMENT_PX: f64 = 220.0;

/// Default radius around bobber drop point checked by coastal bite-escape monitor (720p px).
pub const COASTAL_ESCAPE_FISH_RADIUS_PX: f64 = 185.0;

/// Initial snap radius (720p px) to re-acquire the target coastal fish after holding LMB triggers
/// a 70–190 px aiming camera pan (aligned with MaaPetit `coastal_vision.py:8061`).
const COASTAL_AIM_INITIAL_SNAP_RADIUS_PX: f64 = 220.0;
/// Frame-to-frame snap radius (720p px) for tracking a swimming coastal fish during aiming.
const COASTAL_AIM_TRACK_SNAP_RADIUS_PX: f64 = 150.0;
/// Shoreward horizontal pull magnitude per cancel-pull step (`ocean_side.inland_sign() * 240`,
/// aligned with MaaPetit `coastal_vision.py:6302-6315`).
const COASTAL_CANCEL_PULL_DX_MAG: i32 = 240;

// ===========================================================================
// 1. Injectable AI Backend (`CoastalAiBackend` / `OnnxCoastalAiBackend`)
// ===========================================================================

/// Injectable AI inference backend for coastal fishing (`coastal_seg` + `fish_det` + `reticle_cls`).
///
/// Production code wraps [`CoastalModelPool`] via [`OnnxCoastalAiBackend`]; offline deterministic
/// tests inject mock implementations with zero `.onnx` files.
/// Default consecutive idle frames showing tool wheel visible without equipped/active rod
/// before triggering automatic `Tab` rod re-equip during coastal patrol.
const DEFAULT_COASTAL_ROD_MISSING_CONFIRM_FRAMES: usize = 3;
/// Default consecutive rod re-equip failures before converging to `SafetyStop("rod_equip_failed")`.
const DEFAULT_COASTAL_MAX_CONSECUTIVE_ROD_EQUIP_FAILURES: usize = 2;
/// Default non-dialogue HUD occlusion convergence timeout (9 s) during coastal patrol.
const DEFAULT_COASTAL_HUD_OCCLUSION_TIMEOUT_MS: u64 = 9_000;
/// Default poll interval while observing a potentially transient non-dialogue HUD occlusion.
const DEFAULT_COASTAL_HUD_OCCLUSION_POLL_MS: u64 = 150;

/// Default maximum consecutive coastal catches chained at the same shoreline spot (`8`).
pub const DEFAULT_COASTAL_MAX_CHAINED_SCHOOL_CATCHES: usize = 8;
/// Weak fish-shadow confidence threshold for coastal WaitBite escape veto (`0.16`).
const COASTAL_WEAK_SHADOW_CONF: f32 = 0.16;
/// Extended coastal grace window when a weak (`0.16..min_conf`) fish shadow stays near `drop_xy`.
const COASTAL_WEAK_SHADOW_GRACE_MS: u64 = 11_500;

fn dynamic_coastal_approach_pulse_ms(base_ms: u64, shore_dist_px: Option<f64>) -> u64 {
    if base_ms < 150 {
        return base_ms;
    }
    let Some(dist) = shore_dist_px else {
        return base_ms;
    };
    let span = (280.0 - COASTAL_SHORE_ALREADY_AT_EDGE_PX).max(1.0);
    let t = ((dist - COASTAL_SHORE_ALREADY_AT_EDGE_PX) / span).clamp(0.0, 1.0);
    (150.0 + t * (360.0 - 150.0)).round() as u64
}

pub trait CoastalAiBackend {
    fn segment_coastal(&mut self, bgr_720: &BgrImage) -> Result<CoastalSegResult, VisionError>;

    fn detect_fish(
        &mut self,
        bgr_720: &BgrImage,
        opts: &FishDetOptions<'_>,
    ) -> Result<Vec<FishDetection>, VisionError>;

    fn detect_fish_with_lighting(
        &mut self,
        bgr_720: &BgrImage,
        opts: &FishDetOptions<'_>,
        _lighting: WaterLighting,
    ) -> Result<Vec<FishDetection>, VisionError> {
        self.detect_fish(bgr_720, opts)
    }

    fn reticle_classifier(&mut self) -> &mut dyn ReticleClassifier;
}

/// Production [`CoastalAiBackend`] backed by [`CoastalModelPool`].
pub struct OnnxCoastalAiBackend<'a> {
    coastal_seg: &'a mut LoadedModel,
    fish_det: &'a mut LoadedModel,
    reticle: OnnxReticleClassifier<'a>,
    seg_opts: CoastalSegOptions,
}

impl<'a> OnnxCoastalAiBackend<'a> {
    pub fn new(pool: &'a mut CoastalModelPool) -> Self {
        Self {
            coastal_seg: &mut pool.coastal_seg,
            fish_det: &mut pool.fish_det,
            reticle: OnnxReticleClassifier::new(&mut pool.reticle_cls),
            seg_opts: CoastalSegOptions::default(),
        }
    }
}

impl CoastalAiBackend for OnnxCoastalAiBackend<'_> {
    fn segment_coastal(&mut self, bgr_720: &BgrImage) -> Result<CoastalSegResult, VisionError> {
        run_coastal_seg(self.coastal_seg, bgr_720, self.seg_opts)
    }

    fn detect_fish(
        &mut self,
        bgr_720: &BgrImage,
        opts: &FishDetOptions<'_>,
    ) -> Result<Vec<FishDetection>, VisionError> {
        run_fish_det_with_lighting_norm(self.fish_det, bgr_720, opts).map(|(fishes, _)| fishes)
    }

    fn detect_fish_with_lighting(
        &mut self,
        bgr_720: &BgrImage,
        opts: &FishDetOptions<'_>,
        lighting: WaterLighting,
    ) -> Result<Vec<FishDetection>, VisionError> {
        run_fish_det_with_known_lighting(self.fish_det, bgr_720, opts, lighting)
    }

    fn reticle_classifier(&mut self) -> &mut dyn ReticleClassifier {
        &mut self.reticle
    }
}

// ===========================================================================
// 2. Runtime Configuration & Outcome Summary
// ===========================================================================

/// Detailed timing and threshold configuration for the coastal fishing state machine.
#[derive(Debug, Clone)]
pub struct CoastalRuntimeConfig {
    pub rod: RodEquipConfig,
    pub pitch: PitchConfig,
    /// Lightweight 2-step top-down pitch config used after auto-eat recovery (ZERO `MoveAbs`).
    pub light_pitch: PitchConfig,
    pub cast: FlickCastConfig,
    pub wait_bite: WaitBiteConfig,
    pub reel: ReelConfig,
    pub auto_eat: AutoEatConfig,
    pub patrol: CoastalPatrolConfig,
    /// Unified `contour_2d` wooden-pier bypass parameters (PR-8b).
    pub pier_bypass: UnifiedPierBypassConfig,
    /// Minimum fish detection confidence threshold (default `0.36`).
    pub min_fish_confidence: f32,
    /// Maximum Walk-Only shore-approach pulses per target.
    pub max_approach_pulses: usize,
    /// Duration of each shore-approach walk pulse (ms).
    pub approach_pulse_ms: u64,
    /// Settle delay after releasing walk keys before capturing causal post-move frame (ms).
    pub move_settle_ms: u64,
    /// Minimum visual ground shift (720p px) below which an approach pulse counts as stalled.
    pub airwall_stall_px: f64,
    /// Consecutive confirmed stalled approach pulses required to declare an air wall.
    pub airwall_confirm_streak: usize,
    /// Cumulative confirmed visual displacement cap during shore approach (720p px).
    pub max_approach_displacement_px: f64,
    /// Maximum contour distance (720p px) below which return-to-coastline finishes early.
    pub return_done_lane_dist_px: f64,
    /// Grace window (ms) after casting before coastal fish-departure escape checks activate.
    pub escape_grace_ms: u64,
    /// Minimum interval (ms) between coastal fish-departure checks during `WaitBite`.
    pub escape_check_interval_ms: u64,
    /// Consecutive checks with zero fish shadows near `drop_xy` required to retract early.
    pub escape_missing_checks: usize,
    /// Per-frame capture wait timeout (ms).
    pub frame_timeout_ms: u64,
    /// Optional cap on patrol loop iterations (`None` = bounded by `FishingStopGuard`).
    pub max_patrol_ticks: Option<usize>,
    /// Whether to save UID-masked diagnostic screenshots on stamina safety stops.
    pub save_safety_diagnostics: bool,
    /// Consecutive idle frames showing tool wheel visible without equipped/active rod before
    /// triggering automatic `Tab` rod re-equip (`0` = disabled).
    pub rod_missing_confirm_frames: usize,
    /// Consecutive failed rod re-equip cycles before `SafetyStop("rod_equip_failed")`.
    pub max_consecutive_rod_equip_failures: usize,
    /// Bounded duration (ms) of persistent non-dialogue idle HUD loss before `SafetyStop("hud_occluded")`
    /// (`0` = disabled).
    pub hud_occlusion_timeout_ms: u64,
    /// Poll interval (ms) while waiting to confirm persistent HUD occlusion.
    pub hud_occlusion_poll_ms: u64,
    /// Maximum consecutive catches chained at the same shoreline spot without returning to route.
    pub max_chained_school_catches: usize,
}

impl CoastalRuntimeConfig {
    pub fn from_coastal_config(_cfg: &CoastalFishingConfig) -> Self {
        Self {
            rod: RodEquipConfig::default(),
            pitch: PitchConfig::default(),
            light_pitch: PitchConfig::light(),
            cast: FlickCastConfig::default(),
            wait_bite: WaitBiteConfig::default(),
            reel: ReelConfig::default(),
            auto_eat: AutoEatConfig::default(),
            patrol: CoastalPatrolConfig::default(),
            pier_bypass: UnifiedPierBypassConfig::default(),
            min_fish_confidence: COASTAL_FISH_DEFAULT_MIN_CONF,
            max_approach_pulses: 4,
            approach_pulse_ms: 200,
            move_settle_ms: 60,
            airwall_stall_px: COASTAL_DEFAULT_STALL_SHIFT_PX,
            airwall_confirm_streak: 2,
            max_approach_displacement_px: DEFAULT_COASTAL_MAX_APPROACH_DISPLACEMENT_PX,
            return_done_lane_dist_px: 65.0,
            escape_grace_ms: 7_500,
            escape_check_interval_ms: 450,
            escape_missing_checks: 3,
            frame_timeout_ms: DEFAULT_FISHING_FRAME_TIMEOUT_MS,
            max_patrol_ticks: None,
            save_safety_diagnostics: true,
            rod_missing_confirm_frames: DEFAULT_COASTAL_ROD_MISSING_CONFIRM_FRAMES,
            max_consecutive_rod_equip_failures: DEFAULT_COASTAL_MAX_CONSECUTIVE_ROD_EQUIP_FAILURES,
            hud_occlusion_timeout_ms: DEFAULT_COASTAL_HUD_OCCLUSION_TIMEOUT_MS,
            hud_occlusion_poll_ms: DEFAULT_COASTAL_HUD_OCCLUSION_POLL_MS,
            max_chained_school_catches: DEFAULT_COASTAL_MAX_CHAINED_SCHOOL_CATCHES,
        }
    }
}

fn coastal_cancel_patrol_cooldown_ms(reason: FlickCancelReason) -> u64 {
    match reason {
        FlickCancelReason::OutOfRangeRed | FlickCancelReason::OnTargetMiss => 2_200,
        FlickCancelReason::Timeout | FlickCancelReason::StepLimitReached => 1_800,
        FlickCancelReason::ReticleLost => 1_400,
    }
}

fn save_coastal_diagnostic_with_meta(
    ctx: &TaskContext,
    enabled: bool,
    code: &str,
    frame: &Arc<Frame>,
    diag_seq: &mut u64,
    meta: serde_json::Value,
) {
    if !enabled {
        return;
    }
    *diag_seq = diag_seq.saturating_add(1);
    let filename = format!("fishing_{code}_{}_{}.png", frame.seq, *diag_seq);
    let json_str = serde_json::to_string_pretty(&meta).unwrap_or_else(|_| "{}".into());
    let _ = ctx.save_diagnostic_with_metadata(
        filename,
        Arc::clone(frame),
        Vec::new(),
        None,
        json_str,
    );
}

/// Summary metrics returned by [`run_coastal_fishing_with_backend`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoastalRunSummary {
    pub core: FishingCoreOutcome,
    pub ocean_side: Option<OceanSide>,
    pub patrol_ticks: u32,
    pub sidesteps: u32,
    pub turnarounds: u32,
    pub pier_bypasses: u32,
    pub pier_bypass_ticks: u32,
    pub approach_attempts: u32,
    pub airwall_aborts: u32,
    pub return_steps: u32,
    pub skip_zones_recorded: u32,
    pub phases_visited: Vec<CoastalPhase>,
}

// ===========================================================================
// 3. Internal Helpers (Guaranteed Pure-Release, Causal Frames, Sidestep, Turnaround)
// ===========================================================================

#[derive(Debug, Clone)]
struct CoastalApproachPulseRecord {
    keys: Vec<LogicalKey>,
    pulse_ms: u64,
    confirmed_motion: bool,
}

#[derive(Debug, Default)]
struct CoastalApproachTrace {
    moved_pulses: Vec<CoastalApproachPulseRecord>,
    cum_displacement_px: f64,
    unmeasured_pulses: usize,
    hit_airwall: bool,
    pre_approach_plan: Option<CoastalContourPlan>,
}

enum SidestepOutcome {
    /// Forward probe visually confirmed walking progress past the obstacle.
    Cleared,
    /// Confirmed obstruction (`MotionAssessment::Stalled` on forward probe or ocean coverage
    /// dropped below guardrail) -> escalate to 180° turnaround.
    Blocked,
    /// Bounded sidestep steps finished with low-texture `Unmeasurable` forward probe and no
    /// confirmed stall or ocean-coverage failure -> resume patrol without blind 180° turnaround.
    Unconfirmed,
    LimitReached(FishingStopTrigger),
}

enum TurnaroundOutcome {
    Locked,
    NotLocked,
    LimitReached(FishingStopTrigger),
}

fn set_phase(
    ctx: &TaskContext,
    phase: CoastalPhase,
    visited: &mut Vec<CoastalPhase>,
    stop_guard: &mut FishingStopGuard,
) {
    ctx.set_phase_label(phase.as_label());
    if visited.last().copied() != Some(phase) {
        visited.push(phase);
    }
    stop_guard.publish_telemetry(
        ctx,
        phase.as_telemetry_phase(),
        false,
        phase.as_telemetry_detail(),
        false,
    );
}

fn release_all_held_best_effort(ctx: &TaskContext, fallback_frame: &Arc<Frame>) {
    let f = ctx
        .latest_frame()
        .unwrap_or_else(|| Arc::clone(fallback_frame));
    let _ = ctx.set_held_inputs(&HeldInputs::empty(), &f);
}

fn capture_next_or_fresh(
    ctx: &TaskContext,
    last_seq: u64,
    timeout: Duration,
) -> Result<Arc<Frame>, RuntimeError> {
    if ctx.is_stopped() {
        return Err(RuntimeError::Stopped(ctx.stop_reason()));
    }
    match ctx.wait_frame_after_seq(last_seq, timeout) {
        Ok(f) => Ok(f),
        Err(RuntimeError::Stopped(r)) => Err(RuntimeError::Stopped(r)),
        Err(RuntimeError::Platform(PlatformError::FrozenFrame(_))) if ctx.is_stopped() => {
            Err(RuntimeError::Stopped(ctx.stop_reason()))
        }
        Err(err) => Err(err),
    }
}

/// Strictly require a causal post-action frame captured AFTER `min_captured_at` (`action_done_at + settle`).
fn capture_fresh_settled_after(
    ctx: &TaskContext,
    min_captured_at: Instant,
    timeout: Duration,
) -> Result<Arc<Frame>, RuntimeError> {
    if ctx.is_stopped() {
        return Err(RuntimeError::Stopped(ctx.stop_reason()));
    }
    match ctx.capture_fresh_after(min_captured_at, timeout) {
        Ok(f) => Ok(f),
        Err(RuntimeError::Stopped(r)) => Err(RuntimeError::Stopped(r)),
        Err(RuntimeError::Platform(PlatformError::FrozenFrame(_))) if ctx.is_stopped() => {
            Err(RuntimeError::Stopped(ctx.stop_reason()))
        }
        Err(err) => Err(err),
    }
}

/// Refresh `cur_frame` whenever its age exceeds `FRESH_ACTION_FRAME_MAX_AGE` so long recoveries
/// never pass stale frames to `validate_intent`.
fn ensure_fresh_frame(
    ctx: &TaskContext,
    cur_frame: &mut Arc<Frame>,
    timeout: Duration,
) -> Result<(), RuntimeError> {
    if ctx.is_stopped() {
        return Err(RuntimeError::Stopped(ctx.stop_reason()));
    }
    let now = ctx.now();
    if let Some(latest) = ctx.latest_frame() {
        if latest.seq >= cur_frame.seq
            && now.saturating_duration_since(latest.captured_at) <= FRESH_ACTION_FRAME_MAX_AGE
        {
            *cur_frame = latest;
            return Ok(());
        }
    }
    if now.saturating_duration_since(cur_frame.captured_at) <= FRESH_ACTION_FRAME_MAX_AGE {
        return Ok(());
    }
    let min_after = cur_frame
        .captured_at
        .max(now.checked_sub(Duration::from_millis(50)).unwrap_or(now));
    let fresh = match ctx.capture_fresh_after(min_after, timeout) {
        Ok(f) => f,
        Err(RuntimeError::Stopped(r)) => return Err(RuntimeError::Stopped(r)),
        Err(RuntimeError::Platform(PlatformError::FrozenFrame(_))) if ctx.is_stopped() => {
            return Err(RuntimeError::Stopped(ctx.stop_reason()));
        }
        Err(err) => return Err(err),
    };
    *cur_frame = fresh;
    Ok(())
}

/// Fail closed whenever rod reset/retraction returns `Ok(false)`.
fn require_idle_rod_recovery(
    recovered: bool,
    context: &str,
    ctx: &TaskContext,
    fallback_frame: &Arc<Frame>,
) -> Result<(), RuntimeError> {
    if recovered {
        return Ok(());
    }
    release_all_held_best_effort(ctx, fallback_frame);
    Err(RuntimeError::Other(format!(
        "coastal_fishing failed to confirm idle fishing rod after {context}; aborting fail-closed"
    )))
}

/// Perform lightweight 2-step top-down camera pitch self-healing (strictly `move_rel`, ZERO
/// `MoveAbs`), capture a causal settled post-pitch frame, and reset previous-frame motion
/// tracking references so pitch shift never pollutes `SkipZone` or stall measurements.
fn execute_coastal_light_pitch_self_heal(
    ctx: &TaskContext,
    runtime_cfg: &CoastalRuntimeConfig,
    frame_timeout: Duration,
    cur_frame: &mut Arc<Frame>,
    prev_patrol_720: &mut Option<BgrImage>,
    last_walk_keys: &mut Vec<LogicalKey>,
) -> Result<(), RuntimeError> {
    *prev_patrol_720 = None;
    last_walk_keys.clear();
    if runtime_cfg.light_pitch.steps == 0 {
        return Ok(());
    }
    release_all_held_best_effort(ctx, cur_frame);
    ensure_fresh_frame(ctx, cur_frame, frame_timeout)?;
    let mut pitch_moves_cfg = runtime_cfg.light_pitch;
    let pitch_settle = Duration::from_millis(pitch_moves_cfg.settle_ms);
    pitch_moves_cfg.settle_ms = 0;
    pitch_to_top_down(ctx, cur_frame, &pitch_moves_cfg)?;
    let pitch_done_at = ctx.now();
    let pitch_settled_at = pitch_done_at + pitch_settle;
    if !pitch_settle.is_zero() {
        ctx.sleep_interruptible(pitch_settle)?;
    }
    *cur_frame = capture_fresh_settled_after(ctx, pitch_settled_at, frame_timeout)?;
    Ok(())
}

/// Emit chunked horizontal relative camera yaw (`ZERO MoveAbs`), returning `done_at + settle`
/// for causal post-yaw frame capture.
fn emit_chunked_yaw(
    ctx: &TaskContext,
    source_frame: &Frame,
    mut total_dx: i32,
    settle_ms: u64,
) -> Result<Instant, RuntimeError> {
    let chunk_limit = COASTAL_YAW_CHUNK_DX.min(MAX_MOVE_REL_DX);
    while total_dx != 0 {
        if ctx.is_stopped() {
            return Err(RuntimeError::Stopped(ctx.stop_reason()));
        }
        let step = total_dx.clamp(-chunk_limit, chunk_limit);
        ctx.move_rel(step, 0, source_frame)?;
        total_dx -= step;
        if total_dx != 0 {
            ctx.sleep_interruptible(Duration::from_millis(35))?;
        }
    }
    let done_at = ctx.now();
    let settle = Duration::from_millis(settle_ms);
    let settled_at = done_at + settle;
    if !settle.is_zero() {
        ctx.sleep_interruptible(settle)?;
    }
    Ok(settled_at)
}

/// Outcome of a single Walk-Only `WASD` pulse with final pre-press limit gating.
enum WalkPulseOutcome {
    /// Walk keys were held, released, and settled; carries `release_done_at + settle`.
    Completed(Instant),
    /// A stop limit (`max_catches` / `max_duration_min` / `no_catch_timeout_min`) fired
    /// immediately before key press; ZERO walk keys were emitted.
    LimitReached(FishingStopTrigger),
}

/// Execute one strictly Walk-Only `WASD` pulse (`ZERO LShift`, `ZERO MoveAbs`) using nested
/// RAII [`TaskContext::with_key_held`] scopes so ANY interruption (`StopSignal` mid-sleep,
/// `PreEmitHook` block, focus loss, or panic unwind) guarantees immediate release with
/// `emergency_release_all()` fallback even outside `Engine`.
///
/// Performs a final stop-signal, latched-stamina, and [`FishingStopGuard::check_limits`] check
/// strictly AFTER any preceding frame capture / segmentation / planning and IMMEDIATELY BEFORE
/// pressing keys, returning [`WalkPulseOutcome::LimitReached`] with zero input if expired.
#[allow(clippy::too_many_arguments)]
fn execute_walk_pulse(
    ctx: &TaskContext,
    guard: &FishingStopGuard,
    pre_emit_guard: &FishingPreEmitGuard,
    source_frame: &Arc<Frame>,
    keys: &[LogicalKey],
    pulse_ms: u64,
    settle_ms: u64,
) -> Result<WalkPulseOutcome, RuntimeError> {
    if ctx.is_stopped() {
        return Err(RuntimeError::Stopped(ctx.stop_reason()));
    }
    pre_emit_guard.check_latched_stamina(ctx, guard)?;
    if let Some(trigger) = guard.check_limits(ctx.now()) {
        return Ok(WalkPulseOutcome::LimitReached(trigger));
    }

    let desired = coastal_walk_only_held_inputs(keys);
    if desired.is_empty() || pulse_ms == 0 {
        return Ok(WalkPulseOutcome::Completed(ctx.now()));
    }
    let mut walk_keys: Vec<LogicalKey> = desired.keys.into_iter().collect();
    walk_keys.sort_by_key(|k| match k {
        LogicalKey::MoveForward => 0u8,
        LogicalKey::MoveBackward => 1,
        LogicalKey::MoveLeft => 2,
        LogicalKey::MoveRight => 3,
        _ => 4,
    });

    fn hold_walk_keys_recursively(
        ctx: &TaskContext,
        source_frame: &Frame,
        keys: &[LogicalKey],
        hold: Duration,
    ) -> Result<(), RuntimeError> {
        match keys.split_first() {
            Some((&first, rest)) => ctx.with_key_held(first, source_frame, || {
                hold_walk_keys_recursively(ctx, source_frame, rest, hold)
            }),
            None => ctx.sleep_interruptible(hold),
        }
    }

    let hold_dur = Duration::from_millis(pulse_ms);
    if let Err(err) = hold_walk_keys_recursively(ctx, source_frame, &walk_keys, hold_dur) {
        return Err(resolve_stamina_emit_block(
            ctx,
            Some(guard),
            Some(pre_emit_guard),
            source_frame,
            err,
        ));
    }

    let release_done_at = ctx.now();
    let settle = Duration::from_millis(settle_ms);
    let settled_at = release_done_at + settle;
    if !settle.is_zero() {
        ctx.sleep_interruptible(settle)?;
    }
    Ok(WalkPulseOutcome::Completed(settled_at))
}

fn mask_ellipse_in_hud(
    hud: &mut [u8],
    width: u32,
    height: u32,
    center: RefPoint,
    rx: f64,
    ry: f64,
) {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || hud.len() != w * h || rx <= 0.0 || ry <= 0.0 {
        return;
    }
    let cx = f64::from(center.x);
    let cy = f64::from(center.y);
    let x0 = ((cx - rx).floor() as isize).clamp(0, (w - 1) as isize) as usize;
    let x1 = ((cx + rx).ceil() as isize).clamp(0, (w - 1) as isize) as usize;
    let y0 = ((cy - ry).floor() as isize).clamp(0, (h - 1) as isize) as usize;
    let y1 = ((cy + ry).ceil() as isize).clamp(0, (h - 1) as isize) as usize;
    for y in y0..=y1 {
        let dy = (y as f64 - cy) / ry;
        let dy2 = dy * dy;
        let row = &mut hud[y * w..(y + 1) * w];
        for x in x0..=x1 {
            let dx = (x as f64 - cx) / rx;
            if dx * dx + dy2 <= 1.0 {
                row[x] = 255;
            }
        }
    }
}

fn detect_coastal_fishes_with_reticle_mask(
    backend: &mut dyn CoastalAiBackend,
    bgr_720: &BgrImage,
    seg: &CoastalSegResult,
    min_conf: f32,
    reticle_center: Option<RefPoint>,
    known_lighting: Option<WaterLighting>,
) -> Result<Vec<FishDetection>, RuntimeError> {
    let mut hud = build_fish_hud_mask(bgr_720);
    if let Some(rc) = reticle_center {
        mask_ellipse_in_hud(
            &mut hud,
            bgr_720.width(),
            bgr_720.height(),
            rc,
            FISH_EXCLUDE_ELLIPSE_RX,
            FISH_EXCLUDE_ELLIPSE_RY,
        );
    }
    let water_opt = if seg.ocean_px > 0 {
        Some(seg.ocean_mask.as_slice())
    } else {
        None
    };
    let pier_opt = if seg.pier_px > 0 {
        Some(seg.pier_mask.as_slice())
    } else {
        None
    };
    let opts = FishDetOptions {
        conf_fish: min_conf,
        conf_gold: min_conf.max(0.35),
        max_y: COASTAL_FISH_MAX_Y as i32,
        hud_mask: Some(&hud),
        exclude_xy: Some(DEFAULT_PLAYER_XY),
        water_mask: water_opt,
        max_water_dist_px: water_opt.map(|_| COASTAL_FISH_MAX_OCEAN_DIST_PX),
        pier_mask: pier_opt,
        ..FishDetOptions::default()
    };
    match known_lighting {
        Some(lighting) => backend.detect_fish_with_lighting(bgr_720, &opts, lighting),
        None => backend.detect_fish(bgr_720, &opts),
    }
    .map_err(|e| RuntimeError::Internal(format!("fish_det failed: {e}")))
}

fn detect_coastal_fishes(
    backend: &mut dyn CoastalAiBackend,
    bgr_720: &BgrImage,
    seg: &CoastalSegResult,
    min_conf: f32,
) -> Result<Vec<FishDetection>, RuntimeError> {
    detect_coastal_fishes_with_reticle_mask(backend, bgr_720, seg, min_conf, None, None)
}

/// Single-pass weak-shadow detector for coastal `WaitBite` escape veto: lowers BOTH normal and
/// gold thresholds to `weak_conf` (`0.16`) so dimmed golden fish shadows (`0.16..0.35`) are not
/// stripped before the weak-shadow escape veto evaluates them.
fn detect_coastal_fishes_weak(
    backend: &mut dyn CoastalAiBackend,
    bgr_720: &BgrImage,
    seg: &CoastalSegResult,
    weak_conf: f32,
) -> Result<Vec<FishDetection>, RuntimeError> {
    let hud = build_fish_hud_mask(bgr_720);
    let water_opt = if seg.ocean_px > 0 {
        Some(seg.ocean_mask.as_slice())
    } else {
        None
    };
    let pier_opt = if seg.pier_px > 0 {
        Some(seg.pier_mask.as_slice())
    } else {
        None
    };
    let opts = FishDetOptions {
        conf_fish: weak_conf,
        conf_gold: weak_conf,
        max_y: COASTAL_FISH_MAX_Y as i32,
        hud_mask: Some(&hud),
        exclude_xy: Some(DEFAULT_PLAYER_XY),
        water_mask: water_opt,
        max_water_dist_px: water_opt.map(|_| COASTAL_FISH_MAX_OCEAN_DIST_PX),
        pier_mask: pier_opt,
        ..FishDetOptions::default()
    };
    backend
        .detect_fish(bgr_720, &opts)
        .map_err(|e| RuntimeError::Internal(format!("fish_det failed: {e}")))
}

#[inline]
fn point_in_reticle_exclude_ellipse(pt_xy: (f64, f64), reticle_center: RefPoint) -> bool {
    let dx = (pt_xy.0 - f64::from(reticle_center.x)) / FISH_EXCLUDE_ELLIPSE_RX;
    let dy = (pt_xy.1 - f64::from(reticle_center.y)) / FISH_EXCLUDE_ELLIPSE_RY;
    dx * dx + dy * dy <= 1.0
}

/// Live coastal aiming provider pairing `reticle_cls` with per-frame `coastal_seg` + `fish_det`
/// target tracking (masking the bright reticle glow halo so the bobber ring is never self-detected
/// as a moving fish, while following swimming fish and compensating the 70–190 px LMB camera pan).
pub(crate) struct CoastalAimVisionProvider<'a> {
    pub(crate) backend: &'a mut dyn CoastalAiBackend,
    pub(crate) min_fish_confidence: f32,
    pub(crate) target_quality: TargetFishQuality,
    pub(crate) target_is_gold: bool,
    pub(crate) first_snap: bool,
    pub(crate) known_lighting: Option<WaterLighting>,
    pub(crate) last_tracked_xy: Option<(f64, f64)>,
}

impl ReticleClassifier for CoastalAimVisionProvider<'_> {
    fn classify(
        &mut self,
        bgr_720: &BgrImage,
        cx: i32,
        cy: i32,
    ) -> Result<ReticleClassification, VisionError> {
        self.backend.reticle_classifier().classify(bgr_720, cx, cy)
    }
}

impl AimVisionProvider for CoastalAimVisionProvider<'_> {
    fn track_target(
        &mut self,
        view: &FrameView<'_>,
        reticle_center: Option<RefPoint>,
        anchor_xy: (f64, f64),
    ) -> Result<Option<RefPoint>, RuntimeError> {
        // After the initial post-LMB-pan re-acquisition (`!self.first_snap`), if the current
        // target anchor itself lies inside the reticle's 78×54 glow-exclusion ellipse, the
        // reticle is self-occluding our locked target fish. Keep the bg_shift-compensated
        // `anchor_xy` so we finish converging on it instead of jumping onto a neighboring fish.
        if !self.first_snap {
            if let Some(rc) = reticle_center {
                if point_in_reticle_exclude_ellipse(anchor_xy, rc) {
                    return Ok(None);
                }
            }
        }

        self.last_tracked_xy = Some(anchor_xy);
        let seg = self
            .backend
            .segment_coastal(view.frame_720())
            .map_err(|e| RuntimeError::Internal(format!("aim coastal_seg failed: {e}")))?;
        let fishes = detect_coastal_fishes_with_reticle_mask(
            self.backend,
            view.frame_720(),
            &seg,
            self.min_fish_confidence,
            reticle_center,
            self.known_lighting,
        )?;
        let snap_radius = if self.first_snap {
            COASTAL_AIM_INITIAL_SNAP_RADIUS_PX
        } else {
            COASTAL_AIM_TRACK_SNAP_RADIUS_PX
        };
        let matched = fishes
            .iter()
            .filter(|f| {
                if !(f.cx.is_finite() && f.cy.is_finite()) {
                    return false;
                }
                if !self.target_quality.matches_detection(f) || f.is_gold != self.target_is_gold {
                    return false;
                }
                if let Some(rc) = reticle_center {
                    if point_in_reticle_exclude_ellipse((f.cx, f.cy), rc) {
                        return false;
                    }
                }
                (f.cx - anchor_xy.0).hypot(f.cy - anchor_xy.1) <= snap_radius
            })
            .min_by(|a, b| {
                let da = (a.cx - anchor_xy.0).hypot(a.cy - anchor_xy.1);
                let db = (b.cx - anchor_xy.0).hypot(b.cy - anchor_xy.1);
                da.total_cmp(&db)
            });

        if let Some(fish) = matched {
            self.first_snap = false;
            self.last_tracked_xy = Some((fish.cx, fish.cy));
            return Ok(Some(RefPoint::new(
                fish.cx.round().clamp(0.0, f64::from(REF_WIDTH - 1)) as u32,
                fish.cy.round().clamp(0.0, f64::from(REF_HEIGHT - 1)) as u32,
            )));
        }
        Ok(None)
    }
}

fn match_nearby_fish(
    fishes: &[FishDetection],
    prev: &FishDetection,
    max_dist_px: f64,
) -> Option<FishDetection> {
    fishes
        .iter()
        .filter(|f| (f.cx - prev.cx).hypot(f.cy - prev.cy) <= max_dist_px)
        .min_by(|a, b| {
            let da = (a.cx - prev.cx).hypot(a.cy - prev.cy);
            let db = (b.cx - prev.cx).hypot(b.cy - prev.cy);
            da.total_cmp(&db)
        })
        .cloned()
}

/// Execute a bounded Walk-Only inland rock sidestep (`inland_key` strafe + forward probe) with
/// causal post-step frame shift measurement, Skip Zone translation, and ocean coverage guardrail.
#[allow(clippy::too_many_arguments)]
fn execute_coastal_sidestep(
    ctx: &TaskContext,
    stamina: &StaminaVision,
    guard: &FishingStopGuard,
    pre_emit_guard: &FishingPreEmitGuard,
    backend: &mut dyn CoastalAiBackend,
    patrol: &mut CoastalPatrolController,
    skip_zones: &mut CoastalSkipZoneTracker,
    inland_key: LogicalKey,
    max_steps: usize,
    pulse_ms: u64,
    settle_ms: u64,
    frame_timeout: Duration,
    cur_frame: &mut Arc<Frame>,
) -> Result<SidestepOutcome, RuntimeError> {
    release_all_held_best_effort(ctx, cur_frame);
    let steps_cap = max_steps.max(1);
    let min_ocean_ratio = patrol.config().sidestep_min_ocean_ratio;
    let min_shift_px = patrol.config().stall_min_shift_px;
    let ocean_side = patrol.ocean_side();
    let mut last_probe_stalled = false;

    for _step in 0..steps_cap {
        if ctx.is_stopped() {
            return Err(RuntimeError::Stopped(ctx.stop_reason()));
        }
        pre_emit_guard.check_latched_stamina(ctx, guard)?;
        if let Some(trigger) = guard.check_limits(ctx.now()) {
            return Ok(SidestepOutcome::LimitReached(trigger));
        }
        ensure_fresh_frame(ctx, cur_frame, frame_timeout)?;

        // 1. Walk-Only inland strafe pulse around the beach rock.
        let prev_inland_720: BgrImage = (**FrameView::new(cur_frame)
            .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?
            .frame_720())
        .clone();
        let strafe_keys = [inland_key];
        let strafe_settled_at = match execute_walk_pulse(
            ctx,
            guard,
            pre_emit_guard,
            cur_frame,
            &strafe_keys,
            pulse_ms,
            settle_ms,
        )? {
            WalkPulseOutcome::Completed(t) => t,
            WalkPulseOutcome::LimitReached(trigger) => {
                return Ok(SidestepOutcome::LimitReached(trigger));
            }
        };
        *cur_frame = capture_fresh_settled_after(ctx, strafe_settled_at, frame_timeout)?;
        let strafe_view = FrameView::new(cur_frame)
            .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;
        guard.check_stamina(ctx, stamina, cur_frame, &strafe_view)?;
        if let Some((dx, dy)) =
            measure_coastal_ground_shift_px(&prev_inland_720, strafe_view.frame_720(), ocean_side)
        {
            skip_zones.shift(dx, dy);
        }

        // Guardrail: abort sidestep early if ocean coverage fell too low (never wander inland).
        let strafe_seg = backend
            .segment_coastal(strafe_view.frame_720())
            .map_err(|e| RuntimeError::Internal(format!("coastal_seg failed: {e}")))?;
        if ocean_band_coverage(&strafe_seg.ocean_mask, strafe_seg.width, strafe_seg.height)
            < min_ocean_ratio
        {
            patrol.note_sidestep_result(false);
            return Ok(SidestepOutcome::Blocked);
        }

        // 2. Forward probe pulse to test whether the rock obstacle has been cleared.
        // R5: Independently re-check stop signal, latched stamina, and stop limits BEFORE
        // emitting the forward probe pulse so an expired timer never emits an extra walk key.
        if ctx.is_stopped() {
            return Err(RuntimeError::Stopped(ctx.stop_reason()));
        }
        pre_emit_guard.check_latched_stamina(ctx, guard)?;
        if let Some(trigger) = guard.check_limits(ctx.now()) {
            return Ok(SidestepOutcome::LimitReached(trigger));
        }
        ensure_fresh_frame(ctx, cur_frame, frame_timeout)?;
        let prev_fwd_720: BgrImage = (**FrameView::new(cur_frame)
            .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?
            .frame_720())
        .clone();
        let fwd_keys = [LogicalKey::MoveForward];
        let fwd_settled_at = match execute_walk_pulse(
            ctx,
            guard,
            pre_emit_guard,
            cur_frame,
            &fwd_keys,
            pulse_ms,
            settle_ms,
        )? {
            WalkPulseOutcome::Completed(t) => t,
            WalkPulseOutcome::LimitReached(trigger) => {
                return Ok(SidestepOutcome::LimitReached(trigger));
            }
        };
        *cur_frame = capture_fresh_settled_after(ctx, fwd_settled_at, frame_timeout)?;
        let fwd_view = FrameView::new(cur_frame)
            .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;
        guard.check_stamina(ctx, stamina, cur_frame, &fwd_view)?;
        let fwd_shift =
            measure_coastal_ground_shift_px(&prev_fwd_720, fwd_view.frame_720(), ocean_side);
        if let Some((dx, dy)) = fwd_shift {
            skip_zones.shift(dx, dy);
        }
        match evaluate_walk_progress(&fwd_keys, fwd_shift, min_shift_px) {
            MotionAssessment::Progressed { .. } => {
                patrol.note_sidestep_result(true);
                return Ok(SidestepOutcome::Cleared);
            }
            MotionAssessment::Stalled { .. } => {
                last_probe_stalled = true;
            }
            MotionAssessment::Unmeasurable => {
                // Low-texture forward probe cannot confirm a physical obstruction; never equate
                // `None` with confirmed `Stalled` to escalate into a blind 180° turnaround.
                last_probe_stalled = false;
            }
        }
    }

    if last_probe_stalled {
        patrol.note_sidestep_result(false);
        Ok(SidestepOutcome::Blocked)
    } else {
        patrol.note_sidestep_unconfirmed();
        Ok(SidestepOutcome::Unconfirmed)
    }
}

/// Execute a bounded, interruptible segmented 180° turnaround (`move_rel` only, last step clipped
/// to remaining budget). Confirms reverse coastline + opposite [`OceanSide`] on causal post-move
/// frames (`capture_fresh_after(move_done_at + settle)`) and ONLY commits the `OceanSide` flip
/// when visual lock succeeds.
#[allow(clippy::too_many_arguments)]
fn execute_coastal_turnaround(
    ctx: &TaskContext,
    stamina: &StaminaVision,
    guard: &FishingStopGuard,
    pre_emit_guard: &FishingPreEmitGuard,
    backend: &mut dyn CoastalAiBackend,
    patrol: &mut CoastalPatrolController,
    obstacle_policy: &mut dyn CoastalContourObstaclePolicy,
    turn_sign: i32,
    step_dx: i32,
    min_total_dx: i32,
    max_total_dx: i32,
    settle_ms: u64,
    frame_timeout: Duration,
    cur_frame: &mut Arc<Frame>,
) -> Result<TurnaroundOutcome, RuntimeError> {
    release_all_held_best_effort(ctx, cur_frame);
    ensure_fresh_frame(ctx, cur_frame, frame_timeout)?;

    let Some(old_side) = patrol.ocean_side() else {
        patrol.commit_turnaround(false);
        return Ok(TurnaroundOutcome::NotLocked);
    };

    let sign = if turn_sign >= 0 { 1 } else { -1 };
    let step_abs = step_dx.abs().clamp(40, MAX_MOVE_REL_DX);
    let max_dx = max_total_dx.max(1);
    let min_dx = min_total_dx.clamp(1, max_dx);
    let mut total_dx = 0i32;

    while total_dx < max_dx {
        if ctx.is_stopped() {
            return Err(RuntimeError::Stopped(ctx.stop_reason()));
        }
        pre_emit_guard.check_latched_stamina(ctx, guard)?;
        if let Some(trigger) = guard.check_limits(ctx.now()) {
            patrol.commit_turnaround(false);
            return Ok(TurnaroundOutcome::LimitReached(trigger));
        }

        // Clip final step strictly to remaining yaw budget so total_dx NEVER exceeds max_dx.
        let remaining = max_dx.saturating_sub(total_dx);
        let step = step_abs.min(remaining);
        if step <= 0 {
            break;
        }

        ctx.move_rel(sign * step, 0, cur_frame)?;
        let move_done_at = ctx.now();
        total_dx = total_dx.saturating_add(step);
        let settle = Duration::from_millis(settle_ms);
        let min_captured_at = move_done_at + settle;
        if !settle.is_zero() {
            ctx.sleep_interruptible(settle)?;
        }

        if total_dx < min_dx && total_dx < max_dx {
            continue;
        }

        // Strictly require a causal post-move frame captured AFTER `move_done_at + settle`.
        let next = capture_fresh_settled_after(ctx, min_captured_at, frame_timeout)?;
        *cur_frame = next;
        let view = FrameView::new(cur_frame)
            .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;
        guard.check_stamina(ctx, stamina, cur_frame, &view)?;
        let seg = backend
            .segment_coastal(view.frame_720())
            .map_err(|e| RuntimeError::Internal(format!("coastal_seg failed: {e}")))?;

        // Verify pure reverse ocean contour without polluting stateful PR-8b obstacle debounce.
        let mut pure_ocean = NoOpPierBypassPolicy;
        if patrol.is_turnaround_locked(&seg, old_side, &mut pure_ocean) {
            patrol.commit_turnaround(true);
            obstacle_policy.reset();
            return Ok(TurnaroundOutcome::Locked);
        }
    }

    tracing::warn!(
        total_dx,
        max_dx,
        old_side = old_side.as_str(),
        "coastal turnaround exhausted yaw budget without locking opposite ocean flank"
    );
    patrol.commit_turnaround(false);
    Ok(TurnaroundOutcome::NotLocked)
}

/// Decide whether an unconfirmed low-texture approach pulse should be reversed on return (R3).
///
/// Requires ALL of:
/// 1. Both current and pre-approach plans have an attached coastal route, and the character is
///    currently off-route (`!is_plan_on_coastal_route`).
/// 2. The full 2D nearest-contour offset projects meaningfully onto the reverse walk unit vector
///    `(rx, ry)` (`cur_proj_toward > return_done_lane_dist_px * 0.5` and cosine alignment `>= 0.35`),
///    preventing diagonal reverse pulses (`S+D`) from walking away from a contour ahead of the player.
/// 3. Both the 2D projection along `rev_keys` and `dist_to_lane_px` grew by at least `12 px`
///    compared to `pre_plan`, proving the unconfirmed pulse genuinely moved off-route.
pub(crate) fn should_reverse_unconfirmed_coastal_pulse(
    rev_keys: &[LogicalKey],
    cur_plan: &CoastalContourPlan,
    pre_plan: Option<&CoastalContourPlan>,
    return_done_lane_dist_px: f64,
) -> bool {
    if !cur_plan.has_attached_route()
        || is_plan_on_coastal_route(cur_plan, return_done_lane_dist_px)
    {
        return false;
    }
    let Some(pre) = pre_plan.filter(|p| p.has_attached_route()) else {
        return false;
    };
    let (rx, ry) = coastal_walk_keys_unit_vector(rev_keys);
    if rx == 0.0 && ry == 0.0 {
        return false;
    }
    let (cur_ox, cur_oy) = cur_plan.nearest_offset_xy;
    let (pre_ox, pre_oy) = pre.nearest_offset_xy;
    if !(cur_ox.is_finite() && cur_oy.is_finite() && pre_ox.is_finite() && pre_oy.is_finite()) {
        return false;
    }
    let cur_proj_toward = rx * cur_ox + ry * cur_oy;
    if cur_proj_toward <= return_done_lane_dist_px * 0.5 {
        return false;
    }
    let cur_norm = cur_ox.hypot(cur_oy);
    if cur_norm < 1e-6 || (cur_proj_toward / cur_norm) < 0.35 {
        return false;
    }
    const MIN_PROVEN_OFFSET_GROWTH_PX: f64 = 12.0;
    let pre_proj_toward = rx * pre_ox + ry * pre_oy;
    let growth_along_rev = cur_proj_toward - pre_proj_toward;
    let dist_growth = cur_plan.dist_to_lane_px - pre.dist_to_lane_px;
    growth_along_rev >= MIN_PROVEN_OFFSET_GROWTH_PX && dist_growth >= MIN_PROVEN_OFFSET_GROWTH_PX
}

/// Walk safely back to the coastal `contour_2d` route by reversing recorded approach pulses
/// (`WASD` only, ZERO `LShift`, ZERO `MoveAbs`). Shifts active Skip Zones on every causal post-step
/// frame, independently checks stop limits before every pulse (R5), and terminates early ONLY on a
/// verified attached coastal contour (never synthetic recovery).
#[allow(clippy::too_many_arguments)]
fn return_to_coastal_route(
    ctx: &TaskContext,
    stamina: &StaminaVision,
    guard: &FishingStopGuard,
    pre_emit_guard: &FishingPreEmitGuard,
    backend: &mut dyn CoastalAiBackend,
    patrol: &mut CoastalPatrolController,
    obstacle_policy: &mut dyn CoastalContourObstaclePolicy,
    skip_zones: &mut CoastalSkipZoneTracker,
    runtime_cfg: &CoastalRuntimeConfig,
    trace: &mut CoastalApproachTrace,
    cur_frame: &mut Arc<Frame>,
    return_steps_counter: &mut u32,
) -> Result<Option<FishingStopTrigger>, RuntimeError> {
    if trace.moved_pulses.is_empty() {
        *trace = CoastalApproachTrace::default();
        return Ok(None);
    }
    let frame_timeout = Duration::from_millis(runtime_cfg.frame_timeout_ms.max(50));
    let mut latest_plan: Option<CoastalContourPlan> = None;

    while let Some(pulse) = trace.moved_pulses.last().cloned() {
        if ctx.is_stopped() {
            release_all_held_best_effort(ctx, cur_frame);
            return Err(RuntimeError::Stopped(ctx.stop_reason()));
        }
        pre_emit_guard.check_latched_stamina(ctx, guard)?;
        if let Some(trigger) = guard.check_limits(ctx.now()) {
            release_all_held_best_effort(ctx, cur_frame);
            return Ok(Some(trigger));
        }
        ensure_fresh_frame(ctx, cur_frame, frame_timeout)?;

        let rev_keys = invert_coastal_walk_keys(&pulse.keys);
        if rev_keys.is_empty() {
            trace.moved_pulses.pop();
            continue;
        }

        if !pulse.confirmed_motion {
            if latest_plan.is_none() {
                let cur_view = FrameView::new(cur_frame)
                    .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;
                let cur_seg = backend
                    .segment_coastal(cur_view.frame_720())
                    .map_err(|e| RuntimeError::Internal(format!("coastal_seg failed: {e}")))?;
                latest_plan = patrol.plan_frame(&cur_seg, obstacle_policy);
            }
            let Some(ref cur_plan) = latest_plan else {
                trace.moved_pulses.pop();
                continue;
            };
            if !should_reverse_unconfirmed_coastal_pulse(
                &rev_keys,
                cur_plan,
                trace.pre_approach_plan.as_ref(),
                runtime_cfg.return_done_lane_dist_px,
            ) {
                trace.moved_pulses.pop();
                continue;
            }
        }

        let prev_720: BgrImage = (**FrameView::new(cur_frame)
            .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?
            .frame_720())
        .clone();

        let settled_at = match execute_walk_pulse(
            ctx,
            guard,
            pre_emit_guard,
            cur_frame,
            &rev_keys,
            pulse.pulse_ms,
            runtime_cfg.move_settle_ms,
        )? {
            WalkPulseOutcome::Completed(t) => t,
            WalkPulseOutcome::LimitReached(trigger) => {
                release_all_held_best_effort(ctx, cur_frame);
                return Ok(Some(trigger));
            }
        };
        *return_steps_counter = return_steps_counter.saturating_add(1);

        let next = capture_fresh_settled_after(ctx, settled_at, frame_timeout)?;
        *cur_frame = next;
        let view = FrameView::new(cur_frame)
            .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;

        if let Some((dx, dy)) =
            measure_coastal_ground_shift_px(&prev_720, view.frame_720(), patrol.ocean_side())
        {
            skip_zones.shift(dx, dy);
        }
        // Pop strictly AFTER physical reverse execution & SkipZone translation, and BEFORE
        // `check_stamina` so auto-eat interruption never double-reverses a completed step while
        // preserving all remaining unreversed pulses.
        trace.moved_pulses.pop();

        guard.check_stamina(ctx, stamina, cur_frame, &view)?;

        let seg = backend
            .segment_coastal(view.frame_720())
            .map_err(|e| RuntimeError::Internal(format!("coastal_seg failed: {e}")))?;
        latest_plan = patrol.plan_frame(&seg, obstacle_policy);
        if latest_plan
            .as_ref()
            .is_some_and(|p| is_plan_on_coastal_route(p, runtime_cfg.return_done_lane_dist_px))
        {
            trace.moved_pulses.clear();
            break;
        }
    }

    if trace.moved_pulses.is_empty() {
        *trace = CoastalApproachTrace::default();
    }
    release_all_held_best_effort(ctx, cur_frame);
    Ok(None)
}

// ===========================================================================
// 4. Main Synchronous Coastal Fishing Entry Points
// ===========================================================================

/// Production entry point wired into `Engine::default_task_runner` for
/// `(TaskConfig::CoastalFishing, TaskModels::Coastal)`.
///
/// Calibration persistence follows `ctx.asset_paths().calibration_path`:
/// - `Some(path)` -> `CalibrationStoreMode::ReadWrite(path)` (atomic persistence beside `petit-kit.json`)
/// - `None` -> `CalibrationStoreMode::MemoryOnly` (zero disk writes in offline/replay runs)
pub fn run_coastal_fishing(
    cfg: &CoastalFishingConfig,
    ctx: &TaskContext,
    pool: &mut CoastalModelPool,
) -> Result<(), RuntimeError> {
    let store = match ctx.asset_paths().calibration_path.clone() {
        Some(path) => CalibrationStore::new(CalibrationStoreMode::ReadWrite(path)),
        None => CalibrationStore::memory_only(),
    };
    let mut backend = OnnxCoastalAiBackend::new(pool);
    let runtime_cfg = CoastalRuntimeConfig::from_coastal_config(cfg);
    let summary =
        run_coastal_fishing_with_backend(cfg, ctx, &mut backend, store, &runtime_cfg)?;
    tracing::info!(
        catches = summary.core.stats.catches,
        casts = summary.core.stats.casts,
        cancelled = summary.core.stats.cancelled,
        escaped = summary.core.stats.escaped,
        auto_eats = summary.core.stats.auto_eats,
        patrol_ticks = summary.patrol_ticks,
        sidesteps = summary.sidesteps,
        turnarounds = summary.turnarounds,
        pier_bypasses = summary.pier_bypasses,
        pier_bypass_ticks = summary.pier_bypass_ticks,
        ocean_side = ?summary.ocean_side,
        stop_trigger = ?summary.core.stop_trigger,
        "coastal_fishing completed cleanly"
    );
    Ok(())
}

/// Injectable coastal fishing state machine using [`UnifiedPierBypassPolicy`] by default when
/// `cfg.pier_bypass_enabled` is `true`, or [`NoOpPierBypassPolicy`] when disabled
/// (zero `.onnx` required in tests).
pub fn run_coastal_fishing_with_backend(
    cfg: &CoastalFishingConfig,
    ctx: &TaskContext,
    backend: &mut dyn CoastalAiBackend,
    calibration_store: CalibrationStore,
    runtime_cfg: &CoastalRuntimeConfig,
) -> Result<CoastalRunSummary, RuntimeError> {
    if cfg.pier_bypass_enabled {
        let mut pier_policy = UnifiedPierBypassPolicy::new(runtime_cfg.pier_bypass);
        run_coastal_fishing_with_policy(
            cfg,
            ctx,
            backend,
            &mut pier_policy,
            calibration_store,
            runtime_cfg,
        )
    } else {
        let mut no_op_pier = NoOpPierBypassPolicy;
        run_coastal_fishing_with_policy(
            cfg,
            ctx,
            backend,
            &mut no_op_pier,
            calibration_store,
            runtime_cfg,
        )
    }
}

/// Full injectable coastal fishing state machine accepting a custom [`CoastalContourObstaclePolicy`]
/// (the PR-8b pluggable wooden-pier bypass seam).
///
/// Policy task lifecycle: `obstacle_policy.reset()` is invoked unconditionally at run entry AND
/// on every exit path (normal completion, stop limits, `SafetyStop`, `Stopped`, `Err`, or panic)
/// so transient debounce state and cached masks never leak across separate runs reusing the same
/// policy instance.
#[allow(clippy::too_many_arguments)]
pub fn run_coastal_fishing_with_policy(
    cfg: &CoastalFishingConfig,
    ctx: &TaskContext,
    backend: &mut dyn CoastalAiBackend,
    obstacle_policy: &mut dyn CoastalContourObstaclePolicy,
    calibration_store: CalibrationStore,
    runtime_cfg: &CoastalRuntimeConfig,
) -> Result<CoastalRunSummary, RuntimeError> {
    struct ObstaclePolicyLifecycleGuard<'a> {
        policy: &'a mut dyn CoastalContourObstaclePolicy,
    }
    impl<'a> ObstaclePolicyLifecycleGuard<'a> {
        fn new(policy: &'a mut dyn CoastalContourObstaclePolicy) -> Self {
            policy.reset();
            Self { policy }
        }
        fn as_mut_policy(&mut self) -> &mut dyn CoastalContourObstaclePolicy {
            self.policy
        }
    }
    impl Drop for ObstaclePolicyLifecycleGuard<'_> {
        fn drop(&mut self) {
            self.policy.reset();
        }
    }

    let mut obstacle_policy_guard = ObstaclePolicyLifecycleGuard::new(obstacle_policy);
    cfg.validate_prestart()?;
    if ctx.is_stopped() {
        return Err(RuntimeError::Stopped(ctx.stop_reason()));
    }

    let bundle = FishingVisionBundle::new()
        .map_err(|e| RuntimeError::Internal(format!("load fishing vision bundle: {e}")))?;
    let dialogue_arc = Arc::new(bundle.dialogue);
    let stamina_arc = Arc::new(bundle.stamina);
    let fishing_vision = bundle.fishing;

    let mut stop_policy = FishingStopPolicy::from(cfg);
    stop_policy.save_safety_diagnostics = runtime_cfg.save_safety_diagnostics;

    // 1. Construct ONE shared `Arc<FishingPreEmitGuard>`, register on `ctx`, and attach to
    //    `FishingStopGuard::with_pre_emit_guard` so every fishing press path shares the same gate.
    let pre_emit_guard = FishingPreEmitGuard::new(
        Arc::clone(&dialogue_arc),
        Arc::clone(&stamina_arc),
        stop_policy.stamina_policy,
    );
    pre_emit_guard.register_on(ctx);
    let mut stop_guard = FishingStopGuard::new(stop_policy, ctx.now())
        .with_pre_emit_guard(Arc::clone(&pre_emit_guard));
    stop_guard.configure_live_tracking("coastal", ctx.fishing_ledger().cloned());

    let frame_timeout = Duration::from_millis(runtime_cfg.frame_timeout_ms.max(50));
    let mut cur_frame = match ctx.latest_frame() {
        Some(f) => f,
        None => ctx.wait_frame_after_seq(0, frame_timeout)?,
    };

    // Always pure-release all held inputs on EVERY exit path (normal, SafetyStop, stop, Err, panic).
    struct CoastalExitGuard<'a> {
        ctx: &'a TaskContext,
        fallback: Arc<Frame>,
    }
    impl Drop for CoastalExitGuard<'_> {
        fn drop(&mut self) {
            release_all_held_best_effort(self.ctx, &self.fallback);
        }
    }
    let _exit_guard = CoastalExitGuard {
        ctx,
        fallback: Arc::clone(&cur_frame),
    };

    let run_result: Result<CoastalRunSummary, RuntimeError> = (|| {
    let mut phases_visited = Vec::<CoastalPhase>::new();
    set_phase(ctx, CoastalPhase::Patrol, &mut phases_visited, &mut stop_guard);

    let mut auto_eat_tracker = AutoEatTracker::new();

    // 2. Startup stamina check, rod equip/reset (fail-closed), and top-down pitch (ZERO MoveAbs).
    let init_view =
        FrameView::new(&cur_frame).map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;
    if let Err(err) = stop_guard.check_stamina(ctx, &stamina_arc, &cur_frame, &init_view) {
        if cfg.auto_eat {
            if let Some(code) = recoverable_stamina_code(&err) {
                let recovered = recover_stamina_via_auto_eat(
                    ctx,
                    &fishing_vision,
                    &dialogue_arc,
                    &stamina_arc,
                    &mut stop_guard,
                    &pre_emit_guard,
                    &mut auto_eat_tracker,
                    &runtime_cfg.auto_eat,
                    &cur_frame,
                    code,
                )?;
                cur_frame = recovered.frame;
            } else {
                return Err(err);
            }
        } else {
            return Err(err);
        }
    }
    if let Some(trigger) = stop_guard.check_limits(ctx.now()) {
        return Ok(CoastalRunSummary {
            core: stop_guard.outcome(Some(trigger)),
            ocean_side: None,
            patrol_ticks: 0,
            sidesteps: 0,
            turnarounds: 0,
            pier_bypasses: 0,
            pier_bypass_ticks: 0,
            approach_attempts: 0,
            airwall_aborts: 0,
            return_steps: 0,
            skip_zones_recorded: 0,
            phases_visited,
        });
    }

    // R2: If the rod is already active on startup, reset it FIRST and fail closed immediately
    // on `Ok(false)` rather than falling through `ensure_fishing_rod_equipped_with_guard` into
    // `Tab` tool-wheel switching.
    loop {
        let equip_step: Result<(), RuntimeError> = (|| {
            let startup_view = FrameView::new(&cur_frame)
                .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;
            if fishing_vision.is_fishing_rod_active(&startup_view) {
                let recovered = reset_active_rod_with_guard(
                    ctx,
                    &fishing_vision,
                    Some(&stop_guard),
                    Some(&pre_emit_guard),
                    &runtime_cfg.rod,
                )?;
                require_idle_rod_recovery(recovered, "startup active rod reset", ctx, &cur_frame)?;
                ensure_fresh_frame(ctx, &mut cur_frame, frame_timeout)?;
            } else {
                let _equip = ensure_fishing_rod_equipped_strict_with_guard(
                    ctx,
                    &fishing_vision,
                    Some(&stop_guard),
                    Some(&pre_emit_guard),
                    &runtime_cfg.rod,
                )?;
                cur_frame = ctx.latest_frame().unwrap_or(cur_frame.clone());
                let post_equip_view = FrameView::new(&cur_frame)
                    .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;
                if fishing_vision.is_fishing_rod_active(&post_equip_view) {
                    let recovered = reset_active_rod_with_guard(
                        ctx,
                        &fishing_vision,
                        Some(&stop_guard),
                        Some(&pre_emit_guard),
                        &runtime_cfg.rod,
                    )?;
                    require_idle_rod_recovery(
                        recovered,
                        "post-equip active rod reset",
                        ctx,
                        &cur_frame,
                    )?;
                    ensure_fresh_frame(ctx, &mut cur_frame, frame_timeout)?;
                }
            }
            Ok(())
        })();
        match equip_step {
            Ok(()) => break,
            Err(err) if cfg.auto_eat && recoverable_stamina_code(&err).is_some() => {
                let code = recoverable_stamina_code(&err).unwrap_or("stamina_no_stamina_icon");
                let recovered = recover_stamina_via_auto_eat(
                    ctx,
                    &fishing_vision,
                    &dialogue_arc,
                    &stamina_arc,
                    &mut stop_guard,
                    &pre_emit_guard,
                    &mut auto_eat_tracker,
                    &runtime_cfg.auto_eat,
                    &cur_frame,
                    code,
                )?;
                cur_frame = recovered.frame;
            }
            Err(err) => return Err(err),
        }
    }

    let mut pitch_moves_cfg = runtime_cfg.pitch;
    let pitch_settle = Duration::from_millis(pitch_moves_cfg.settle_ms);
    pitch_moves_cfg.settle_ms = 0;
    pitch_to_top_down(ctx, &cur_frame, &pitch_moves_cfg)?;
    let pitch_done_at = ctx.now();
    let pitch_settled_at = pitch_done_at + pitch_settle;
    if !pitch_settle.is_zero() {
        ctx.sleep_interruptible(pitch_settle)?;
    }
    cur_frame = capture_fresh_settled_after(ctx, pitch_settled_at, frame_timeout)?;

    let mut tracker = AdaptiveFlickTracker::new(calibration_store);
    let mut patrol = CoastalPatrolController::new(runtime_cfg.patrol);
    let mut skip_zones = CoastalSkipZoneTracker::new();

    let mut patrol_ticks = 0u32;
    let mut pier_bypasses = 0u32;
    let mut pier_bypass_ticks = 0u32;
    let mut was_pier_bypass_active = false;
    let mut approach_attempts = 0u32;
    let mut airwall_aborts = 0u32;
    let mut return_steps = 0u32;
    let mut skip_zones_recorded = 0u32;
    let mut prev_patrol_720: Option<BgrImage> = None;
    let mut last_walk_keys: Vec<LogicalKey> = Vec::new();
    let mut pending_return_trace = CoastalApproachTrace::default();
    let mut rod_missing_streak = 0usize;
    let mut consecutive_rod_equip_failures = 0usize;
    let mut hud_missing_since: Option<Instant> = None;
    let mut skip_fish_until: Option<Instant> = None;
    let mut consecutive_cancels = 0u32;
    let mut cancel_diag_saved = 0u32;
    let mut diag_seq = 0u64;
    let mut proactive_low_stamina_streak = 0usize;
    let mut proactive_eat_cooldown_until: Option<Instant> = None;
    let mut proactive_eat_disabled = false;

    let stop_trigger: Option<FishingStopTrigger> = loop {
        let step_res: Result<Option<Option<FishingStopTrigger>>, RuntimeError> = (|| {
        if ctx.is_stopped() {
            return Err(RuntimeError::Stopped(ctx.stop_reason()));
        }
        pre_emit_guard.check_latched_stamina(ctx, &stop_guard)?;
        if let Some(trigger) = stop_guard.check_limits(ctx.now()) {
            return Ok(Some(Some(trigger)));
        }
        if let Some(cap) = runtime_cfg.max_patrol_ticks {
            if (patrol_ticks as usize) >= cap {
                return Ok(Some(None));
            }
        }

        set_phase(ctx, CoastalPhase::Patrol, &mut phases_visited, &mut stop_guard);
        let view = FrameView::new(&cur_frame)
            .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;
        stop_guard.check_stamina(ctx, &stamina_arc, &cur_frame, &view)?;

        // Dismiss unexpected dialogue safely before continuing patrol.
        if dialogue_arc.detect_dialogue(&view).is_some() {
            hud_missing_since = None;
            rod_missing_streak = 0;
            release_all_held_best_effort(ctx, &cur_frame);
            let _ = dismiss_catch_dialogue_with_guard(
                ctx,
                &fishing_vision,
                &dialogue_arc,
                Some(&stop_guard),
                Some(&pre_emit_guard),
                Some(Arc::clone(&cur_frame)),
                &runtime_cfg.reel.dialogue,
            )?;
            cur_frame = capture_next_or_fresh(ctx, cur_frame.seq, frame_timeout)?;
            prev_patrol_720 = None;
            last_walk_keys.clear();
            return Ok(None);
        }

        // Persistent non-dialogue HUD occlusion convergence (matching pond_fishing, ZERO Esc/MoveAbs).
        if runtime_cfg.hud_occlusion_timeout_ms > 0
            && !is_idle_hud(&fishing_vision, &view)
            && !fishing_vision.is_fishing_rod_active(&view)
        {
            release_all_held_best_effort(ctx, &cur_frame);
            prev_patrol_720 = None;
            last_walk_keys.clear();
            rod_missing_streak = 0;

            let now_occ = ctx.now();
            let since = *hud_missing_since.get_or_insert(now_occ);
            let elapsed = now_occ.saturating_duration_since(since);
            let occlusion_limit =
                Duration::from_millis(runtime_cfg.hud_occlusion_timeout_ms.max(1));
            if elapsed >= occlusion_limit {
                let occ_kind = fishing_vision.classify_hud_occlusion(&view);
                let occ_code = occ_kind.safety_stop_code();
                save_coastal_diagnostic_with_meta(
                    ctx,
                    runtime_cfg.save_safety_diagnostics,
                    occ_code,
                    &cur_frame,
                    &mut diag_seq,
                    serde_json::json!({
                        "mode": "coastal",
                        "code": occ_code,
                        "elapsed_ms": elapsed.as_millis() as u64,
                        "patrol_ticks": patrol_ticks,
                    }),
                );
                tracing::warn!(
                    code = occ_code,
                    occlusion_kind = ?occ_kind,
                    elapsed_ms = elapsed.as_millis() as u64,
                    frame_seq = cur_frame.seq,
                    "persistent non-dialogue HUD occlusion during coastal patrol; stopping safely"
                );
                return Err(RuntimeError::SafetyStop {
                    code: occ_code.into(),
                    message: format!(
                        "idle HUD lost ({occ_code}) for {} ms during coastal patrol; stopping safely without blind Esc",
                        elapsed.as_millis()
                    ),
                });
            }
            let remain = occlusion_limit.saturating_sub(elapsed);
            let poll_dur =
                Duration::from_millis(runtime_cfg.hud_occlusion_poll_ms.max(20)).min(remain);
            if !poll_dur.is_zero() {
                ctx.sleep_interruptible(poll_dur)?;
            }
            cur_frame = capture_next_or_fresh(ctx, cur_frame.seq, frame_timeout)?;
            return Ok(None);
        }
        hud_missing_since = None;

        // Periodic idle rod re-check during coastal patrol (matching pond_fishing).
        if runtime_cfg.rod_missing_confirm_frames > 0 {
            let rod_missing = fishing_vision.is_tool_visible(&view)
                && !fishing_vision.is_fishing_rod_equipped(&view)
                && !fishing_vision.is_fishing_rod_active(&view);
            if rod_missing {
                rod_missing_streak = rod_missing_streak.saturating_add(1);
                if rod_missing_streak >= runtime_cfg.rod_missing_confirm_frames {
                    release_all_held_best_effort(ctx, &cur_frame);
                    prev_patrol_720 = None;
                    last_walk_keys.clear();
                    rod_missing_streak = 0;

                    match ensure_fishing_rod_equipped_strict_with_guard(
                        ctx,
                        &fishing_vision,
                        Some(&stop_guard),
                        Some(&pre_emit_guard),
                        &runtime_cfg.rod,
                    ) {
                        Ok(_) => {
                            consecutive_rod_equip_failures = 0;
                            cur_frame = capture_next_or_fresh(ctx, cur_frame.seq, frame_timeout)?;
                            return Ok(None);
                        }
                        Err(err @ (RuntimeError::Stopped(_) | RuntimeError::SafetyStop { .. })) => {
                            return Err(err);
                        }
                        Err(err) => {
                            consecutive_rod_equip_failures =
                                consecutive_rod_equip_failures.saturating_add(1);
                            tracing::warn!(
                                consecutive_rod_equip_failures,
                                error = %err,
                                "periodic coastal idle rod re-equip failed"
                            );
                            if consecutive_rod_equip_failures
                                >= runtime_cfg.max_consecutive_rod_equip_failures.max(1)
                            {
                                release_all_held_best_effort(ctx, &cur_frame);
                                save_coastal_diagnostic_with_meta(
                                    ctx,
                                    runtime_cfg.save_safety_diagnostics,
                                    "rod_equip_failed",
                                    &cur_frame,
                                    &mut diag_seq,
                                    serde_json::json!({
                                        "mode": "coastal",
                                        "code": "rod_equip_failed",
                                        "consecutive_failures": consecutive_rod_equip_failures,
                                        "error": err.to_string(),
                                    }),
                                );
                                return Err(RuntimeError::SafetyStop {
                                    code: "rod_equip_failed".into(),
                                    message: format!(
                                        "failed to re-equip coastal fishing rod after {consecutive_rod_equip_failures} consecutive cycle(s): {err}"
                                    ),
                                });
                            }
                            cur_frame = capture_next_or_fresh(ctx, cur_frame.seq, frame_timeout)?;
                            return Ok(None);
                        }
                    }
                }
            } else {
                rod_missing_streak = 0;
                if fishing_vision.is_fishing_rod_equipped(&view) {
                    consecutive_rod_equip_failures = 0;
                }
            }
        }

        // Zero-OCR proactive low-stamina `[Z]` eating (digits 1..=5, 2-frame debounced, idle HUD
        // only): tops up stamina between casts before hitting `0` without ever triggering early
        // SafetyStop if food is empty/unavailable (true `0` hunger remains fail-closed).
        if cfg.auto_eat
            && !proactive_eat_disabled
            && pending_return_trace.moved_pulses.is_empty()
            && is_settled_idle_hud(&fishing_vision, &view)
            && proactive_eat_cooldown_until.is_none_or(|until| ctx.now() >= until)
        {
            if let Some(low_digit) = stamina_arc.detect_low_stamina_digit(&view) {
                proactive_low_stamina_streak = proactive_low_stamina_streak.saturating_add(1);
                if proactive_low_stamina_streak >= 2
                    && stamina_arc.has_quick_food_available(&view)
                {
                    proactive_low_stamina_streak = 0;
                    tracing::info!(
                        low_digit,
                        "coastal proactive zero-OCR low-stamina digit detected; triggering quick-food [Z]"
                    );
                    match recover_stamina_via_auto_eat(
                        ctx,
                        &fishing_vision,
                        &dialogue_arc,
                        &stamina_arc,
                        &mut stop_guard,
                        &pre_emit_guard,
                        &mut auto_eat_tracker,
                        &runtime_cfg.auto_eat,
                        &cur_frame,
                        "stamina_low_proactive",
                    ) {
                        Ok(recovered) => {
                            cur_frame = recovered.frame;
                            proactive_eat_cooldown_until =
                                Some(ctx.now() + Duration::from_secs(12));
                            execute_coastal_light_pitch_self_heal(
                                ctx,
                                runtime_cfg,
                                frame_timeout,
                                &mut cur_frame,
                                &mut prev_patrol_720,
                                &mut last_walk_keys,
                            )?;
                            return Ok(None);
                        }
                        Err(RuntimeError::SafetyStop { code, .. }) => {
                            tracing::info!(
                                code = %code,
                                "coastal proactive low-stamina eat skipped; continuing until true zero hunger"
                            );
                            proactive_eat_disabled = true;
                            proactive_eat_cooldown_until =
                                Some(ctx.now() + Duration::from_secs(12));
                            cur_frame = capture_next_or_fresh(ctx, cur_frame.seq, frame_timeout)?;
                            return Ok(None);
                        }
                        Err(err) => return Err(err),
                    }
                }
            } else {
                proactive_low_stamina_streak = 0;
            }
        } else {
            proactive_low_stamina_streak = 0;
        }

        // R4: If an earlier `auto_eat` recovery interrupted Approach / Aim / WaitBite / Reel or
        // return-to-route while displaced off the coastline contour, finish reversing remaining
        // approach pulses BEFORE resuming regular patrol / fish scanning.
        if !pending_return_trace.moved_pulses.is_empty() {
            set_phase(ctx, CoastalPhase::Patrol, &mut phases_visited, &mut stop_guard);
            ensure_fresh_frame(ctx, &mut cur_frame, frame_timeout)?;
            if let Some(trigger) = return_to_coastal_route(
                ctx,
                &stamina_arc,
                &stop_guard,
                &pre_emit_guard,
                backend,
                &mut patrol,
                obstacle_policy_guard.as_mut_policy(),
                &mut skip_zones,
                runtime_cfg,
                &mut pending_return_trace,
                &mut cur_frame,
                &mut return_steps,
            )? {
                return Ok(Some(Some(trigger)));
            }
            patrol.reset_transient_streaks();
            prev_patrol_720 = None;
            last_walk_keys.clear();
            cur_frame = capture_next_or_fresh(ctx, cur_frame.seq, frame_timeout)?;
            return Ok(None);
        }

        // Evaluate directional-projection ground motion after a patrol walk step & shift Skip Zones.
        let cur_720 = view.frame_720();
        if !last_walk_keys.is_empty() {
            if let Some(ref prev_img) = prev_patrol_720 {
                let shift =
                    measure_coastal_ground_shift_px(prev_img, cur_720, patrol.ocean_side());
                let _assessment = patrol.observe_walk_motion(&last_walk_keys, shift);
                if let Some((dx, dy)) = shift {
                    skip_zones.shift(dx, dy);
                }
            }
        }
        last_walk_keys.clear();

        let seg = backend
            .segment_coastal(cur_720)
            .map_err(|e| RuntimeError::Internal(format!("coastal_seg failed: {e}")))?;
        let plan_opt = patrol.plan_frame(&seg, obstacle_policy_guard.as_mut_policy());
        let now = ctx.now();
        skip_zones.prune_expired(now);

        let pier_bypass_active = plan_opt
            .as_ref()
            .is_some_and(|p| p.obstacle_augment.is_pier_bypass_active());
        if pier_bypass_active {
            pier_bypass_ticks = pier_bypass_ticks.saturating_add(1);
            was_pier_bypass_active = true;
        } else if was_pier_bypass_active {
            was_pier_bypass_active = false;
            pier_bypasses = pier_bypasses.saturating_add(1);
            tracing::info!(
                pier_bypasses,
                pier_bypass_ticks,
                "coastal_fishing completed unified contour_2d wooden-pier bypass"
            );
        }

        // Scan for castable coastal fish shadows ONLY when ocean coverage meets guardrail,
        // wooden-pier bypass is inactive, and post-cancel forward patrol cooldown has elapsed.
        let in_fish_cooldown = skip_fish_until.is_some_and(|until| now < until);
        if !in_fish_cooldown {
            skip_fish_until = None;
        }
        let candidates = if plan_opt.is_some() && !pier_bypass_active && !in_fish_cooldown {
            let hud_mask = build_fish_hud_mask(cur_720);
            let raw_fishes =
                detect_coastal_fishes(backend, cur_720, &seg, runtime_cfg.min_fish_confidence)?;
            filter_castable_coastal_fishes(
                &raw_fishes,
                cfg.target_quality,
                runtime_cfg.min_fish_confidence,
                &skip_zones,
                now,
                &seg,
                Some(&hud_mask),
            )
        } else {
            Vec::new()
        };

        if let Some(initial_target) = candidates.into_iter().next() {
            tracing::info!(
                fish_x = initial_target.cx.round() as i32,
                fish_y = initial_target.cy.round() as i32,
                is_gold = initial_target.is_gold,
                conf = format!("{:.2}", initial_target.confidence),
                patrol_ticks,
                "coastal target_locked"
            );
            // Pure-release all movement keys before shore approach / aiming.
            release_all_held_best_effort(ctx, &cur_frame);
            prev_patrol_720 = None;

            let mut active_target = Some(initial_target);
            let mut active_seg = seg;
            let mut aborted_for_pier_bypass = false;
            pending_return_trace = CoastalApproachTrace {
                pre_approach_plan: plan_opt.clone(),
                ..CoastalApproachTrace::default()
            };
            let trace = &mut pending_return_trace;

            if let Some(ref tgt) = active_target {
                let init_keys = choose_coastal_approach_keys(tgt, patrol.ocean_side());
                let shore_dist = measure_coastal_shore_distance_px(&active_seg, &init_keys);
                let at_shore_init =
                    shore_dist.is_some_and(|d| d <= COASTAL_SHORE_ALREADY_AT_EDGE_PX);
                let ready_now = is_ready_to_cast_coastal(tgt, &active_seg, at_shore_init);
                let needs_approach = runtime_cfg.max_approach_pulses > 0
                    && (!ready_now
                        || shore_dist.is_some_and(|d| d > COASTAL_SHORE_ALREADY_AT_EDGE_PX));

                if needs_approach {
                    set_phase(ctx, CoastalPhase::Approach, &mut phases_visited, &mut stop_guard);
                    approach_attempts = approach_attempts.saturating_add(1);
                    let mut airwall_streak = 0usize;

                    for _pulse in 0..runtime_cfg.max_approach_pulses {
                        if ctx.is_stopped() {
                            return Err(RuntimeError::Stopped(ctx.stop_reason()));
                        }
                        pre_emit_guard.check_latched_stamina(ctx, &stop_guard)?;
                        if let Some(trigger) = stop_guard.check_limits(ctx.now()) {
                            return Ok(Some(Some(trigger)));
                        }

                        if trace.cum_displacement_px >= runtime_cfg.max_approach_displacement_px {
                            break;
                        }

                        let Some(ref cur_tgt) = active_target else {
                            break;
                        };
                        let step_keys =
                            choose_coastal_approach_keys(cur_tgt, patrol.ocean_side());
                        if step_keys.is_empty() {
                            break;
                        }
                        let dist_before =
                            measure_coastal_shore_distance_px(&active_seg, &step_keys);
                        if dist_before.is_some_and(|d| d <= COASTAL_SHORE_ALREADY_AT_EDGE_PX)
                            && is_ready_to_cast_coastal(cur_tgt, &active_seg, true)
                        {
                            break;
                        }

                        ensure_fresh_frame(ctx, &mut cur_frame, frame_timeout)?;
                        let prev_img: BgrImage = (**FrameView::new(&cur_frame)
                            .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?
                            .frame_720())
                        .clone();

                        let pulse_ms = dynamic_coastal_approach_pulse_ms(
                            runtime_cfg.approach_pulse_ms,
                            dist_before,
                        );
                        let settled_at = match execute_walk_pulse(
                            ctx,
                            &stop_guard,
                            &pre_emit_guard,
                            &cur_frame,
                            &step_keys,
                            pulse_ms,
                            runtime_cfg.move_settle_ms,
                        )? {
                            WalkPulseOutcome::Completed(t) => t,
                            WalkPulseOutcome::LimitReached(trigger) => {
                                return Ok(Some(Some(trigger)));
                            }
                        };

                        cur_frame = capture_fresh_settled_after(ctx, settled_at, frame_timeout)?;
                        let next_view = FrameView::new(&cur_frame)
                            .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;

                        let shift = measure_coastal_ground_shift_px(
                            &prev_img,
                            next_view.frame_720(),
                            patrol.ocean_side(),
                        );
                        let mut step_shift_xy = (0.0f64, 0.0f64);
                        match evaluate_walk_progress(
                            &step_keys,
                            shift,
                            runtime_cfg.airwall_stall_px,
                        ) {
                            MotionAssessment::Progressed {
                                total_shift_px,
                                expected_proj_px,
                                shift_px: (dx, dy),
                            } => {
                                if total_shift_px >= 1.0 {
                                    skip_zones.shift(dx, dy);
                                    step_shift_xy = (dx, dy);
                                }
                                airwall_streak = 0;
                                trace.cum_displacement_px += expected_proj_px;
                                trace.moved_pulses.push(CoastalApproachPulseRecord {
                                    keys: step_keys,
                                    pulse_ms,
                                    confirmed_motion: true,
                                });
                            }
                            MotionAssessment::Stalled {
                                total_shift_px,
                                expected_proj_px,
                                shift_px: (dx, dy),
                            } => {
                                if total_shift_px >= 1.0 {
                                    skip_zones.shift(dx, dy);
                                    step_shift_xy = (dx, dy);
                                }
                                airwall_streak += 1;
                                if airwall_streak >= runtime_cfg.airwall_confirm_streak.max(1) {
                                    trace.hit_airwall = true;
                                    airwall_aborts = airwall_aborts.saturating_add(1);
                                    tracing::info!(
                                        airwall_streak,
                                        total_shift_px,
                                        expected_proj_px,
                                        "coastal shore approach stopped on directional air wall"
                                    );
                                }
                            }
                            MotionAssessment::Unmeasurable => {
                                airwall_streak = 0;
                                trace.unmeasured_pulses =
                                    trace.unmeasured_pulses.saturating_add(1);
                                trace.moved_pulses.push(CoastalApproachPulseRecord {
                                    keys: step_keys,
                                    pulse_ms,
                                    confirmed_motion: false,
                                });
                            }
                        }

                        // Record the just-executed approach pulse BEFORE `check_stamina` so an
                        // auto-eat interruption right after stepping toward shore never loses it.
                        stop_guard.check_stamina(ctx, &stamina_arc, &cur_frame, &next_view)?;

                        // Always refresh segmentation & target fish on the final frame BEFORE
                        // breaking on air wall so a vanished fish is never cast at from stale state.
                        active_seg = backend
                            .segment_coastal(next_view.frame_720())
                            .map_err(|e| {
                                RuntimeError::Internal(format!("coastal_seg failed: {e}"))
                            })?;
                        // R4 + RR2: Advance the pier bypass policy on every fresh Approach
                        // segmentation frame; when bypass activates, record a temporary Skip Zone
                        // at the aborted target's current screen position (translated back during
                        // `return_to_coastal_route`) so returning to a clear shore never loops on
                        // the same fish, then abort approach and skip Aim.
                        let approach_plan = patrol
                            .plan_frame(&active_seg, obstacle_policy_guard.as_mut_policy());
                        if approach_plan
                            .as_ref()
                            .is_some_and(|p| p.obstacle_augment.is_pier_bypass_active())
                        {
                            skip_zones.record_target_failure(
                                cur_tgt.cx + step_shift_xy.0,
                                cur_tgt.cy + step_shift_xy.1,
                                ctx.now(),
                                CoastalSkipZoneReason::ApproachBlocked,
                            );
                            skip_zones_recorded = skip_zones_recorded.saturating_add(1);
                            aborted_for_pier_bypass = true;
                            pier_bypass_ticks = pier_bypass_ticks.saturating_add(1);
                            was_pier_bypass_active = true;
                            active_target = None;
                            tracing::info!(
                                "coastal shore approach aborted: wooden-pier bypass activated on fresh segmentation"
                            );
                            break;
                        }
                        let updated_hud = build_fish_hud_mask(next_view.frame_720());
                        let updated_raw = detect_coastal_fishes(
                            backend,
                            next_view.frame_720(),
                            &active_seg,
                            runtime_cfg.min_fish_confidence,
                        )?;
                        let updated_castable = filter_castable_coastal_fishes(
                            &updated_raw,
                            cfg.target_quality,
                            runtime_cfg.min_fish_confidence,
                            &skip_zones,
                            ctx.now(),
                            &active_seg,
                            Some(&updated_hud),
                        );
                        active_target = match_nearby_fish(
                            &updated_castable,
                            cur_tgt,
                            COASTAL_FISH_CONFIRM_MATCH_PX,
                        )
                        .or_else(|| updated_castable.into_iter().next());

                        if trace.hit_airwall || active_target.is_none() {
                            break;
                        }
                    }
                }
            }

            // Unconditionally re-verify cast readiness on the final target after approach budget.
            let cast_target = active_target
                .as_ref()
                .filter(|tgt| {
                    let keys_now = choose_coastal_approach_keys(tgt, patrol.ocean_side());
                    let shore_dist_now = measure_coastal_shore_distance_px(&active_seg, &keys_now);
                    let at_shore_now = trace.hit_airwall
                        || shore_dist_now.is_some_and(|d| d <= COASTAL_SHORE_ALREADY_AT_EDGE_PX);
                    is_ready_to_cast_coastal(tgt, &active_seg, at_shore_now)
                })
                .cloned();

            if !trace.moved_pulses.is_empty() || trace.hit_airwall {
                tracing::info!(
                    pulses = trace.moved_pulses.len(),
                    cum_disp_px = format!("{:.1}", trace.cum_displacement_px),
                    hit_airwall = trace.hit_airwall,
                    ready = cast_target.is_some(),
                    "coastal approach_done"
                );
            }
            if let Some(mut spot_target) = cast_target {
                let mut chained_catches = 0usize;
                let mut need_chain_pitch_heal = false;
                loop {
                    let target = spot_target;
                    let mut caught_this_attempt = false;
                    pre_emit_guard.check_latched_stamina(ctx, &stop_guard)?;
                    if let Some(trigger) = stop_guard.check_limits(ctx.now()) {
                        return Ok(Some(Some(trigger)));
                    }
                    ensure_fresh_frame(ctx, &mut cur_frame, frame_timeout)?;
                    let pre_cast_view = FrameView::new(&cur_frame)
                        .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;
                    stop_guard.check_stamina(ctx, &stamina_arc, &cur_frame, &pre_cast_view)?;

                    // Phase: Aim & Cast using PR-6 `flick_cast_with_provider` with live coastal fish
                    // tracking, pure-Rust `bg_shift` camera-pan compensation, and shoreward cancel pull.
                    set_phase(ctx, CoastalPhase::Aim, &mut phases_visited, &mut stop_guard);
                    stop_guard.set_active_cast_is_gold(target.is_gold);
                    let mut cast_cfg = runtime_cfg.cast;
                    cast_cfg.target = RefPoint::new(
                        target.cx.round().clamp(0.0, f64::from(REF_WIDTH - 1)) as u32,
                        target.cy.round().clamp(0.0, f64::from(REF_HEIGHT - 1)) as u32,
                    );
                    if let Some(side) = patrol.ocean_side() {
                        cast_cfg.cancel_pull_dx = side.inland_sign() * COASTAL_CANCEL_PULL_DX_MAG;
                    }
                    let pre_aim_lighting = classify_water_lighting(
                        pre_cast_view.frame_720(),
                        if active_seg.ocean_px > 0 {
                            Some(active_seg.ocean_mask.as_slice())
                        } else {
                            None
                        },
                    );
                    let mut aim_provider = CoastalAimVisionProvider {
                        backend,
                        min_fish_confidence: runtime_cfg.min_fish_confidence,
                        target_quality: cfg.target_quality,
                        target_is_gold: target.is_gold,
                        first_snap: true,
                        known_lighting: Some(pre_aim_lighting),
                        last_tracked_xy: None,
                    };
                    let cast_outcome = flick_cast_with_provider(
                        ctx,
                        &fishing_vision,
                        &stamina_arc,
                        &mut stop_guard,
                        &mut aim_provider,
                        &mut tracker,
                        &cast_cfg,
                    )?;
                    let aim_skip_xy = aim_provider.last_tracked_xy.unwrap_or((target.cx, target.cy));
                    drop(aim_provider);
                    if let Some(latest) = ctx.latest_frame() { cur_frame = latest; }

                    match cast_outcome {
                        FlickCastOutcome::CastReleased { drop_xy, .. } => {
                            consecutive_cancels = 0;
                            set_phase(ctx, CoastalPhase::WaitBite, &mut phases_visited, &mut stop_guard);
                            let escape_grace = Duration::from_millis(runtime_cfg.escape_grace_ms);
                            let escape_interval =
                                Duration::from_millis(runtime_cfg.escape_check_interval_ms);
                            let escape_missing_limit = runtime_cfg.escape_missing_checks.max(1);
                            let min_conf = runtime_cfg.min_fish_confidence;
                            let target_quality = cfg.target_quality;
                            let mut last_escape_check_at: Option<Instant> = None;
                            let mut no_nearby_fish_streak = 0usize;

                            let bite_outcome = wait_for_bite_with_hint(
                                ctx,
                                &fishing_vision,
                                &dialogue_arc,
                                &stamina_arc,
                                &mut stop_guard,
                                &runtime_cfg.wait_bite,
                                Some(drop_xy),
                                Some(|v: &FrameView<'_>, check_now: Instant, started: Instant| {
                                    let elapsed = check_now.saturating_duration_since(started);
                                    if elapsed < escape_grace {
                                        return false;
                                    }
                                    if let Some(prev_chk) = last_escape_check_at {
                                        if check_now.saturating_duration_since(prev_chk)
                                            < escape_interval
                                        {
                                            return false;
                                        }
                                    }
                                    last_escape_check_at = Some(check_now);
                                    let Ok(seg_b) = backend.segment_coastal(v.frame_720()) else {
                                        return false;
                                    };
                                    let weak_thr = min_conf.min(COASTAL_WEAK_SHADOW_CONF);
                                    let Ok(fishes_b) = detect_coastal_fishes_weak(
                                        backend,
                                        v.frame_720(),
                                        &seg_b,
                                        weak_thr,
                                    ) else {
                                        return false;
                                    };
                                    let has_strong = fishes_b.iter().any(|f| {
                                        let strong_thr = if f.is_gold {
                                            min_conf.max(0.35)
                                        } else {
                                            min_conf
                                        };
                                        f.confidence >= strong_thr
                                            && target_quality.matches_detection(f)
                                            && (f.cx - f64::from(drop_xy.x))
                                                .hypot(f.cy - f64::from(drop_xy.y))
                                                <= COASTAL_ESCAPE_FISH_RADIUS_PX
                                    });
                                    let weak_veto = !has_strong
                                        && elapsed
                                            < Duration::from_millis(COASTAL_WEAK_SHADOW_GRACE_MS)
                                        && fishes_b.iter().any(|f| {
                                            f.confidence >= COASTAL_WEAK_SHADOW_CONF
                                                && target_quality.matches_detection(f)
                                                && (f.cx - f64::from(drop_xy.x))
                                                    .hypot(f.cy - f64::from(drop_xy.y))
                                                    <= COASTAL_ESCAPE_FISH_RADIUS_PX
                                        });
                                    if has_strong || weak_veto {
                                        no_nearby_fish_streak = 0;
                                        false
                                    } else {
                                        no_nearby_fish_streak += 1;
                                        no_nearby_fish_streak >= escape_missing_limit
                                    }
                                }),
                            )?;
                            if let Some(latest) = ctx.latest_frame() { cur_frame = latest; }

                        match bite_outcome {
                            BiteOutcome::Bitten { .. } => {
                                set_phase(ctx, CoastalPhase::Reel, &mut phases_visited, &mut stop_guard);
                                let reel_outcome = run_reel_loop(
                                    ctx,
                                    &fishing_vision,
                                    &dialogue_arc,
                                    &stamina_arc,
                                    &mut stop_guard,
                                    Some(&pre_emit_guard),
                                    &runtime_cfg.reel,
                                )?;
                                if let Some(latest) = ctx.latest_frame() { cur_frame = latest; }
                                match reel_outcome {
                                    ReelOutcome::Caught { is_new_dialogue, .. } => {
                                        caught_this_attempt = true;
                                        if is_new_dialogue {
                                            need_chain_pitch_heal = true;
                                        }
                                        auto_eat_tracker.note_fishing_progress();
                                        if let Some(trigger) = stop_guard.check_limits(ctx.now()) {
                                            return Ok(Some(Some(trigger)));
                                        }
                                        ensure_fresh_frame(ctx, &mut cur_frame, frame_timeout)?;
                                    }
                                    ReelOutcome::LineSnapped { red_releases } => {
                                        tracing::warn!(
                                            red_releases,
                                            "coastal reel returned to idle without catch toast/dialogue (line snapped); catch count not incremented"
                                        );
                                        skip_zones.record_target_failure(
                                            target.cx,
                                            target.cy,
                                            ctx.now(),
                                            CoastalSkipZoneReason::EscapedOrTimedOut,
                                        );
                                        skip_zones_recorded =
                                            skip_zones_recorded.saturating_add(1);
                                        if let Some(trigger) = stop_guard.check_limits(ctx.now()) {
                                            return Ok(Some(Some(trigger)));
                                        }
                                        ensure_fresh_frame(ctx, &mut cur_frame, frame_timeout)?;
                                    }
                                    ReelOutcome::DialogueUnsettled { outcome, .. } => {
                                        tracing::warn!(
                                            ?outcome,
                                            "coastal catch dialogue unsettled; catch count not incremented"
                                        );
                                        let recovered = reset_active_rod_with_guard(
                                            ctx,
                                            &fishing_vision,
                                            Some(&stop_guard),
                                            Some(&pre_emit_guard),
                                            &runtime_cfg.rod,
                                        )?;
                                        require_idle_rod_recovery(
                                            recovered,
                                            "unsettled coastal catch dialogue",
                                            ctx,
                                            &cur_frame,
                                        )?;
                                        ensure_fresh_frame(ctx, &mut cur_frame, frame_timeout)?;
                                    }
                                    ReelOutcome::TimedOut { .. } => {
                                        skip_zones.record_target_failure(
                                            target.cx,
                                            target.cy,
                                            ctx.now(),
                                            CoastalSkipZoneReason::EscapedOrTimedOut,
                                        );
                                        skip_zones_recorded =
                                            skip_zones_recorded.saturating_add(1);
                                        let recovered = reset_active_rod_with_guard(
                                            ctx,
                                            &fishing_vision,
                                            Some(&stop_guard),
                                            Some(&pre_emit_guard),
                                            &runtime_cfg.rod,
                                        )?;
                                        require_idle_rod_recovery(
                                            recovered,
                                            "coastal reel timeout",
                                            ctx,
                                            &cur_frame,
                                        )?;
                                        ensure_fresh_frame(ctx, &mut cur_frame, frame_timeout)?;
                                    }
                                    ReelOutcome::Stopped { reason, .. } => {
                                        return Err(RuntimeError::Stopped(reason));
                                    }
                                }
                            }
                            BiteOutcome::EarlyDialogue { frame, .. } => {
                                set_phase(ctx, CoastalPhase::Reel, &mut phases_visited, &mut stop_guard);
                                let dismiss = dismiss_catch_dialogue_with_guard(
                                    ctx,
                                    &fishing_vision,
                                    &dialogue_arc,
                                    Some(&stop_guard),
                                    Some(&pre_emit_guard),
                                    Some(frame),
                                    &runtime_cfg.reel.dialogue,
                                )?;
                                if let Some(latest) = ctx.latest_frame() { cur_frame = latest; }
                                match dismiss {
                                    DialogueDismissOutcome::Dismissed { steps } => {
                                        if steps > 0 {
                                            stop_guard.note_dialogue_dismissed();
                                        }
                                        stop_guard.note_catch(ctx.now(), true);
                                        stop_guard.publish_telemetry(
                                            ctx,
                                            "reel",
                                            false,
                                            "钓获新鱼种",
                                            true,
                                        );
                                        tracing::info!(
                                            is_new_dialogue = true,
                                            early_dialogue = true,
                                            dialogue_steps = steps,
                                            catches = stop_guard.stats().catches,
                                            "reel_result: caught"
                                        );
                                        caught_this_attempt = true;
                                        need_chain_pitch_heal = true;
                                        auto_eat_tracker.note_fishing_progress();
                                        if let Some(trigger) = stop_guard.check_limits(ctx.now()) {
                                            return Ok(Some(Some(trigger)));
                                        }
                                        ensure_fresh_frame(ctx, &mut cur_frame, frame_timeout)?;
                                    }
                                    other => {
                                        stop_guard.clear_active_cast_target();
                                        tracing::warn!(
                                            ?other,
                                            "coastal early catch dialogue unsettled"
                                        );
                                        let chk_view = FrameView::new(&cur_frame).map_err(|e| {
                                            RuntimeError::Other(format!("frame view: {e}"))
                                        })?;
                                        if fishing_vision.is_fishing_rod_active(&chk_view) {
                                            let recovered = reset_active_rod_with_guard(
                                                ctx,
                                                &fishing_vision,
                                                Some(&stop_guard),
                                                Some(&pre_emit_guard),
                                                &runtime_cfg.rod,
                                            )?;
                                            require_idle_rod_recovery(
                                                recovered,
                                                "unsettled early coastal dialogue",
                                                ctx,
                                                &cur_frame,
                                            )?;
                                        }
                                        ensure_fresh_frame(ctx, &mut cur_frame, frame_timeout)?;
                                    }
                                }
                            }
                            BiteOutcome::Escaped { retracted }
                            | BiteOutcome::TimedOut { retracted } => {
                                let now_esc = ctx.now();
                                skip_zones.record_target_failure(
                                    aim_skip_xy.0,
                                    aim_skip_xy.1,
                                    now_esc,
                                    CoastalSkipZoneReason::EscapedOrTimedOut,
                                );
                                skip_zones_recorded = skip_zones_recorded.saturating_add(1);
                                skip_fish_until = Some(now_esc + Duration::from_millis(1_000));
                                // R2: `wait_for_bite` already ran full retraction retries; fail
                                // closed immediately when `retracted == false` without issuing
                                // another retraction press.
                                require_idle_rod_recovery(
                                    retracted,
                                    "coastal bite escape/timeout retraction",
                                    ctx,
                                    &cur_frame,
                                )?;
                                ensure_fresh_frame(ctx, &mut cur_frame, frame_timeout)?;
                            }
                            BiteOutcome::CastCancelled => {
                                skip_zones.record_target_failure(
                                    aim_skip_xy.0,
                                    aim_skip_xy.1,
                                    ctx.now(),
                                    CoastalSkipZoneReason::AimCancelled,
                                );
                                skip_zones_recorded = skip_zones_recorded.saturating_add(1);
                                ensure_fresh_frame(ctx, &mut cur_frame, frame_timeout)?;
                            }
                            BiteOutcome::LimitReached(trigger) => {
                                return Ok(Some(Some(trigger)));
                            }
                            BiteOutcome::Stopped(reason) => {
                                return Err(RuntimeError::Stopped(reason));
                            }
                        }
                    }
                    FlickCastOutcome::Cancelled {
                        reason,
                        on_red,
                        steps,
                    } => {
                        consecutive_cancels = consecutive_cancels.saturating_add(1);
                        let skip_reason = if on_red || reason == FlickCancelReason::OutOfRangeRed {
                            CoastalSkipZoneReason::OutOfRangeRed
                        } else {
                            CoastalSkipZoneReason::AimCancelled
                        };
                        let now_cancel = ctx.now();
                        skip_zones.record_target_failure(
                            aim_skip_xy.0,
                            aim_skip_xy.1,
                            now_cancel,
                            skip_reason,
                        );
                        skip_zones_recorded = skip_zones_recorded.saturating_add(1);
                        let cooldown_ms = coastal_cancel_patrol_cooldown_ms(reason);
                        skip_fish_until = Some(now_cancel + Duration::from_millis(cooldown_ms));

                        if consecutive_cancels >= 3
                            && consecutive_cancels % 3 == 0
                            && cancel_diag_saved < 3
                        {
                            cancel_diag_saved = cancel_diag_saved.saturating_add(1);
                            save_coastal_diagnostic_with_meta(
                                ctx,
                                runtime_cfg.save_safety_diagnostics,
                                "coastal_cancel_streak",
                                &cur_frame,
                                &mut diag_seq,
                                serde_json::json!({
                                    "mode": "coastal",
                                    "reason": reason.as_str(),
                                    "on_red": on_red,
                                    "steps": steps,
                                    "consecutive_cancels": consecutive_cancels,
                                    "target_xy": [target.cx, target.cy],
                                    "skip_xy": [aim_skip_xy.0, aim_skip_xy.1],
                                    "cooldown_ms": cooldown_ms,
                                    "stats": stop_guard.stats(),
                                }),
                            );
                        }

                        let chk_view = FrameView::new(&cur_frame)
                            .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;
                        if fishing_vision.is_fishing_rod_active(&chk_view) {
                            let recovered = reset_active_rod_with_guard(
                                ctx,
                                &fishing_vision,
                                Some(&stop_guard),
                                Some(&pre_emit_guard),
                                &runtime_cfg.rod,
                            )?;
                            require_idle_rod_recovery(
                                recovered,
                                "cancelled coastal flick cast",
                                ctx,
                                &cur_frame,
                            )?;
                        }
                        ensure_fresh_frame(ctx, &mut cur_frame, frame_timeout)?;
                    }
                }
                    stop_guard.clear_active_cast_target();

                    if caught_this_attempt
                        && runtime_cfg.max_chained_school_catches > 0
                        && {
                            chained_catches = chained_catches.saturating_add(1);
                            chained_catches < runtime_cfg.max_chained_school_catches
                        }
                        && !ctx.is_stopped()
                        && stop_guard.check_limits(ctx.now()).is_none()
                    {
                        if need_chain_pitch_heal {
                            execute_coastal_light_pitch_self_heal(
                                ctx,
                                runtime_cfg,
                                frame_timeout,
                                &mut cur_frame,
                                &mut prev_patrol_720,
                                &mut last_walk_keys,
                            )?;
                            need_chain_pitch_heal = false;
                        } else {
                            cur_frame = capture_next_or_fresh(ctx, cur_frame.seq, frame_timeout)?;
                        }
                        let chain_view = FrameView::new(&cur_frame)
                            .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;
                        if is_settled_idle_hud(&fishing_vision, &chain_view)
                            && dialogue_arc.detect_dialogue(&chain_view).is_none()
                        {
                            stop_guard.check_stamina(ctx, &stamina_arc, &cur_frame, &chain_view)?;
                            let chain_seg = backend
                                .segment_coastal(chain_view.frame_720())
                                .map_err(|e| {
                                    RuntimeError::Internal(format!("coastal_seg failed: {e}"))
                                })?;
                            let chain_plan = patrol
                                .plan_frame(&chain_seg, obstacle_policy_guard.as_mut_policy());
                            let chain_pier = chain_plan
                                .as_ref()
                                .is_some_and(|p| p.obstacle_augment.is_pier_bypass_active());
                            if chain_plan.is_some() && !chain_pier {
                                let chain_hud = build_fish_hud_mask(chain_view.frame_720());
                                let chain_raw = detect_coastal_fishes(
                                    backend,
                                    chain_view.frame_720(),
                                    &chain_seg,
                                    runtime_cfg.min_fish_confidence,
                                )?;
                                let chain_now = ctx.now();
                                skip_zones.prune_expired(chain_now);
                                let chain_cands = filter_castable_coastal_fishes(
                                    &chain_raw,
                                    cfg.target_quality,
                                    runtime_cfg.min_fish_confidence,
                                    &skip_zones,
                                    chain_now,
                                    &chain_seg,
                                    Some(&chain_hud),
                                );
                                let next_ready = chain_cands.into_iter().find(|cand| {
                                    let keys =
                                        choose_coastal_approach_keys(cand, patrol.ocean_side());
                                    let sd = measure_coastal_shore_distance_px(&chain_seg, &keys);
                                    let at_shore = trace.hit_airwall
                                        || sd.is_some_and(|d| {
                                            d <= COASTAL_SHORE_ALREADY_AT_EDGE_PX
                                        });
                                    is_ready_to_cast_coastal(cand, &chain_seg, at_shore)
                                });
                                if let Some(next_tgt) = next_ready {
                                    active_seg = chain_seg;
                                    spot_target = next_tgt;
                                    tracing::info!(
                                        chained_catches,
                                        fish_x = spot_target.cx.round() as i32,
                                        fish_y = spot_target.cy.round() as i32,
                                        "coastal same_spot_chain_next_fish"
                                    );
                                    continue;
                                }
                            }
                        }
                    }
                    break;
                }
            } else if let Some(ref unready_tgt) = active_target {
                stop_guard.note_approach_blocked();
                let now_blk = ctx.now();
                skip_zones.record_target_failure(
                    unready_tgt.cx,
                    unready_tgt.cy,
                    now_blk,
                    CoastalSkipZoneReason::ApproachBlocked,
                );
                skip_zones_recorded = skip_zones_recorded.saturating_add(1);
                skip_fish_until = Some(now_blk + Duration::from_millis(1_200));
            }

            // Safely reverse walk back onto the coastal contour after shore approach.
            if !trace.moved_pulses.is_empty() {
                set_phase(ctx, CoastalPhase::Patrol, &mut phases_visited, &mut stop_guard);
                ensure_fresh_frame(ctx, &mut cur_frame, frame_timeout)?;
                if let Some(trigger) = return_to_coastal_route(
                    ctx,
                    &stamina_arc,
                    &stop_guard,
                    &pre_emit_guard,
                    backend,
                    &mut patrol,
                    obstacle_policy_guard.as_mut_policy(),
                    &mut skip_zones,
                    runtime_cfg,
                    trace,
                    &mut cur_frame,
                    &mut return_steps,
                )? {
                    return Ok(Some(Some(trigger)));
                }
            } else {
                *trace = CoastalApproachTrace::default();
            }

            patrol.reset_transient_streaks();
            if !aborted_for_pier_bypass {
                obstacle_policy_guard.as_mut_policy().reset();
                was_pier_bypass_active = false;
            }
            cur_frame = capture_next_or_fresh(ctx, cur_frame.seq, frame_timeout)?;
            return Ok(None);
        }

        // No ready fish detected: execute one coastal patrol / sidestep / turnaround command.
        patrol_ticks = patrol_ticks.saturating_add(1);
        let cmd = match plan_opt {
            Some(ref plan) => patrol.decide_command(plan),
            None => patrol.decide_initial_search_sweep(),
        };

        // RR2: Re-check stop limits after segmentation/detection/planning before emitting
        // any yaw or walk command for this patrol tick.
        if let Some(trigger) = stop_guard.check_limits(ctx.now()) {
            return Ok(Some(Some(trigger)));
        }

        let mut next_fresh_after: Option<Instant> = None;
        match cmd {
            CoastalPatrolCommand::Walk {
                keys,
                yaw_dx,
                pulse_ms,
            } => {
                // R4: Isolate camera yaw from walk translation measurement by capturing a causal
                // post-yaw settled baseline frame before pressing walk keys.
                if yaw_dx != 0 {
                    let yaw_settled_at =
                        emit_chunked_yaw(ctx, &cur_frame, yaw_dx, runtime_cfg.move_settle_ms)?;
                    cur_frame = capture_fresh_settled_after(ctx, yaw_settled_at, frame_timeout)?;
                    let post_yaw_view = FrameView::new(&cur_frame)
                        .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;
                    stop_guard.check_stamina(ctx, &stamina_arc, &cur_frame, &post_yaw_view)?;
                    pre_emit_guard.check_latched_stamina(ctx, &stop_guard)?;
                    if let Some(trigger) = stop_guard.check_limits(ctx.now()) {
                        return Ok(Some(Some(trigger)));
                    }
                    prev_patrol_720 = Some((**post_yaw_view.frame_720()).clone());
                } else {
                    prev_patrol_720 = Some((**cur_720).clone());
                }
                let settled_at = match execute_walk_pulse(
                    ctx,
                    &stop_guard,
                    &pre_emit_guard,
                    &cur_frame,
                    &keys,
                    pulse_ms,
                    runtime_cfg.move_settle_ms,
                )? {
                    WalkPulseOutcome::Completed(t) => t,
                    WalkPulseOutcome::LimitReached(trigger) => return Ok(Some(Some(trigger))),
                };
                last_walk_keys = keys;
                next_fresh_after = Some(settled_at);
            }
            CoastalPatrolCommand::Pivot { yaw_dx, settle_ms }
            | CoastalPatrolCommand::SearchSweep { yaw_dx, settle_ms } => {
                release_all_held_best_effort(ctx, &cur_frame);
                prev_patrol_720 = None;
                let settled_at = emit_chunked_yaw(ctx, &cur_frame, yaw_dx, settle_ms)?;
                next_fresh_after = Some(settled_at);
            }
            CoastalPatrolCommand::Sidestep {
                inland_key,
                max_steps,
                pulse_ms,
                settle_ms,
            } => {
                prev_patrol_720 = None;
                set_phase(ctx, CoastalPhase::Sidestep, &mut phases_visited, &mut stop_guard);
                match execute_coastal_sidestep(
                    ctx,
                    &stamina_arc,
                    &stop_guard,
                    &pre_emit_guard,
                    backend,
                    &mut patrol,
                    &mut skip_zones,
                    inland_key,
                    max_steps,
                    pulse_ms,
                    settle_ms,
                    frame_timeout,
                    &mut cur_frame,
                )? {
                    SidestepOutcome::Cleared => {
                        skip_fish_until = None;
                    }
                    SidestepOutcome::Unconfirmed => {
                        tracing::info!(
                            "coastal sidestep forward probe was low-texture unmeasurable without confirmed stall; resuming patrol without turnaround"
                        );
                    }
                    SidestepOutcome::LimitReached(trigger) => return Ok(Some(Some(trigger))),
                    SidestepOutcome::Blocked => {
                        // Sidestep could not clear the obstacle -> escalate to 180° turnaround.
                        if let Some(side) = patrol.ocean_side() {
                            if let CoastalPatrolCommand::Turnaround {
                                turn_sign,
                                step_dx,
                                min_total_dx,
                                max_total_dx,
                                settle_ms: t_settle,
                            } = patrol.make_turnaround_command(side)
                            {
                                set_phase(ctx, CoastalPhase::Turnaround, &mut phases_visited, &mut stop_guard);
                                match execute_coastal_turnaround(
                                    ctx,
                                    &stamina_arc,
                                    &stop_guard,
                                    &pre_emit_guard,
                                    backend,
                                    &mut patrol,
                                    obstacle_policy_guard.as_mut_policy(),
                                    turn_sign,
                                    step_dx,
                                    min_total_dx,
                                    max_total_dx,
                                    t_settle,
                                    frame_timeout,
                                    &mut cur_frame,
                                )? {
                                    TurnaroundOutcome::Locked => {
                                        was_pier_bypass_active = false;
                                        skip_fish_until = None;
                                    }
                                    TurnaroundOutcome::NotLocked => {}
                                    TurnaroundOutcome::LimitReached(trigger) => {
                                        return Ok(Some(Some(trigger)));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            CoastalPatrolCommand::Turnaround {
                turn_sign,
                step_dx,
                min_total_dx,
                max_total_dx,
                settle_ms,
            } => {
                prev_patrol_720 = None;
                set_phase(ctx, CoastalPhase::Turnaround, &mut phases_visited, &mut stop_guard);
                match execute_coastal_turnaround(
                    ctx,
                    &stamina_arc,
                    &stop_guard,
                    &pre_emit_guard,
                    backend,
                    &mut patrol,
                    obstacle_policy_guard.as_mut_policy(),
                    turn_sign,
                    step_dx,
                    min_total_dx,
                    max_total_dx,
                    settle_ms,
                    frame_timeout,
                    &mut cur_frame,
                )? {
                    TurnaroundOutcome::Locked => {
                        was_pier_bypass_active = false;
                        skip_fish_until = None;
                    }
                    TurnaroundOutcome::NotLocked => {}
                    TurnaroundOutcome::LimitReached(trigger) => return Ok(Some(Some(trigger))),
                }
            }
            CoastalPatrolCommand::SafetyStopUnmeasurable {
                reframe_attempts,
                unmeasurable_ticks,
            } => {
                release_all_held_best_effort(ctx, &cur_frame);
                save_coastal_diagnostic_with_meta(
                    ctx,
                    runtime_cfg.save_safety_diagnostics,
                    "coastal_unmeasurable",
                    &cur_frame,
                    &mut diag_seq,
                    serde_json::json!({
                        "mode": "coastal",
                        "code": "coastal_unmeasurable_recovery_exhausted",
                        "reframe_attempts": reframe_attempts,
                        "unmeasurable_ticks": unmeasurable_ticks,
                    }),
                );
                tracing::warn!(
                    reframe_attempts,
                    unmeasurable_ticks,
                    "coastal patrol exhausted bounded low-texture unmeasurable recovery budget after unconfirmed sidestep; stopping safely"
                );
                return Err(RuntimeError::SafetyStop {
                    code: "coastal_unmeasurable_recovery_exhausted".into(),
                    message: format!(
                        "coastal patrol remained visually unmeasurable for {unmeasurable_ticks} tick(s) across {reframe_attempts} reframe attempt(s) after an unconfirmed sidestep; stopping safely without blind turnaround"
                    ),
                });
            }
        }

        cur_frame = match next_fresh_after {
            Some(min_at) => capture_fresh_settled_after(ctx, min_at, frame_timeout)?,
            None => capture_next_or_fresh(ctx, cur_frame.seq, frame_timeout)?,
        };
        Ok(None)
        })();

        match step_res {
            Ok(None) => {}
            Ok(Some(trigger)) => break trigger,
            Err(err) if cfg.auto_eat && recoverable_stamina_code(&err).is_some() => {
                let code = recoverable_stamina_code(&err).unwrap_or("stamina_no_stamina_icon");
                let recovered = recover_stamina_via_auto_eat(
                    ctx,
                    &fishing_vision,
                    &dialogue_arc,
                    &stamina_arc,
                    &mut stop_guard,
                    &pre_emit_guard,
                    &mut auto_eat_tracker,
                    &runtime_cfg.auto_eat,
                    &cur_frame,
                    code,
                )?;
                cur_frame = recovered.frame;
                execute_coastal_light_pitch_self_heal(
                    ctx,
                    runtime_cfg,
                    frame_timeout,
                    &mut cur_frame,
                    &mut prev_patrol_720,
                    &mut last_walk_keys,
                )?;
                // R3: Do NOT reset `obstacle_policy_guard` or `was_pier_bypass_active` here;
                // stationary auto-eat + light pitch does not alter ground position/heading beside
                // a wooden pier, so hysteresis and fish-cast suppression must remain intact.
                patrol.reset_transient_streaks();
                hud_missing_since = None;
                rod_missing_streak = 0;
            }
            Err(err) => return Err(err),
        }
    };

    release_all_held_best_effort(ctx, &cur_frame);
    Ok(CoastalRunSummary {
        core: stop_guard.outcome(stop_trigger),
        ocean_side: patrol.ocean_side(),
        patrol_ticks,
        sidesteps: patrol.sidestep_count(),
        turnarounds: patrol.turnaround_count(),
        pier_bypasses,
        pier_bypass_ticks,
        approach_attempts,
        airwall_aborts,
        return_steps,
        skip_zones_recorded,
        phases_visited,
    })
    })();

    stop_guard.finish_live_tracking(
        ctx,
        if run_result.is_ok() {
            "任务完成"
        } else {
            "任务结束"
        },
    );
    let final_stats = stop_guard.stats();
    let outcome_label = match &run_result {
        Ok(s) => format!("ok:{:?}", s.core.stop_trigger),
        Err(RuntimeError::Stopped(r)) => format!("stopped:{r:?}"),
        Err(RuntimeError::SafetyStop { code, .. }) => format!("safety_stop:{code}"),
        Err(e) => format!("err:{e}"),
    };
    tracing::info!(
        outcome = %outcome_label,
        elapsed_secs = stop_guard.elapsed(ctx.now()).as_secs(),
        catches = final_stats.catches,
        casts = final_stats.casts,
        cancelled = final_stats.cancelled,
        escaped = final_stats.escaped,
        timed_out = final_stats.timed_out,
        auto_eats = final_stats.auto_eats,
        approach_blocked = final_stats.approach_blocked,
        cancel_reasons = ?final_stats.cancel_reasons,
        "coastal_fishing session summary"
    );
    run_result
}

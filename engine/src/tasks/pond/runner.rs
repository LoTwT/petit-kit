//! Single-threaded synchronous inland pond fishing state machine (`PondPhase::{Patrol, Approach,
//! Aim, WaitBite, Reel}`).
//!
//! ## Hard Invariants Enforced Throughout
//! - **Walk-Only Patrol & Approach (User Decision Q6)**: Strictly pure `WASD` movement via
//!   [`walk_only_held_inputs`] — ZERO `LogicalKey::Sprint` (`LShift`) or right-mouse sprint.
//! - **3D Zero `MoveAbs`**: Never calls `click_left`, `drag_left`, `move_ref`, or `MouseLeftDown(pt)`.
//! - **Single Shared `Arc<FishingPreEmitGuard>`**: Built once, registered on `TaskContext`, attached
//!   to `FishingStopGuard::with_pre_emit_guard`, and passed to every `*_with_guard` entry point.
//! - **Pluggable PR-7b Seam**: [`PondAimStrategy`] cleanly isolates aiming/casting (PR-7a uses
//!   [`DirectFlickAimStrategy`] backed by PR-6's [`flick_cast`]; PR-7b can plug in predictive flick
//!   without rewriting the patrol/approach/reel runner).

use crate::game::{LogicalKey, RefPoint, REF_HEIGHT, REF_WIDTH};
use crate::platform::{Frame, HeldInputs, PlatformError};
use crate::runtime::{EmitBlockReason, RuntimeError, TaskContext, MAX_MOVE_REL_DX};
use crate::tasks::fishing::ai::{
    build_fish_hud_mask, build_player_sprite_mask, run_fish_det_with_known_lighting,
    run_fish_det_with_lighting_norm, run_inland_seg, FishDetOptions, FishDetection,
    InlandSegOptions, InlandSegResult, WaterLighting, PLAYER_TILE_CENTER_XY,
};
use crate::tasks::fishing::audio::{
    KnockAudioMonitor, KnockGate, DEFAULT_KNOCK_SILENCE_SECS,
};
use crate::tasks::fishing::auto_eat::{
    recover_stamina_via_auto_eat, try_proactive_eat_portable_food, AutoEatConfig, AutoEatTracker,
    ProactiveEatOutcome,
};
use crate::tasks::fishing::calibration::{
    AdaptiveFlickTracker, CalibrationStore, CalibrationStoreMode,
};
use crate::tasks::fishing::cast::{
    flick_cast, FlickCancelReason, FlickCastConfig, FlickCastOutcome, OnnxReticleClassifier,
    ReticleClassifier,
};
use crate::tasks::fishing::guard::{
    recoverable_stamina_code, resolve_stamina_emit_block, FishingCoreOutcome, FishingPreEmitGuard,
    FishingStopGuard, FishingStopPolicy, FishingStopTrigger, TargetFishQuality,
};
use crate::tasks::fishing::reel::{
    dismiss_catch_dialogue_with_guard, run_reel_loop, wait_for_bite_with_hint_and_audio,
    BiteOutcome, DialogueDismissOutcome, InlandBobberEscapeMonitor, ReelConfig, ReelOutcome,
    WaitBiteConfig,
};
use crate::tasks::fishing::rod::{
    ensure_fishing_rod_equipped_with_guard, is_idle_hud, is_settled_idle_hud, pitch_to_top_down,
    reset_active_rod_with_guard, retract_cast_and_wait_with_guard, PitchConfig, RodEquipConfig,
    DEFAULT_FISHING_FRAME_TIMEOUT_MS,
};
use crate::tasks::fishing::vision::{
    DialogueDetector, FishingVision, FishingVisionBundle, StaminaVision,
};
use crate::tasks::pond::patrol::{
    invert_walk_keys, measure_ground_shift_px, walk_keys_unit_vector, walk_only_held_inputs,
    ActivePatrolMode, PatrolCommand, PatrolControllerConfig, PatrolPlan, PondPatrolController,
    DEFAULT_STALL_SHIFT_PX,
};
use crate::tasks::pond::predictive::{
    CastEscapeContext, InlandPredictiveEscapeMonitor, PredictiveFlickAimStrategy,
};
use crate::tasks::pond::tracker::HalfGrayScene;
use crate::tasks::pond::target::{
    choose_shore_approach_keys, effective_shore_distance_px, filter_castable_pond_fishes_for_aim,
    is_ready_to_cast_pond_for_aim, SkipZoneReason, SkipZoneTracker, SHORE_ALREADY_AT_EDGE_PX,
};
use crate::tasks::pond::{PondAimMode, PondFishingConfig, PondPhase};
use crate::vision::cv::{BgrImage, FrameView};
use crate::vision::onnx_pool::{LoadedModel, PondModelPool};
use crate::vision::VisionError;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Maximum Euclidean shift (1280×720 px) used to re-match a tracked target fish across steps.
const FISH_CONFIRM_MATCH_PX: f64 = 110.0;

/// Maximum horizontal relative mouse chunk per camera rotation step.
const YAW_CHUNK_DX: i32 = 260;

/// Maximum age of a cached frame allowed to authorize a new press intent (`< DEFAULT_INTENT_TTL`).
const FRESH_ACTION_FRAME_MAX_AGE: Duration = Duration::from_millis(80);

/// Default cumulative visual displacement cap during shore approach (1280×720 px).
pub const DEFAULT_MAX_APPROACH_DISPLACEMENT_PX: f64 = 220.0;

/// Default maximum lateral distance from patrol white line permitted during shore approach (px).
pub const DEFAULT_MAX_APPROACH_LINE_DIST_PX: f64 = 290.0;

/// Default low-frequency periodic lightweight top-down pitch interval in casts (`15..=20` range).
pub const DEFAULT_PERIODIC_PITCH_EVERY_CASTS: u32 = 16;

/// Default startup scan limit before failing with `SafetyStop("pond_startup_route_missing")`.
pub const DEFAULT_STARTUP_ROUTE_CONFIRM_MAX_TICKS: usize = 6;

/// Default consecutive unmeasured low-texture approach pulses before boundedly stopping approach.
pub const DEFAULT_MAX_APPROACH_UNMEASURED_STREAK: usize = 3;

/// Default consecutive idle frames showing tool wheel visible without equipped/active rod before
/// triggering automatic `Tab` rod re-equip (`>= 3` frames).
pub const DEFAULT_ROD_MISSING_CONFIRM_FRAMES: usize = 3;

/// Default consecutive rod re-equip failures before converging to `SafetyStop("rod_equip_failed")`.
pub const DEFAULT_MAX_CONSECUTIVE_ROD_EQUIP_FAILURES: usize = 2;

/// Default non-dialogue HUD occlusion convergence timeout (9 s, within 8–10 s guardrail).
pub const DEFAULT_HUD_OCCLUSION_TIMEOUT_MS: u64 = 9_000;

/// Default poll interval while observing a potentially transient non-dialogue HUD occlusion.
pub const DEFAULT_HUD_OCCLUSION_POLL_MS: u64 = 150;

/// Inland pond fish detection thresholds aligned with MaaPetit `inland_fishing_vision.py:56-57`.
pub(crate) const POND_FISH_CONF_THRESHOLD: f32 = 0.35;
pub(crate) const POND_GOLD_CONF_THRESHOLD: f32 = 0.36;

/// Default maximum consecutive catches chained at the same shoreline spot before returning to
/// patrol route (aligned with MaaPetit `MAX_CHAINED_SCHOOL_CATCHES = 8`).
pub const DEFAULT_MAX_CHAINED_SCHOOL_CATCHES: usize = 8;
/// Minimum distance (720p px) from a just-cancelled fish for an adjacent-fish single retry at the
/// same spot before returning to patrol route.
const ADJACENT_FISH_RETRY_MIN_DIST_PX: f64 = 90.0;

/// Scale shore-approach walk pulse dynamically within `150..=360 ms` proportional to shoreline
/// distance when using production defaults (`base_ms >= 150`); preserves smaller test overrides.
fn dynamic_pond_approach_pulse_ms(base_ms: u64, shore_dist_px: Option<f64>) -> u64 {
    if base_ms < 150 {
        return base_ms;
    }
    let Some(dist) = shore_dist_px else {
        return base_ms;
    };
    let span = (280.0 - SHORE_ALREADY_AT_EDGE_PX).max(1.0);
    let t = ((dist - SHORE_ALREADY_AT_EDGE_PX) / span).clamp(0.0, 1.0);
    (150.0 + t * (360.0 - 150.0)).round() as u64
}

/// Build combined HUD + player-sprite exclusion mask (`1280×720`) so shadows beneath the player's
/// boots/body are never mis-detected as inland pond fish shadows.
pub(crate) fn build_pond_fish_hud_mask(bgr_720: &BgrImage) -> Vec<u8> {
    let mut hud = build_fish_hud_mask(bgr_720);
    let player = build_player_sprite_mask(bgr_720.width(), bgr_720.height());
    for (h_px, &p_px) in hud.iter_mut().zip(player.iter()) {
        if p_px > 0 {
            *h_px = 255;
        }
    }
    hud
}

// ===========================================================================
// 1. Pluggable AI Backend & PR-7b Aim Strategy Traits
// ===========================================================================

/// Injectable AI inference backend for inland pond fishing.
///
/// Production code wraps [`PondModelPool`] via [`OnnxPondAiBackend`]; offline state-machine
/// tests inject deterministic mocks with zero `.onnx` files.
pub trait PondAiBackend {
    fn segment_inland(&mut self, bgr_720: &BgrImage) -> Result<InlandSegResult, VisionError>;

    /// Fast water-only segmentation for Aim frames (skips CV white-line top-hat & distance
    /// transform). Default forwards to [`Self::segment_inland`] for mock backends.
    fn segment_inland_water_only(
        &mut self,
        bgr_720: &BgrImage,
    ) -> Result<InlandSegResult, VisionError> {
        self.segment_inland(bgr_720)
    }

    fn detect_fish(
        &mut self,
        bgr_720: &BgrImage,
        opts: &FishDetOptions<'_>,
    ) -> Result<Vec<FishDetection>, VisionError>;

    /// Single-pass fish detection using a pre-classified [`WaterLighting`] snapshot (avoids
    /// dual-pass sunset/night inference on latency-sensitive Aim frames). Default forwards to
    /// [`Self::detect_fish`] for mock backends.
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

/// Production [`PondAiBackend`] backed by [`PondModelPool`] (`inland_seg` + `fish_det` + `reticle_cls`).
pub struct OnnxPondAiBackend<'a> {
    inland_seg: &'a mut LoadedModel,
    fish_det: &'a mut LoadedModel,
    reticle: OnnxReticleClassifier<'a>,
    inland_opts: InlandSegOptions,
}

impl<'a> OnnxPondAiBackend<'a> {
    pub fn new(pool: &'a mut PondModelPool) -> Self {
        Self {
            inland_seg: &mut pool.inland_seg,
            fish_det: &mut pool.fish_det,
            reticle: OnnxReticleClassifier::new(&mut pool.reticle_cls),
            inland_opts: InlandSegOptions::default(),
        }
    }
}

impl PondAiBackend for OnnxPondAiBackend<'_> {
    fn segment_inland(&mut self, bgr_720: &BgrImage) -> Result<InlandSegResult, VisionError> {
        run_inland_seg(self.inland_seg, bgr_720, self.inland_opts)
    }

    fn segment_inland_water_only(
        &mut self,
        bgr_720: &BgrImage,
    ) -> Result<InlandSegResult, VisionError> {
        let mut opts = self.inland_opts;
        opts.refine_white_line_cv = false;
        run_inland_seg(self.inland_seg, bgr_720, opts)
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

/// Pluggable aiming & casting strategy seam for Stage 2 pond fishing.
///
/// - **PR-7b default**: [`PredictiveFlickAimStrategy`], tracking patrol fish velocity, session
///   response latency/gain curve, 16:9 dual-bank perspective reach, and 40 px quick release.
/// - **PR-7a fallback**: [`DirectFlickAimStrategy`], delegating directly to PR-6's [`flick_cast`].
pub trait PondAimStrategy {
    /// Whether this strategy uses PR-7b 16:9 dual-bank perspective reach gating during target
    /// selection and shore approach. Defaults to `false` (`DirectFlickAimStrategy`).
    fn uses_predictive_reach(&self) -> bool {
        false
    }

    /// Feed a patrol or shore-approach frame with raw fish detections so predictive strategies
    /// can maintain background-compensated fish velocity tracks prior to aiming.
    fn observe_patrol_frame(
        &mut self,
        _bgr_720: &BgrImage,
        _fishes: &[FishDetection],
        _now: Instant,
        _settled: bool,
    ) {
    }

    /// Clear transient patrol tracks (e.g. after catch settlement or unexpected dialogue) while
    /// retaining session-level response calibration.
    fn reset_patrol_tracking(&mut self) {}

    #[allow(clippy::too_many_arguments)]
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
    ) -> Result<FlickCastOutcome, RuntimeError>;

    /// Full PR-7b aiming entry point with access to [`PondAiBackend`] (enabling live fish
    /// re-detection and Patrol -> Aim velocity handoff) and `target_quality`.
    ///
    /// Default implementation delegates to [`Self::aim_and_cast`].
    #[allow(clippy::too_many_arguments)]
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
        _target_quality: TargetFishQuality,
        _pre_aim_frame: &BgrImage,
    ) -> Result<FlickCastOutcome, RuntimeError> {
        self.aim_and_cast(
            ctx,
            vision,
            stamina,
            guard,
            backend.reticle_classifier(),
            tracker,
            target,
            seg,
            cast_cfg,
        )
    }

    /// Optional post-cast handoff metadata synced to `WaitBite` bobber/ripple escape monitoring.
    fn last_cast_escape_context(&self) -> Option<CastEscapeContext> {
        None
    }

    /// Optional release-frame water segmentation synced to `WaitBite` escape monitoring (RRR1).
    fn last_cast_release_seg(&self) -> Option<&InlandSegResult> {
        None
    }

    /// Optional half-resolution release scene used to detect `WaitBite` viewpoint shifts (RRR1).
    fn last_cast_release_scene(&self) -> Option<&HalfGrayScene> {
        None
    }

    /// Latest tracked/predicted target coordinates from the most recent Aim attempt (used to
    /// place `SkipZone` at post-aim coordinates rather than stale patrol coordinates).
    fn last_aim_target_xy(&self) -> Option<(f64, f64)> {
        None
    }
}

/// PR-7a default aiming strategy delegating directly to PR-6's [`flick_cast`].
#[derive(Debug, Default, Clone, Copy)]
pub struct DirectFlickAimStrategy;

impl PondAimStrategy for DirectFlickAimStrategy {
    fn aim_and_cast(
        &mut self,
        ctx: &TaskContext,
        vision: &FishingVision,
        stamina: &StaminaVision,
        guard: &mut FishingStopGuard,
        classifier: &mut dyn ReticleClassifier,
        tracker: &mut AdaptiveFlickTracker,
        target: &FishDetection,
        _seg: &InlandSegResult,
        cast_cfg: &FlickCastConfig,
    ) -> Result<FlickCastOutcome, RuntimeError> {
        let mut cfg = *cast_cfg;
        cfg.target = RefPoint::new(
            target.cx.round().clamp(0.0, f64::from(REF_WIDTH - 1)) as u32,
            target.cy.round().clamp(0.0, f64::from(REF_HEIGHT - 1)) as u32,
        );
        flick_cast(ctx, vision, stamina, guard, classifier, tracker, &cfg)
    }
}

// ===========================================================================
// 2. Runtime Tuning & Outcome Summary
// ===========================================================================

/// Detailed timing and threshold configuration for the pond state machine.
#[derive(Debug, Clone)]
pub struct PondRuntimeConfig {
    pub rod: RodEquipConfig,
    pub pitch: PitchConfig,
    /// Lightweight 2-step top-down pitch config used at recovery points and periodic self-healing.
    pub light_pitch: PitchConfig,
    /// Trigger lightweight top-down pitch every N casts as low-frequency backstop (`0` = disabled).
    pub periodic_pitch_every_casts: u32,
    pub cast: FlickCastConfig,
    pub wait_bite: WaitBiteConfig,
    pub reel: ReelConfig,
    pub auto_eat: AutoEatConfig,
    pub patrol: PatrolControllerConfig,
    /// Maximum startup patrol scan ticks without confirming an initial route before converging to
    /// `SafetyStop("pond_startup_route_missing")` (`0` = disabled).
    pub startup_route_confirm_max_ticks: usize,
    /// Maximum walk-only approach pulses toward the shoreline before aborting or casting.
    pub max_approach_pulses: usize,
    /// Duration of each shore-approach walk pulse (ms).
    pub approach_pulse_ms: u64,
    /// Settle delay after releasing approach/return walk keys before capturing next frame (ms).
    pub move_settle_ms: u64,
    /// Stationary confirmation wait (ms) after stopping patrol walk when a fish is first spotted
    /// (captures a settled confirmation frame and feeds `settled = true` to `PondPatrolTracker`;
    /// `0` = disabled).
    pub post_stop_confirm_ms: u64,
    /// Minimum visual ground displacement (1280×720 px) below which an approach pulse counts as stalled.
    pub airwall_stall_px: f64,
    /// Consecutive stalled approach pulses required to declare an air wall / blocked bank.
    pub airwall_confirm_streak: usize,
    /// Maximum consecutive unmeasured (`None`) low-texture approach pulses before boundedly
    /// terminating approach (`0` = disabled).
    pub max_approach_unmeasured_streak: usize,
    /// Consecutive idle frames showing tool wheel visible without equipped/active rod required
    /// before triggering automatic `Tab` rod re-equip (default `3`).
    pub rod_missing_confirm_frames: usize,
    /// Consecutive failed rod re-equip cycles before converging to `SafetyStop("rod_equip_failed")`.
    pub max_consecutive_rod_equip_failures: usize,
    /// Bounded duration (ms) of persistent non-dialogue idle HUD loss before converging to
    /// `SafetyStop("hud_occluded")` with a UID-masked diagnostic (zero `Esc`, zero `MoveAbs`).
    pub hud_occlusion_timeout_ms: u64,
    /// Poll interval (ms) while waiting to confirm persistent HUD occlusion.
    pub hud_occlusion_poll_ms: u64,
    /// Cumulative confirmed visual displacement cap during shore approach (1280×720 px).
    pub max_approach_displacement_px: f64,
    /// Maximum distance from patrol white line allowed during shore approach (1280×720 px).
    pub max_approach_line_dist_px: f64,
    /// Distance-to-line threshold (px) below which returning to patrol route terminates early.
    pub return_done_line_dist_px: f64,
    /// Inland bobber escape monitor grace window after cast (ms).
    pub bobber_escape_grace_ms: u64,
    /// Consecutive missing-bobber frames after grace required to retract early.
    pub bobber_escape_missing_frames: usize,
    /// Per-frame wait timeout during patrol/approach (ms).
    pub frame_timeout_ms: u64,
    /// Optional safety cap on patrol loop iterations (`None` = unbounded, gated by `FishingStopGuard`).
    pub max_patrol_ticks: Option<usize>,
    /// Whether `run_pond_fishing` saves UID-masked diagnostics on safety stops.
    pub save_safety_diagnostics: bool,
    /// Maximum consecutive catches chained at the same shoreline spot without returning to patrol
    /// route (`0` = disable school chaining; default `8`).
    pub max_chained_school_catches: usize,
}

impl PondRuntimeConfig {
    pub fn from_pond_config(cfg: &PondFishingConfig) -> Self {
        Self {
            rod: RodEquipConfig::default(),
            pitch: PitchConfig {
                steps: 7,
                dy_step: 200,
                step_delay_ms: 30,
                settle_ms: 100,
            },
            light_pitch: PitchConfig::light(),
            periodic_pitch_every_casts: DEFAULT_PERIODIC_PITCH_EVERY_CASTS,
            cast: FlickCastConfig {
                // Aligned with MaaPetit `aim_and_cast.py`: pond LMB-hold ring often finishes
                // fading in after 250 ms (`initial_hold_s = 0.36 s`) and uses 7 missing polls
                // across the 3-step progressive upward reveal (`35 + 50 + 70 = 155 px`).
                initial_appear_wait_ms: 360,
                missing_cancel_streak: 7,
                ..FlickCastConfig::default()
            },
            wait_bite: WaitBiteConfig::default(),
            reel: ReelConfig::default(),
            auto_eat: AutoEatConfig::default(),
            patrol: PatrolControllerConfig {
                patrol_mode: cfg.patrol_mode,
                route_mode: cfg.route_mode,
                ..PatrolControllerConfig::default()
            },
            startup_route_confirm_max_ticks: DEFAULT_STARTUP_ROUTE_CONFIRM_MAX_TICKS,
            max_approach_pulses: 5,
            approach_pulse_ms: 200,
            move_settle_ms: 60,
            post_stop_confirm_ms: 100,
            airwall_stall_px: DEFAULT_STALL_SHIFT_PX,
            airwall_confirm_streak: 2,
            max_approach_unmeasured_streak: DEFAULT_MAX_APPROACH_UNMEASURED_STREAK,
            rod_missing_confirm_frames: DEFAULT_ROD_MISSING_CONFIRM_FRAMES,
            max_consecutive_rod_equip_failures: DEFAULT_MAX_CONSECUTIVE_ROD_EQUIP_FAILURES,
            hud_occlusion_timeout_ms: DEFAULT_HUD_OCCLUSION_TIMEOUT_MS,
            hud_occlusion_poll_ms: DEFAULT_HUD_OCCLUSION_POLL_MS,
            max_approach_displacement_px: DEFAULT_MAX_APPROACH_DISPLACEMENT_PX,
            max_approach_line_dist_px: DEFAULT_MAX_APPROACH_LINE_DIST_PX,
            return_done_line_dist_px: 55.0,
            bobber_escape_grace_ms: 2_600,
            bobber_escape_missing_frames: 4,
            frame_timeout_ms: DEFAULT_FISHING_FRAME_TIMEOUT_MS,
            max_patrol_ticks: None,
            save_safety_diagnostics: true,
            max_chained_school_catches: DEFAULT_MAX_CHAINED_SCHOOL_CATCHES,
        }
    }
}

/// Summary metrics returned by [`run_pond_fishing_with_backend`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PondRunSummary {
    pub core: FishingCoreOutcome,
    pub active_patrol_mode: ActivePatrolMode,
    pub patrol_ticks: u32,
    pub approach_attempts: u32,
    pub airwall_aborts: u32,
    pub return_steps: u32,
    pub skip_zones_recorded: u32,
    pub turnarounds: u32,
    pub phases_visited: Vec<PondPhase>,
}

// ===========================================================================
// 3. Internal Helpers (Guaranteed Pure-Release, Chunked Yaw, Approach/Return)
// ===========================================================================

/// One executed approach pulse, distinguishing visually confirmed motion from unmeasurable steps.
#[derive(Debug, Clone)]
struct ApproachPulseRecord {
    keys: Vec<LogicalKey>,
    pulse_ms: u64,
    confirmed_motion: bool,
}

/// Records actual executed approach walk pulses so return-to-route reverses only real movement.
#[derive(Debug, Default)]
struct ApproachTrace {
    moved_pulses: Vec<ApproachPulseRecord>,
    cum_displacement_px: f64,
    unmeasured_pulses: usize,
    hit_airwall: bool,
    /// Snapshot of the patrol plan immediately before shore approach began (used by RRR2 to verify
    /// whether unconfirmed low-texture pulses actually displaced the character away from the route).
    pre_approach_plan: Option<PatrolPlan>,
}

fn set_phase(
    ctx: &TaskContext,
    phase: PondPhase,
    visited: &mut Vec<PondPhase>,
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

/// Capture a causal post-action frame strictly AFTER `min_captured_at` (action completion + settle
/// window), preventing buffered pre-action frames from satisfying visual confirmation or motion
/// shift measurement (RR4).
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

/// Ensure `cur_frame` is fresh enough (`<= FRESH_ACTION_FRAME_MAX_AGE`) to authorize a press
/// intent without triggering `IntentRejected("intent expired")` after long recovery waits.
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

fn cancel_patrol_cooldown_ms(reason: FlickCancelReason) -> u64 {
    match reason {
        FlickCancelReason::OutOfRangeRed | FlickCancelReason::OnTargetMiss => 2_200,
        FlickCancelReason::Timeout | FlickCancelReason::StepLimitReached => 1_800,
        FlickCancelReason::ReticleLost => 1_400,
    }
}

fn save_pond_safety_diagnostic(
    ctx: &TaskContext,
    enabled: bool,
    code: &str,
    frame: &Arc<Frame>,
    diag_seq: &mut u64,
) {
    save_pond_diagnostic_with_meta(
        ctx,
        enabled,
        code,
        frame,
        diag_seq,
        serde_json::json!({
            "mode": "pond",
            "code": code,
            "frame_seq": frame.seq,
        }),
    );
}

fn save_pond_diagnostic_with_meta(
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

/// Perform lightweight top-down camera pitch self-healing (strictly `move_rel`, zero `MoveAbs`):
/// 1. Pure-releases all held keys/mouse BEFORE pitching.
/// 2. Refreshes `cur_frame` and emits `pitch_to_top_down(..., &runtime_cfg.light_pitch)`.
/// 3. Captures a strictly causal post-settle frame via [`capture_fresh_settled_after`].
/// 4. Resets `prev_patrol_720`, `last_step_walked`, and `aim_strategy.reset_patrol_tracking()` so
///    pitch image shift can NEVER pollute `SkipZone` translations or `PondPatrolTracker` fish velocity.
#[allow(clippy::too_many_arguments)]
fn execute_light_pitch_self_heal(
    ctx: &TaskContext,
    runtime_cfg: &PondRuntimeConfig,
    frame_timeout: Duration,
    cur_frame: &mut Arc<Frame>,
    prev_patrol_720: &mut Option<BgrImage>,
    last_step_walked: &mut bool,
    aim_strategy: &mut dyn PondAimStrategy,
) -> Result<(), RuntimeError> {
    if runtime_cfg.light_pitch.steps == 0 {
        *prev_patrol_720 = None;
        *last_step_walked = false;
        aim_strategy.reset_patrol_tracking();
        *cur_frame = capture_next_or_fresh(ctx, cur_frame.seq, frame_timeout)?;
        return Ok(());
    }
    release_all_held_best_effort(ctx, cur_frame);
    ensure_fresh_frame(ctx, cur_frame, frame_timeout)?;
    pitch_to_top_down(ctx, cur_frame, &runtime_cfg.light_pitch)?;
    let pitch_done_at = ctx.now();
    *cur_frame = capture_fresh_settled_after(ctx, pitch_done_at, frame_timeout)?;
    *prev_patrol_720 = None;
    *last_step_walked = false;
    aim_strategy.reset_patrol_tracking();
    Ok(())
}

/// If a rod reset/retract press was blocked specifically by a newly appeared catch dialogue
/// (`fishing_dialogue_*`), defer to [`require_idle_rod_recovery`] as `Ok(false)` so it can
/// self-heal via `dismiss_catch_dialogue_with_guard` instead of aborting with raw `EmitBlocked`.
fn defer_dialogue_emit_block(res: Result<bool, RuntimeError>) -> Result<bool, RuntimeError> {
    match res {
        Ok(recovered) => Ok(recovered),
        Err(RuntimeError::EmitBlocked(EmitBlockReason::Other(ref msg)))
            if msg.contains("fishing_dialogue") =>
        {
            Ok(false)
        }
        Err(err) => Err(err),
    }
}

/// Fail closed when rod reset/retraction cannot confirm an idle equipped rod (R2), AFTER first
/// checking for two recoverable/convergent conditions (ZERO `Esc`, ZERO `MoveAbs`):
/// 1. A delayed catch dialogue just popped up -> self-heal via [`dismiss_catch_dialogue_with_guard`]
///    and verify idle HUD (or retry rod reset once if rod remained active).
/// 2. Persistent non-dialogue HUD occlusion (`!is_idle_hud && !is_fishing_rod_active`) lasting
///    `runtime_cfg.hud_occlusion_timeout_ms` -> pure-release inputs, save UID-masked diagnostic
///    PNG, and converge to `RuntimeError::SafetyStop { code: "hud_occluded", .. }`.
#[allow(clippy::too_many_arguments)]
fn require_idle_rod_recovery(
    recovered: bool,
    context: &str,
    ctx: &TaskContext,
    vision: &FishingVision,
    dialogue: &DialogueDetector,
    stamina: &StaminaVision,
    guard: &mut FishingStopGuard,
    pre_emit_guard: &FishingPreEmitGuard,
    runtime_cfg: &PondRuntimeConfig,
    frame_timeout: Duration,
    cur_frame: &mut Arc<Frame>,
    diag_seq: &mut u64,
) -> Result<(), RuntimeError> {
    if recovered {
        return Ok(());
    }

    if let Some(latest) = ctx.latest_frame() {
        *cur_frame = latest;
    }

    // Helper: attempt delayed catch dialogue dismissal and verify idle rod return.
    let try_dismiss_delayed_dialogue =
        |ctx: &TaskContext,
         guard: &mut FishingStopGuard,
         cur_frame: &mut Arc<Frame>|
         -> Result<bool, RuntimeError> {
            release_all_held_best_effort(ctx, cur_frame);
            let dismiss = dismiss_catch_dialogue_with_guard(
                ctx,
                vision,
                dialogue,
                Some(guard),
                Some(pre_emit_guard),
                Some(Arc::clone(cur_frame)),
                &runtime_cfg.reel.dialogue,
            )?;
            if let Some(latest) = ctx.latest_frame() {
                *cur_frame = latest;
            }
            if let DialogueDismissOutcome::Dismissed { steps } = dismiss {
                if steps > 0 {
                    guard.note_dialogue_dismissed();
                }
                *cur_frame = capture_next_or_fresh(ctx, cur_frame.seq, frame_timeout)?;
                let after_view = FrameView::new(cur_frame)
                    .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;
                if is_settled_idle_hud(vision, &after_view) {
                    return Ok(true);
                }
                if vision.is_fishing_rod_active(&after_view) {
                    let retry_ok = defer_dialogue_emit_block(reset_active_rod_with_guard(
                        ctx,
                        vision,
                        Some(guard),
                        Some(pre_emit_guard),
                        &runtime_cfg.rod,
                    ))?;
                    if let Some(latest) = ctx.latest_frame() {
                        *cur_frame = latest;
                    }
                    if retry_ok {
                        return Ok(true);
                    }
                }
            }
            Ok(false)
        };

    let check_view =
        FrameView::new(cur_frame).map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;
    guard.check_stamina(ctx, stamina, cur_frame, &check_view)?;

    // 1. Delayed catch dialogue self-healing.
    if dialogue.detect_dialogue(&check_view).is_some()
        && try_dismiss_delayed_dialogue(ctx, guard, cur_frame)?
    {
        tracing::info!(
            context,
            "idle rod recovery self-healed by dismissing delayed catch dialogue"
        );
        return Ok(());
    }

    // 2. Non-dialogue HUD occlusion check (`!is_idle_hud && !is_fishing_rod_active`).
    let cur_view =
        FrameView::new(cur_frame).map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;
    if is_settled_idle_hud(vision, &cur_view) {
        return Ok(());
    }
    if !is_idle_hud(vision, &cur_view) && !vision.is_fishing_rod_active(&cur_view) {
        release_all_held_best_effort(ctx, cur_frame);
        let occluded_since = ctx.now();
        let occlusion_limit = Duration::from_millis(runtime_cfg.hud_occlusion_timeout_ms.max(1));
        let poll_interval = Duration::from_millis(runtime_cfg.hud_occlusion_poll_ms.max(20));

        loop {
            if ctx.is_stopped() {
                return Err(RuntimeError::Stopped(ctx.stop_reason()));
            }
            let elapsed = ctx.now().saturating_duration_since(occluded_since);
            if elapsed >= occlusion_limit {
                release_all_held_best_effort(ctx, cur_frame);
                let occ_kind = FrameView::new(cur_frame)
                    .ok()
                    .map(|v| vision.classify_hud_occlusion(&v))
                    .unwrap_or(crate::tasks::fishing::vision::HudOcclusionKind::Unknown);
                let occ_code = occ_kind.safety_stop_code();
                save_pond_diagnostic_with_meta(
                    ctx,
                    runtime_cfg.save_safety_diagnostics,
                    occ_code,
                    cur_frame,
                    diag_seq,
                    serde_json::json!({
                        "mode": "pond",
                        "code": occ_code,
                        "occlusion_kind": format!("{occ_kind:?}"),
                        "context": context,
                        "elapsed_ms": elapsed.as_millis() as u64,
                        "frame_seq": cur_frame.seq,
                    }),
                );
                tracing::warn!(
                    context,
                    code = occ_code,
                    occlusion_kind = ?occ_kind,
                    elapsed_ms = elapsed.as_millis() as u64,
                    frame_seq = cur_frame.seq,
                    "persistent non-dialogue HUD occlusion during rod recovery; stopping safely"
                );
                return Err(RuntimeError::SafetyStop {
                    code: occ_code.into(),
                    message: format!(
                        "idle HUD remained occluded ({occ_code}, non-dialogue) for {} ms after {context}; stopping safely without blind Esc",
                        elapsed.as_millis()
                    ),
                });
            }

            let remain = occlusion_limit.saturating_sub(elapsed);
            let sleep_dur = poll_interval.min(remain);
            if !sleep_dur.is_zero() {
                ctx.sleep_interruptible(sleep_dur)?;
            }
            *cur_frame = capture_next_or_fresh(ctx, cur_frame.seq, frame_timeout)?;
            let poll_view = FrameView::new(cur_frame)
                .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;
            guard.check_stamina(ctx, stamina, cur_frame, &poll_view)?;

            if dialogue.detect_dialogue(&poll_view).is_some()
                && try_dismiss_delayed_dialogue(ctx, guard, cur_frame)?
            {
                tracing::info!(
                    context,
                    "idle rod recovery self-healed by dismissing delayed catch dialogue during occlusion watch"
                );
                return Ok(());
            }
            let post_view = FrameView::new(cur_frame)
                .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;
            if is_settled_idle_hud(vision, &post_view) {
                return Ok(());
            }
            if vision.is_fishing_rod_active(&post_view) {
                break;
            }
        }
    }

    release_all_held_best_effort(ctx, cur_frame);
    Err(RuntimeError::Other(format!(
        "failed to confirm idle fishing rod after {context}; aborting before further movement or casts"
    )))
}

/// Execute a bounded, interruptible incremental ~180° turnaround with visual reverse-route lock
/// confirmation (aligned with `line_contour.py::smooth_white_line_turnaround`, R4).
#[allow(clippy::too_many_arguments)]
fn execute_turnaround(
    ctx: &TaskContext,
    stamina: &StaminaVision,
    guard: &FishingStopGuard,
    pre_emit_guard: &FishingPreEmitGuard,
    backend: &mut dyn PondAiBackend,
    patrol: &mut PondPatrolController,
    turn_sign: i32,
    step_dx: i32,
    min_total_dx: i32,
    max_total_dx: i32,
    settle_ms: u64,
    frame_timeout: Duration,
    cur_frame: &mut Arc<Frame>,
) -> Result<(Option<FishingStopTrigger>, bool), RuntimeError> {
    release_all_held_best_effort(ctx, cur_frame);
    ensure_fresh_frame(ctx, cur_frame, frame_timeout)?;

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
            return Ok((Some(trigger), false));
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

        // RR4: Strictly require a causal frame captured AFTER the last rotation step + settle
        // window so an older buffered frame from an earlier rotation can never prematurely lock.
        let next = capture_fresh_settled_after(ctx, min_captured_at, frame_timeout)?;
        *cur_frame = next;
        let view = FrameView::new(cur_frame)
            .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;
        guard.check_stamina(ctx, stamina, cur_frame, &view)?;
        let seg = backend
            .segment_inland(view.frame_720())
            .map_err(|e| RuntimeError::Internal(format!("inland_seg failed: {e}")))?;
        let candidate_plan = patrol.plan_frame_for_turnaround_check(&seg);
        if patrol.is_turnaround_locked(&candidate_plan) {
            patrol.observe_turnaround_yaw(total_dx);
            patrol.commit_turnaround(true);
            return Ok((None, true));
        }
    }

    tracing::warn!(
        total_dx,
        max_dx,
        "turnaround exhausted yaw budget without visually locking reverse route"
    );
    patrol.commit_turnaround(false);
    Ok((None, false))
}

/// Emit chunked horizontal relative camera rotation (`ZERO MoveAbs`).
fn emit_chunked_yaw(
    ctx: &TaskContext,
    source_frame: &Frame,
    mut total_dx: i32,
    settle_ms: u64,
) -> Result<(), RuntimeError> {
    let chunk_limit = YAW_CHUNK_DX.min(MAX_MOVE_REL_DX);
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
    if settle_ms > 0 {
        ctx.sleep_interruptible(Duration::from_millis(settle_ms))?;
    }
    Ok(())
}

/// Execute one pure walk-only `WASD` pulse (`ZERO LShift`, `ZERO MoveAbs`) with guaranteed
/// pure release on `Ok`, `Err`, or early stop. Returns the settled timestamp
/// (`release_done_at + settle`) suitable for causal [`capture_fresh_settled_after`] calls.
#[allow(clippy::too_many_arguments)]
fn execute_walk_pulse(
    ctx: &TaskContext,
    guard: &FishingStopGuard,
    pre_emit_guard: &FishingPreEmitGuard,
    source_frame: &Arc<Frame>,
    keys: &[LogicalKey],
    pulse_ms: u64,
    settle_ms: u64,
) -> Result<Instant, RuntimeError> {
    let desired = walk_only_held_inputs(keys);
    if desired.is_empty() || pulse_ms == 0 {
        return Ok(ctx.now());
    }
    if let Err(err) = ctx.set_held_inputs(&desired, source_frame) {
        release_all_held_best_effort(ctx, source_frame);
        return Err(resolve_stamina_emit_block(
            ctx,
            Some(guard),
            Some(pre_emit_guard),
            source_frame,
            err,
        ));
    }

    let sleep_res = ctx.sleep_interruptible(Duration::from_millis(pulse_ms));
    let release_frame = ctx
        .latest_frame()
        .unwrap_or_else(|| Arc::clone(source_frame));
    let release_res = ctx.set_held_inputs(&HeldInputs::empty(), &release_frame);

    if let Err(err) = sleep_res {
        return Err(err);
    }
    if let Err(err) = release_res {
        release_all_held_best_effort(ctx, &release_frame);
        return Err(err);
    }
    let release_done_at = ctx.now();
    let settle = Duration::from_millis(settle_ms);
    let settled_at = release_done_at + settle;
    if !settle.is_zero() {
        ctx.sleep_interruptible(settle)?;
    }
    Ok(settled_at)
}

fn detect_pond_fishes(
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
        conf_fish: POND_FISH_CONF_THRESHOLD,
        conf_gold: POND_GOLD_CONF_THRESHOLD,
        hud_mask: Some(&hud),
        water_mask: water_opt,
        max_water_dist_px: water_opt.map(|_| 28.0),
        ..FishDetOptions::default()
    };
    backend
        .detect_fish(bgr_720, &opts)
        .map_err(|e| RuntimeError::Internal(format!("fish_det failed: {e}")))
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

/// Returns `true` when raw (unmasked) `white_line_mask` has white-line pixels directly inside the
/// canonical avatar sprite mask (`build_player_sprite_mask`), proving sprite occlusion of the line.
fn has_white_line_in_player_sprite_box(seg: &InlandSegResult) -> bool {
    let expected = (seg.width as usize).saturating_mul(seg.height as usize);
    if seg.white_line_mask.len() != expected || expected == 0 {
        return false;
    }
    let sprite = build_player_sprite_mask(seg.width, seg.height);
    let mut hits = 0usize;
    for (&wl, &sp) in seg.white_line_mask.iter().zip(sprite.iter()) {
        if wl > 0 && sp > 0 {
            hits += 1;
            if hits >= 16 {
                return true;
            }
        }
    }
    false
}

/// Returns `true` when `plan` confirms the character is back on a real attached patrol strip.
///
/// RRR1: Narrows avatar-sprite occlusion compensation strictly to centered longitudinal white
/// lines genuinely occluded by `build_player_sprite_mask` (`[607..679, 306..459]`):
/// - laterally inside the avatar occlusion band (`|signed_lateral_px| <= min(max_dist_px, 40)`),
/// - nearest visible seed immediately above the sprite cutout (`dist_to_line_px <= 136`),
/// - heading longitudinally forward (`|bearing_deg| <= 28°`) and extending forward past the
///   sprite top (`target_xy.1 <= 265 px`), rejecting distant horizontal cross-lines,
/// - backed by occlusion continuity (either `rear_px >= 16` behind the avatar's feet or raw
///   white-line pixels inside `build_player_sprite_mask`).
fn is_plan_on_patrol_route(plan: &PatrolPlan, seg: &InlandSegResult, max_dist_px: f64) -> bool {
    if !plan.has_attached_route() {
        return false;
    }
    if plan.dist_to_line_px <= max_dist_px {
        return true;
    }
    if plan.mode != ActivePatrolMode::WhiteLine {
        return false;
    }
    let sprite_half_x = max_dist_px.min(40.0);
    let aligned_longitudinal = plan.signed_lateral_px.abs() <= sprite_half_x
        && plan.dist_to_line_px <= 136.0
        && plan.bearing_deg.abs() <= 28.0
        && plan.target_xy.1 <= 265.0;
    if !aligned_longitudinal {
        return false;
    }
    plan.rear_px >= 16 || has_white_line_in_player_sprite_box(seg)
}

/// RRR2: Decide whether an unconfirmed low-texture approach pulse (`confirmed_motion == false`)
/// should be reversed during `return_to_patrol_route`.
///
/// Requires ALL of:
/// 1. Current segmentation shows a real attached route and the character is currently off-route.
/// 2. `rev_keys` actually points TOWARD the attached route (shortening the offset, never walking
///    further away from a route on the opposite side).
/// 3. If a valid attached route existed right before approach (`pre_plan`), visual segmentation
///    confirms that approach actually increased offset away from the route along the approach
///    direction (preventing drift when an already off-route character was blocked and never moved).
fn should_reverse_unconfirmed_pulse(
    rev_keys: &[LogicalKey],
    cur_plan: &PatrolPlan,
    cur_seg: &InlandSegResult,
    pre_plan: Option<&PatrolPlan>,
    return_done_line_dist_px: f64,
) -> bool {
    if !cur_plan.has_attached_route()
        || is_plan_on_patrol_route(cur_plan, cur_seg, return_done_line_dist_px)
    {
        return false;
    }
    let (rx, ry) = walk_keys_unit_vector(rev_keys);
    let moves_toward_route = if rx.abs() > 0.1 {
        rx * cur_plan.signed_lateral_px > 0.0
            && cur_plan.signed_lateral_px.abs() > return_done_line_dist_px * 0.5
    } else if ry.abs() > 0.1 {
        let player_y = f64::from(PLAYER_TILE_CENTER_XY.1);
        ry * (cur_plan.target_xy.1 - player_y) > 0.0
    } else {
        false
    };
    if !moves_toward_route {
        return false;
    }

    const MIN_PROVEN_OFFSET_GROWTH_PX: f64 = 12.0;
    if let Some(pre) = pre_plan.filter(|p| p.has_attached_route()) {
        if rx.abs() > 0.1 {
            let lat_shift_along_rev = (cur_plan.signed_lateral_px - pre.signed_lateral_px) * rx;
            if lat_shift_along_rev < MIN_PROVEN_OFFSET_GROWTH_PX {
                return false;
            }
        } else if cur_plan.dist_to_line_px - pre.dist_to_line_px < MIN_PROVEN_OFFSET_GROWTH_PX {
            return false;
        }
    }
    true
}

/// Walk back along the reverse of recorded shore-approach pulses until returning to the white-line
/// or water-edge patrol strip (pure walk-only `WASD`, ZERO `LShift`, ZERO `MoveAbs`).
///
/// - Measures visual ground displacement on causal post-settle frames (`capture_fresh_settled_after`,
///   RR4) and shifts active [`SkipZoneTracker`] regions accordingly (R1).
/// - Uses `pulse.confirmed_motion`, route-direction alignment, and pre/post approach offset growth
///   before executing unconfirmed low-texture pulses so an unmoved blocked character never walks
///   away from the patrol line (RR2 + RRR2).
/// - Refreshes stale frames before authorizing reverse keys (R7).
/// - Only terminates early when a real attached route ribbon (`is_plan_on_patrol_route`) is
///   confirmed rather than synthetic side-arm/locked-side recovery turns or distant horizontal
///   cross-lines (R9 + RR3 + RRR1).
#[allow(clippy::too_many_arguments)]
fn return_to_patrol_route(
    ctx: &TaskContext,
    stamina: &StaminaVision,
    guard: &FishingStopGuard,
    pre_emit_guard: &FishingPreEmitGuard,
    backend: &mut dyn PondAiBackend,
    patrol: &mut PondPatrolController,
    skip_zones: &mut SkipZoneTracker,
    runtime_cfg: &PondRuntimeConfig,
    trace: &mut ApproachTrace,
    cur_frame: &mut Arc<Frame>,
    return_steps_counter: &mut u32,
) -> Result<(), RuntimeError> {
    if trace.moved_pulses.is_empty() {
        *trace = ApproachTrace::default();
        return Ok(());
    }
    let frame_timeout = Duration::from_millis(runtime_cfg.frame_timeout_ms.max(50));
    let mut latest_route: Option<(PatrolPlan, InlandSegResult)> = None;

    while let Some(pulse) = trace.moved_pulses.last().cloned() {
        if ctx.is_stopped() {
            release_all_held_best_effort(ctx, cur_frame);
            return Err(RuntimeError::Stopped(ctx.stop_reason()));
        }
        pre_emit_guard.check_latched_stamina(ctx, guard)?;
        ensure_fresh_frame(ctx, cur_frame, frame_timeout)?;

        let rev_keys = invert_walk_keys(&pulse.keys);
        if rev_keys.is_empty() {
            trace.moved_pulses.pop();
            continue;
        }

        // RR2 + RRR2: For pulses whose displacement was unmeasurable (`confirmed_motion == false`),
        // only execute reverse movement when current visual segmentation proves we stand off an
        // attached route, `rev_keys` moves TOWARD that route, and (if pre-approach route existed)
        // the offset actually grew in the approach direction.
        if !pulse.confirmed_motion {
            if latest_route.is_none() {
                let cur_view = FrameView::new(cur_frame)
                    .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;
                let cur_seg = backend
                    .segment_inland(cur_view.frame_720())
                    .map_err(|e| RuntimeError::Internal(format!("inland_seg failed: {e}")))?;
                let cur_plan = patrol.plan_frame(&cur_seg);
                latest_route = Some((cur_plan, cur_seg));
            }
            let (cur_plan, cur_seg) = latest_route.as_ref().expect("populated above");
            if !should_reverse_unconfirmed_pulse(
                &rev_keys,
                cur_plan,
                cur_seg,
                trace.pre_approach_plan.as_ref(),
                runtime_cfg.return_done_line_dist_px,
            ) {
                trace.moved_pulses.pop();
                continue;
            }
        }

        let prev_720: BgrImage = (**FrameView::new(cur_frame)
            .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?
            .frame_720())
        .clone();

        let settled_at = execute_walk_pulse(
            ctx,
            guard,
            pre_emit_guard,
            cur_frame,
            &rev_keys,
            pulse.pulse_ms,
            runtime_cfg.move_settle_ms,
        )?;
        *return_steps_counter = return_steps_counter.saturating_add(1);

        // RR4: Require a causal frame captured strictly AFTER the return walk pulse + settle window.
        let next = capture_fresh_settled_after(ctx, settled_at, frame_timeout)?;
        *cur_frame = next;
        let view = FrameView::new(cur_frame)
            .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;

        if let Some((dx, dy)) = measure_ground_shift_px(&prev_720, view.frame_720()) {
            skip_zones.shift(dx, dy);
        }
        // Pop this pulse strictly AFTER physical execution & SkipZone translation, and BEFORE
        // `check_stamina` so an auto-eat interruption never double-reverses a completed step
        // while preserving all remaining unreversed pulses.
        trace.moved_pulses.pop();

        guard.check_stamina(ctx, stamina, cur_frame, &view)?;

        let seg = backend
            .segment_inland(view.frame_720())
            .map_err(|e| RuntimeError::Internal(format!("inland_seg failed: {e}")))?;
        let plan = patrol.plan_frame(&seg);
        let done = is_plan_on_patrol_route(&plan, &seg, runtime_cfg.return_done_line_dist_px);
        latest_route = Some((plan, seg));
        if done {
            trace.moved_pulses.clear();
            break;
        }
    }
    if trace.moved_pulses.is_empty() {
        *trace = ApproachTrace::default();
    }
    release_all_held_best_effort(ctx, cur_frame);
    Ok(())
}

// ===========================================================================
// 4. Main Synchronous Pond Fishing Entry Points
// ===========================================================================

/// Production entry point wired into `Engine::default_task_runner` for
/// `(TaskConfig::PondFishing, TaskModels::Pond)`.
///
/// Calibration persistence follows `ctx.asset_paths().calibration_path`:
/// - `Some(path)` -> `CalibrationStoreMode::ReadWrite(path)` (atomic persistence beside `petit-kit.json`)
/// - `None` -> `CalibrationStoreMode::MemoryOnly` (zero disk writes in offline/replay runs)
pub fn run_pond_fishing(
    cfg: &PondFishingConfig,
    ctx: &TaskContext,
    pool: &mut PondModelPool,
) -> Result<(), RuntimeError> {
    let store = match ctx.asset_paths().calibration_path.clone() {
        Some(path) => CalibrationStore::new(CalibrationStoreMode::ReadWrite(path)),
        None => CalibrationStore::memory_only(),
    };
    let mut backend = OnnxPondAiBackend::new(pool);
    let runtime_cfg = PondRuntimeConfig::from_pond_config(cfg);
    let summary = match cfg.aim_mode {
        PondAimMode::PredictiveFlick => {
            let mut strategy = PredictiveFlickAimStrategy::default();
            run_pond_fishing_with_backend(
                cfg,
                ctx,
                &mut backend,
                &mut strategy,
                store,
                &runtime_cfg,
            )?
        }
        PondAimMode::DirectFlick => {
            let mut strategy = DirectFlickAimStrategy;
            run_pond_fishing_with_backend(
                cfg,
                ctx,
                &mut backend,
                &mut strategy,
                store,
                &runtime_cfg,
            )?
        }
    };
    tracing::info!(
        catches = summary.core.stats.catches,
        casts = summary.core.stats.casts,
        cancelled = summary.core.stats.cancelled,
        escaped = summary.core.stats.escaped,
        auto_eats = summary.core.stats.auto_eats,
        patrol_ticks = summary.patrol_ticks,
        mode = ?summary.active_patrol_mode,
        aim_mode = ?cfg.aim_mode,
        stop_trigger = ?summary.core.stop_trigger,
        "pond_fishing completed cleanly"
    );
    Ok(())
}

/// Full injectable inland pond fishing state machine (zero `.onnx` required in tests).
#[allow(clippy::too_many_arguments)]
pub fn run_pond_fishing_with_backend(
    cfg: &PondFishingConfig,
    ctx: &TaskContext,
    backend: &mut dyn PondAiBackend,
    aim_strategy: &mut dyn PondAimStrategy,
    calibration_store: CalibrationStore,
    runtime_cfg: &PondRuntimeConfig,
) -> Result<PondRunSummary, RuntimeError> {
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
    //    `FishingStopGuard` so every fishing press path shares the exact same stamina/dialogue gate.
    let pre_emit_guard = FishingPreEmitGuard::new(
        Arc::clone(&dialogue_arc),
        Arc::clone(&stamina_arc),
        stop_policy.stamina_policy,
    );
    pre_emit_guard.register_on(ctx);
    let mut stop_guard = FishingStopGuard::new(stop_policy, ctx.now())
        .with_pre_emit_guard(Arc::clone(&pre_emit_guard));
    stop_guard.configure_live_tracking("pond", ctx.fishing_ledger().cloned());

    let frame_timeout = Duration::from_millis(runtime_cfg.frame_timeout_ms.max(50));
    let mut cur_frame = match ctx.latest_frame() {
        Some(f) => f,
        None => ctx.wait_frame_after_seq(0, frame_timeout)?,
    };

    // Always pure-release any held inputs on EVERY exit path (normal, SafetyStop, stop, or error).
    struct PondExitGuard<'a> {
        ctx: &'a TaskContext,
        fallback: Arc<Frame>,
    }
    impl Drop for PondExitGuard<'_> {
        fn drop(&mut self) {
            release_all_held_best_effort(self.ctx, &self.fallback);
        }
    }
    let _exit_guard = PondExitGuard {
        ctx,
        fallback: Arc::clone(&cur_frame),
    };

    let run_result: Result<PondRunSummary, RuntimeError> = (|| {
    let mut phases_visited = Vec::<PondPhase>::new();
    set_phase(ctx, PondPhase::Patrol, &mut phases_visited, &mut stop_guard);

    let mut auto_eat_tracker = AutoEatTracker::new();

    // 2. Startup equipment check (equip/reset rod) + top-down camera pitch (ZERO MoveAbs).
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
        return Ok(PondRunSummary {
            core: stop_guard.outcome(Some(trigger)),
            active_patrol_mode: ActivePatrolMode::WhiteLine,
            patrol_ticks: 0,
            approach_attempts: 0,
            airwall_aborts: 0,
            return_steps: 0,
            skip_zones_recorded: 0,
            turnarounds: 0,
            phases_visited,
        });
    }

    loop {
        match ensure_fishing_rod_equipped_with_guard(
            ctx,
            &fishing_vision,
            Some(&stop_guard),
            Some(&pre_emit_guard),
            &runtime_cfg.rod,
        ) {
            Ok(_) => break,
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
    if let Some(latest) = ctx.latest_frame() { cur_frame = latest; }
    if runtime_cfg.pitch.steps > 0 {
        release_all_held_best_effort(ctx, &cur_frame);
        ensure_fresh_frame(ctx, &mut cur_frame, frame_timeout)?;
        pitch_to_top_down(ctx, &cur_frame, &runtime_cfg.pitch)?;
        let startup_pitch_done_at = ctx.now();
        cur_frame = capture_fresh_settled_after(ctx, startup_pitch_done_at, frame_timeout)?;
    } else {
        cur_frame = capture_next_or_fresh(ctx, cur_frame.seq, frame_timeout)?;
    }

    let mut tracker = AdaptiveFlickTracker::new(calibration_store);
    let mut patrol = PondPatrolController::new(runtime_cfg.patrol);
    let mut skip_zones = SkipZoneTracker::new();
    let predictive_reach = aim_strategy.uses_predictive_reach();

    let mut patrol_ticks = 0u32;
    let mut approach_attempts = 0u32;
    let mut airwall_aborts = 0u32;
    let mut return_steps = 0u32;
    let mut skip_zones_recorded = 0u32;
    let mut prev_patrol_720: Option<BgrImage> = None;
    let mut last_step_walked = false;
    let mut initial_route_confirmed = false;
    let mut startup_missing_route_ticks = 0usize;
    let mut rod_missing_streak = 0usize;
    let mut consecutive_rod_equip_failures = 0usize;
    let mut hud_missing_since: Option<Instant> = None;
    let mut casts_since_last_pitch = 0u32;
    let mut diag_seq = 0u64;
    let mut skip_fish_until: Option<Instant> = None;
    let mut consecutive_cancels = 0u32;
    let mut cancel_diag_saved = 0u32;
    let mut pending_return_trace = ApproachTrace::default();
    let mut proactive_low_stamina_streak = 0usize;
    let mut proactive_eat_cooldown_until: Option<Instant> = None;
    let mut proactive_eats_since_catch = 0usize;
    const MAX_PROACTIVE_EATS_PER_CATCH: usize = 2;

    // Best-effort Windows WASAPI loopback audio gate (only started when explicitly enabled and
    // backed by a live Win32 window; shares `ctx.clock()` domain, transparently falls back to
    // pure vision when unsupported/unavailable/muted, and stops non-blockingly on Drop).
    let knock_monitor = if cfg.knock_sound_gate {
        Some(KnockAudioMonitor::start_best_effort(
            ctx.target_hwnd(),
            Arc::clone(ctx.clock()),
            DEFAULT_KNOCK_SILENCE_SECS,
        ))
    } else {
        None
    };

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

        set_phase(ctx, PondPhase::Patrol, &mut phases_visited, &mut stop_guard);
        let view = FrameView::new(&cur_frame)
            .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;
        stop_guard.check_stamina(ctx, &stamina_arc, &cur_frame, &view)?;

        // If an unexpected dialogue appeared during patrol, release keys, dismiss cleanly, and
        // immediately self-heal camera pitch with causal settled capture + tracking reset.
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
            execute_light_pitch_self_heal(
                ctx,
                runtime_cfg,
                frame_timeout,
                &mut cur_frame,
                &mut prev_patrol_720,
                &mut last_step_walked,
                aim_strategy,
            )?;
            casts_since_last_pitch = 0;
            return Ok(None);
        }

        // Non-casting/non-reeling persistent non-dialogue HUD occlusion convergence (ZERO Esc / ZERO MoveAbs).
        if !is_idle_hud(&fishing_vision, &view) && !fishing_vision.is_fishing_rod_active(&view) {
            release_all_held_best_effort(ctx, &cur_frame);
            prev_patrol_720 = None;
            last_step_walked = false;
            aim_strategy.reset_patrol_tracking();
            rod_missing_streak = 0;

            let now = ctx.now();
            let since = *hud_missing_since.get_or_insert(now);
            let elapsed = now.saturating_duration_since(since);
            let occlusion_limit = Duration::from_millis(runtime_cfg.hud_occlusion_timeout_ms.max(1));
            if elapsed >= occlusion_limit {
                let occ_kind = fishing_vision.classify_hud_occlusion(&view);
                let occ_code = occ_kind.safety_stop_code();
                save_pond_diagnostic_with_meta(
                    ctx,
                    runtime_cfg.save_safety_diagnostics,
                    occ_code,
                    &cur_frame,
                    &mut diag_seq,
                    serde_json::json!({
                        "mode": "pond",
                        "code": occ_code,
                        "occlusion_kind": format!("{occ_kind:?}"),
                        "elapsed_ms": elapsed.as_millis() as u64,
                        "patrol_ticks": patrol_ticks,
                        "frame_seq": cur_frame.seq,
                    }),
                );
                tracing::warn!(
                    code = occ_code,
                    occlusion_kind = ?occ_kind,
                    elapsed_ms = elapsed.as_millis() as u64,
                    patrol_ticks,
                    frame_seq = cur_frame.seq,
                    "persistent non-dialogue HUD occlusion during patrol; stopping safely"
                );
                return Err(RuntimeError::SafetyStop {
                    code: occ_code.into(),
                    message: format!(
                        "idle HUD lost ({occ_code}) for {} ms during patrol; stopping safely without blind Esc",
                        elapsed.as_millis()
                    ),
                });
            }
            let remain = occlusion_limit.saturating_sub(elapsed);
            let poll_dur = Duration::from_millis(runtime_cfg.hud_occlusion_poll_ms.max(20)).min(remain);
            if !poll_dur.is_zero() {
                ctx.sleep_interruptible(poll_dur)?;
            }
            cur_frame = capture_next_or_fresh(ctx, cur_frame.seq, frame_timeout)?;
            return Ok(None);
        }
        hud_missing_since = None;

        // Periodic idle rod re-check: require `is_tool_visible && !is_fishing_rod_equipped &&
        // !is_fishing_rod_active` for `>= rod_missing_confirm_frames` (default 3) consecutive
        // unoccluded frames before invoking `ensure_fishing_rod_equipped_with_guard`; consecutive
        // equip failures converge to `SafetyStop("rod_equip_failed")` rather than looping `Tab`.
        let rod_missing = fishing_vision.is_tool_visible(&view)
            && !fishing_vision.is_fishing_rod_equipped(&view)
            && !fishing_vision.is_fishing_rod_active(&view);
        if rod_missing {
            rod_missing_streak = rod_missing_streak.saturating_add(1);
            if rod_missing_streak >= runtime_cfg.rod_missing_confirm_frames.max(1) {
                release_all_held_best_effort(ctx, &cur_frame);
                prev_patrol_720 = None;
                last_step_walked = false;
                aim_strategy.reset_patrol_tracking();
                rod_missing_streak = 0;

                match ensure_fishing_rod_equipped_with_guard(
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
                            "periodic idle rod re-equip failed"
                        );
                        if consecutive_rod_equip_failures
                            >= runtime_cfg.max_consecutive_rod_equip_failures.max(1)
                        {
                            release_all_held_best_effort(ctx, &cur_frame);
                            save_pond_safety_diagnostic(
                                ctx,
                                runtime_cfg.save_safety_diagnostics,
                                "rod_equip_failed",
                                &cur_frame,
                                &mut diag_seq,
                            );
                            return Err(RuntimeError::SafetyStop {
                                code: "rod_equip_failed".into(),
                                message: format!(
                                    "failed to re-equip fishing rod after {consecutive_rod_equip_failures} consecutive cycle(s): {err}"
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

        // R4: If an earlier `auto_eat` recovery interrupted Approach / Aim / WaitBite / Reel or
        // return-to-route while displaced off the patrol strip, finish reversing the remaining
        // approach pulses BEFORE resuming regular patrol / fish scanning.
        if !pending_return_trace.moved_pulses.is_empty() {
            set_phase(ctx, PondPhase::Patrol, &mut phases_visited, &mut stop_guard);
            ensure_fresh_frame(ctx, &mut cur_frame, frame_timeout)?;
            return_to_patrol_route(
                ctx,
                &stamina_arc,
                &stop_guard,
                &pre_emit_guard,
                backend,
                &mut patrol,
                &mut skip_zones,
                runtime_cfg,
                &mut pending_return_trace,
                &mut cur_frame,
                &mut return_steps,
            )?;
            patrol.reset_transient_streaks();
            aim_strategy.reset_patrol_tracking();
            prev_patrol_720 = None;
            last_step_walked = false;
            cur_frame = capture_next_or_fresh(ctx, cur_frame.seq, frame_timeout)?;
            return Ok(None);
        }

        // Update visual stall tracker & shift skip zones using pure-Rust phase correlation.
        let cur_720 = view.frame_720();
        let had_recent_walk = last_step_walked;
        if last_step_walked {
            if let Some(ref prev_img) = prev_patrol_720 {
                let shift = measure_ground_shift_px(prev_img, cur_720);
                patrol.observe_walk_motion(shift);
                if let Some((dx, dy)) = shift {
                    skip_zones.shift(dx, dy);
                }
            }
        }
        last_step_walked = false;

        // Zero-OCR proactive low-stamina `[Z]` eating (digits 1..=5, 2-frame debounced, runs AFTER
        // walk motion & skip-zone shift settlement). Pre-press misses skip silently without writing
        // diagnostics or touching passive `AutoEatTracker` budget; post-press popups fail closed.
        if cfg.auto_eat
            && proactive_eats_since_catch < MAX_PROACTIVE_EATS_PER_CATCH
            && is_settled_idle_hud(&fishing_vision, &view)
            && proactive_eat_cooldown_until.is_none_or(|until| ctx.now() >= until)
        {
            if let Some(low_digit) = stamina_arc.detect_low_stamina_digit(&view) {
                proactive_low_stamina_streak = proactive_low_stamina_streak.saturating_add(1);
                if proactive_low_stamina_streak >= 2
                    && !stamina_arc.is_food_ui_blocked(&view)
                    && stamina_arc.has_quick_food_available(&view)
                {
                    proactive_low_stamina_streak = 0;
                    match try_proactive_eat_portable_food(
                        ctx,
                        &fishing_vision,
                        &dialogue_arc,
                        &stamina_arc,
                        &mut stop_guard,
                        &pre_emit_guard,
                        &runtime_cfg.auto_eat,
                        &cur_frame,
                        low_digit,
                    )? {
                        ProactiveEatOutcome::Eaten { frame } => {
                            cur_frame = frame;
                            proactive_eats_since_catch = proactive_eats_since_catch.saturating_add(1);
                            proactive_eat_cooldown_until =
                                Some(ctx.now() + Duration::from_secs(12));
                            execute_light_pitch_self_heal(
                                ctx,
                                runtime_cfg,
                                frame_timeout,
                                &mut cur_frame,
                                &mut prev_patrol_720,
                                &mut last_step_walked,
                                aim_strategy,
                            )?;
                            casts_since_last_pitch = 0;
                            return Ok(None);
                        }
                        ProactiveEatOutcome::Skipped { reason } => {
                            tracing::debug!(
                                low_digit,
                                reason,
                                "proactive low-stamina eat skipped before pressing Z"
                            );
                            proactive_eat_cooldown_until =
                                Some(ctx.now() + Duration::from_secs(12));
                        }
                    }
                }
            } else {
                proactive_low_stamina_streak = 0;
            }
        } else {
            proactive_low_stamina_streak = 0;
        }

        let seg = backend
            .segment_inland(cur_720)
            .map_err(|e| RuntimeError::Internal(format!("inland_seg failed: {e}")))?;
        let plan = patrol.plan_frame(&seg);
        let now = ctx.now();
        skip_zones.prune_expired(now);

        // Startup route existence confirmation guardrail: converge cleanly to bounded SafetyStop
        // if no initial white-line or shoreline route is found after startup camera pitch.
        if !initial_route_confirmed {
            if plan.has_attached_route() || plan.at_dead_end {
                initial_route_confirmed = true;
                startup_missing_route_ticks = 0;
            } else if runtime_cfg.startup_route_confirm_max_ticks > 0 {
                startup_missing_route_ticks = startup_missing_route_ticks.saturating_add(1);
                if startup_missing_route_ticks >= runtime_cfg.startup_route_confirm_max_ticks {
                    release_all_held_best_effort(ctx, &cur_frame);
                    save_pond_safety_diagnostic(
                        ctx,
                        runtime_cfg.save_safety_diagnostics,
                        "pond_startup_route_missing",
                        &cur_frame,
                        &mut diag_seq,
                    );
                    tracing::warn!(
                        startup_missing_route_ticks,
                        "startup patrol route not found; stopping safely"
                    );
                    return Err(RuntimeError::SafetyStop {
                        code: "pond_startup_route_missing".into(),
                        message: format!(
                            "no initial pond patrol route (white line or water edge) confirmed after {startup_missing_route_ticks} startup scan(s); check starting position"
                        ),
                    });
                }
            }
        }

        // Scan for castable fish shadows (skipped during active post-cancel/post-escape forward
        // patrol cooldown so the character walks away from a failed spot instead of looping on it).
        let in_fish_cooldown = skip_fish_until.is_some_and(|until| now < until);
        if !in_fish_cooldown {
            skip_fish_until = None;
        }
        let candidates = if in_fish_cooldown {
            Vec::new()
        } else {
            // R4: Feed `cur_frame.captured_at` (capture timestamp base) so inference latency jitter
            // never distorts velocity estimates.
            let raw_fishes = detect_pond_fishes(backend, cur_720, &seg)?;
            aim_strategy.observe_patrol_frame(cur_720, &raw_fishes, cur_frame.captured_at, false);
            filter_castable_pond_fishes_for_aim(
                &raw_fishes,
                cfg.target_quality,
                &skip_zones,
                now,
                if seg.water_px > 0 {
                    Some(seg.water_mask.as_slice())
                } else {
                    None
                },
                seg.width,
                seg.height,
                true,
                predictive_reach,
            )
        };

        if let Some(initial_target) = candidates.into_iter().next() {
            // Stop patrolling cleanly (pure-release all WASD keys) before approach/aim.
            release_all_held_best_effort(ctx, &cur_frame);
            prev_patrol_720 = None;

            let mut active_target = Some(initial_target);
            let mut active_seg = seg;

            // Post-stop stationary confirmation: when a fish is first spotted right after a
            // patrol walk step, wait `post_stop_confirm_ms` (100 ms) so walk inertia settles and
            // feed a stationary `settled = true` second frame into `PondPatrolTracker`.
            if had_recent_walk && runtime_cfg.post_stop_confirm_ms > 0 {
                let pre_confirm_720: BgrImage = (**cur_720).clone();
                let stop_at = ctx.now();
                let confirm_wait = Duration::from_millis(runtime_cfg.post_stop_confirm_ms);
                ctx.sleep_interruptible(confirm_wait)?;
                cur_frame = capture_fresh_settled_after(ctx, stop_at + confirm_wait, frame_timeout)?;
                let confirm_view = FrameView::new(&cur_frame)
                    .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;
                stop_guard.check_stamina(ctx, &stamina_arc, &cur_frame, &confirm_view)?;
                if let Some((dx, dy)) =
                    measure_ground_shift_px(&pre_confirm_720, confirm_view.frame_720())
                {
                    skip_zones.shift(dx, dy);
                }
                let confirm_seg = backend
                    .segment_inland(confirm_view.frame_720())
                    .map_err(|e| RuntimeError::Internal(format!("inland_seg failed: {e}")))?;
                let confirm_raw =
                    detect_pond_fishes(backend, confirm_view.frame_720(), &confirm_seg)?;
                aim_strategy.observe_patrol_frame(
                    confirm_view.frame_720(),
                    &confirm_raw,
                    cur_frame.captured_at,
                    true,
                );
                let confirm_castable = filter_castable_pond_fishes_for_aim(
                    &confirm_raw,
                    cfg.target_quality,
                    &skip_zones,
                    ctx.now(),
                    if confirm_seg.water_px > 0 {
                        Some(confirm_seg.water_mask.as_slice())
                    } else {
                        None
                    },
                    confirm_seg.width,
                    confirm_seg.height,
                    true,
                    predictive_reach,
                );
                active_seg = confirm_seg;
                active_target = active_target
                    .as_ref()
                    .and_then(|t0| match_nearby_fish(&confirm_castable, t0, FISH_CONFIRM_MATCH_PX))
                    .or_else(|| confirm_castable.into_iter().next());
                if active_target.is_none() {
                    // R5: Advance `cur_frame` to a fresh frame before returning so the next
                    // patrol tick never re-runs inference or emits `Walk` on an aged frame.
                    cur_frame = capture_next_or_fresh(ctx, cur_frame.seq, frame_timeout)?;
                    return Ok(None);
                }
            }

            if let Some(ref tgt) = active_target {
                tracing::info!(
                    fish_x = tgt.cx.round() as i32,
                    fish_y = tgt.cy.round() as i32,
                    is_gold = tgt.is_gold,
                    conf = format!("{:.2}", tgt.confidence),
                    patrol_ticks,
                    "pond target_locked"
                );
            }
            pending_return_trace = ApproachTrace {
                pre_approach_plan: Some(plan.clone()),
                ..ApproachTrace::default()
            };
            let trace = &mut pending_return_trace;
            let mut approach_preview_deg = plan.preview_bearing_deg;

            // Check if shore approach is needed (far from water edge or outside immediate ready band).
            if let Some(ref tgt) = active_target {
                let water_opt = if active_seg.water_px > 0 {
                    Some(active_seg.water_mask.as_slice())
                } else {
                    None
                };
                let init_keys =
                    choose_shore_approach_keys(tgt, water_opt, active_seg.width, active_seg.height);
                let shore_dist = effective_shore_distance_px(
                    (tgt.cx, tgt.cy),
                    &init_keys,
                    water_opt,
                    active_seg.width,
                    active_seg.height,
                );
                let at_shore_init = shore_dist.is_some_and(|d| d <= SHORE_ALREADY_AT_EDGE_PX);
                let ready_now = is_ready_to_cast_pond_for_aim(
                    tgt,
                    water_opt,
                    active_seg.width,
                    active_seg.height,
                    false,
                    at_shore_init,
                    plan.preview_bearing_deg,
                    true,
                    predictive_reach,
                    false,
                );
                let needs_approach = runtime_cfg.max_approach_pulses > 0
                    && (!ready_now || shore_dist.is_some_and(|d| d > SHORE_ALREADY_AT_EDGE_PX));

                if needs_approach {
                    set_phase(ctx, PondPhase::Approach, &mut phases_visited, &mut stop_guard);
                    approach_attempts = approach_attempts.saturating_add(1);
                    let mut airwall_streak = 0usize;
                    let mut unmeasured_streak = 0usize;
                    let mut lost_line_streak = 0usize;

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
                        let w_opt = if active_seg.water_px > 0 {
                            Some(active_seg.water_mask.as_slice())
                        } else {
                            None
                        };
                        let step_keys = choose_shore_approach_keys(
                            cur_tgt,
                            w_opt,
                            active_seg.width,
                            active_seg.height,
                        );
                        let dist_before = effective_shore_distance_px(
                            (cur_tgt.cx, cur_tgt.cy),
                            &step_keys,
                            w_opt,
                            active_seg.width,
                            active_seg.height,
                        );
                        if dist_before.is_some_and(|d| d <= SHORE_ALREADY_AT_EDGE_PX)
                            && is_ready_to_cast_pond_for_aim(
                                cur_tgt,
                                w_opt,
                                active_seg.width,
                                active_seg.height,
                                false,
                                true,
                                0.0,
                                true,
                                predictive_reach,
                                false,
                            )
                        {
                            break;
                        }

                        ensure_fresh_frame(ctx, &mut cur_frame, frame_timeout)?;
                        let prev_img: BgrImage = (**FrameView::new(&cur_frame)
                            .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?
                            .frame_720())
                        .clone();

                        let pulse_ms = dynamic_pond_approach_pulse_ms(
                            runtime_cfg.approach_pulse_ms,
                            dist_before,
                        );
                        let settled_at = execute_walk_pulse(
                            ctx,
                            &stop_guard,
                            &pre_emit_guard,
                            &cur_frame,
                            &step_keys,
                            pulse_ms,
                            runtime_cfg.move_settle_ms,
                        )?;

                        cur_frame = capture_fresh_settled_after(ctx, settled_at, frame_timeout)?;
                        let next_view = FrameView::new(&cur_frame)
                            .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;

                        // R6 + RR2: Check BOTH total displacement AND projection onto expected motion
                        // direction (ground moves opposite to walk keys `(-vx, -vy)`), and
                        // distinguish unmeasurable (`None`) from confirmed motion vs stall.
                        // Record the executed approach pulse BEFORE `check_stamina` so an auto-eat
                        // interruption right after stepping off-route never loses this step.
                        let (vx, vy) = walk_keys_unit_vector(&step_keys);
                        let shift = measure_ground_shift_px(&prev_img, next_view.frame_720());
                        match shift {
                            Some((dx, dy)) => {
                                unmeasured_streak = 0;
                                let total_shift = dx.hypot(dy);
                                let expected_proj = dx * (-vx) + dy * (-vy);
                                if total_shift >= 1.0 {
                                    skip_zones.shift(dx, dy);
                                }
                                let stalled = total_shift < runtime_cfg.airwall_stall_px
                                    || expected_proj < runtime_cfg.airwall_stall_px * 0.5;
                                if stalled {
                                    airwall_streak += 1;
                                    if airwall_streak >= runtime_cfg.airwall_confirm_streak.max(1) {
                                        trace.hit_airwall = true;
                                        airwall_aborts = airwall_aborts.saturating_add(1);
                                        tracing::info!(
                                            airwall_streak,
                                            total_shift,
                                            expected_proj,
                                            "shore approach stopped on air wall / blocked directional motion"
                                        );
                                    }
                                } else {
                                    airwall_streak = 0;
                                    trace.cum_displacement_px += expected_proj;
                                    trace.moved_pulses.push(ApproachPulseRecord {
                                        keys: step_keys,
                                        pulse_ms,
                                        confirmed_motion: true,
                                    });
                                }
                            }
                            None => {
                                // Night / low-texture frames (`None`) MUST NOT unconditionally
                                // clear `airwall_streak` (otherwise alternating Stall / None at
                                // night can never confirm an air wall). Keep existing
                                // `airwall_streak` intact and bound consecutive unmeasured steps.
                                unmeasured_streak = unmeasured_streak.saturating_add(1);
                                trace.unmeasured_pulses = trace.unmeasured_pulses.saturating_add(1);
                                trace.moved_pulses.push(ApproachPulseRecord {
                                    keys: step_keys,
                                    pulse_ms,
                                    confirmed_motion: false,
                                });
                            }
                        }

                        stop_guard.check_stamina(ctx, &stamina_arc, &cur_frame, &next_view)?;

                        // R6: Always refresh segmentation and target fish on the final frame BEFORE
                        // breaking on air wall so a vanished fish can never be cast at from a stale frame.
                        active_seg = backend
                            .segment_inland(next_view.frame_720())
                            .map_err(|e| {
                                RuntimeError::Internal(format!("inland_seg failed: {e}"))
                            })?;
                        let updated_raw =
                            detect_pond_fishes(backend, next_view.frame_720(), &active_seg)?;
                        // R4: Unified capture timestamp base across Patrol, Approach, and Aim.
                        aim_strategy.observe_patrol_frame(
                            next_view.frame_720(),
                            &updated_raw,
                            cur_frame.captured_at,
                            false,
                        );
                        let updated_castable = filter_castable_pond_fishes_for_aim(
                            &updated_raw,
                            cfg.target_quality,
                            &skip_zones,
                            ctx.now(),
                            if active_seg.water_px > 0 {
                                Some(active_seg.water_mask.as_slice())
                            } else {
                                None
                            },
                            active_seg.width,
                            active_seg.height,
                            true,
                            predictive_reach,
                        );
                        active_target = match_nearby_fish(
                            &updated_castable,
                            cur_tgt,
                            FISH_CONFIRM_MATCH_PX,
                        )
                        .or_else(|| updated_castable.into_iter().next());

                        if trace.hit_airwall
                            || active_target.is_none()
                            || (runtime_cfg.max_approach_unmeasured_streak > 0
                                && unmeasured_streak >= runtime_cfg.max_approach_unmeasured_streak)
                        {
                            break;
                        }

                        // R5: Respect patrol-line distance & lost-line aborts during approach.
                        let approach_plan = patrol.plan_frame(&active_seg);
                        approach_preview_deg = approach_plan.preview_bearing_deg;
                        if approach_plan.mode == ActivePatrolMode::WhiteLine {
                            if !approach_plan.has_attached_route() {
                                lost_line_streak += 1;
                                if lost_line_streak >= 2 {
                                    break;
                                }
                            } else {
                                lost_line_streak = 0;
                                if approach_plan.dist_to_line_px
                                    > runtime_cfg.max_approach_line_dist_px
                                {
                                    break;
                                }
                            }
                        }
                    }
                }
            }

            // R5: Always verify cast readiness on the final target after approach (never bypass
            // readiness when pulse/displacement/off-line budgets expire).
            let cast_target = active_target
                .as_ref()
                .filter(|tgt| {
                    let w_opt = if active_seg.water_px > 0 {
                        Some(active_seg.water_mask.as_slice())
                    } else {
                        None
                    };
                    let check_keys = choose_shore_approach_keys(
                        tgt,
                        w_opt,
                        active_seg.width,
                        active_seg.height,
                    );
                    let shore_dist_now = effective_shore_distance_px(
                        (tgt.cx, tgt.cy),
                        &check_keys,
                        w_opt,
                        active_seg.width,
                        active_seg.height,
                    );
                    let at_shore_now = trace.hit_airwall
                        || shore_dist_now.is_some_and(|d| d <= SHORE_ALREADY_AT_EDGE_PX);
                    is_ready_to_cast_pond_for_aim(
                        tgt,
                        w_opt,
                        active_seg.width,
                        active_seg.height,
                        false,
                        at_shore_now,
                        approach_preview_deg,
                        true,
                        predictive_reach,
                        false,
                    )
                })
                .cloned();

            let mut need_light_pitch_recovery = false;
            if !trace.moved_pulses.is_empty() || trace.hit_airwall {
                tracing::info!(
                    pulses = trace.moved_pulses.len(),
                    cum_disp_px = format!("{:.1}", trace.cum_displacement_px),
                    hit_airwall = trace.hit_airwall,
                    ready = cast_target.is_some(),
                    "pond approach_done"
                );
            }
            if let Some(mut spot_target) = cast_target {
                let mut chained_catches = 0usize;
                let mut spot_cancel_retries = 0usize;
                loop {
                    let target = spot_target;
                    let mut caught_this_attempt = false;
                    let mut cancelled_at_xy: Option<(f64, f64)> = None;

                    // Re-check stop limits & stamina right before casting.
                    pre_emit_guard.check_latched_stamina(ctx, &stop_guard)?;
                    if let Some(trigger) = stop_guard.check_limits(ctx.now()) {
                        return Ok(Some(Some(trigger)));
                    }
                    let pre_cast_view = FrameView::new(&cur_frame)
                        .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;
                    stop_guard.check_stamina(ctx, &stamina_arc, &cur_frame, &pre_cast_view)?;

                    // Phase: Aim & Cast (pluggable `PondAimStrategy`: PR-7b `PredictiveFlickAimStrategy`
                    // default or PR-7a `DirectFlickAimStrategy`)
                    set_phase(ctx, PondPhase::Aim, &mut phases_visited, &mut stop_guard);
                    stop_guard.set_active_cast_is_gold(target.is_gold);
                    let cast_outcome = aim_strategy.aim_and_cast_with_backend(
                        ctx,
                        &fishing_vision,
                        &stamina_arc,
                        &mut stop_guard,
                        backend,
                        &mut tracker,
                        &target,
                        &active_seg,
                        &runtime_cfg.cast,
                        cfg.target_quality,
                        pre_cast_view.frame_720(),
                    )?;
                    if let Some(latest) = ctx.latest_frame() { cur_frame = latest; }

                    match cast_outcome {
                        FlickCastOutcome::CastReleased { drop_xy, .. } => {
                            consecutive_cancels = 0;
                            casts_since_last_pitch = casts_since_last_pitch.saturating_add(1);
                            if let Some(ref km) = knock_monitor {
                                km.begin_cast(ctx.now());
                            }
                            let knock_gate_ref: Option<&dyn KnockGate> =
                                knock_monitor.as_ref().map(|m| m as &dyn KnockGate);
                            // Phase: WaitBite (PR-7b `InlandPredictiveEscapeMonitor` when escape context
                            // is synced, else PR-7a `InlandBobberEscapeMonitor`)
                            set_phase(ctx, PondPhase::WaitBite, &mut phases_visited, &mut stop_guard);
                            let bite_outcome = if let Some(escape_ctx) =
                                aim_strategy.last_cast_escape_context()
                            {
                                // RRR1: Seed WaitBite escape monitoring with the Aim release-frame
                                // water segmentation & reference scene (falling back to `active_seg`
                                // only if the strategy does not supply one).
                                let wait_bite_seg = aim_strategy
                                    .last_cast_release_seg()
                                    .unwrap_or(&active_seg);
                                let mut pred_escape_mon = InlandPredictiveEscapeMonitor::new(
                                    &fishing_vision,
                                    wait_bite_seg,
                                    escape_ctx,
                                    cfg.target_quality,
                                    runtime_cfg.bobber_escape_grace_ms,
                                    runtime_cfg.bobber_escape_missing_frames,
                                )
                                .with_reference_scene(aim_strategy.last_cast_release_scene().cloned());
                                wait_for_bite_with_hint_and_audio(
                                    ctx,
                                    &fishing_vision,
                                    &dialogue_arc,
                                    &stamina_arc,
                                    &mut stop_guard,
                                    &runtime_cfg.wait_bite,
                                    Some(drop_xy),
                                    knock_gate_ref,
                                    Some(|v: &FrameView<'_>, now, started| {
                                        pred_escape_mon.check_escaped(v, now, started, backend)
                                    }),
                                )?
                            } else {
                                let mut escape_mon = InlandBobberEscapeMonitor::new(
                                    &fishing_vision,
                                    &active_seg.water_mask,
                                    runtime_cfg.bobber_escape_grace_ms,
                                    runtime_cfg.bobber_escape_missing_frames,
                                );
                                wait_for_bite_with_hint_and_audio(
                                    ctx,
                                    &fishing_vision,
                                    &dialogue_arc,
                                    &stamina_arc,
                                    &mut stop_guard,
                                    &runtime_cfg.wait_bite,
                                    Some(drop_xy),
                                    knock_gate_ref,
                                    if active_seg.water_px > 0 {
                                        Some(|v: &FrameView<'_>, now, started| {
                                            escape_mon.check_escaped(v, now, started)
                                        })
                                    } else {
                                        None
                                    },
                                )?
                            };
                            if let Some(latest) = ctx.latest_frame() { cur_frame = latest; }

                        match bite_outcome {
                            BiteOutcome::Bitten { .. } => {
                                set_phase(ctx, PondPhase::Reel, &mut phases_visited, &mut stop_guard);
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
                                        auto_eat_tracker.note_fishing_progress();
                                        proactive_eats_since_catch = 0;
                                        if is_new_dialogue {
                                            need_light_pitch_recovery = true;
                                        }
                                        if let Some(trigger) = stop_guard.check_limits(ctx.now()) {
                                            return Ok(Some(Some(trigger)));
                                        }
                                    }
                                    ReelOutcome::LineSnapped { red_releases } => {
                                        tracing::warn!(
                                            red_releases,
                                            "pond reel returned to idle without catch toast/dialogue (line snapped); catch count and no-catch timer not updated"
                                        );
                                        need_light_pitch_recovery = true;
                                        let (sx, sy) = aim_strategy
                                            .last_aim_target_xy()
                                            .unwrap_or((target.cx, target.cy));
                                        skip_zones.record_target_failure(
                                            sx,
                                            sy,
                                            ctx.now(),
                                            SkipZoneReason::EscapedOrTimedOut,
                                        );
                                        skip_zones_recorded = skip_zones_recorded.saturating_add(1);
                                        let chk_view = FrameView::new(&cur_frame).map_err(|e| {
                                            RuntimeError::Other(format!("frame view: {e}"))
                                        })?;
                                        if fishing_vision.is_fishing_rod_active(&chk_view) {
                                            let recovered = defer_dialogue_emit_block(
                                                reset_active_rod_with_guard(
                                                    ctx,
                                                    &fishing_vision,
                                                    Some(&stop_guard),
                                                    Some(&pre_emit_guard),
                                                    &runtime_cfg.rod,
                                                ),
                                            )?;
                                            require_idle_rod_recovery(
                                                recovered,
                                                "line snap",
                                                ctx,
                                                &fishing_vision,
                                                &dialogue_arc,
                                                &stamina_arc,
                                                &mut stop_guard,
                                                &pre_emit_guard,
                                                runtime_cfg,
                                                frame_timeout,
                                                &mut cur_frame,
                                                &mut diag_seq,
                                            )?;
                                        }
                                        if let Some(trigger) = stop_guard.check_limits(ctx.now()) {
                                            return Ok(Some(Some(trigger)));
                                        }
                                        ensure_fresh_frame(ctx, &mut cur_frame, frame_timeout)?;
                                    }
                                    ReelOutcome::DialogueUnsettled { outcome, .. } => {
                                        tracing::warn!(
                                            ?outcome,
                                            "catch dialogue remained unsettled; catch count not incremented"
                                        );
                                        need_light_pitch_recovery = true;
                                        let recovered = defer_dialogue_emit_block(
                                            reset_active_rod_with_guard(
                                                ctx,
                                                &fishing_vision,
                                                Some(&stop_guard),
                                                Some(&pre_emit_guard),
                                                &runtime_cfg.rod,
                                            ),
                                        )?;
                                        require_idle_rod_recovery(
                                            recovered,
                                            "unsettled catch dialogue",
                                            ctx,
                                            &fishing_vision,
                                            &dialogue_arc,
                                            &stamina_arc,
                                            &mut stop_guard,
                                            &pre_emit_guard,
                                            runtime_cfg,
                                            frame_timeout,
                                            &mut cur_frame,
                                            &mut diag_seq,
                                        )?;
                                        ensure_fresh_frame(ctx, &mut cur_frame, frame_timeout)?;
                                    }
                                    ReelOutcome::TimedOut { .. } => {
                                        need_light_pitch_recovery = true;
                                        let (sx, sy) = aim_strategy
                                            .last_aim_target_xy()
                                            .unwrap_or((target.cx, target.cy));
                                        skip_zones.record_target_failure(
                                            sx,
                                            sy,
                                            ctx.now(),
                                            SkipZoneReason::EscapedOrTimedOut,
                                        );
                                        skip_zones_recorded = skip_zones_recorded.saturating_add(1);
                                        let recovered = defer_dialogue_emit_block(
                                            reset_active_rod_with_guard(
                                                ctx,
                                                &fishing_vision,
                                                Some(&stop_guard),
                                                Some(&pre_emit_guard),
                                                &runtime_cfg.rod,
                                            ),
                                        )?;
                                        require_idle_rod_recovery(
                                            recovered,
                                            "reel timeout",
                                            ctx,
                                            &fishing_vision,
                                            &dialogue_arc,
                                            &stamina_arc,
                                            &mut stop_guard,
                                            &pre_emit_guard,
                                            runtime_cfg,
                                            frame_timeout,
                                            &mut cur_frame,
                                            &mut diag_seq,
                                        )?;
                                        ensure_fresh_frame(ctx, &mut cur_frame, frame_timeout)?;
                                    }
                                    ReelOutcome::Stopped { reason, .. } => {
                                        return Err(RuntimeError::Stopped(reason));
                                    }
                                }
                            }
                            BiteOutcome::EarlyDialogue { frame, .. } => {
                                set_phase(ctx, PondPhase::Reel, &mut phases_visited, &mut stop_guard);
                                need_light_pitch_recovery = true;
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
                                        auto_eat_tracker.note_fishing_progress();
                                        proactive_eats_since_catch = 0;
                                        if let Some(trigger) = stop_guard.check_limits(ctx.now()) {
                                            return Ok(Some(Some(trigger)));
                                        }
                                    }
                                    other => {
                                        stop_guard.clear_active_cast_target();
                                        tracing::warn!(
                                            ?other,
                                            "early catch dialogue remained unsettled; catch count not incremented"
                                        );
                                        let chk_view = FrameView::new(&cur_frame).map_err(|e| {
                                            RuntimeError::Other(format!("frame view: {e}"))
                                        })?;
                                        if fishing_vision.is_fishing_rod_active(&chk_view) {
                                            let recovered = defer_dialogue_emit_block(
                                                reset_active_rod_with_guard(
                                                    ctx,
                                                    &fishing_vision,
                                                    Some(&stop_guard),
                                                    Some(&pre_emit_guard),
                                                    &runtime_cfg.rod,
                                                ),
                                            )?;
                                            require_idle_rod_recovery(
                                                recovered,
                                                "unsettled early dialogue",
                                                ctx,
                                                &fishing_vision,
                                                &dialogue_arc,
                                                &stamina_arc,
                                                &mut stop_guard,
                                                &pre_emit_guard,
                                                runtime_cfg,
                                                frame_timeout,
                                                &mut cur_frame,
                                                &mut diag_seq,
                                            )?;
                                        }
                                        ensure_fresh_frame(ctx, &mut cur_frame, frame_timeout)?;
                                    }
                                }
                            }
                            BiteOutcome::Escaped { retracted }
                            | BiteOutcome::TimedOut { retracted } => {
                                need_light_pitch_recovery = true;
                                let (sx, sy) = aim_strategy
                                    .last_aim_target_xy()
                                    .unwrap_or((target.cx, target.cy));
                                skip_zones.record_target_failure(
                                    sx,
                                    sy,
                                    ctx.now(),
                                    SkipZoneReason::EscapedOrTimedOut,
                                );
                                skip_zones_recorded = skip_zones_recorded.saturating_add(1);
                                skip_fish_until = Some(ctx.now() + Duration::from_millis(1_000));
                                if !retracted {
                                    let recovered = defer_dialogue_emit_block(
                                        retract_cast_and_wait_with_guard(
                                            ctx,
                                            &fishing_vision,
                                            Some(&stop_guard),
                                            Some(&pre_emit_guard),
                                            Duration::from_millis(
                                                runtime_cfg.rod.retract_timeout_ms,
                                            ),
                                            runtime_cfg.rod.retract_retries,
                                        ),
                                    )?;
                                    require_idle_rod_recovery(
                                        recovered,
                                        "bite escape/timeout retraction",
                                        ctx,
                                        &fishing_vision,
                                        &dialogue_arc,
                                        &stamina_arc,
                                        &mut stop_guard,
                                        &pre_emit_guard,
                                        runtime_cfg,
                                        frame_timeout,
                                        &mut cur_frame,
                                        &mut diag_seq,
                                    )?;
                                }
                                ensure_fresh_frame(ctx, &mut cur_frame, frame_timeout)?;
                            }
                            BiteOutcome::CastCancelled => {
                                need_light_pitch_recovery = true;
                                let (sx, sy) = aim_strategy
                                    .last_aim_target_xy()
                                    .unwrap_or((target.cx, target.cy));
                                skip_zones.record_target_failure(
                                    sx,
                                    sy,
                                    ctx.now(),
                                    SkipZoneReason::AimCancelled,
                                );
                                skip_zones_recorded = skip_zones_recorded.saturating_add(1);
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
                        need_light_pitch_recovery = true;
                        consecutive_cancels = consecutive_cancels.saturating_add(1);
                        let skip_reason = if on_red || reason == FlickCancelReason::OutOfRangeRed {
                            SkipZoneReason::OutOfRangeRed
                        } else {
                            SkipZoneReason::AimCancelled
                        };
                        let (sx, sy) = aim_strategy
                            .last_aim_target_xy()
                            .unwrap_or((target.cx, target.cy));
                        let now_cancel = ctx.now();
                        skip_zones.record_target_failure(sx, sy, now_cancel, skip_reason);
                        skip_zones_recorded = skip_zones_recorded.saturating_add(1);
                        let cooldown_ms = cancel_patrol_cooldown_ms(reason);
                        skip_fish_until = Some(now_cancel + Duration::from_millis(cooldown_ms));
                        cancelled_at_xy = Some((sx, sy));

                        if consecutive_cancels >= 3
                            && consecutive_cancels % 3 == 0
                            && cancel_diag_saved < 3
                        {
                            cancel_diag_saved = cancel_diag_saved.saturating_add(1);
                            save_pond_diagnostic_with_meta(
                                ctx,
                                runtime_cfg.save_safety_diagnostics,
                                "pond_cancel_streak",
                                &cur_frame,
                                &mut diag_seq,
                                serde_json::json!({
                                    "mode": "pond",
                                    "reason": reason.as_str(),
                                    "on_red": on_red,
                                    "steps": steps,
                                    "consecutive_cancels": consecutive_cancels,
                                    "target_xy": [target.cx, target.cy],
                                    "skip_xy": [sx, sy],
                                    "cooldown_ms": cooldown_ms,
                                    "stats": stop_guard.stats(),
                                }),
                            );
                        }

                        // Guarantee rod is idle before returning to route (R2 + R7).
                        let chk_view = FrameView::new(&cur_frame)
                            .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;
                        if fishing_vision.is_fishing_rod_active(&chk_view) {
                            let recovered = defer_dialogue_emit_block(
                                reset_active_rod_with_guard(
                                    ctx,
                                    &fishing_vision,
                                    Some(&stop_guard),
                                    Some(&pre_emit_guard),
                                    &runtime_cfg.rod,
                                ),
                            )?;
                            require_idle_rod_recovery(
                                recovered,
                                "cancelled flick cast",
                                ctx,
                                &fishing_vision,
                                &dialogue_arc,
                                &stamina_arc,
                                &mut stop_guard,
                                &pre_emit_guard,
                                runtime_cfg,
                                frame_timeout,
                                &mut cur_frame,
                                &mut diag_seq,
                            )?;
                        }
                        ensure_fresh_frame(ctx, &mut cur_frame, frame_timeout)?;
                    }
                }
                    stop_guard.clear_active_cast_target();

                    // Same-spot school chaining (`MAX_CHAINED_SCHOOL_CATCHES = 8`) after a clean
                    // catch, OR 1 adjacent-fish retry (`>= 90 px`) after a spot cancel, avoiding
                    // redundant return-to-line -> re-approach round trips while standing on shore.
                    let try_chain_after_catch = caught_this_attempt
                        && runtime_cfg.max_chained_school_catches > 0
                        && {
                            chained_catches = chained_catches.saturating_add(1);
                            chained_catches < runtime_cfg.max_chained_school_catches
                        };
                    let try_adjacent_after_cancel = cancelled_at_xy.is_some()
                        && runtime_cfg.max_chained_school_catches > 0
                        && spot_cancel_retries < 1;

                    if (try_chain_after_catch || try_adjacent_after_cancel)
                        && !ctx.is_stopped()
                        && stop_guard.check_limits(ctx.now()).is_none()
                    {
                        // Self-heal camera pitch in place when the previous cast triggered a
                        // new-species dialogue, cancel, or periodic pitch threshold, and always
                        // reset stale cross-cast fish tracks before seeding the fresh bank scan.
                        let periodic_pitch_due = runtime_cfg.periodic_pitch_every_casts > 0
                            && casts_since_last_pitch >= runtime_cfg.periodic_pitch_every_casts;
                        if need_light_pitch_recovery || periodic_pitch_due {
                            execute_light_pitch_self_heal(
                                ctx,
                                runtime_cfg,
                                frame_timeout,
                                &mut cur_frame,
                                &mut prev_patrol_720,
                                &mut last_step_walked,
                                aim_strategy,
                            )?;
                            need_light_pitch_recovery = false;
                            casts_since_last_pitch = 0;
                        } else {
                            aim_strategy.reset_patrol_tracking();
                            cur_frame = capture_next_or_fresh(ctx, cur_frame.seq, frame_timeout)?;
                        }
                        let chain_view = FrameView::new(&cur_frame)
                            .map_err(|e| RuntimeError::Other(format!("frame view: {e}")))?;
                        if is_settled_idle_hud(&fishing_vision, &chain_view)
                            && dialogue_arc.detect_dialogue(&chain_view).is_none()
                        {
                            stop_guard.check_stamina(ctx, &stamina_arc, &cur_frame, &chain_view)?;
                            let chain_seg = backend
                                .segment_inland(chain_view.frame_720())
                                .map_err(|e| {
                                    RuntimeError::Internal(format!("inland_seg failed: {e}"))
                                })?;
                            let chain_raw =
                                detect_pond_fishes(backend, chain_view.frame_720(), &chain_seg)?;
                            aim_strategy.observe_patrol_frame(
                                chain_view.frame_720(),
                                &chain_raw,
                                cur_frame.captured_at,
                                false,
                            );
                            let w_opt = if chain_seg.water_px > 0 {
                                Some(chain_seg.water_mask.as_slice())
                            } else {
                                None
                            };
                            let chain_now = ctx.now();
                            skip_zones.prune_expired(chain_now);
                            let chain_cands = filter_castable_pond_fishes_for_aim(
                                &chain_raw,
                                cfg.target_quality,
                                &skip_zones,
                                chain_now,
                                w_opt,
                                chain_seg.width,
                                chain_seg.height,
                                true,
                                predictive_reach,
                            );
                            let next_ready = chain_cands.into_iter().find(|cand| {
                                if let Some((cx, cy)) = cancelled_at_xy {
                                    if (cand.cx - cx).hypot(cand.cy - cy)
                                        < ADJACENT_FISH_RETRY_MIN_DIST_PX
                                    {
                                        return false;
                                    }
                                }
                                let keys = choose_shore_approach_keys(
                                    cand,
                                    w_opt,
                                    chain_seg.width,
                                    chain_seg.height,
                                );
                                let sd = effective_shore_distance_px(
                                    (cand.cx, cand.cy),
                                    &keys,
                                    w_opt,
                                    chain_seg.width,
                                    chain_seg.height,
                                );
                                let at_shore = trace.hit_airwall
                                    || sd.is_some_and(|d| d <= SHORE_ALREADY_AT_EDGE_PX);
                                is_ready_to_cast_pond_for_aim(
                                    cand,
                                    w_opt,
                                    chain_seg.width,
                                    chain_seg.height,
                                    false,
                                    at_shore,
                                    approach_preview_deg,
                                    true,
                                    predictive_reach,
                                    false,
                                )
                            });
                            if let Some(next_tgt) = next_ready {
                                active_seg = chain_seg;
                                spot_target = next_tgt;
                                if try_adjacent_after_cancel {
                                    spot_cancel_retries = spot_cancel_retries.saturating_add(1);
                                    skip_fish_until = None;
                                }
                                tracing::info!(
                                    chained_catches,
                                    spot_cancel_retries,
                                    fish_x = spot_target.cx.round() as i32,
                                    fish_y = spot_target.cy.round() as i32,
                                    "pond same_spot_chain_next_fish"
                                );
                                continue;
                            }
                        }
                    }
                    break;
                }
            } else if let Some(ref unready_tgt) = active_target {
                // R5: Approach ended (air wall, pulse/displacement budget, or off-line abort)
                // without bringing the fish into castable reach -> record skip zone & return.
                stop_guard.note_approach_blocked();
                let now_blk = ctx.now();
                skip_zones.record_target_failure(
                    unready_tgt.cx,
                    unready_tgt.cy,
                    now_blk,
                    SkipZoneReason::ApproachBlocked,
                );
                skip_zones_recorded = skip_zones_recorded.saturating_add(1);
                skip_fish_until = Some(now_blk + Duration::from_millis(1_200));
            }

            // Return to patrol line if approach displaced us off the white line / water-edge band.
            if !trace.moved_pulses.is_empty() {
                set_phase(ctx, PondPhase::Patrol, &mut phases_visited, &mut stop_guard);
                ensure_fresh_frame(ctx, &mut cur_frame, frame_timeout)?;
                return_to_patrol_route(
                    ctx,
                    &stamina_arc,
                    &stop_guard,
                    &pre_emit_guard,
                    backend,
                    &mut patrol,
                    &mut skip_zones,
                    runtime_cfg,
                    trace,
                    &mut cur_frame,
                    &mut return_steps,
                )?;
            } else {
                *trace = ApproachTrace::default();
            }

            patrol.reset_transient_streaks();
            let periodic_pitch_due = runtime_cfg.periodic_pitch_every_casts > 0
                && casts_since_last_pitch >= runtime_cfg.periodic_pitch_every_casts;
            if need_light_pitch_recovery || periodic_pitch_due {
                execute_light_pitch_self_heal(
                    ctx,
                    runtime_cfg,
                    frame_timeout,
                    &mut cur_frame,
                    &mut prev_patrol_720,
                    &mut last_step_walked,
                    aim_strategy,
                )?;
                casts_since_last_pitch = 0;
            } else {
                aim_strategy.reset_patrol_tracking();
                cur_frame = capture_next_or_fresh(ctx, cur_frame.seq, frame_timeout)?;
            }
            return Ok(None);
        }

        // No ready fish detected: execute one walk-only patrol step (`WASD` + relative yaw).
        patrol_ticks = patrol_ticks.saturating_add(1);
        let cmd = patrol.decide_command(&plan);
        let mut next_fresh_after: Option<Instant> = None;
        match cmd {
            PatrolCommand::Walk {
                keys,
                yaw_dx,
                pulse_ms,
            } => {
                prev_patrol_720 = Some((**cur_720).clone());
                if yaw_dx != 0 {
                    // R6: Camera yaw rotation breaks pure-translation assumptions; clear transient
                    // patrol tracks while preserving the session response model.
                    aim_strategy.reset_patrol_tracking();
                    emit_chunked_yaw(ctx, &cur_frame, yaw_dx, 0)?;
                }
                let settled_at = execute_walk_pulse(
                    ctx,
                    &stop_guard,
                    &pre_emit_guard,
                    &cur_frame,
                    &keys,
                    pulse_ms,
                    runtime_cfg.move_settle_ms,
                )?;
                next_fresh_after = Some(settled_at);
                last_step_walked = true;
            }
            PatrolCommand::Pivot { yaw_dx, settle_ms }
            | PatrolCommand::SearchSweep { yaw_dx, settle_ms } => {
                release_all_held_best_effort(ctx, &cur_frame);
                prev_patrol_720 = None;
                // R6: Clear transient patrol tracks across non-translational camera turns while
                // retaining the session response model.
                aim_strategy.reset_patrol_tracking();
                emit_chunked_yaw(ctx, &cur_frame, yaw_dx, settle_ms)?;
            }
            PatrolCommand::Turnaround {
                turn_sign,
                step_dx,
                min_total_dx,
                max_total_dx,
                settle_ms,
            } => {
                prev_patrol_720 = None;
                // R6: Clear transient patrol tracks across 180° turnaround sweeps while retaining
                // the session response model.
                aim_strategy.reset_patrol_tracking();
                let (turn_trigger, turn_locked) = execute_turnaround(
                    ctx,
                    &stamina_arc,
                    &stop_guard,
                    &pre_emit_guard,
                    backend,
                    &mut patrol,
                    turn_sign,
                    step_dx,
                    min_total_dx,
                    max_total_dx,
                    settle_ms,
                    frame_timeout,
                    &mut cur_frame,
                )?;
                if let Some(trigger) = turn_trigger {
                    return Ok(Some(Some(trigger)));
                }
                if turn_locked {
                    skip_fish_until = None;
                }
                if patrol.turnaround_failure_limit_reached() {
                    release_all_held_best_effort(ctx, &cur_frame);
                    save_pond_safety_diagnostic(
                        ctx,
                        runtime_cfg.save_safety_diagnostics,
                        "pond_turnaround_failed",
                        &cur_frame,
                        &mut diag_seq,
                    );
                    tracing::warn!(
                        failed_turnaround_streak = patrol.failed_turnaround_streak(),
                        "consecutive turnarounds exhausted yaw budget without locking reverse route; stopping safely"
                    );
                    return Err(RuntimeError::SafetyStop {
                        code: "pond_turnaround_failed".into(),
                        message: format!(
                            "turnaround exhausted yaw budget without locking reverse route for {} consecutive attempt(s); stopping safely",
                            patrol.failed_turnaround_streak()
                        ),
                    });
                }
            }
            PatrolCommand::SafetyStop { code, message } => {
                release_all_held_best_effort(ctx, &cur_frame);
                save_pond_safety_diagnostic(
                    ctx,
                    runtime_cfg.save_safety_diagnostics,
                    code,
                    &cur_frame,
                    &mut diag_seq,
                );
                tracing::warn!(code, %message, "pond patrol anti-loop circuit breaker triggered");
                return Err(RuntimeError::SafetyStop {
                    code: code.to_string(),
                    message,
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
                execute_light_pitch_self_heal(
                    ctx,
                    runtime_cfg,
                    frame_timeout,
                    &mut cur_frame,
                    &mut prev_patrol_720,
                    &mut last_step_walked,
                    aim_strategy,
                )?;
                prev_patrol_720 = None;
                last_step_walked = false;
                aim_strategy.reset_patrol_tracking();
                patrol.reset_transient_streaks();
                casts_since_last_pitch = 0;
                hud_missing_since = None;
                rod_missing_streak = 0;
            }
            Err(err) => return Err(err),
        }
    };

    release_all_held_best_effort(ctx, &cur_frame);
    Ok(PondRunSummary {
        core: stop_guard.outcome(stop_trigger),
        active_patrol_mode: patrol.active_mode(),
        patrol_ticks,
        approach_attempts,
        airwall_aborts,
        return_steps,
        skip_zones_recorded,
        turnarounds: patrol.turnaround_count(),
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
        "pond_fishing session summary"
    );
    run_result
}

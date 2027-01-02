//! Stage 2: Inland pond automatic fishing (`pond_fishing`) configuration, patrol navigation,
//! `bank_aware` targeting, 16:9 dual-bank perspective reach (`within_pond_cast_reach`),
//! patrol fish velocity tracking (`PondPatrolTracker`), session latency/gain modeling
//! (`PondResponseModel`), `PredictiveFlickAimStrategy` (40 px quick release), and
//! single-threaded synchronous state machine.
//!
//! - Pure walk-only patrol & approach (`WASD` only; strictly ZERO `LShift` / sprint, User Decision Q6).
//! - Strictly ZERO `MoveAbs` across 3D pointer-lock phases (`Patrol`, `Approach`, `Aim`, `WaitBite`, `Reel`).
//! - Pluggable [`PondAimStrategy`] seam: PR-7b defaults to [`PredictiveFlickAimStrategy`]
//!   (`PondAimMode::PredictiveFlick`), while retaining [`DirectFlickAimStrategy`]
//!   (`PondAimMode::DirectFlick`).

pub mod patrol;
pub mod predictive;
pub mod response;
pub mod runner;
pub mod target;
pub mod tracker;

#[cfg(test)]
mod predictive_tests;
#[cfg(test)]
mod tests;

use crate::runtime::RuntimeError;
use crate::tasks::fishing::TargetFishQuality;
use serde::{Deserialize, Serialize};

pub use patrol::{
    bearing_to_patrol_walk_keys, build_inner_bank_envelope_small, build_water_edge_ribbon_small,
    detect_water_ahead, detect_water_side, invert_walk_keys, measure_ground_shift_px,
    plan_inner_bank_patrol, plan_water_edge_patrol, plan_white_line_patrol, walk_keys_for_vector,
    walk_keys_unit_vector, walk_only_held_inputs, ActivePatrolMode, BankDivider, PatrolCommand,
    PatrolControllerConfig, PatrolPlan, PondPatrolController,
};
pub use predictive::{
    compute_safe_predicted_target, CastEscapeContext, InlandPredictiveEscapeMonitor,
    LastPredictiveAimSummary, PredictiveFlickAimStrategy, PredictiveFlickConfig,
    ESCAPE_FLICK_BOBBER_MAX_OFFSET_PX, MAX_RELEASE_DECISION_FRAME_AGE,
    POND_QUICK_RELEASE_TOLERANCE_PX, PREDICTED_LEAD_WATER_MARGIN_PX, RELEASE_WATER_MARGIN_PX,
};
pub use response::{
    AxisGainCurve, PondResponseModel, DEFAULT_RESPONSE_DELAY_S, MAX_MICKEYS_PER_PX,
    MAX_RESPONSE_DELAY_S, MIN_MICKEYS_PER_PX, MIN_RESPONSE_DELAY_S,
};
pub use runner::{
    run_pond_fishing, run_pond_fishing_with_backend, DirectFlickAimStrategy, OnnxPondAiBackend,
    PondAiBackend, PondAimStrategy, PondRunSummary, PondRuntimeConfig,
};
pub use target::{
    bank_offset, choose_shore_approach_keys, clamp_point_to_pond_cast_reach,
    effective_shore_distance_px, filter_castable_pond_fishes, filter_castable_pond_fishes_for_aim,
    fish_has_pond_water, fish_in_inland_reach_envelope, fish_within_pond_cast_reach,
    is_fish_separated_by_land_barrier, is_inside_player_exclusion, is_ready_to_cast_pond,
    is_ready_to_cast_pond_for_aim, measure_shore_distance_along_keys, measure_shore_distance_px,
    safe_lead_in_water, within_pond_cast_reach, within_pond_cast_reach_with_scale, SkipZone,
    SkipZoneReason, SkipZoneTracker, INLAND_DIRECT_SIDE_READY_MIN_Y, POND_CAST_REACH_ORIGIN_YS,
    POND_CAST_REACH_PERSPECTIVE_Y, POND_CAST_REACH_RX, POND_CAST_REACH_RY,
};
pub use tracker::{
    estimate_scene_translation_px, HalfGrayScene, PatrolHandoff, PondMotionPredictor,
    PondPatrolTracker, TrackedPondFish, POND_DEFAULT_MAX_LEAD_PX, POND_MAX_OBSERVE_INTERVAL_S,
    POND_MAX_SWIM_SPEED_PX_S, POND_MIN_OBSERVE_INTERVAL_S, POND_MIN_SWIM_SPEED_PX_S,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PondPhase {
    Patrol,
    Approach,
    Aim,
    WaitBite,
    Reel,
}

impl PondPhase {
    /// Human- and UI-readable phase label published to `EnginePhase::Running { phase_label, .. }`.
    pub const fn as_label(self) -> &'static str {
        match self {
            Self::Patrol => "pond_patrol",
            Self::Approach => "pond_approach",
            Self::Aim => "pond_aim",
            Self::WaitBite => "pond_wait_bite",
            Self::Reel => "pond_reel",
        }
    }

    /// Canonical phase identifier used in [`crate::runtime::FishingLiveTelemetry`].
    pub const fn as_telemetry_phase(self) -> &'static str {
        match self {
            Self::Patrol => "patrol",
            Self::Approach => "approach",
            Self::Aim => "aim",
            Self::WaitBite => "wait_bite",
            Self::Reel => "reel",
        }
    }

    /// Concise Chinese status detail for live telemetry / overlay display.
    pub const fn as_telemetry_detail(self) -> &'static str {
        match self {
            Self::Patrol => "巡逻找鱼",
            Self::Approach => "靠近水岸",
            Self::Aim => "瞄准抛竿",
            Self::WaitBite => "等待咬钩",
            Self::Reel => "拉线收竿",
        }
    }
}

/// Inland pond patrol surface tracking mode (`auto` by default).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PondPatrolMode {
    /// Prefer tilled-soil white line; automatically fall back to shoreline `water_edge` when absent.
    #[default]
    Auto,
    /// Strictly track the painted tilled-soil white line.
    WhiteLine,
    /// Strictly follow the land-side shoreline strip derived from `inland_water`.
    WaterEdge,
    /// Multi-pond inner-bank grass-island patrol: smooths short coves & spurs via 2D convex-hull
    /// chords and bridges narrow inter-pond land dividers cleanly in the steering mask.
    InnerBank,
}

/// Inland pond route topology mode (`loop` by default).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PondRouteMode {
    /// Closed-loop continuous patrol around the pond.
    #[default]
    Loop,
    /// Open-ended route: reverse travel direction at endpoints or persistent stalls.
    Turnaround,
}

/// Inland pond aiming strategy mode (`predictive_flick` by default).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PondAimMode {
    /// PR-7b predictive flick: patrol fish velocity tracking, session response curve, 16:9
    /// dual-bank perspective reach gating, and 40 px quick release.
    #[default]
    PredictiveFlick,
    /// PR-7a direct flick servo (`DirectFlickAimStrategy` / `flick_cast`).
    DirectFlick,
}

/// Strongly-typed configuration for inland pond automatic fishing (`petit-kit.json`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PondFishingConfig {
    pub intra_threads: usize,
    pub inter_threads: usize,
    pub use_directml: bool,
    /// Maximum caught fish before stopping (`0` = unlimited).
    pub max_catches: u32,
    /// Maximum run duration in minutes (`0` = unlimited).
    pub max_duration_min: u32,
    /// Stop automatically if no fish is caught within this many minutes (`default = 5`, `0` = disabled).
    pub no_catch_timeout_min: u32,
    /// Target fish quality filter (`all` by default).
    pub target_quality: TargetFishQuality,
    /// Patrol tracking mode (`auto` by default: white line with automatic `water_edge` fallback).
    pub patrol_mode: PondPatrolMode,
    /// Route topology (`loop` by default, or `turnaround` for open-ended paths).
    pub route_mode: PondRouteMode,
    /// Aiming strategy mode (`predictive_flick` by default, or `direct_flick`).
    pub aim_mode: PondAimMode,
    /// Automatically short-press `[Z]` to eat portable quick-food on low stamina (`true` by default).
    pub auto_eat: bool,
    /// Optional Windows WASAPI hook-knock audio early-retract gate (`false` by default; best-effort
    /// with transparent fallback to pure vision when unsupported, unavailable, or muted).
    pub knock_sound_gate: bool,
}

impl Default for PondFishingConfig {
    fn default() -> Self {
        Self {
            intra_threads: 4,
            inter_threads: 1,
            use_directml: false,
            max_catches: 0,
            max_duration_min: 0,
            no_catch_timeout_min: 5,
            target_quality: TargetFishQuality::All,
            patrol_mode: PondPatrolMode::Auto,
            route_mode: PondRouteMode::Loop,
            aim_mode: PondAimMode::PredictiveFlick,
            auto_eat: true,
            knock_sound_gate: false,
        }
    }
}

impl PondFishingConfig {
    /// Validate run-start stop guardrails before any OS/backend side effects occur.
    pub fn validate_prestart(&self) -> Result<(), RuntimeError> {
        if self.max_catches == 0 && self.max_duration_min == 0 && self.no_catch_timeout_min == 0 {
            return Err(RuntimeError::PreflightFailed(
                "pond_fishing refuses unbounded run: at least one of max_catches, max_duration_min, or no_catch_timeout_min must be non-zero".into(),
            ));
        }
        Ok(())
    }
}

/// Capture-independent pond fishing pre-start configuration validation.
pub fn validate_prestart(cfg: &PondFishingConfig) -> Result<(), RuntimeError> {
    cfg.validate_prestart()
}

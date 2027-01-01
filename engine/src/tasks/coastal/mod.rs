//! Stage 2: Coastal automatic fishing (`coastal_fishing`) configuration, `contour_2d` shoreline
//! Pure Pursuit patrol, unified `contour_2d` wooden-pier distance-field bypass (PR-8b),
//! rock sidestep, cliff/beach-end 180° turnaround, target filtering (excluding `wooden_pier`),
//! direct PR-6 `flick_cast` aiming, and synchronous state machine.
//!
//! - Walk-Only patrol, pier bypass, sidestep, approach, and return (`WASD` only; strictly ZERO
//!   `LShift` / sprint, User Decision Q6).
//! - Strictly ZERO `MoveAbs` across 3D pointer-lock phases.
//! - Direct PR-6 `flick_cast` aiming (NO `predictive_flick`, NO 3-DOF SIFT).
//! - Pluggable [`CoastalContourObstaclePolicy`] seam defaulting to [`UnifiedPierBypassPolicy`]
//!   (2-frame anti-flicker debounce + `pier_bottom_y` gating/hysteresis + dilated `wooden_pier`
//!   distance-field merge), while preserving [`NoOpPierBypassPolicy`] and
//!   [`run_coastal_fishing_with_policy`] for A/B comparison tests.

pub mod patrol;
pub mod pier;
pub mod runner;
pub mod target;

#[cfg(test)]
mod pier_tests;
#[cfg(test)]
mod tests;

use crate::runtime::RuntimeError;
use crate::tasks::fishing::TargetFishQuality;
use serde::{Deserialize, Serialize};

pub use patrol::{
    ahead_corridor_water_ratio, bearing_to_coastal_walk_keys, coastal_walk_keys_unit_vector,
    coastal_walk_only_held_inputs, contour_2d_steer_step, detect_ocean_side,
    detect_ocean_side_from_mask, evaluate_walk_progress, inland_half_ocean_ratio,
    invert_coastal_walk_keys, measure_coastal_ground_shift_px, ocean_band_coverage,
    plan_coastal_contour_2d, CoastalContourObstaclePolicy, CoastalContourOptions,
    CoastalContourPlan, CoastalObstacleAugment, CoastalPatrolCommand, CoastalPatrolConfig,
    CoastalPatrolController, MotionAssessment, NoOpPierBypassPolicy, OceanSide,
    COASTAL_CONTOUR_BAND_HALF_PX, COASTAL_CONTOUR_LOOKAHEAD_PX, COASTAL_CONTOUR_PREVIEW_PX,
    COASTAL_CONTOUR_STANDOFF_PX, COASTAL_DEFAULT_STALL_SHIFT_PX, COASTAL_MIN_ACTIVE_OCEAN_RATIO,
    COASTAL_MIN_FORWARD_REACH_PX, COASTAL_MIN_OCEAN_COVERAGE, COASTAL_TURNAROUND_MAX_DX,
    COASTAL_TURNAROUND_MIN_DX, COASTAL_TURNAROUND_STEP_DX,
};
pub use pier::{
    UnifiedPierBypassConfig, UnifiedPierBypassPolicy, DEFAULT_PIER_ACTIVE_AHEAD_MIN_PX,
    DEFAULT_PIER_ACTIVE_MIN_BOTTOM_Y, DEFAULT_PIER_ACTIVE_SIDE_FRONT_MIN_PX,
    DEFAULT_PIER_AHEAD_MIN_PX, DEFAULT_PIER_BESIDE_MIN_BOTTOM_Y,
    DEFAULT_PIER_BYPASS_LOOKAHEAD_PX, DEFAULT_PIER_CLEAR_FOOT_MARGIN_PX,
    DEFAULT_PIER_ENTER_CONFIRM_FRAMES, DEFAULT_PIER_ENTER_MAX_TOP_Y,
    DEFAULT_PIER_ENTER_MIN_BOTTOM_Y, DEFAULT_PIER_EXIT_CONFIRM_FRAMES, DEFAULT_PIER_EXTRA_PAD_PX,
    DEFAULT_PIER_MIN_COMPONENT_SMALL_CELLS,
};
pub use runner::{
    run_coastal_fishing, run_coastal_fishing_with_backend, run_coastal_fishing_with_policy,
    CoastalAiBackend, CoastalRunSummary, CoastalRuntimeConfig, OnnxCoastalAiBackend,
    COASTAL_ESCAPE_FISH_RADIUS_PX, DEFAULT_COASTAL_MAX_APPROACH_DISPLACEMENT_PX,
};
pub use target::{
    choose_coastal_approach_keys, filter_castable_coastal_fishes,
    is_inside_coastal_player_exclusion, is_plan_on_coastal_route, is_ready_to_cast_coastal,
    measure_coastal_shore_distance_px, CoastalSkipZone, CoastalSkipZoneReason,
    CoastalSkipZoneTracker, COASTAL_AT_SHORE_READY_MAX_DIST_PX, COASTAL_FISH_DEFAULT_MIN_CONF,
    COASTAL_FISH_MAX_DIST_PX, COASTAL_FISH_MAX_OCEAN_DIST_PX, COASTAL_FISH_MAX_Y,
    COASTAL_FISH_MIN_OCEAN_COVERAGE, COASTAL_FISH_MIN_Y, COASTAL_READY_MAX_DIST_PX,
    COASTAL_SHORE_ALREADY_AT_EDGE_PX, COASTAL_SKIP_ZONE_OUT_OF_RANGE_TTL,
    COASTAL_SKIP_ZONE_RADIUS_PX, COASTAL_SKIP_ZONE_TTL,
};

/// Observable synchronous state-machine phase for coastal automatic fishing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CoastalPhase {
    Patrol,
    Sidestep,
    Turnaround,
    Approach,
    Aim,
    WaitBite,
    Reel,
}

impl CoastalPhase {
    /// Human- and UI-readable phase label published to `EnginePhase::Running { phase_label, .. }`.
    pub const fn as_label(self) -> &'static str {
        match self {
            Self::Patrol => "coastal_patrol",
            Self::Sidestep => "coastal_sidestep",
            Self::Turnaround => "coastal_turnaround",
            Self::Approach => "coastal_approach",
            Self::Aim => "coastal_aim",
            Self::WaitBite => "coastal_wait_bite",
            Self::Reel => "coastal_reel",
        }
    }

    /// Canonical phase identifier used in [`crate::runtime::FishingLiveTelemetry`].
    pub const fn as_telemetry_phase(self) -> &'static str {
        match self {
            Self::Patrol => "patrol",
            Self::Sidestep => "sidestep",
            Self::Turnaround => "turnaround",
            Self::Approach => "approach",
            Self::Aim => "aim",
            Self::WaitBite => "wait_bite",
            Self::Reel => "reel",
        }
    }

    /// Concise Chinese status detail for live telemetry / overlay display.
    pub const fn as_telemetry_detail(self) -> &'static str {
        match self {
            Self::Patrol => "海岸巡逻",
            Self::Sidestep => "侧移绕障",
            Self::Turnaround => "海岸掉头",
            Self::Approach => "靠近海岸",
            Self::Aim => "瞄准抛竿",
            Self::WaitBite => "等待咬钩",
            Self::Reel => "拉线收竿",
        }
    }
}

/// Strongly-typed configuration for coastal automatic fishing (`petit-kit.json`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CoastalFishingConfig {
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
    /// Enable unified `contour_2d` wooden-pier distance-field bypass (`true` by default).
    pub pier_bypass_enabled: bool,
    /// Automatically short-press `[Z]` to eat portable quick-food on low stamina (`true` by default).
    pub auto_eat: bool,
}

impl Default for CoastalFishingConfig {
    fn default() -> Self {
        Self {
            intra_threads: 4,
            inter_threads: 1,
            use_directml: false,
            max_catches: 0,
            max_duration_min: 0,
            no_catch_timeout_min: 5,
            target_quality: TargetFishQuality::All,
            pier_bypass_enabled: true,
            auto_eat: true,
        }
    }
}

impl CoastalFishingConfig {
    /// Validate run-start stop guardrails before any OS/backend side effects occur.
    pub fn validate_prestart(&self) -> Result<(), RuntimeError> {
        if self.max_catches == 0 && self.max_duration_min == 0 && self.no_catch_timeout_min == 0 {
            return Err(RuntimeError::PreflightFailed(
                "coastal_fishing refuses unbounded run: at least one of max_catches, max_duration_min, or no_catch_timeout_min must be non-zero".into(),
            ));
        }
        Ok(())
    }
}

/// Capture-independent coastal fishing pre-start configuration validation.
pub fn validate_prestart(cfg: &CoastalFishingConfig) -> Result<(), RuntimeError> {
    cfg.validate_prestart()
}

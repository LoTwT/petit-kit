//! Stage 2: Inland pond automatic fishing (`pond_fishing`) configuration and pre-start validation.
//!
//! Single-threaded synchronous control loop with explicit phase transitions.

use crate::runtime::RuntimeError;
use crate::tasks::fishing::TargetFishQuality;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PondPhase {
    Patrol,
    Approach,
    Aim,
    WaitBite,
    Reel,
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

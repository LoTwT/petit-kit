//! Stage 2: Inland pond automatic fishing (`pond_fishing`) state machine.
//!
//! Single-threaded synchronous control loop with explicit phase transitions.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PondPhase {
    Patrol,
    Approach,
    Aim,
    WaitBite,
    Reel,
}

fn default_intra_threads() -> usize {
    4
}

fn default_inter_threads() -> usize {
    1
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PondFishingConfig {
    #[serde(default = "default_intra_threads")]
    pub intra_threads: usize,
    #[serde(default = "default_inter_threads")]
    pub inter_threads: usize,
    #[serde(default)]
    pub use_directml: bool,
}

impl Default for PondFishingConfig {
    fn default() -> Self {
        Self {
            intra_threads: default_intra_threads(),
            inter_threads: default_inter_threads(),
            use_directml: false,
        }
    }
}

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

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PondFishingConfig {
    pub intra_threads: usize,
    pub use_directml: bool,
}

impl Default for PondFishingConfig {
    fn default() -> Self {
        Self {
            intra_threads: 2,
            use_directml: false,
        }
    }
}

//! Stage 1: Automatic cooking (`cooking`) safety-critical UI state machine.
//!
//! Design invariants (to be implemented after Stage 0 physical probes pass):
//! - Dual-frame ingredient quality verification (fail-closed)
//! - High-quality confirmation popup priority interception
//! - Zero ONNX model loading (lightweight startup)

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CookingConfig {
    /// Target number of cooking batches (`None` = run until ingredients exhausted or timeout).
    pub max_batches: Option<u32>,
    /// Abort immediately if high-quality ingredient warning appears (fail-closed default: true).
    pub block_high_quality_ingredients: bool,
}

impl Default for CookingConfig {
    fn default() -> Self {
        Self {
            max_batches: None,
            block_high_quality_ingredients: true,
        }
    }
}

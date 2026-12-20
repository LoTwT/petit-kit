//! Strongly-typed task configuration and vertical-slice gameplay modules.
//!
//! No dynamic plugin registries or schema-driven forms: add a new task by adding
//! a module here and a variant to `TaskConfig`.

pub mod coastal;
pub mod cooking;
pub mod fishing;
pub mod pond;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum TaskConfig {
    Cooking(cooking::CookingConfig),
    PondFishing(pond::PondFishingConfig),
    CoastalFishing(coastal::CoastalFishingConfig),
}

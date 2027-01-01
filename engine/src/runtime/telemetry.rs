//! Zero-OCR, task-discriminated live telemetry published through `EngineStatus.telemetry`.
//!
//! All rates (`catches_per_hour`, `catch_rate_pct`, `rounds_per_hour`) and `elapsed_secs` are
//! derived strictly from `TaskContext::now()` (`Clock`) so `MockClock` tests are deterministic.

use crate::tasks::fishing::FishingSessionStats;
use serde::{Deserialize, Serialize};

/// Task-discriminated live telemetry snapshot attached to [`crate::runtime::EngineStatus`].
///
/// Retained across `Running -> Stopped` so UI/CLI/Overlay can display the last session summary,
/// and cleared atomically on the next `Preflight` entry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TaskTelemetry {
    Fishing(FishingLiveTelemetry),
    Cooking(CookingLiveTelemetry),
}

/// Real-time telemetry for `pond_fishing` and `coastal_fishing`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FishingLiveTelemetry {
    /// `"pond"` or `"coastal"`.
    pub mode: String,
    /// Current phase (`"patrol"`, `"approach"`, `"aim"`, `"wait_bite"`, `"reel"`, `"auto_eat"`,
    /// `"sidestep"`, `"turnaround"`).
    pub phase: String,
    /// `true` while red-line tension is active or cooling down during `reel`.
    pub danger: bool,
    /// Optional `0.0..=1.0` progress toward `max_catches` or `max_duration_min` when configured.
    pub progress: Option<f32>,
    /// Concise human-readable status detail for the current phase.
    pub detail: String,
    /// Live cumulative counters for the current session (including `gold_shadow_catches`).
    pub stats: FishingSessionStats,
    /// Active session duration in whole seconds derived from `Clock::now()`.
    pub elapsed_secs: u64,
    /// Session catches per hour (`0.0` when `elapsed_secs == 0`).
    pub catches_per_hour: f32,
    /// Session catch rate percentage `catches / casts * 100.0` (`0.0` when `casts == 0`).
    pub catch_rate_pct: f32,
    /// Unix wall-clock milliseconds of the latest catch in this session (if any).
    pub last_catch_ms: Option<u64>,
}

/// Real-time telemetry for `cooking`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CookingLiveTelemetry {
    /// `"preflight"`, `"menu"`, `"fire"`, or `"cutscene"`.
    pub phase: String,
    /// Concise human-readable status detail.
    pub detail: String,
    /// Number of completed cooking rounds in this session.
    pub rounds_completed: u32,
    /// Configured round limit (`0` = unlimited).
    pub max_rounds: u32,
    /// Number of high-quality confirmation modals accepted in this session.
    pub hq_confirmed: u32,
    /// Active session duration in whole seconds derived from `Clock::now()`.
    pub elapsed_secs: u64,
    /// Session rounds per hour (`0.0` when `elapsed_secs == 0`).
    pub rounds_per_hour: f32,
}

/// Compute `count / (elapsed_secs / 3600)` rounded to 1 decimal place (`0.0` when `elapsed_secs == 0`).
pub fn compute_rate_per_hour(count: u32, elapsed_secs: u64) -> f32 {
    if count == 0 || elapsed_secs == 0 {
        return 0.0;
    }
    let raw = f64::from(count) * 3600.0 / (elapsed_secs as f64);
    ((raw * 10.0).round() / 10.0) as f32
}

/// Compute `catches / casts * 100.0` rounded to 1 decimal place (`0.0` when `casts == 0`).
pub fn compute_catch_rate_pct(catches: u32, casts: u32) -> f32 {
    if catches == 0 || casts == 0 {
        return 0.0;
    }
    let raw = (f64::from(catches) / f64::from(casts) * 100.0).clamp(0.0, 100.0);
    ((raw * 10.0).round() / 10.0) as f32
}

/// Compute optional `0.0..=1.0` progress ratio toward `max_catches` or `max_duration_min`.
pub fn compute_fishing_progress(
    catches: u32,
    max_catches: u32,
    elapsed_secs: u64,
    max_duration_min: u32,
) -> Option<f32> {
    let catch_ratio = if max_catches > 0 {
        Some((f64::from(catches) / f64::from(max_catches)).clamp(0.0, 1.0) as f32)
    } else {
        None
    };
    let time_ratio = if max_duration_min > 0 {
        let total = u64::from(max_duration_min) * 60;
        Some(((elapsed_secs as f64) / (total as f64)).clamp(0.0, 1.0) as f32)
    } else {
        None
    };
    match (catch_ratio, time_ratio) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn telemetry_rates_and_serde_roundtrip() {
        assert_eq!(compute_rate_per_hour(10, 0), 0.0);
        assert_eq!(compute_rate_per_hour(15, 1800), 30.0);
        assert_eq!(compute_catch_rate_pct(0, 0), 0.0);
        assert_eq!(compute_catch_rate_pct(7, 10), 70.0);
        assert_eq!(compute_fishing_progress(5, 20, 600, 0), Some(0.25));
        assert_eq!(compute_fishing_progress(5, 0, 300, 10), Some(0.5));
        assert_eq!(compute_fishing_progress(5, 0, 300, 0), None);

        let fish = TaskTelemetry::Fishing(FishingLiveTelemetry {
            mode: "pond".into(),
            phase: "reel".into(),
            danger: true,
            progress: Some(0.5),
            detail: "红线松手避险".into(),
            stats: FishingSessionStats {
                casts: 10,
                catches: 8,
                gold_shadow_catches: 2,
                ..Default::default()
            },
            elapsed_secs: 600,
            catches_per_hour: 48.0,
            catch_rate_pct: 80.0,
            last_catch_ms: Some(1_798_761_600_000),
        });
        let json = serde_json::to_string(&fish).unwrap();
        assert!(json.contains("\"kind\":\"fishing\""));
        assert_eq!(serde_json::from_str::<TaskTelemetry>(&json).unwrap(), fish);

        let cook = TaskTelemetry::Cooking(CookingLiveTelemetry {
            phase: "cutscene".into(),
            detail: "跳过过场".into(),
            rounds_completed: 4,
            max_rounds: 20,
            hq_confirmed: 1,
            elapsed_secs: 120,
            rounds_per_hour: 120.0,
        });
        let cook_json = serde_json::to_string(&cook).unwrap();
        assert!(cook_json.contains("\"kind\":\"cooking\""));
        assert_eq!(
            serde_json::from_str::<TaskTelemetry>(&cook_json).unwrap(),
            cook
        );
    }
}

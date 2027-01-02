//! Stage 2 shared fishing AI, zero-OCR vision, calibration persistence, and core control loop
//! (`16:9` / `1280×720`).
//!
//! Strictly zero OpenCV, zero OCR, zero network reconnect, and zero `MoveAbs` during 3D
//! pointer-lock fishing phases (optional best-effort Windows WASAPI `knock_sound_gate` falls
//! back transparently to pure vision whenever unavailable or muted):
//! - `ai`: Pure-Rust pre/post-processing for the 4 ONNX models (`inland_seg`, `coastal_seg`,
//!   `fish_det`, `reticle_cls`), with decoupled pure decoders testable without `.onnx` weights.
//! - `audio`: Pure-Rust `rustfft` hook-knock detector (`KnockDetector`) & optional Windows
//!   WASAPI loopback early-retract gate (`KnockAudioMonitor`, fail-open to pure vision).
//! - `vision`: Embedded 16-template `FishingVision`, `DialogueDetector`, `StaminaVision` (with
//!   `[Z]` quick-food HUD visibility & UI-blocked toast detection), camera-aligned
//!   `ReelBackgroundModel`, `RoundLineLock`, and unified `FishingFrameReport`.
//! - `calibration`: Per-axis `FlickCalibration`, `AdaptiveFlickTracker`, and atomic JSON
//!   persistence (`CalibrationStore` / `CalibrationStoreMode`, zero writes in replay/read-only).
//! - `guard`: `TargetFishQuality`, `FishingStopGuard`, `FishingSessionStats`, `FishingCoreOutcome`,
//!   zero-OCR stamina safety stop, and press-only `FishingPreEmitGuard` (`PreEmitHook`, including
//!   `QuickFoodEatPermit` and scoped auto-eat recovery exemptions).
//! - `auto_eat`: Shared zero-OCR portable quick-food (`[Z]`) automatic stamina recovery loop
//!   reused by `pond_fishing` and `coastal_fishing`.
//! - `rod`: Zero-OCR rod detection, `reset_active_rod`, `Tab` wheel `ensure_fishing_rod_equipped`,
//!   3D-safe `retract_cast_and_wait`, and `pitch_to_top_down`.
//! - `cast`: Injectable `ReticleClassifier` + `OnnxReticleClassifier` and 3D `flick_cast` servo
//!   with out-of-range `Red` / timeout cancellation.
//! - `reel`: `wait_for_bite`, `InlandBobberEscapeMonitor`, `run_reel_loop` (Q5 45 ms / `>= 2` frame
//!   TTL-exempt red-line fast release), and zero-OCR `dismiss_catch_dialogue`.

pub mod ai;
pub mod audio;
pub mod auto_eat;
pub mod calibration;
pub mod cast;
pub mod guard;
pub mod ledger;
pub mod reel;
pub mod rod;
pub mod vision;

pub use audio::{
    KnockAudioMonitor, KnockDetector, KnockGate, DEFAULT_KNOCK_IGNORE_AFTER_RELEASE_SECS,
    DEFAULT_KNOCK_SILENCE_SECS,
};
pub use auto_eat::{
    recover_stamina_via_auto_eat, try_proactive_eat_portable_food, AutoEatConfig, AutoEatOutcome,
    AutoEatTracker, ProactiveEatOutcome, DEFAULT_AUTO_EAT_POLL_INTERVAL_MS,
    DEFAULT_AUTO_EAT_PRE_IDLE_TIMEOUT_MS, DEFAULT_AUTO_EAT_PRE_SETTLE_MS,
    DEFAULT_AUTO_EAT_RECOVERY_CONFIRM_FRAMES, DEFAULT_AUTO_EAT_SETTLE_TIMEOUT_MS,
    DEFAULT_AUTO_EAT_TOAST_FADE_GUARD_MS, DEFAULT_MAX_CONSECUTIVE_INEFFECTIVE_EATS,
};
pub use calibration::{
    calibration_path_beside, AdaptiveFlickTracker, AxisCalibration, CalibrationConfidence,
    CalibrationStore, CalibrationStoreMode, FlickCalibration, DEFAULT_CALIBRATION_FILENAME,
    DEFAULT_PX_PER_MICKEY, FLICK_CALIBRATION_VERSION, MAX_PX_PER_MICKEY, MIN_PX_PER_MICKEY,
};
pub use cast::{
    flick_cast, flick_cast_with_provider, flick_cast_with_tracker, AimVisionProvider,
    FlickCancelReason, FlickCastConfig, FlickCastOutcome, OnnxReticleClassifier, ReticleClassifier,
};
pub use guard::{
    is_recoverable_stamina_alert, is_recoverable_stamina_stop_code, recoverable_stamina_code,
    resolve_stamina_emit_block, stamina_code_from_emit_block, AutoEatRecoveryGuard,
    DialogueDismissPermit, FishingCoreOutcome, FishingPreEmitGuard, FishingSessionStats,
    FishingStopGuard, FishingStopPolicy, FishingStopTrigger, QuickFoodEatPermit, StaminaAlert,
    StaminaAlertEvent, StaminaGuardPolicy, StaminaRecoveryRetractPermit, StaminaSnapshot,
    TargetFishQuality, FISHING_STAMINA_EMIT_BLOCK_PREFIX,
};
pub use ledger::{
    game_day_hour_slot_index, ledger_path_beside, DailyLedgerRecord, FishingDailyReport,
    FishingLedgerFile, FishingLedgerMode, FishingLedgerStore, HourlyBucket, HourlySlotReport,
    DEFAULT_GAME_DAY_RESET_HOUR, DEFAULT_LEDGER_FILENAME, DEFAULT_LEDGER_PERSIST_INTERVAL_MS,
    DEFAULT_LEDGER_RETENTION_DAYS, FISHING_LEDGER_VERSION, MIN_CURRENT_HOUR_ESTIMATE_SECS,
};
pub use reel::{
    dismiss_catch_dialogue, dismiss_catch_dialogue_with_guard, run_reel_loop, wait_for_bite,
    wait_for_bite_with_hint, wait_for_bite_with_hint_and_audio, BiteOutcome, DialogueDismissConfig,
    DialogueDismissOutcome, InlandBobberEscapeMonitor, ReelConfig, ReelOutcome, WaitBiteConfig,
    DEFAULT_BITE_TIMEOUT_MS, DEFAULT_CATCH_EVIDENCE_WINDOW_MS, DEFAULT_CATCH_TOAST_RECENCY_MS,
    DEFAULT_INITIAL_LIFT_MS, DEFAULT_RED_CLEAR_CONFIRM_FRAMES, DEFAULT_RED_COOLDOWN_MS,
    DEFAULT_RED_TRIGGER_FRAMES, DEFAULT_REEL_TIMEOUT_MS,
};
pub use rod::{
    ensure_fishing_rod_equipped, ensure_fishing_rod_equipped_strict_with_guard,
    ensure_fishing_rod_equipped_with_guard, pitch_to_top_down, reset_active_rod,
    reset_active_rod_with_guard, retract_cast_and_wait, retract_cast_and_wait_with_guard,
    PitchConfig, RodEquipConfig, RodEquipOutcome, DEFAULT_LIGHT_PITCH_STEPS, DEFAULT_PITCH_DY,
    DEFAULT_PITCH_SETTLE_MS, DEFAULT_PITCH_STEPS, DEFAULT_PITCH_STEP_DELAY_MS,
    DEFAULT_ROD_EQUIP_MAX_ATTEMPTS, WHEEL_CENTER_XY, WHEEL_ROD_DEFAULT_XY,
};

#[cfg(test)]
mod tests;
#[cfg(test)]
mod core_tests;

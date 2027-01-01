//! Thin NSH 0.10.0 native module (`petit-native`) bridging TSX UI to `petit-engine`.
//!
//! Exports a single `#[class] PetitBridge` whose methods return unified JSON envelopes
//! (`{"ok":true,"data":...}` / `{"ok":false,"error":{"code":...,"message":...,"detail":...}}`).
//! Zero `nsh-base` or Rust UI components live in this crate.

mod bridge;
#[cfg(any(test, debug_assertions, feature = "mock"))]
mod mock;

use bridge::{ASYNC_STOP_TIMEOUT, BridgeError, PetitBridgeCore, err_json};
use nsh_core::prelude::*;
use serde_json::Value;
use std::sync::Arc;

/// What `petit-native` exports to TSX (`import { PetitBridge } from "petit-native"`).
#[native_module("petit-native")]
fn native(registry: &mut Registry) {
    registry.class::<PetitBridge>();
}

/// Thread-safe native bridge between the NSH TSX desktop shell and `petit-engine`.
#[class]
pub struct PetitBridge {
    core: Arc<PetitBridgeCore>,
}

#[class]
impl PetitBridge {
    /// Construct the bridge, installing process-level emergency release hooks (live mode) and
    /// wiring the process-wide `LogRing` tracing layer.
    pub fn new() -> Self {
        Self {
            core: Arc::new(PetitBridgeCore::new()),
        }
    }

    /// Return the current serializable engine & bridge lifecycle status snapshot JSON envelope.
    pub fn status_snapshot(&self) -> String {
        self.core.status_snapshot_json()
    }

    /// Return the current 06:00 game-day fishing daily report from the shared in-memory
    /// `FishingLedgerStore` (zero disk I/O on the NSH core thread).
    pub fn fishing_daily_report(&self) -> String {
        self.core.fishing_daily_report_json()
    }

    /// Enable or disable the idle/stopped draggable native overlay preview (Live mode only;
    /// Mock mode tracks the preview flag without spawning any Win32 thread or window).
    pub fn set_overlay_preview(&self, enabled: bool) -> String {
        self.core.set_overlay_preview_json(enabled)
    }

    /// Return the current `AppConfig`, `config_path`, `base_dir`, and resolved absolute asset paths.
    /// Fails closed with `config_io` when an existing `petit-kit.json` failed to load on startup.
    pub fn load_config(&self) -> String {
        self.core.load_config_json()
    }

    /// Atomically persist an `AppConfig` JSON string and rebuild the idle `Engine` sharing the
    /// same `LogRing`. Rejected with `engine_busy` / `engine_wedged` if a run is active or wedged.
    pub fn save_config(&self, config_json: String) -> String {
        self.core.save_config_json(&config_json)
    }

    /// Atomically reset `AppConfig` to defaults and rebuild the idle `Engine`.
    pub fn reset_config(&self) -> String {
        self.core.reset_config_json()
    }

    /// Incrementally pull structured log entries with `seq > after_seq` (capped at `limit`).
    pub fn logs_after(&self, after_seq: u64, limit: u32) -> String {
        self.core.logs_after_json(after_seq, limit)
    }

    /// Pull up to `limit` most recent structured log entries along with `latest_seq`.
    pub fn recent_logs(&self, limit: u32) -> String {
        self.core.recent_logs_json(limit)
    }

    /// Validate and resolve `diagnostics_dir` against `base_dir` (rejecting empty paths and
    /// symlink/reparse traversal), create it if missing, and return its absolute path.
    pub fn ensure_diagnostics_dir(&self) -> String {
        self.core.ensure_diagnostics_dir_json()
    }

    /// Validate/create `diagnostics_dir` off the NSH core thread and open it in the OS native
    /// file manager (Live backend only; Mock backend never spawns an OS process).
    pub async fn open_diagnostics_dir(this: Instance<Self>) -> String {
        let ctx = this.with(|bridge| bridge.core.open_diagnostics_context());
        match blocking(move || PetitBridgeCore::compute_open_diagnostics_dir_json(ctx)).await {
            Ok(json) => json,
            Err(join_err) => err_json(BridgeError::new(
                "internal",
                format!("openDiagnosticsDir worker panicked or was cancelled: {join_err}"),
                Value::Null,
            )),
        }
    }

    /// Validate and resolve `logs_dir` against `base_dir` (rejecting empty paths and
    /// symlink/reparse traversal), create it if missing, and return its absolute path.
    pub fn ensure_logs_dir(&self) -> String {
        self.core.ensure_logs_dir_json()
    }

    /// Validate/create `logs_dir` off the NSH core thread and open it in the OS native
    /// file manager (Live backend only; Mock backend never spawns an OS process).
    pub async fn open_logs_dir(this: Instance<Self>) -> String {
        let ctx = this.with(|bridge| bridge.core.open_logs_context());
        match blocking(move || PetitBridgeCore::compute_open_logs_dir_json(ctx)).await {
            Ok(json) => json,
            Err(join_err) => err_json(BridgeError::new(
                "internal",
                format!("openLogsDir worker panicked or was cancelled: {join_err}"),
                Value::Null,
            )),
        }
    }

    /// Synchronously stop the active run within a single 100 ms bounded deadline (+ immediate
    /// backend-isolated emergency release), fitting safely inside NSH's 200 ms quit budget.
    pub fn stop_sync(&self) -> String {
        self.core.stop_sync_json()
    }

    /// Start `"cooking"`, `"pond"`, or `"coastal"` on the blocking thread pool without stalling
    /// the NSH UI/core thread. Optional `config_json` (strictly validated; blank string rejected)
    /// atomically saves and rebuilds the idle `Engine` off the UI thread before starting.
    pub async fn start_task(
        this: Instance<Self>,
        task_kind: String,
        config_json: Option<String>,
    ) -> String {
        let core = this.with(|bridge| Arc::clone(&bridge.core));
        let reserved = match core.reserve_start_task(&task_kind, config_json.as_deref()) {
            Ok(r) => r,
            Err(err) => return err_json(err),
        };
        match blocking(move || PetitBridgeCore::execute_reserved_start(reserved)).await {
            Ok(json) => json,
            Err(join_err) => err_json(BridgeError::new(
                "internal",
                format!("startTask worker panicked or was cancelled: {join_err}"),
                Value::Null,
            )),
        }
    }

    /// Stop the active run on the blocking thread pool with a 3-second bounded deadline.
    /// R1.1a: Snapshots the generation-bound `StopTarget` (and anchors the 3 s deadline + triggers
    /// any pending start cancellation) synchronously on the NSH core thread BEFORE queueing onto
    /// `blocking(...)`, so queueing delay can never target a later run generation.
    pub async fn stop_task(this: Instance<Self>) -> String {
        let (core, target) = this.with(|bridge| {
            let core = Arc::clone(&bridge.core);
            let target = core.snapshot_stop_target(ASYNC_STOP_TIMEOUT, false);
            (core, target)
        });
        match blocking(move || core.execute_stop_target(target)).await {
            Ok(json) => json,
            Err(join_err) => err_json(BridgeError::new(
                "internal",
                format!("stopTask worker panicked or was cancelled: {join_err}"),
                Value::Null,
            )),
        }
    }

    /// Read-only filesystem probe for templates, pond/coastal ONNX models, `ort_dylib`,
    /// `calibration_path`, and `diagnostics_dir`. Never initializes ONNX Runtime or writes disk.
    pub async fn refresh_readiness(this: Instance<Self>) -> String {
        let ctx = this.with(|bridge| bridge.core.probe_context());
        match blocking(move || PetitBridgeCore::compute_readiness_json(ctx)).await {
            Ok(json) => json,
            Err(join_err) => err_json(BridgeError::new(
                "internal",
                format!("refreshReadiness worker panicked or was cancelled: {join_err}"),
                Value::Null,
            )),
        }
    }

    /// Read-only pre-start validation reusing `petit-engine`'s task and model-file validators.
    pub async fn validate_task(
        this: Instance<Self>,
        task_kind: String,
        config_json: Option<String>,
    ) -> String {
        let ctx = this.with(|bridge| bridge.core.probe_context());
        match blocking(move || {
            PetitBridgeCore::compute_validate_task_json(ctx, &task_kind, config_json.as_deref())
        })
        .await
        {
            Ok(json) => json,
            Err(join_err) => err_json(BridgeError::new(
                "internal",
                format!("validateTask worker panicked or was cancelled: {join_err}"),
                Value::Null,
            )),
        }
    }
}

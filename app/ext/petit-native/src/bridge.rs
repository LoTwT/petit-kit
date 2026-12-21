//! Pure-Rust bridge core (`PetitBridgeCore`) independent of `nsh-core`.
//!
//! Enforces all Stage 3 PR-10a invariants:
//! - C1: Serialized `BridgeState` lock preventing `saveConfig`/`resetConfig`/concurrent `startTask`
//!       races while `starting || wedged || phase not in {Idle, Stopped}`.
//! - C2: Blocking `Engine::start` / `stop_with_timeout` / filesystem probes execute outside the
//!       `BridgeState` lock (and off the NSH core thread via `nsh_core::prelude::blocking`).
//! - C3: Process-level panic & Ctrl+C emergency hooks installed on init; `stopSync()` completes
//!       within the 200 ms quit budget (`stop_with_timeout(100ms)` + emergency release).
//! - C4: Deterministic `base_dir` & `config_path` resolution (`PETIT_CONFIG_PATH > exe_dir > cwd`),
//!       resolving relative paths to absolute paths for `Engine` without mutating persisted
//!       `petit-kit.json` values.
//! - H2: Compile-isolated offline mock backend (`#[cfg(any(test, debug_assertions, feature = "mock"))]`),
//!       never exposed to JS API arguments or production release builds.
//! - H3: Unified JSON envelope (`{"ok":true,"data":...}` / `{"ok":false,"error":{code,message,detail}}`).
//! - H5: Read-only readiness probe & pre-start task validation reusing `petit-engine` validators.
//! - M5: Timeout on active stop marks `wedged = true` and fails closed on subsequent starts/saves.
//! - M7: Incremental `logsAfter(after_seq, limit)` using `LogRing::since_with_latest`.

#[cfg(any(test, debug_assertions, feature = "mock"))]
use crate::mock::{MockControl, MockEngineBackend, MockScenario, build_mock_runner};
use petit_engine::platform::emergency::{
    install_console_ctrl_emergency_handler, install_panic_emergency_hook,
    trigger_process_emergency_release,
};
use petit_engine::runtime::config::{
    DEFAULT_CONFIG_FILENAME, paths_conflict_for_calibration,
};
use petit_engine::runtime::{
    AppConfig, AssetPathOverrides, AssetPaths, DEFAULT_LOG_RING_CAPACITY, Engine, EngineError,
    EnginePhase, LogEntry, LogRing, LogRingLayer, RuntimeError, StopReason,
};
use petit_engine::tasks::TaskConfig;
use petit_engine::tasks::cooking::vision::CookingVision;
use petit_engine::tasks::fishing::calibration_path_beside;
use petit_engine::vision::onnx_pool::{
    ALL_COASTAL_MODELS, ALL_POND_MODELS, ModelSpec, validate_coastal_model_files,
    validate_pond_model_files,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;
use tracing_subscriber::EnvFilter;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

/// Bounded wait budget used by `stopTask()` (async).
pub const ASYNC_STOP_TIMEOUT: Duration = Duration::from_secs(3);
/// Bounded wait budget used by `stopSync()` (sync, fits safely within NSH's 200 ms quit budget).
pub const SYNC_STOP_TIMEOUT: Duration = Duration::from_millis(100);
/// Default / upper cap for log queries to prevent oversized JSON payloads.
pub const MAX_LOG_QUERY_LIMIT: usize = 512;

/// Global process-wide `LogRing` wired once to `tracing_subscriber` + `LogRingLayer` (without
/// `tracing-log`, avoiding any conflict with NSH's host `log::set_logger`).
pub fn global_log_ring() -> Arc<LogRing> {
    static GLOBAL_RING: OnceLock<Arc<LogRing>> = OnceLock::new();
    Arc::clone(GLOBAL_RING.get_or_init(|| {
        let ring = LogRing::new(DEFAULT_LOG_RING_CAPACITY);
        let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
        let _ = tracing_subscriber::registry()
            .with(filter)
            .with(LogRingLayer::new(Arc::clone(&ring)))
            .try_init();
        ring
    }))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackendKind {
    Live,
    Mock,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BridgeError {
    pub code: String,
    pub message: String,
    pub detail: Value,
}

impl BridgeError {
    pub fn new(code: impl Into<String>, message: impl Into<String>, detail: Value) -> Self {
        Self {
            code: code.into(),
            message: message.into(),
            detail,
        }
    }

    pub fn from_engine_error(err: EngineError) -> Self {
        let message = err.to_string();
        match serde_json::to_value(&err) {
            Ok(Value::Object(mut map)) => {
                let code = map
                    .remove("code")
                    .and_then(|v| v.as_str().map(ToOwned::to_owned))
                    .unwrap_or_else(|| "internal".to_string());
                let detail = map.remove("detail").unwrap_or(Value::Null);
                Self {
                    code,
                    message,
                    detail,
                }
            }
            _ => Self::new("internal", message, Value::Null),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Envelope<T> {
    Ok { ok: bool, data: T },
    Err { ok: bool, error: BridgeError },
}

impl<T: Serialize> Envelope<T> {
    pub fn ok(data: T) -> Self {
        Self::Ok { ok: true, data }
    }

    pub fn err(error: BridgeError) -> Self {
        Self::Err { ok: false, error }
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string(self).unwrap_or_else(|e| {
            format!(
                r#"{{"ok":false,"error":{{"code":"internal","message":"serialize envelope failed: {}","detail":null}}}}"#,
                e.to_string().replace('"', "'")
            )
        })
    }
}

pub fn err_json(error: BridgeError) -> String {
    Envelope::<Value>::err(error).to_json()
}

pub fn ok_json<T: Serialize>(data: T) -> String {
    Envelope::ok(data).to_json()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TaskKind {
    Cooking,
    Pond,
    Coastal,
}

impl TaskKind {
    pub fn parse(raw: &str) -> Result<Self, BridgeError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "cooking" => Ok(Self::Cooking),
            "pond" | "pond_fishing" => Ok(Self::Pond),
            "coastal" | "coastal_fishing" => Ok(Self::Coastal),
            other => Err(BridgeError::new(
                "invalid_json",
                format!("unsupported taskKind '{other}'; expected 'cooking', 'pond', or 'coastal'"),
                serde_json::json!({ "task_kind": other }),
            )),
        }
    }

    pub fn build_task_config(self, cfg: &AppConfig) -> TaskConfig {
        match self {
            Self::Cooking => TaskConfig::Cooking(cfg.cooking.clone()),
            Self::Pond => TaskConfig::PondFishing(cfg.pond.clone()),
            Self::Coastal => TaskConfig::CoastalFishing(cfg.coastal.clone()),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StatusSnapshotDto {
    pub phase: EnginePhase,
    pub estop_vk: u32,
    pub freeze_threshold_ms: u64,
    pub starting: bool,
    pub wedged: bool,
    pub backend: BackendKind,
    pub config_path: String,
    pub base_dir: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResolvedAssetsDto {
    pub templates_dir: String,
    pub models_dir: String,
    pub ort_dylib: Option<String>,
    pub calibration_path: Option<String>,
    pub diagnostics_dir: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoadConfigDto {
    pub config: AppConfig,
    pub config_path: String,
    pub base_dir: String,
    pub resolved_assets: ResolvedAssetsDto,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LogsDto {
    pub entries: Vec<LogEntry>,
    pub latest_seq: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StartTaskDto {
    pub run_id: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StopTaskDto {
    pub stopped: bool,
    pub timed_out: bool,
    pub wedged: bool,
    pub reason: Option<StopReason>,
    pub phase: EnginePhase,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EnsureDiagnosticsDirDto {
    pub path: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelFileProbeDto {
    pub name: String,
    pub path: String,
    pub exists: bool,
    pub non_empty: bool,
    pub size_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelPoolReadinessDto {
    pub dir: String,
    pub ready: bool,
    pub files: Vec<ModelFileProbeDto>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TemplatesReadinessDto {
    pub dir: String,
    pub embedded_core_count: usize,
    pub embedded_ready: bool,
    pub bag_full_path: String,
    pub bag_full_present: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OrtDylibReadinessDto {
    /// `"system_default"` | `"custom_ready"` | `"custom_missing"`
    pub status: String,
    pub path: Option<String>,
    pub ready: bool,
    pub detail: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PathStatusDto {
    pub path: Option<String>,
    pub exists: bool,
    pub conflict: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReadinessDto {
    pub templates: TemplatesReadinessDto,
    pub pond_models: ModelPoolReadinessDto,
    pub coastal_models: ModelPoolReadinessDto,
    pub ort_dylib: OrtDylibReadinessDto,
    pub calibration: PathStatusDto,
    pub diagnostics_dir: PathStatusDto,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValidationIssueDto {
    pub code: String,
    pub message: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskValidationDto {
    pub valid: bool,
    pub blockers: Vec<ValidationIssueDto>,
    pub warnings: Vec<ValidationIssueDto>,
}

/// Resolved startup paths (`base_dir` & `config_path`, both strictly absolute).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedBasePaths {
    pub base_dir: PathBuf,
    pub config_path: PathBuf,
}

/// Resolve `base_dir` and `config_path` with deterministic precedence:
/// 1. `PETIT_CONFIG_PATH` env var (relative paths resolved against `cwd`).
/// 2. `exe_dir` if `exe_dir/petit-kit.json` or `exe_dir/assets/` exists (Windows packaged launch).
/// 3. `cwd` (or repo root when `cwd` is `<repo>/app` without `assets/` while `<repo>/assets` &
///    `<repo>/engine` exist, covering `nsh run app` / `nsh test app`).
pub fn resolve_base_paths(
    env_config_path: Option<&str>,
    exe_dir: Option<&Path>,
    cwd: &Path,
) -> ResolvedBasePaths {
    if let Some(raw) = env_config_path.map(str::trim).filter(|s| !s.is_empty()) {
        let candidate = PathBuf::from(raw);
        let abs_cfg = if candidate.is_absolute() {
            candidate
        } else {
            cwd.join(candidate)
        };
        let base_dir = abs_cfg
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map(Path::to_path_buf)
            .unwrap_or_else(|| cwd.to_path_buf());
        return ResolvedBasePaths {
            base_dir,
            config_path: abs_cfg,
        };
    }

    if let Some(dir) = exe_dir {
        if dir.join(DEFAULT_CONFIG_FILENAME).is_file() || dir.join("assets").is_dir() {
            let abs_dir = if dir.is_absolute() {
                dir.to_path_buf()
            } else {
                cwd.join(dir)
            };
            return ResolvedBasePaths {
                config_path: abs_dir.join(DEFAULT_CONFIG_FILENAME),
                base_dir: abs_dir,
            };
        }
    }

    let base_dir = if cwd.file_name().and_then(|n| n.to_str()) == Some("app")
        && !cwd.join("assets").is_dir()
    {
        if let Some(parent) = cwd.parent() {
            if parent.join("assets").is_dir() && parent.join("engine").is_dir() {
                parent.to_path_buf()
            } else {
                cwd.to_path_buf()
            }
        } else {
            cwd.to_path_buf()
        }
    } else {
        cwd.to_path_buf()
    };

    ResolvedBasePaths {
        config_path: base_dir.join(DEFAULT_CONFIG_FILENAME),
        base_dir,
    }
}

pub fn resolve_path_against_base(base_dir: &Path, p: &Path) -> PathBuf {
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        base_dir.join(p)
    }
}

fn resolve_absolute_assets(
    base_dir: &Path,
    config_path: &Path,
    overrides: &AssetPathOverrides,
) -> (AssetPaths, Option<String>) {
    let raw = AssetPaths::resolve(overrides, base_dir);
    let mut abs = AssetPaths {
        templates_dir: resolve_path_against_base(base_dir, &raw.templates_dir),
        models_dir: resolve_path_against_base(base_dir, &raw.models_dir),
        ort_dylib: raw
            .ort_dylib
            .as_deref()
            .map(|p| resolve_path_against_base(base_dir, p)),
        calibration_path: None,
    };
    match abs.clone().try_with_config_path(config_path) {
        Ok(updated) => (updated, None),
        Err(err) => {
            abs.calibration_path = None;
            (abs, Some(err.to_string()))
        }
    }
}

fn engine_config_with_abs_paths(config: &AppConfig, base_dir: &Path) -> AppConfig {
    let mut resolved = config.clone();
    resolved.diagnostics_dir = resolve_path_against_base(base_dir, &config.diagnostics_dir);
    resolved
}

fn is_idle_or_stopped(phase: &EnginePhase) -> bool {
    matches!(phase, EnginePhase::Idle | EnginePhase::Stopped { .. })
}

fn is_active_phase(phase: &EnginePhase) -> bool {
    matches!(
        phase,
        EnginePhase::Preflight | EnginePhase::Running { .. } | EnginePhase::Stopping
    )
}

#[cfg(any(test, debug_assertions, feature = "mock"))]
fn mock_env_enabled() -> bool {
    std::env::var("PETIT_BRIDGE_MOCK")
        .map(|v| {
            let trimmed = v.trim();
            trimmed == "1" || trimmed.eq_ignore_ascii_case("true")
        })
        .unwrap_or(false)
}

struct BridgeState {
    engine: Arc<Engine>,
    log_ring: Arc<LogRing>,
    config: AppConfig,
    config_path: PathBuf,
    base_dir: PathBuf,
    assets: AssetPaths,
    asset_overrides: AssetPathOverrides,
    path_conflict: Option<String>,
    starting: bool,
    wedged: bool,
    backend_kind: BackendKind,
    #[cfg(any(test, debug_assertions, feature = "mock"))]
    mock_control: Option<Arc<MockControl>>,
}

impl BridgeState {
    fn rebuild_idle_engine(&self, config: &AppConfig, assets: &AssetPaths) -> Arc<Engine> {
        let engine_cfg = engine_config_with_abs_paths(config, &self.base_dir);
        #[cfg(any(test, debug_assertions, feature = "mock"))]
        if let Some(ref ctrl) = self.mock_control {
            let backend = Arc::new(MockEngineBackend::new(Arc::clone(ctrl)));
            let runner = build_mock_runner(Arc::clone(ctrl));
            return Arc::new(Engine::with_backend(
                engine_cfg,
                assets.clone(),
                backend,
                Arc::clone(&self.log_ring),
                runner,
            ));
        }
        Arc::new(Engine::new_with_log_ring(
            engine_cfg,
            assets.clone(),
            Arc::clone(&self.log_ring),
        ))
    }

    fn load_config_dto(&self) -> LoadConfigDto {
        let abs_diag = resolve_path_against_base(&self.base_dir, &self.config.diagnostics_dir);
        LoadConfigDto {
            config: self.config.clone(),
            config_path: self.config_path.to_string_lossy().into_owned(),
            base_dir: self.base_dir.to_string_lossy().into_owned(),
            resolved_assets: ResolvedAssetsDto {
                templates_dir: self.assets.templates_dir.to_string_lossy().into_owned(),
                models_dir: self.assets.models_dir.to_string_lossy().into_owned(),
                ort_dylib: self
                    .assets
                    .ort_dylib
                    .as_ref()
                    .map(|p| p.to_string_lossy().into_owned()),
                calibration_path: self
                    .assets
                    .calibration_path
                    .as_ref()
                    .map(|p| p.to_string_lossy().into_owned()),
                diagnostics_dir: abs_diag.to_string_lossy().into_owned(),
            },
        }
    }

    fn reject_if_not_mutable(&self) -> Result<(), BridgeError> {
        if self.wedged {
            return Err(BridgeError::new(
                "engine_wedged",
                "engine worker timed out during stop and is wedged; restart the app before starting or modifying configuration",
                Value::Null,
            ));
        }
        if self.starting {
            return Err(BridgeError::new(
                "engine_busy",
                "engine startup is already in progress",
                serde_json::json!({ "starting": true }),
            ));
        }
        let phase = self.engine.status_snapshot().phase;
        if !is_idle_or_stopped(&phase) {
            return Err(BridgeError::new(
                "engine_busy",
                "engine is currently active; stop the task before modifying configuration or starting another run",
                serde_json::to_value(&phase).unwrap_or(Value::Null),
            ));
        }
        Ok(())
    }
}

/// RAII guard resetting `BridgeState::starting = false` even on error, cancellation, or panic.
pub struct StartingResetGuard {
    state: Arc<Mutex<BridgeState>>,
}

impl Drop for StartingResetGuard {
    fn drop(&mut self) {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.starting = false;
    }
}

/// Prepared non-blocking start payload returned by [`PetitBridgeCore::prepare_start_task`].
pub struct PreparedStart {
    pub engine: Arc<Engine>,
    pub task: TaskConfig,
    pub guard: StartingResetGuard,
}

/// Snapshot of config + paths for read-only blocking probes (`refreshReadiness` / `validateTask`).
pub struct ProbeContext {
    pub config: AppConfig,
    pub config_path: PathBuf,
    pub base_dir: PathBuf,
    pub assets: AssetPaths,
    pub path_conflict: Option<String>,
    pub wedged: bool,
}

/// Pure-Rust bridge core wrapped by `nsh_core`'s `#[class] PetitBridge`.
pub struct PetitBridgeCore {
    state: Arc<Mutex<BridgeState>>,
}

impl PetitBridgeCore {
    /// Production constructor honoring `PETIT_CONFIG_PATH > exe_dir > cwd` and compile-isolated
    /// `PETIT_BRIDGE_MOCK=1` (in debug/test/`mock`-feature builds only).
    pub fn new() -> Self {
        install_panic_emergency_hook();
        install_console_ctrl_emergency_handler();

        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        let exe_dir = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(Path::to_path_buf));
        let env_cfg = std::env::var("PETIT_CONFIG_PATH").ok();
        let resolved = resolve_base_paths(env_cfg.as_deref(), exe_dir.as_deref(), &cwd);

        let log_ring = global_log_ring();

        #[cfg(any(test, debug_assertions, feature = "mock"))]
        if mock_env_enabled() {
            let scenario = MockScenario::from_env();
            let control = MockControl::new(scenario);
            return Self::build_internal(
                resolved,
                AssetPathOverrides::default(),
                log_ring,
                BackendKind::Mock,
                Some(control),
            );
        }

        Self::build_internal(
            resolved,
            AssetPathOverrides::default(),
            log_ring,
            BackendKind::Live,
            #[cfg(any(test, debug_assertions, feature = "mock"))]
            None,
        )
    }

    #[cfg(test)]
    pub(crate) fn new_live_for_test(
        base_dir: PathBuf,
        config_path: PathBuf,
        overrides: AssetPathOverrides,
        log_ring: Arc<LogRing>,
    ) -> Self {
        install_panic_emergency_hook();
        install_console_ctrl_emergency_handler();
        Self::build_internal(
            ResolvedBasePaths {
                base_dir,
                config_path,
            },
            overrides,
            log_ring,
            BackendKind::Live,
            None,
        )
    }

    #[cfg(test)]
    pub(crate) fn new_mock_for_test(
        base_dir: PathBuf,
        config_path: PathBuf,
        overrides: AssetPathOverrides,
        log_ring: Arc<LogRing>,
        control: Arc<MockControl>,
    ) -> Self {
        install_panic_emergency_hook();
        install_console_ctrl_emergency_handler();
        Self::build_internal(
            ResolvedBasePaths {
                base_dir,
                config_path,
            },
            overrides,
            log_ring,
            BackendKind::Mock,
            Some(control),
        )
    }

    fn build_internal(
        resolved: ResolvedBasePaths,
        asset_overrides: AssetPathOverrides,
        log_ring: Arc<LogRing>,
        backend_kind: BackendKind,
        #[cfg(any(test, debug_assertions, feature = "mock"))] mock_control: Option<Arc<MockControl>>,
    ) -> Self {
        let config = match AppConfig::load_or_default(&resolved.config_path) {
            Ok(cfg) => cfg,
            Err(err) => {
                tracing::error!(
                    path = %resolved.config_path.display(),
                    error = %err,
                    "failed to load petit-kit.json on bridge startup; falling back to defaults"
                );
                AppConfig::default()
            }
        };

        let (assets, path_conflict) =
            resolve_absolute_assets(&resolved.base_dir, &resolved.config_path, &asset_overrides);
        let engine_cfg = engine_config_with_abs_paths(&config, &resolved.base_dir);

        let engine = {
            #[cfg(any(test, debug_assertions, feature = "mock"))]
            {
                if let Some(ref ctrl) = mock_control {
                    let backend = Arc::new(MockEngineBackend::new(Arc::clone(ctrl)));
                    let runner = build_mock_runner(Arc::clone(ctrl));
                    Arc::new(Engine::with_backend(
                        engine_cfg,
                        assets.clone(),
                        backend,
                        Arc::clone(&log_ring),
                        runner,
                    ))
                } else {
                    Arc::new(Engine::new_with_log_ring(
                        engine_cfg,
                        assets.clone(),
                        Arc::clone(&log_ring),
                    ))
                }
            }
            #[cfg(not(any(test, debug_assertions, feature = "mock")))]
            {
                Arc::new(Engine::new_with_log_ring(
                    engine_cfg,
                    assets.clone(),
                    Arc::clone(&log_ring),
                ))
            }
        };

        Self {
            state: Arc::new(Mutex::new(BridgeState {
                engine,
                log_ring,
                config,
                config_path: resolved.config_path,
                base_dir: resolved.base_dir,
                assets,
                asset_overrides,
                path_conflict,
                starting: false,
                wedged: false,
                backend_kind,
                #[cfg(any(test, debug_assertions, feature = "mock"))]
                mock_control,
            })),
        }
    }

    /// Synchronous status snapshot JSON envelope.
    pub fn status_snapshot_json(&self) -> String {
        let guard = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let snap = guard.engine.status_snapshot();
        ok_json(StatusSnapshotDto {
            phase: snap.phase,
            estop_vk: snap.estop_vk,
            freeze_threshold_ms: snap.freeze_threshold_ms,
            starting: guard.starting,
            wedged: guard.wedged,
            backend: guard.backend_kind,
            config_path: guard.config_path.to_string_lossy().into_owned(),
            base_dir: guard.base_dir.to_string_lossy().into_owned(),
        })
    }

    /// Synchronous config + resolved paths JSON envelope.
    pub fn load_config_json(&self) -> String {
        let guard = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        ok_json(guard.load_config_dto())
    }

    /// Synchronous incremental log pull (`seq > after_seq`, ascending order, capped at `limit`).
    pub fn logs_after_json(&self, after_seq: u64, limit: u32) -> String {
        let ring = {
            let guard = self
                .state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            Arc::clone(&guard.log_ring)
        };
        let capped = (limit as usize).min(MAX_LOG_QUERY_LIMIT);
        let (entries, latest_seq) = ring.since_with_latest(after_seq, capped);
        ok_json(LogsDto {
            entries,
            latest_seq,
        })
    }

    /// Synchronous recent log pull (compat narrow API).
    pub fn recent_logs_json(&self, limit: u32) -> String {
        self.logs_after_json(0, limit)
    }

    /// Synchronously save a validated `AppConfig` atomically and rebuild the idle `Engine`
    /// preserving the shared `Arc<LogRing>`. Rejected when `starting || wedged || active`.
    pub fn save_config_json(&self, config_json: &str) -> String {
        let new_cfg: AppConfig = match serde_json::from_str(config_json) {
            Ok(cfg) => cfg,
            Err(err) => {
                return err_json(BridgeError::new(
                    "invalid_json",
                    format!("invalid AppConfig JSON: {err}"),
                    Value::Null,
                ));
            }
        };
        self.apply_config_update(new_cfg)
    }

    /// Synchronously reset `AppConfig` to defaults, persist atomically, and rebuild the idle
    /// `Engine` preserving the shared `Arc<LogRing>`. Rejected when `starting || wedged || active`.
    pub fn reset_config_json(&self) -> String {
        self.apply_config_update(AppConfig::default())
    }

    fn apply_config_update(&self, new_cfg: AppConfig) -> String {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Err(err) = guard.reject_if_not_mutable() {
            return err_json(err);
        }

        let (assets, conflict) = resolve_absolute_assets(
            &guard.base_dir,
            &guard.config_path,
            &guard.asset_overrides,
        );
        if let Some(msg) = conflict {
            guard.path_conflict = Some(msg.clone());
            return err_json(BridgeError::new("path_conflict", msg, Value::Null));
        }

        if let Err(err) = new_cfg.save(&guard.config_path) {
            return err_json(BridgeError::new(
                "config_io",
                err.to_string(),
                serde_json::json!({ "config_path": guard.config_path.to_string_lossy() }),
            ));
        }

        let rebuilt = guard.rebuild_idle_engine(&new_cfg, &assets);
        guard.config = new_cfg;
        guard.assets = assets;
        guard.path_conflict = None;
        guard.engine = rebuilt;
        ok_json(guard.load_config_dto())
    }

    /// Resolve `diagnostics_dir` against `base_dir`, `create_dir_all`, and return the absolute path.
    pub fn ensure_diagnostics_dir_json(&self) -> String {
        let abs_dir = {
            let guard = self
                .state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            resolve_path_against_base(&guard.base_dir, &guard.config.diagnostics_dir)
        };
        if let Err(err) = fs::create_dir_all(&abs_dir) {
            return err_json(BridgeError::new(
                "io_error",
                format!("create diagnostics_dir {}: {err}", abs_dir.display()),
                serde_json::json!({ "path": abs_dir.to_string_lossy() }),
            ));
        }
        ok_json(EnsureDiagnosticsDirDto {
            path: abs_dir.to_string_lossy().into_owned(),
        })
    }

    /// Step 1 of `startTask`: validate, optionally save & rebuild idle `Engine`, set `starting = true`,
    /// clone `Arc<Engine>`, and release `BridgeState` lock BEFORE calling `Engine::start`.
    pub fn prepare_start_task(
        &self,
        task_kind_raw: &str,
        config_json: Option<&str>,
    ) -> Result<PreparedStart, BridgeError> {
        let task_kind = TaskKind::parse(task_kind_raw)?;
        let parsed_cfg = match config_json.map(str::trim).filter(|s| !s.is_empty()) {
            Some(raw) => Some(serde_json::from_str::<AppConfig>(raw).map_err(|err| {
                BridgeError::new(
                    "invalid_json",
                    format!("invalid AppConfig JSON: {err}"),
                    Value::Null,
                )
            })?),
            None => None,
        };

        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.reject_if_not_mutable()?;

        if let Some(new_cfg) = parsed_cfg {
            let (assets, conflict) = resolve_absolute_assets(
                &guard.base_dir,
                &guard.config_path,
                &guard.asset_overrides,
            );
            if let Some(msg) = conflict {
                guard.path_conflict = Some(msg.clone());
                return Err(BridgeError::new("path_conflict", msg, Value::Null));
            }
            if let Err(err) = new_cfg.save(&guard.config_path) {
                return Err(BridgeError::new(
                    "config_io",
                    err.to_string(),
                    serde_json::json!({ "config_path": guard.config_path.to_string_lossy() }),
                ));
            }
            let rebuilt = guard.rebuild_idle_engine(&new_cfg, &assets);
            guard.config = new_cfg;
            guard.assets = assets;
            guard.path_conflict = None;
            guard.engine = rebuilt;
        } else if let Some(ref msg) = guard.path_conflict {
            return Err(BridgeError::new("path_conflict", msg.clone(), Value::Null));
        }

        let task = task_kind.build_task_config(&guard.config);
        guard.starting = true;
        let engine = Arc::clone(&guard.engine);
        drop(guard);

        Ok(PreparedStart {
            engine,
            task,
            guard: StartingResetGuard {
                state: Arc::clone(&self.state),
            },
        })
    }

    /// Execute the blocking `Engine::start` step on a worker/blocking thread.
    pub fn execute_prepared_start(prepared: PreparedStart) -> String {
        let PreparedStart {
            engine,
            task,
            guard: _reset_guard,
        } = prepared;
        match engine.start(task) {
            Ok(run_id) => ok_json(StartTaskDto { run_id }),
            Err(err) => err_json(BridgeError::from_engine_error(err)),
        }
    }

    /// Convenience blocking start helper for pure-Rust tests.
    #[cfg(test)]
    pub fn start_task_blocking(&self, task_kind: &str, config_json: Option<&str>) -> String {
        match self.prepare_start_task(task_kind, config_json) {
            Ok(prepared) => Self::execute_prepared_start(prepared),
            Err(err) => err_json(err),
        }
    }

    /// Execute bounded stop (`timeout`) without holding `BridgeState` lock.
    /// Marks `wedged = true` if an active run timed out without reaching `Stopped`.
    pub fn stop_with_budget_json(&self, timeout: Duration, trigger_process_release: bool) -> String {
        let (engine, was_active) = {
            let guard = self
                .state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let phase = guard.engine.status_snapshot().phase;
            let active = guard.starting || is_active_phase(&phase);
            (Arc::clone(&guard.engine), active)
        };

        if trigger_process_release && was_active {
            // Lock-free process-wide whitelist release ensures physical release even if the
            // engine is still in `Preflight` before `start_capture_and_safety` registered I/O.
            trigger_process_emergency_release();
        }

        let reason = engine.stop_with_timeout(timeout);
        let after_phase = engine.status_snapshot().phase;
        let timed_out = was_active && reason.is_none() && !is_idle_or_stopped(&after_phase);

        let wedged = {
            let mut guard = self
                .state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if timed_out {
                guard.wedged = true;
            }
            guard.wedged
        };

        let stopped = reason.is_some() || is_idle_or_stopped(&after_phase);
        ok_json(StopTaskDto {
            stopped,
            timed_out,
            wedged,
            reason,
            phase: after_phase,
        })
    }

    /// Synchronous bounded stop dedicated to `Application.on("quit")` / window close
    /// (guaranteed to stay safely inside NSH's 200 ms quit budget).
    pub fn stop_sync_json(&self) -> String {
        self.stop_with_budget_json(SYNC_STOP_TIMEOUT, true)
    }

    /// Snapshot current config/paths under lock for read-only blocking probes.
    pub fn probe_context(&self) -> ProbeContext {
        let guard = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        ProbeContext {
            config: guard.config.clone(),
            config_path: guard.config_path.clone(),
            base_dir: guard.base_dir.clone(),
            assets: guard.assets.clone(),
            path_conflict: guard.path_conflict.clone(),
            wedged: guard.wedged,
        }
    }

    /// Read-only readiness check (ZERO ONNX initialization, ZERO disk writes).
    pub fn compute_readiness_json(ctx: ProbeContext) -> String {
        let bag_full_path = ctx
            .assets
            .templates_dir
            .join("cooking")
            .join("cook_bag_full.png");
        let (embedded_core_count, embedded_ready, bag_full_present) =
            match CookingVision::from_templates_dir(&ctx.assets.templates_dir) {
                Ok(v) => (v.embedded_template_count(), true, v.has_bag_full_template()),
                Err(_) => (10, false, bag_full_path.is_file()),
            };

        let pond_models = probe_model_pool(
            &ctx.assets.models_dir,
            &ALL_POND_MODELS,
            validate_pond_model_files(&ctx.assets.models_dir),
        );
        let coastal_models = probe_model_pool(
            &ctx.assets.models_dir,
            &ALL_COASTAL_MODELS,
            validate_coastal_model_files(&ctx.assets.models_dir),
        );

        let ort_dylib = match &ctx.assets.ort_dylib {
            None => OrtDylibReadinessDto {
                status: "system_default".into(),
                path: None,
                ready: true,
                detail: Some(
                    "Using system/default ONNX Runtime library resolution (no custom override set)"
                        .into(),
                ),
            },
            Some(path) if path.is_file() => OrtDylibReadinessDto {
                status: "custom_ready".into(),
                path: Some(path.to_string_lossy().into_owned()),
                ready: true,
                detail: None,
            },
            Some(path) => OrtDylibReadinessDto {
                status: "custom_missing".into(),
                path: Some(path.to_string_lossy().into_owned()),
                ready: false,
                detail: Some(format!(
                    "configured ort_dylib file not found: {}",
                    path.display()
                )),
            },
        };

        let cal_default = calibration_path_beside(&ctx.config_path);
        let cal_conflict = ctx.path_conflict.clone().or_else(|| {
            if paths_conflict_for_calibration(&ctx.config_path, &cal_default) {
                Some(format!(
                    "config path '{}' conflicts with calibration path '{}'",
                    ctx.config_path.display(),
                    cal_default.display()
                ))
            } else {
                None
            }
        });
        let calibration = PathStatusDto {
            path: ctx
                .assets
                .calibration_path
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned()),
            exists: ctx
                .assets
                .calibration_path
                .as_ref()
                .is_some_and(|p| p.is_file()),
            conflict: cal_conflict,
        };

        let abs_diag = resolve_path_against_base(&ctx.base_dir, &ctx.config.diagnostics_dir);
        let diagnostics_dir = PathStatusDto {
            path: Some(abs_diag.to_string_lossy().into_owned()),
            exists: abs_diag.is_dir(),
            conflict: None,
        };

        ok_json(ReadinessDto {
            templates: TemplatesReadinessDto {
                dir: ctx.assets.templates_dir.to_string_lossy().into_owned(),
                embedded_core_count,
                embedded_ready,
                bag_full_path: bag_full_path.to_string_lossy().into_owned(),
                bag_full_present,
            },
            pond_models,
            coastal_models,
            ort_dylib,
            calibration,
            diagnostics_dir,
        })
    }

    /// Read-only task validation reusing `petit-engine`'s `validate_prestart` and model-file
    /// validators so PR-10b TSX never duplicates business rules.
    pub fn compute_validate_task_json(
        ctx: ProbeContext,
        task_kind_raw: &str,
        config_json: Option<&str>,
    ) -> String {
        let task_kind = match TaskKind::parse(task_kind_raw) {
            Ok(k) => k,
            Err(err) => return err_json(err),
        };
        let cfg = match config_json.map(str::trim).filter(|s| !s.is_empty()) {
            Some(raw) => match serde_json::from_str::<AppConfig>(raw) {
                Ok(parsed) => parsed,
                Err(err) => {
                    return err_json(BridgeError::new(
                        "invalid_json",
                        format!("invalid AppConfig JSON: {err}"),
                        Value::Null,
                    ));
                }
            },
            None => ctx.config.clone(),
        };

        let mut blockers: Vec<ValidationIssueDto> = Vec::new();
        let mut warnings: Vec<ValidationIssueDto> = Vec::new();

        if ctx.wedged {
            blockers.push(ValidationIssueDto {
                code: "engine_wedged".into(),
                message: "engine worker timed out during stop; restart the app before starting"
                    .into(),
            });
        }
        if let Some(ref conflict) = ctx.path_conflict {
            blockers.push(ValidationIssueDto {
                code: "path_conflict".into(),
                message: conflict.clone(),
            });
        }

        match task_kind {
            TaskKind::Cooking => {
                match petit_engine::tasks::cooking::validate_prestart(&cfg.cooking, &ctx.assets) {
                    Ok(vision) => {
                        if !vision.has_bag_full_template() {
                            warnings.push(ValidationIssueDto {
                                code: "bag_full_template_missing".into(),
                                message: "未检测到 cook_bag_full.png，运行期仅依赖连续无奖励两轮兜底停机。".into(),
                            });
                        }
                    }
                    Err(RuntimeError::SafetyStop { code, message }) => {
                        blockers.push(ValidationIssueDto { code, message });
                    }
                    Err(err) => {
                        blockers.push(ValidationIssueDto {
                            code: "cooking_prestart_failed".into(),
                            message: err.to_string(),
                        });
                    }
                }
            }
            TaskKind::Pond => {
                if let Err(err) = petit_engine::tasks::pond::validate_prestart(&cfg.pond) {
                    blockers.push(ValidationIssueDto {
                        code: "unbounded_run".into(),
                        message: err.to_string(),
                    });
                }
                if let Err(err) = validate_pond_model_files(&ctx.assets.models_dir) {
                    blockers.push(ValidationIssueDto {
                        code: "model_files_missing".into(),
                        message: err.to_string(),
                    });
                }
                check_ort_dylib_blocker(&ctx.assets, &mut blockers);
            }
            TaskKind::Coastal => {
                if let Err(err) = petit_engine::tasks::coastal::validate_prestart(&cfg.coastal) {
                    blockers.push(ValidationIssueDto {
                        code: "unbounded_run".into(),
                        message: err.to_string(),
                    });
                }
                if let Err(err) = validate_coastal_model_files(&ctx.assets.models_dir) {
                    blockers.push(ValidationIssueDto {
                        code: "model_files_missing".into(),
                        message: err.to_string(),
                    });
                }
                check_ort_dylib_blocker(&ctx.assets, &mut blockers);
            }
        }

        ok_json(TaskValidationDto {
            valid: blockers.is_empty(),
            blockers,
            warnings,
        })
    }
}

fn check_ort_dylib_blocker(assets: &AssetPaths, blockers: &mut Vec<ValidationIssueDto>) {
    // `ort_dylib == None` means system/default resolution and is NEVER an error.
    if let Some(ref path) = assets.ort_dylib {
        if !path.is_file() {
            blockers.push(ValidationIssueDto {
                code: "ort_dylib_missing".into(),
                message: format!("configured ort_dylib file not found: {}", path.display()),
            });
        }
    }
}

fn probe_model_pool(
    models_dir: &Path,
    specs: &[ModelSpec],
    validation: Result<(), petit_engine::vision::VisionError>,
) -> ModelPoolReadinessDto {
    let files = specs
        .iter()
        .map(|spec| {
            let full = models_dir.join(spec.rel_path);
            let (exists, non_empty, size_bytes) = match fs::metadata(&full) {
                Ok(meta) if meta.is_file() => (true, meta.len() > 0, meta.len()),
                _ => (false, false, 0),
            };
            ModelFileProbeDto {
                name: spec.name.to_string(),
                path: full.to_string_lossy().into_owned(),
                exists,
                non_empty,
                size_bytes,
            }
        })
        .collect();

    ModelPoolReadinessDto {
        dir: models_dir.to_string_lossy().into_owned(),
        ready: validation.is_ok(),
        files,
        error: validation.err().map(|e| e.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;
    use std::thread;
    use std::time::{Instant, SystemTime, UNIX_EPOCH};

    static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

    fn temp_workspace(prefix: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let seq = TEST_DIR_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "petit_bridge_{prefix}_{}_{nanos}_{seq}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn parse_json(raw: &str) -> Value {
        serde_json::from_str(raw).expect("bridge output must be valid JSON")
    }

    fn make_valid_cooking_config_json() -> String {
        let mut cfg = AppConfig::default();
        cfg.cooking.max_rounds = 3;
        serde_json::to_string(&cfg).unwrap()
    }

    #[test]
    fn c1_c2_preflight_hold_blocks_concurrent_start_and_config_mutations_and_is_interruptible() {
        let dir = temp_workspace("c1_c2");
        let cfg_path = dir.join("petit-kit.json");
        let ctrl = MockControl::new(MockScenario::PreflightHold);
        let core = Arc::new(PetitBridgeCore::new_mock_for_test(
            dir.clone(),
            cfg_path.clone(),
            AssetPathOverrides::default(),
            LogRing::new(64),
            Arc::clone(&ctrl),
        ));

        let core_bg = Arc::clone(&core);
        let cfg_json = make_valid_cooking_config_json();
        let start_handle = thread::spawn(move || {
            core_bg.start_task_blocking("cooking", Some(&cfg_json))
        });

        assert!(
            ctrl.wait_preflight_entered(Duration::from_secs(2)),
            "mock preflight_hold should enter Preflight"
        );

        // C2: statusSnapshot() returns immediately with Preflight & starting == true.
        let snap = parse_json(&core.status_snapshot_json());
        assert_eq!(snap["ok"], true);
        assert_eq!(snap["data"]["phase"]["kind"], "preflight");
        assert_eq!(snap["data"]["starting"], true);
        assert_eq!(snap["data"]["wedged"], false);
        assert_eq!(snap["data"]["backend"], "mock");

        // C1: saveConfig, resetConfig, and a second startTask MUST all be rejected with engine_busy.
        let save_res = parse_json(&core.save_config_json(&make_valid_cooking_config_json()));
        assert_eq!(save_res["ok"], false);
        assert_eq!(save_res["error"]["code"], "engine_busy");

        let reset_res = parse_json(&core.reset_config_json());
        assert_eq!(reset_res["ok"], false);
        assert_eq!(reset_res["error"]["code"], "engine_busy");

        let dup_start = parse_json(&core.start_task_blocking("cooking", None));
        assert_eq!(dup_start["ok"], false);
        assert_eq!(dup_start["error"]["code"], "engine_busy");

        // C2: concurrent stopTask wakes preflight immediately and finishes cleanly.
        let t_stop = Instant::now();
        let stop_res = parse_json(&core.stop_with_budget_json(ASYNC_STOP_TIMEOUT, false));
        assert_eq!(stop_res["ok"], true);
        assert_eq!(stop_res["data"]["stopped"], true);
        assert_eq!(stop_res["data"]["timed_out"], false);
        assert_eq!(stop_res["data"]["wedged"], false);
        assert!(
            t_stop.elapsed() < Duration::from_millis(500),
            "stopTask should wake Preflight promptly"
        );

        let start_res = parse_json(&start_handle.join().unwrap());
        assert_eq!(start_res["ok"], false);
        assert_eq!(start_res["error"]["code"], "stopped");

        // After clean stop, starting resets to false and config mutation succeeds again.
        let snap_after = parse_json(&core.status_snapshot_json());
        assert_eq!(snap_after["data"]["starting"], false);
        assert_eq!(snap_after["data"]["wedged"], false);
        let save_after = parse_json(&core.save_config_json(&make_valid_cooking_config_json()));
        assert_eq!(save_after["ok"], true);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn c3_stop_sync_bounded_in_running_preflight_and_wedged_with_emergency_release() {
        // 1. Running scenario: stopSync returns < 150ms, calls emergency_release_all, not wedged.
        {
            let dir = temp_workspace("c3_running");
            let ctrl = MockControl::new(MockScenario::RunningHold);
            let core = PetitBridgeCore::new_mock_for_test(
                dir.clone(),
                dir.join("petit-kit.json"),
                AssetPathOverrides::default(),
                LogRing::new(64),
                Arc::clone(&ctrl),
            );
            let start_res = parse_json(&core.start_task_blocking(
                "cooking",
                Some(&make_valid_cooking_config_json()),
            ));
            assert_eq!(start_res["ok"], true);
            assert!(ctrl.wait_running_entered(Duration::from_secs(2)));

            let rel_before = ctrl.release_count();
            let t0 = Instant::now();
            let stop_res = parse_json(&core.stop_sync_json());
            let elapsed = t0.elapsed();
            assert!(
                elapsed < Duration::from_millis(150),
                "stopSync in Running must complete < 150ms, took {elapsed:?}"
            );
            assert_eq!(stop_res["ok"], true);
            assert_eq!(stop_res["data"]["stopped"], true);
            assert_eq!(stop_res["data"]["wedged"], false);
            assert!(
                ctrl.release_count() > rel_before,
                "stopSync in Running must invoke emergency_release_all"
            );
            let _ = fs::remove_dir_all(&dir);
        }

        // 2. Preflight scenario: stopSync returns < 150ms, triggers emergency release, not wedged.
        {
            let dir = temp_workspace("c3_preflight");
            let ctrl = MockControl::new(MockScenario::PreflightHold);
            let core = Arc::new(PetitBridgeCore::new_mock_for_test(
                dir.clone(),
                dir.join("petit-kit.json"),
                AssetPathOverrides::default(),
                LogRing::new(64),
                Arc::clone(&ctrl),
            ));
            let core_bg = Arc::clone(&core);
            let cfg_json = make_valid_cooking_config_json();
            let start_handle = thread::spawn(move || {
                core_bg.start_task_blocking("cooking", Some(&cfg_json))
            });
            assert!(ctrl.wait_preflight_entered(Duration::from_secs(2)));

            let rel_before = ctrl.release_count();
            let t0 = Instant::now();
            let stop_res = parse_json(&core.stop_sync_json());
            let elapsed = t0.elapsed();
            assert!(
                elapsed < Duration::from_millis(150),
                "stopSync in Preflight must complete < 150ms, took {elapsed:?}"
            );
            assert_eq!(stop_res["ok"], true);
            assert_eq!(stop_res["data"]["stopped"], true);
            assert_eq!(stop_res["data"]["wedged"], false);
            assert!(
                ctrl.release_count() > rel_before,
                "stopSync in Preflight must invoke emergency_release_all"
            );
            let _ = start_handle.join().unwrap();
            let _ = fs::remove_dir_all(&dir);
        }

        // 3. Wedged scenario: stopSync returns < 150ms, invokes emergency_release_all, marks
        //    wedged = true, and blocks subsequent startTask / saveConfig with engine_wedged.
        {
            let dir = temp_workspace("c3_wedged");
            let ctrl = MockControl::new(MockScenario::Wedged);
            let core = PetitBridgeCore::new_mock_for_test(
                dir.clone(),
                dir.join("petit-kit.json"),
                AssetPathOverrides::default(),
                LogRing::new(64),
                Arc::clone(&ctrl),
            );
            let start_res = parse_json(&core.start_task_blocking(
                "cooking",
                Some(&make_valid_cooking_config_json()),
            ));
            assert_eq!(start_res["ok"], true);
            assert!(ctrl.wait_running_entered(Duration::from_secs(2)));

            let rel_before = ctrl.release_count();
            let t0 = Instant::now();
            let stop_res = parse_json(&core.stop_sync_json());
            let elapsed = t0.elapsed();
            assert!(
                elapsed < Duration::from_millis(150),
                "stopSync in Wedged must return within 150ms, took {elapsed:?}"
            );
            assert_eq!(stop_res["ok"], true);
            assert_eq!(stop_res["data"]["timed_out"], true);
            assert_eq!(stop_res["data"]["wedged"], true);
            assert!(
                ctrl.release_count() > rel_before,
                "stopSync in Wedged must still invoke emergency_release_all"
            );

            let snap = parse_json(&core.status_snapshot_json());
            assert_eq!(snap["data"]["wedged"], true);

            let start_blocked = parse_json(&core.start_task_blocking("cooking", None));
            assert_eq!(start_blocked["ok"], false);
            assert_eq!(start_blocked["error"]["code"], "engine_wedged");

            let save_blocked =
                parse_json(&core.save_config_json(&make_valid_cooking_config_json()));
            assert_eq!(save_blocked["ok"], false);
            assert_eq!(save_blocked["error"]["code"], "engine_wedged");

            // Unblock the detached mock worker cleanly before test exits.
            ctrl.unblock_wedged();
            let _ = fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn c4_relative_paths_resolve_against_base_dir_without_mutating_persisted_json() {
        let dir = temp_workspace("c4_paths");
        let cfg_path = dir.join("petit-kit.json");

        // Verify base_dir precedence: PETIT_CONFIG_PATH > exe_dir > cwd.
        let fake_exe = dir.join("pkg");
        fs::create_dir_all(fake_exe.join("assets")).unwrap();
        let fake_cwd = dir.join("cwd");
        fs::create_dir_all(&fake_cwd).unwrap();

        let from_env = resolve_base_paths(
            Some("custom/petit-kit.json"),
            Some(&fake_exe),
            &fake_cwd,
        );
        assert_eq!(from_env.config_path, fake_cwd.join("custom/petit-kit.json"));
        assert_eq!(from_env.base_dir, fake_cwd.join("custom"));

        let from_exe = resolve_base_paths(None, Some(&fake_exe), &fake_cwd);
        assert_eq!(from_exe.base_dir, fake_exe);
        assert_eq!(from_exe.config_path, fake_exe.join("petit-kit.json"));

        let from_cwd = resolve_base_paths(None, None, &fake_cwd);
        assert_eq!(from_cwd.base_dir, fake_cwd);
        assert_eq!(from_cwd.config_path, fake_cwd.join("petit-kit.json"));

        // Persist config with relative diagnostics_dir ("rel_diag") and relative models_dir override.
        let overrides = AssetPathOverrides {
            templates_dir: Some(PathBuf::from("rel_assets/templates")),
            models_dir: Some(PathBuf::from("rel_assets/models")),
            ort_dylib: None,
        };
        let core = PetitBridgeCore::new_live_for_test(
            dir.clone(),
            cfg_path.clone(),
            overrides,
            LogRing::new(32),
        );

        let mut cfg = AppConfig::default();
        cfg.diagnostics_dir = PathBuf::from("rel_diag");
        cfg.cooking.max_rounds = 4;
        let saved = parse_json(&core.save_config_json(&serde_json::to_string(&cfg).unwrap()));
        assert_eq!(saved["ok"], true);
        assert_eq!(saved["data"]["config"]["diagnostics_dir"], "rel_diag");
        assert_eq!(
            saved["data"]["resolved_assets"]["diagnostics_dir"],
            dir.join("rel_diag").to_string_lossy().as_ref()
        );
        assert_eq!(
            saved["data"]["resolved_assets"]["models_dir"],
            dir.join("rel_assets/models").to_string_lossy().as_ref()
        );

        // Persisted JSON on disk MUST keep relative "rel_diag", never rewritten to absolute!
        let on_disk: Value =
            serde_json::from_str(&fs::read_to_string(&cfg_path).unwrap()).unwrap();
        assert_eq!(on_disk["diagnostics_dir"], "rel_diag");

        // ensureDiagnosticsDir creates the directory and returns the absolute path.
        let ensured = parse_json(&core.ensure_diagnostics_dir_json());
        assert_eq!(ensured["ok"], true);
        let ensured_path = PathBuf::from(ensured["data"]["path"].as_str().unwrap());
        assert!(ensured_path.is_absolute());
        assert_eq!(ensured_path, dir.join("rel_diag"));
        assert!(ensured_path.is_dir());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn h2_live_constructor_never_reports_mock_backend() {
        let dir = temp_workspace("h2_live");
        let core = PetitBridgeCore::new_live_for_test(
            dir.clone(),
            dir.join("petit-kit.json"),
            AssetPathOverrides::default(),
            LogRing::new(32),
        );
        let snap = parse_json(&core.status_snapshot_json());
        assert_eq!(snap["ok"], true);
        assert_eq!(snap["data"]["backend"], "live");
        assert_ne!(snap["data"]["backend"], "mock");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn h3_golden_json_envelopes_for_all_bridge_endpoints() {
        let dir = temp_workspace("h3_golden");
        let cfg_path = dir.join("petit-kit.json");
        let ring = LogRing::new(32);
        ring.push("INFO", "bridge boot");
        ring.push("WARN", "sample warning");

        let ctrl = MockControl::new(MockScenario::QuickComplete);
        let core = PetitBridgeCore::new_mock_for_test(
            dir.clone(),
            cfg_path.clone(),
            AssetPathOverrides::default(),
            Arc::clone(&ring),
            Arc::clone(&ctrl),
        );

        // 1. statusSnapshot
        let snap = parse_json(&core.status_snapshot_json());
        assert_eq!(snap["ok"], true);
        for key in [
            "phase",
            "estop_vk",
            "freeze_threshold_ms",
            "starting",
            "wedged",
            "backend",
            "config_path",
            "base_dir",
        ] {
            assert!(snap["data"].get(key).is_some(), "missing statusSnapshot.{key}");
        }

        // 2. loadConfig
        let loaded = parse_json(&core.load_config_json());
        assert_eq!(loaded["ok"], true);
        for key in ["config", "config_path", "base_dir", "resolved_assets"] {
            assert!(loaded["data"].get(key).is_some(), "missing loadConfig.{key}");
        }
        assert!(loaded["data"]["resolved_assets"]["ort_dylib"].is_null());

        // 3. logsAfter
        let logs0 = parse_json(&core.logs_after_json(0, 10));
        assert_eq!(logs0["ok"], true);
        assert_eq!(logs0["data"]["entries"].as_array().unwrap().len(), 2);
        let seq1 = logs0["data"]["entries"][0]["seq"].as_u64().unwrap();
        let latest = logs0["data"]["latest_seq"].as_u64().unwrap();
        assert_eq!(latest, seq1 + 1);
        let logs_delta = parse_json(&core.logs_after_json(seq1, 10));
        assert_eq!(logs_delta["data"]["entries"].as_array().unwrap().len(), 1);
        assert_eq!(logs_delta["data"]["entries"][0]["message"], "sample warning");

        // 4. startTask success
        let start_ok = parse_json(&core.start_task_blocking(
            "cooking",
            Some(&make_valid_cooking_config_json()),
        ));
        assert_eq!(start_ok["ok"], true);
        assert!(start_ok["data"]["run_id"].as_u64().unwrap() >= 1);
        // Wait for QuickComplete to finish before next start.
        for _ in 0..50 {
            let s = parse_json(&core.status_snapshot_json());
            if s["data"]["phase"]["kind"] == "stopped" {
                break;
            }
            thread::sleep(Duration::from_millis(10));
        }

        // 5. startTask failure preserving EngineError code + detail (HdrUnsupported)
        ctrl.set_scenario(MockScenario::PreflightError);
        let start_err = parse_json(&core.start_task_blocking("cooking", None));
        assert_eq!(start_err["ok"], false);
        assert_eq!(start_err["error"]["code"], "hdr_unsupported");
        assert_eq!(start_err["error"]["detail"]["white_nits"], 400.0);
        assert!(!start_err["error"]["message"].as_str().unwrap().is_empty());

        // 6. validateTask
        let val = parse_json(&PetitBridgeCore::compute_validate_task_json(
            core.probe_context(),
            "cooking",
            None,
        ));
        assert_eq!(val["ok"], true);
        assert_eq!(val["data"]["valid"], true);
        assert!(val["data"]["blockers"].is_array());
        assert!(val["data"]["warnings"].is_array());

        // 7. refreshReadiness
        let ready = parse_json(&PetitBridgeCore::compute_readiness_json(
            core.probe_context(),
        ));
        assert_eq!(ready["ok"], true);
        assert_eq!(ready["data"]["templates"]["embedded_core_count"], 10);
        assert_eq!(ready["data"]["ort_dylib"]["status"], "system_default");
        assert_eq!(ready["data"]["ort_dylib"]["ready"], true);

        // 8. stopSync
        let stop_sync = parse_json(&core.stop_sync_json());
        assert_eq!(stop_sync["ok"], true);
        for key in ["stopped", "timed_out", "wedged", "reason", "phase"] {
            assert!(stop_sync["data"].get(key).is_some(), "missing stopSync.{key}");
        }

        // 9. invalid_json error envelope
        let bad = parse_json(&core.save_config_json("{not json"));
        assert_eq!(bad["ok"], false);
        assert_eq!(bad["error"]["code"], "invalid_json");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn h5_validate_task_reuses_engine_validators_and_treats_none_ort_dylib_as_default() {
        let dir = temp_workspace("h5_validate");
        let models_dir = dir.join("assets").join("models");
        // Populate valid dummy non-empty pond model files so pond model check passes.
        for spec in &ALL_POND_MODELS {
            let p = models_dir.join(spec.rel_path);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(&p, b"onnx-stub").unwrap();
        }

        let core = PetitBridgeCore::new_live_for_test(
            dir.clone(),
            dir.join("petit-kit.json"),
            AssetPathOverrides {
                templates_dir: Some(dir.join("assets").join("templates")),
                models_dir: Some(models_dir.clone()),
                ort_dylib: None,
            },
            LogRing::new(32),
        );

        // 1. Cooking with max_rounds == 0 and NO cook_bag_full.png -> blocker from cooking::validate_prestart.
        let mut cook_unlimited = AppConfig::default();
        cook_unlimited.cooking.max_rounds = 0;
        let cook_res = parse_json(&PetitBridgeCore::compute_validate_task_json(
            core.probe_context(),
            "cooking",
            Some(&serde_json::to_string(&cook_unlimited).unwrap()),
        ));
        assert_eq!(cook_res["ok"], true);
        assert_eq!(cook_res["data"]["valid"], false);
        let cook_blockers = cook_res["data"]["blockers"].as_array().unwrap();
        assert!(
            cook_blockers
                .iter()
                .any(|b| b["code"] == "bag_full_template_missing_unlimited_rounds"),
            "expected bag_full_template_missing_unlimited_rounds blocker, got {cook_blockers:?}"
        );

        // 2. Pond with all-zero limits -> unbounded_run blocker, while ort_dylib = None is NOT a blocker.
        let mut pond_zero = AppConfig::default();
        pond_zero.pond.max_catches = 0;
        pond_zero.pond.max_duration_min = 0;
        pond_zero.pond.no_catch_timeout_min = 0;
        let pond_res = parse_json(&PetitBridgeCore::compute_validate_task_json(
            core.probe_context(),
            "pond",
            Some(&serde_json::to_string(&pond_zero).unwrap()),
        ));
        assert_eq!(pond_res["ok"], true);
        assert_eq!(pond_res["data"]["valid"], false);
        let pond_blockers = pond_res["data"]["blockers"].as_array().unwrap();
        assert_eq!(pond_blockers.len(), 1);
        assert_eq!(pond_blockers[0]["code"], "unbounded_run");

        // 3. Pond with valid default limits + populated models + ort_dylib = None -> valid == true!
        let pond_ok = parse_json(&PetitBridgeCore::compute_validate_task_json(
            core.probe_context(),
            "pond",
            None,
        ));
        assert_eq!(pond_ok["ok"], true);
        assert_eq!(pond_ok["data"]["valid"], true);
        assert!(pond_ok["data"]["blockers"].as_array().unwrap().is_empty());

        // 4. Coastal with missing coastal_seg.onnx -> model_files_missing blocker.
        let coastal_res = parse_json(&PetitBridgeCore::compute_validate_task_json(
            core.probe_context(),
            "coastal",
            None,
        ));
        assert_eq!(coastal_res["ok"], true);
        assert_eq!(coastal_res["data"]["valid"], false);
        let coastal_blockers = coastal_res["data"]["blockers"].as_array().unwrap();
        assert!(
            coastal_blockers
                .iter()
                .any(|b| b["code"] == "model_files_missing"),
            "expected model_files_missing blocker, got {coastal_blockers:?}"
        );

        // 5. Readiness reports ort_dylib as system_default and ready == true.
        let ready = parse_json(&PetitBridgeCore::compute_readiness_json(
            core.probe_context(),
        ));
        assert_eq!(ready["data"]["ort_dylib"]["status"], "system_default");
        assert_eq!(ready["data"]["ort_dylib"]["ready"], true);
        assert_eq!(ready["data"]["pond_models"]["ready"], true);
        assert_eq!(ready["data"]["coastal_models"]["ready"], false);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn path_conflict_rejected_when_config_path_aliases_fishing_calibration() {
        let dir = temp_workspace("path_conflict");
        let conflict_cfg = dir.join("fishing_calibration.json");
        let core = PetitBridgeCore::new_live_for_test(
            dir.clone(),
            conflict_cfg,
            AssetPathOverrides::default(),
            LogRing::new(16),
        );
        let save_res = parse_json(&core.save_config_json(&make_valid_cooking_config_json()));
        assert_eq!(save_res["ok"], false);
        assert_eq!(save_res["error"]["code"], "path_conflict");
        let _ = fs::remove_dir_all(&dir);
    }
}

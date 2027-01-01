//! Pure-Rust bridge core (`PetitBridgeCore`) independent of `nsh-core`.
//!
//! Enforces all Stage 3 PR-10a invariants (including Astra Round 1 R1–R10):
//! - C1 / R1: Generation-scoped `PendingStart { gen, stop: Arc<StopSignal> }` passed directly into
//!            `Engine::start_with_stop_signal`, eliminating any cancellation gap between reserving
//!            a start and `RunHandle` publication.
//! - C2 / R5: Zero disk I/O, canonicalize, worker join, or Engine rebuild on the NSH core thread
//!            during `startTask`; all blocking work executes inside `nsh_core::prelude::blocking`.
//! - C3 / R2 / R3 / R4: Single entry-to-exit deadline covering `stopSync()` / `stopTask()`;
//!            backend-isolated emergency release (Mock NEVER triggers physical Win32 `SendInput`
//!            or `trigger_process_emergency_release`); structured `EngineStopOutcome` accurately
//!            detecting timeouts even when a worker hangs in TLS `Drop` after publishing `Stopped`.
//! - R6: Bounded `try_reclaim_exited_worker` before config save or Engine replacement, with old
//!       `Engine` dropped strictly outside `BridgeState` lock.
//! - R7: Fail-closed `config_load_error` when an existing `petit-kit.json` fails to read/parse
//!       (never silently substituted with defaults for `loadConfig` or `startTask(kind, None)`).
//! - R8: Live path-conflict checks across `startTask`, `validateTask`, `refreshReadiness`,
//!       `saveConfig`, `resetConfig`, and `loadConfig` (zero stale cache).
//! - R9: `AppConfig` enforces `deny_unknown_fields`; blank `Some("   ")` rejected uniformly as
//!       `invalid_json` across `saveConfig`, `startTask`, and `validateTask`.
//! - R10: Shared `diagnostics_dir` validation rejecting empty/whitespace paths and symlink /
//!        Windows reparse-point traversal across config save, readiness, validation, and directory
//!        creation.

#[cfg(any(test, debug_assertions, feature = "mock"))]
use crate::mock::{MockControl, MockEngineBackend, MockScenario, build_mock_runner};
use petit_engine::platform::emergency::{
    install_console_ctrl_emergency_handler, install_panic_emergency_hook,
    trigger_raw_whitelist_release_nonblocking,
};
use petit_engine::platform::win_overlay::OverlayController;
use petit_engine::runtime::config::{
    DEFAULT_CONFIG_FILENAME, OrtDylibSource, find_repo_root_ancestor,
    is_windows_drive_or_root_relative, paths_conflict_for_calibration, paths_conflict_for_ledger,
    validate_output_dir_syntax,
};
use petit_engine::runtime::{
    AppConfig, AssetPathOverrides, AssetPaths, DEFAULT_LOG_RING_CAPACITY, Engine, EngineError,
    EnginePhase, EngineStatus, EngineStopOutcome, FileLogWriter, LogEntry, LogRing, LogRingLayer,
    OverlayConfig, ReclaimWorkerOutcome, RuntimeError, StopReason, StopSignal, TaskTelemetry,
};
use petit_engine::tasks::TaskConfig;
use petit_engine::tasks::cooking::vision::CookingVision;
use petit_engine::tasks::fishing::{
    FishingLedgerMode, FishingLedgerStore, calibration_path_beside, ledger_path_beside,
};
use petit_engine::vision::onnx_pool::{
    ALL_COASTAL_MODELS, ALL_POND_MODELS, ModelSpec, validate_coastal_model_files,
    validate_ort_dylib_file, validate_pond_model_files,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
#[cfg(any(windows, test))]
use std::ffi::OsStr;
use std::ffi::OsString;
use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};
#[cfg(test)]
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};
use tracing_subscriber::EnvFilter;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

/// Bounded wait budget used by `stopTask()` (async).
pub const ASYNC_STOP_TIMEOUT: Duration = Duration::from_secs(3);
/// Bounded wait budget used by `stopSync()` (sync, fits safely within NSH's 200 ms quit budget).
pub const SYNC_STOP_TIMEOUT: Duration = Duration::from_millis(100);
/// Bounded wait used to confirm a previously `Stopped` worker's OS thread (and TLS destructors)
/// has exited before replacing or dropping an `Engine` (R6).
const WORKER_RECLAIM_TIMEOUT: Duration = Duration::from_millis(50);
/// Default / upper cap for log queries to prevent oversized JSON payloads.
pub const MAX_LOG_QUERY_LIMIT: usize = 512;

type EnvLookupFn = Arc<dyn Fn(&str) -> Option<String> + Send + Sync>;

fn default_env_lookup() -> EnvLookupFn {
    Arc::new(|key| std::env::var(key).ok())
}

struct GlobalLogRingState {
    ring: Arc<LogRing>,
    tracing_degraded: bool,
}

/// Record the outcome of `tracing_subscriber::try_init()` into `ring`.
///
/// Returns `true` when tracing is degraded (another global subscriber was already installed so
/// `LogRingLayer` could not attach), writing an explicit `WARN` entry into `ring` instead of
/// silently discarding the failure.
pub(crate) fn record_tracing_init_result<E: std::fmt::Display>(
    ring: &LogRing,
    init_result: Result<(), E>,
) -> bool {
    match init_result {
        Ok(()) => false,
        Err(err) => {
            ring.push(
                "WARN",
                format!(
                    "tracing_subscriber::try_init() failed ({err}); LogRingLayer could not attach to global tracing subscriber (tracing_degraded=true)"
                ),
            );
            true
        }
    }
}

/// Global process-wide `LogRing` wired once to `tracing_subscriber` + `LogRingLayer` (without
/// `tracing-log`, avoiding any conflict with NSH's host `log::set_logger`), along with whether
/// global tracing initialization degraded.
pub fn init_global_log_ring() -> (Arc<LogRing>, bool) {
    static GLOBAL_RING: OnceLock<GlobalLogRingState> = OnceLock::new();
    let state = GLOBAL_RING.get_or_init(|| {
        let ring = LogRing::new(DEFAULT_LOG_RING_CAPACITY);
        let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
        let init_res = tracing_subscriber::registry()
            .with(filter)
            .with(LogRingLayer::new(Arc::clone(&ring)))
            .try_init();
        let tracing_degraded = record_tracing_init_result(&ring, init_res);
        GlobalLogRingState {
            ring,
            tracing_degraded,
        }
    });
    (Arc::clone(&state.ring), state.tracing_degraded)
}

/// Global process-wide `LogRing` accessor.
#[allow(dead_code)]
pub fn global_log_ring() -> Arc<LogRing> {
    init_global_log_ring().0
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

/// R9: Consistent strict optional JSON parsing across `startTask` and `validateTask`.
/// `None` means no override was provided; `Some("")` or `Some("   ")` is strictly rejected with
/// `invalid_json` (matching `saveConfig`).
fn parse_optional_config_json(config_json: Option<&str>) -> Result<Option<AppConfig>, BridgeError> {
    match config_json {
        None => Ok(None),
        Some(raw) => {
            let cfg = serde_json::from_str::<AppConfig>(raw).map_err(|err| {
                BridgeError::new(
                    "invalid_json",
                    format!("invalid AppConfig JSON: {err}"),
                    Value::Null,
                )
            })?;
            cfg.validate_invariants()
                .map_err(|err| BridgeError::new("invalid_json", err, Value::Null))?;
            Ok(Some(cfg))
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StatusSnapshotDto {
    pub phase: EnginePhase,
    pub estop_vk: u32,
    pub freeze_threshold_ms: u64,
    #[serde(default)]
    pub telemetry: Option<TaskTelemetry>,
    pub starting: bool,
    pub wedged: bool,
    pub tracing_degraded: bool,
    pub backend: BackendKind,
    pub config_path: String,
    pub base_dir: String,
    pub config_load_error: Option<String>,
    #[serde(default)]
    pub overlay_preview: bool,
    #[serde(default)]
    pub overlay_dragged_custom: Option<[i32; 2]>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OverlayPreviewDto {
    pub preview_active: bool,
    pub dragged_custom_x: Option<i32>,
    pub dragged_custom_y: Option<i32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResolvedAssetsDto {
    pub templates_dir: String,
    pub models_dir: String,
    pub ort_dylib: Option<String>,
    pub calibration_path: Option<String>,
    pub ledger_path: Option<String>,
    pub diagnostics_dir: String,
    pub logs_dir: String,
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
pub struct OpenDiagnosticsDirDto {
    pub path: String,
    pub opened: bool,
}

/// Snapshot of path + backend state for blocking `openDiagnosticsDir()` / `openLogsDir()`
/// execution off NSH core.
pub struct OpenDiagnosticsContext {
    pub base_dir: PathBuf,
    pub raw_diag: PathBuf,
    pub backend_kind: BackendKind,
}

/// Snapshot of logs directory path + backend state for blocking `openLogsDir()` off NSH core.
pub struct OpenLogsContext {
    pub base_dir: PathBuf,
    pub raw_logs: PathBuf,
    pub backend_kind: BackendKind,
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
    pub bag_full_error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OrtDylibReadinessDto {
    /// `"bundled_ready"` | `"bundled_missing"` | `"custom_ready"` | `"custom_missing"` | `"system_default"`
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
    pub ledger: PathStatusDto,
    pub diagnostics_dir: PathStatusDto,
    pub logs_dir: PathStatusDto,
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
        // R2: Probe `exe_dir/petit-kit.json` with `symlink_metadata` so a directory placeholder,
        // symlink, or permission/I/O error is NOT folded into "missing" and bypassed to `cwd`.
        // Only fall through on explicit `ErrorKind::NotFound`.
        let exe_cfg_present_or_error = match fs::symlink_metadata(dir.join(DEFAULT_CONFIG_FILENAME))
        {
            Ok(_) => true,
            Err(err) => err.kind() != io::ErrorKind::NotFound,
        };
        if exe_cfg_present_or_error || dir.join("assets").is_dir() {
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

    let base_dir = if cwd.join("assets").is_dir() {
        cwd.to_path_buf()
    } else if let Some(repo_root) = find_repo_root_ancestor(cwd) {
        repo_root
    } else if let Some(repo_root) = exe_dir.and_then(find_repo_root_ancestor) {
        repo_root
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

/// R8: Always compute calibration path conflict live against current filesystem state.
fn check_calibration_path_conflict(config_path: &Path) -> Option<String> {
    let cal_path = calibration_path_beside(config_path);
    if paths_conflict_for_calibration(config_path, &cal_path) {
        Some(format!(
            "config path '{}' conflicts with fishing calibration path '{}'; rename the config file so calibration persistence cannot overwrite it",
            config_path.display(),
            cal_path.display()
        ))
    } else {
        None
    }
}

/// R8 / PR 2b: Compute fishing ledger path conflict live against current filesystem state.
fn check_ledger_path_conflict(config_path: &Path) -> Option<String> {
    let ledger_path = ledger_path_beside(config_path);
    if paths_conflict_for_ledger(config_path, &ledger_path) {
        Some(format!(
            "config path '{}' conflicts with fishing ledger path '{}'; rename the config file so ledger persistence cannot overwrite it",
            config_path.display(),
            ledger_path.display()
        ))
    } else {
        None
    }
}

fn current_wall_time_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Off-lock Live-mode overlay update helper (R1 / R2 / R3).
///
/// - Never spawns or updates the Win32 overlay thread under `BackendKind::Mock` or when
///   `config_load_error.is_some()`.
/// - Lazily avoids computing `FishingDailyReport` when idle and preview is off.
fn sync_overlay_if_live(
    backend_kind: BackendKind,
    config_load_error: Option<&str>,
    overlay: &OverlayController,
    overlay_cfg: OverlayConfig,
    snap: EngineStatus,
    ledger: &FishingLedgerStore,
    preview_active: bool,
) {
    if backend_kind != BackendKind::Live || config_load_error.is_some() {
        return;
    }
    let effective_preview = preview_active && !is_active_phase(&snap.phase);
    let needs_report = effective_preview || (overlay_cfg.enabled && is_active_phase(&snap.phase));
    let daily_report = needs_report.then(|| ledger.daily_report(current_wall_time_ms()));
    overlay.update(overlay_cfg, snap, daily_report, effective_preview);
}

fn open_bridge_fishing_ledger(
    backend_kind: BackendKind,
    config_load_error: Option<&str>,
    assets: &AssetPaths,
) -> Arc<FishingLedgerStore> {
    if backend_kind == BackendKind::Live && config_load_error.is_none() {
        if let Some(ref ledger_path) = assets.ledger_path {
            return FishingLedgerStore::open_read_write(ledger_path.clone());
        }
    }
    FishingLedgerStore::memory_only()
}

/// Off-lock Live-mode ledger upgrade helper shared by `apply_config_update` and
/// `execute_reserved_start_inner`: promotes a `MemoryOnly` store (e.g. after recovering from
/// startup `config_load_error` or an R8 symlink path conflict) to `ReadWrite` once `ledger_path`
/// resolves cleanly, while preserving any existing `ReadWrite` store across Engine rebuilds.
fn upgrade_ledger_if_needed(
    backend_kind: BackendKind,
    current: &Arc<FishingLedgerStore>,
    assets: &AssetPaths,
) -> Option<Arc<FishingLedgerStore>> {
    if backend_kind == BackendKind::Live && matches!(current.mode(), FishingLedgerMode::MemoryOnly)
    {
        assets
            .ledger_path
            .clone()
            .map(FishingLedgerStore::open_read_write)
    } else {
        None
    }
}

fn resolve_absolute_assets_with_env(
    base_dir: &Path,
    config_path: &Path,
    overrides: &AssetPathOverrides,
    env_lookup: &EnvLookupFn,
) -> (AssetPaths, Option<String>) {
    let raw = AssetPaths::resolve_with_env(overrides, base_dir, |k| env_lookup(k));
    let mut abs = AssetPaths {
        templates_dir: resolve_path_against_base(base_dir, &raw.templates_dir),
        models_dir: resolve_path_against_base(base_dir, &raw.models_dir),
        ort_dylib: raw
            .ort_dylib
            .as_deref()
            .map(|p| resolve_path_against_base(base_dir, p)),
        ort_dylib_source: raw.ort_dylib_source,
        calibration_path: None,
        ledger_path: None,
    };
    match abs.clone().try_with_config_path(config_path) {
        Ok(updated) => (updated, None),
        Err(err) => {
            abs.calibration_path = None;
            abs.ledger_path = None;
            (abs, Some(err.to_string()))
        }
    }
}

/// R10: Symlink / Windows reparse-point check for a single `symlink_metadata` record.
fn is_symlink_or_reparse(meta: &fs::Metadata) -> bool {
    if meta.file_type().is_symlink() {
        return true;
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
        if (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0 {
            return true;
        }
    }
    false
}

/// On macOS, OS-owned root symlinks (`/var -> private/var`, `/tmp -> private/tmp`,
/// `/etc -> private/etc`) exist above temp workspaces and are not user-controlled traversal.
fn is_macos_os_root_symlink(prefix: &Path) -> bool {
    #[cfg(target_os = "macos")]
    {
        matches!(prefix.to_str(), Some("/var" | "/tmp" | "/etc"))
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = prefix;
        false
    }
}

/// R10 / R10.1: Validate an output directory (`diagnostics_dir` / `logs_dir`) across the ENTIRE
/// absolute path chain (including `base_dir` itself and its ancestors up to the filesystem root,
/// rejecting empty/whitespace paths, Windows drive-relative (`C:foo`, `D:sub\dir`) and
/// single-leading-backslash (`\foo`) paths, symlink/Windows reparse-point traversal, and
/// non-directory files).
fn validate_and_resolve_output_dir(
    field_name: &str,
    base_dir: &Path,
    raw_dir: &Path,
) -> Result<PathBuf, String> {
    validate_output_dir_syntax(field_name, raw_dir)?;

    let resolved = resolve_path_against_base(base_dir, raw_dir);

    // Walk every syntactic prefix of the full absolute path from root/prefix down to `resolved`
    // so symlinks in `base_dir`, its ancestors, or the target dir itself are all caught
    // (on macOS, only OS-owned root links `/var`, `/tmp`, `/etc` are exempted).
    let mut cur = PathBuf::new();
    let mut has_checked_any = false;
    for comp in resolved.components() {
        match comp {
            Component::CurDir => continue,
            Component::Prefix(p) => {
                cur.push(p.as_os_str());
                continue;
            }
            Component::RootDir => {
                cur.push(Component::RootDir.as_os_str());
                continue;
            }
            Component::ParentDir | Component::Normal(_) => {
                cur.push(comp.as_os_str());
                has_checked_any = true;
            }
        }
        check_existing_dir_segment(field_name, &cur)?;
    }

    if !has_checked_any {
        check_existing_dir_segment(field_name, &resolved)?;
    }

    Ok(resolved)
}

fn validate_and_resolve_diagnostics_dir(
    base_dir: &Path,
    raw_diag: &Path,
) -> Result<PathBuf, String> {
    validate_and_resolve_output_dir("diagnostics_dir", base_dir, raw_diag)
}

fn check_existing_dir_segment(field_name: &str, path: &Path) -> Result<(), String> {
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            if is_symlink_or_reparse(&meta) && !is_macos_os_root_symlink(path) {
                return Err(format!(
                    "{field_name} refuses symlink or reparse point at '{}'",
                    path.display()
                ));
            }
            if !meta.is_dir() && !(is_symlink_or_reparse(&meta) && is_macos_os_root_symlink(path)) {
                return Err(format!(
                    "{field_name} path component '{}' exists and is not a directory",
                    path.display()
                ));
            }
            Ok(())
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(format!(
            "inspect {field_name} component '{}': {err}",
            path.display()
        )),
    }
}

/// R10 / R10.1: Create an output directory (`diagnostics_dir` / `logs_dir`), including any missing
/// non-symlink parent directories under a not-yet-created `PETIT_CONFIG_PATH` `base_dir`,
/// component-by-component without ever following a symlink or Windows reparse point.
fn ensure_output_dir_no_symlink(
    field_name: &str,
    base_dir: &Path,
    raw_dir: &Path,
) -> Result<PathBuf, BridgeError> {
    let resolved = validate_and_resolve_output_dir(field_name, base_dir, raw_dir).map_err(|msg| {
        BridgeError::new(
            "path_conflict",
            msg,
            serde_json::json!({ field_name: raw_dir.to_string_lossy() }),
        )
    })?;

    let mut cur = PathBuf::new();
    for comp in resolved.components() {
        match comp {
            Component::CurDir => continue,
            Component::Prefix(p) => {
                cur.push(p.as_os_str());
                continue;
            }
            Component::RootDir => {
                cur.push(Component::RootDir.as_os_str());
                continue;
            }
            Component::ParentDir => {
                cur.push(comp.as_os_str());
                check_existing_dir_segment(field_name, &cur).map_err(|msg| {
                    BridgeError::new(
                        "path_conflict",
                        msg,
                        serde_json::json!({ "path": cur.to_string_lossy() }),
                    )
                })?;
                continue;
            }
            Component::Normal(seg) => {
                cur.push(seg);
            }
        }

        match fs::symlink_metadata(&cur) {
            Ok(meta) => {
                if is_symlink_or_reparse(&meta) && !is_macos_os_root_symlink(&cur) {
                    return Err(BridgeError::new(
                        "path_conflict",
                        format!(
                            "{field_name} refuses symlink or reparse point at '{}'",
                            cur.display()
                        ),
                        serde_json::json!({ "path": cur.to_string_lossy() }),
                    ));
                }
                if !meta.is_dir() && !(is_symlink_or_reparse(&meta) && is_macos_os_root_symlink(&cur))
                {
                    return Err(BridgeError::new(
                        "path_conflict",
                        format!(
                            "{field_name} path component '{}' exists and is not a directory",
                            cur.display()
                        ),
                        serde_json::json!({ "path": cur.to_string_lossy() }),
                    ));
                }
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                match fs::create_dir(&cur) {
                    Ok(()) => {}
                    Err(create_err) if create_err.kind() == io::ErrorKind::AlreadyExists => {
                        check_existing_dir_segment(field_name, &cur).map_err(|msg| {
                            BridgeError::new(
                                "path_conflict",
                                msg,
                                serde_json::json!({ "path": cur.to_string_lossy() }),
                            )
                        })?;
                    }
                    Err(create_err) => {
                        return Err(BridgeError::new(
                            "io_error",
                            format!("create {field_name} {}: {create_err}", cur.display()),
                            serde_json::json!({ "path": cur.to_string_lossy() }),
                        ));
                    }
                }
            }
            Err(err) => {
                return Err(BridgeError::new(
                    "io_error",
                    format!("inspect {field_name} {}: {err}", cur.display()),
                    serde_json::json!({ "path": cur.to_string_lossy() }),
                ));
            }
        }
    }

    // Final post-check on the terminal directory.
    check_existing_dir_segment(field_name, &resolved).map_err(|msg| {
        BridgeError::new(
            "path_conflict",
            msg,
            serde_json::json!({ "path": resolved.to_string_lossy() }),
        )
    })?;
    Ok(resolved)
}

fn ensure_diagnostics_dir_no_symlink(
    base_dir: &Path,
    raw_diag: &Path,
) -> Result<PathBuf, BridgeError> {
    ensure_output_dir_no_symlink("diagnostics_dir", base_dir, raw_diag)
}

fn ensure_logs_dir_no_symlink(base_dir: &Path, raw_logs: &Path) -> Result<PathBuf, BridgeError> {
    ensure_output_dir_no_symlink("logs_dir", base_dir, raw_logs)
}

/// Attach or hot-swap the rolling file log sink on `log_ring` strictly for healthy `Live`
/// configurations. Never attaches under `BackendKind::Mock` or when `config_load_error` is set
/// (R3/R7), and shuts down any replaced sink non-blockingly.
fn reconfigure_file_log_sink(
    log_ring: &LogRing,
    backend_kind: BackendKind,
    config_load_error: Option<&str>,
    base_dir: &Path,
    config: &AppConfig,
) {
    let next_sink = if backend_kind == BackendKind::Live && config_load_error.is_none() {
        validate_and_resolve_output_dir("logs_dir", base_dir, &config.logs_dir)
            .ok()
            .map(|abs_logs_dir| FileLogWriter::new(abs_logs_dir, config.log_max_files))
    } else {
        None
    };
    if let Some(prev) = log_ring.set_file_sink(next_sink) {
        prev.request_shutdown_nonblocking();
    }
}

fn probe_output_dir_status(
    field_name: &str,
    base_dir: &Path,
    raw_dir: &Path,
) -> PathStatusDto {
    match validate_and_resolve_output_dir(field_name, base_dir, raw_dir) {
        Ok(abs_dir) => PathStatusDto {
            path: Some(abs_dir.to_string_lossy().into_owned()),
            exists: abs_dir.is_dir(),
            conflict: None,
        },
        Err(msg) => {
            let raw_str = raw_dir.to_string_lossy();
            let raw_trimmed = raw_str.trim();
            let display_path = if raw_trimmed.is_empty() {
                None
            } else if is_windows_drive_or_root_relative(raw_trimmed) {
                Some(raw_trimmed.to_string())
            } else {
                Some(
                    resolve_path_against_base(base_dir, raw_dir)
                        .to_string_lossy()
                        .into_owned(),
                )
            };
            PathStatusDto {
                path: display_path,
                exists: false,
                conflict: Some(msg),
            }
        }
    }
}

/// Purely lexical normalization of an already-verified diagnostics directory path for OS file
/// manager launch — NEVER invokes `fs::canonicalize` (eliminating post-check symlink-following
/// TOCTOU and silent error fallback).
///
/// Folds `.` / `..` segments, preserves non-UTF-8 `OsStr` path segments losslessly, and on
/// Windows strips `\\?\` (`Prefix::VerbatimDisk`) and `\\?\UNC\` (`Prefix::VerbatimUNC`)
/// prefixes into standard `D:\...` / `\\server\share\...` paths that `explorer.exe` accepts.
fn normalize_dir_for_file_manager(abs_dir: &Path) -> PathBuf {
    let mut prefix_os: Option<OsString> = None;
    let mut has_root = false;
    let mut segments: Vec<OsString> = Vec::new();

    for comp in abs_dir.components() {
        match comp {
            Component::Prefix(p) => {
                prefix_os = Some(normalize_windows_prefix_component(p));
            }
            Component::RootDir => {
                has_root = true;
            }
            Component::CurDir => {}
            Component::ParentDir => {
                segments.pop();
            }
            Component::Normal(seg) => {
                segments.push(seg.to_os_string());
            }
        }
    }

    let mut out = PathBuf::new();
    if let Some(pref) = prefix_os {
        out.push(pref);
    }
    if has_root {
        out.push(Component::RootDir.as_os_str());
    }
    for seg in segments {
        out.push(seg);
    }
    out
}

fn normalize_windows_prefix_component(prefix: std::path::PrefixComponent<'_>) -> OsString {
    use std::path::Prefix;
    match prefix.kind() {
        Prefix::VerbatimDisk(drive) | Prefix::Disk(drive) => {
            let mut s = OsString::with_capacity(2);
            s.push(format!("{}:", char::from(drive)));
            s
        }
        Prefix::VerbatimUNC(server, share) | Prefix::UNC(server, share) => {
            let mut s = OsString::with_capacity(3 + server.len() + share.len());
            s.push(r"\\");
            s.push(server);
            s.push(r"\");
            s.push(share);
            s
        }
        _ => prefix.as_os_str().to_os_string(),
    }
}

/// Cross-platform pure lexical normalizer for Windows verbatim path strings (`\\?\C:\...` and
/// `\\?\UNC\server\share\...`), used alongside `normalize_windows_prefix_component` and directly
/// unit-tested on non-Windows hosts as well.
#[cfg(test)]
fn normalize_windows_verbatim_os_str(raw: &OsStr) -> OsString {
    if let Some(s) = raw.to_str() {
        if let Some(rest) = s.strip_prefix(r"\\?\UNC\") {
            return OsString::from(format!(r"\\{rest}"));
        }
        if let Some(rest) = s.strip_prefix(r"\\?\") {
            let bytes = rest.as_bytes();
            if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
                return OsString::from(rest);
            }
        }
    }
    raw.to_os_string()
}

/// Resolve `<SystemRoot>\explorer.exe` (falling back to `WINDIR`, then bare `explorer.exe`)
/// so `CreateProcessW` does not search the app directory or CWD before SystemRoot.
#[cfg(any(windows, test))]
fn resolve_windows_explorer_exe(
    system_root: Option<&OsStr>,
    windir: Option<&OsStr>,
    is_file: impl Fn(&Path) -> bool,
) -> PathBuf {
    for root in [system_root, windir].into_iter().flatten() {
        if !root.is_empty() {
            let candidate = Path::new(root).join("explorer.exe");
            if is_file(&candidate) {
                return candidate;
            }
        }
    }
    PathBuf::from("explorer.exe")
}

/// Validate that a Windows directory path contains no quotes (`"`) or ASCII control characters
/// (`< 0x20`) and wrap it unconditionally in double quotes (`"<path>"`) for `CommandExt::raw_arg`.
///
/// Unconditional quoting is required because Windows `explorer.exe` uses a custom command-line
/// parser that splits unquoted `,` and `=` tokens (for `/e,/root,...`, `/select,...`), unlike
/// CRT `CommandLineToArgvW` / `Command::arg()`.
#[cfg(any(windows, test))]
fn build_windows_explorer_quoted_arg(dir: &Path) -> io::Result<OsString> {
    let os = dir.as_os_str();
    if os.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "diagnostics_dir path is empty",
        ));
    }
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        for unit in os.encode_wide() {
            if unit == u16::from(b'"') || unit < 0x20 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "diagnostics_dir path contains forbidden quote or control character",
                ));
            }
        }
    }
    #[cfg(not(windows))]
    {
        use std::os::unix::ffi::OsStrExt;
        for &b in os.as_bytes() {
            if b == b'"' || b < 0x20 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "diagnostics_dir path contains forbidden quote or control character",
                ));
            }
        }
    }
    let mut quoted = OsString::with_capacity(os.len() + 2);
    quoted.push("\"");
    quoted.push(os);
    quoted.push("\"");
    Ok(quoted)
}

/// Spawn the OS native file manager for an already-validated diagnostics directory without
/// blocking on child exit (on Windows: `<SystemRoot>\explorer.exe` with unconditionally quoted
/// `raw_arg` to prevent `,`/`=` token splitting; on Unix: direct `.arg()` with no shell).
fn spawn_system_file_manager(dir: &Path) -> io::Result<()> {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        let quoted = build_windows_explorer_quoted_arg(dir)?;
        let explorer = resolve_windows_explorer_exe(
            std::env::var_os("SystemRoot").as_deref(),
            std::env::var_os("WINDIR").as_deref(),
            |p| p.is_file(),
        );
        std::process::Command::new(explorer)
            .raw_arg(quoted)
            .spawn()?;
        Ok(())
    }
    #[cfg(target_os = "macos")]
    {
        std::process::Command::new("open").arg(dir).spawn()?;
        Ok(())
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        std::process::Command::new("xdg-open").arg(dir).spawn()?;
        Ok(())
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
fn mock_env_enabled_with(env_lookup: &EnvLookupFn) -> bool {
    env_lookup("PETIT_BRIDGE_MOCK")
        .map(|v| {
            let trimmed = v.trim();
            trimmed == "1" || trimmed.eq_ignore_ascii_case("true")
        })
        .unwrap_or(false)
}

struct PendingStart {
    launch_gen: u64,
    stop: Arc<StopSignal>,
    /// R1.1b: Monotonic `BridgeState::engine_gen` observed at reservation time so rebuilding an
    /// `Engine` whose `run_id` resets to `1` (e.g. Mock `RunLock::new()`) is never confused with
    /// a historical run on the previous `Engine`.
    prev_engine_gen_at_reserve: u64,
    /// R1.1: `Engine::current_run_id()` observed at reservation time so cancelling a pending
    /// launch before it installs a new `RunHandle` never touches or returns a historical run's
    /// `StopReason`.
    prev_run_id_at_reserve: Option<u64>,
}

struct BridgeState {
    engine: Arc<Engine>,
    /// R1.1b: Monotonically incremented whenever `engine` is replaced.
    engine_gen: u64,
    log_ring: Arc<LogRing>,
    /// Long-lived shared daily fishing ledger surviving idle `Engine` rebuilds (MemoryOnly in
    /// Mock / corrupt-config states; lazy ReadWrite in Live mode).
    fishing_ledger: Arc<FishingLedgerStore>,
    /// Standalone Windows native overlay controller surviving idle `Engine` rebuilds (R2;
    /// never spawned in Mock or `config_load_error` states).
    overlay: Arc<OverlayController>,
    /// Explicit idle/stopped draggable overlay preview toggle (auto-cleared on any run start).
    overlay_preview: bool,
    config: AppConfig,
    /// R7: `Some(err)` when an existing `petit-kit.json` failed to read or parse on startup.
    config_load_error: Option<String>,
    config_path: PathBuf,
    base_dir: PathBuf,
    assets: AssetPaths,
    asset_overrides: AssetPathOverrides,
    env_lookup: EnvLookupFn,
    next_launch_gen: u64,
    /// R1: Active launch reservation carrying the exact `Arc<StopSignal>` passed into
    /// `Engine::start_with_stop_signal`.
    pending_start: Option<PendingStart>,
    /// R6: Serializes `saveConfig` / `resetConfig` while reclaiming a previous worker off-lock.
    config_op_in_flight: bool,
    wedged: bool,
    tracing_degraded: bool,
    backend_kind: BackendKind,
    #[cfg(test)]
    physical_release_count: Arc<AtomicU64>,
    #[cfg(any(test, debug_assertions, feature = "mock"))]
    mock_control: Option<Arc<MockControl>>,
}

impl BridgeState {
    fn build_idle_engine_from_parts(
        base_dir: &Path,
        config: &AppConfig,
        assets: &AssetPaths,
        log_ring: &Arc<LogRing>,
        fishing_ledger: &Arc<FishingLedgerStore>,
        #[cfg(any(test, debug_assertions, feature = "mock"))] mock_control: Option<&Arc<MockControl>>,
    ) -> Arc<Engine> {
        let engine_cfg = engine_config_with_abs_paths(config, base_dir);
        #[cfg(any(test, debug_assertions, feature = "mock"))]
        if let Some(ctrl) = mock_control {
            let backend = Arc::new(MockEngineBackend::new(Arc::clone(ctrl)));
            let runner = build_mock_runner(Arc::clone(ctrl));
            return Arc::new(
                Engine::with_backend(
                    engine_cfg,
                    assets.clone(),
                    backend,
                    Arc::clone(log_ring),
                    runner,
                )
                .with_fishing_ledger(Some(Arc::clone(fishing_ledger))),
            );
        }
        Arc::new(
            Engine::new_with_log_ring(engine_cfg, assets.clone(), Arc::clone(log_ring))
                .with_fishing_ledger(Some(Arc::clone(fishing_ledger))),
        )
    }

    fn rebuild_idle_engine(&self, config: &AppConfig, assets: &AssetPaths) -> Arc<Engine> {
        Self::build_idle_engine_from_parts(
            &self.base_dir,
            config,
            assets,
            &self.log_ring,
            &self.fishing_ledger,
            #[cfg(any(test, debug_assertions, feature = "mock"))]
            self.mock_control.as_ref(),
        )
    }

    fn replace_engine(&mut self, new_engine: Arc<Engine>) -> Arc<Engine> {
        self.engine_gen = self.engine_gen.saturating_add(1);
        std::mem::replace(&mut self.engine, new_engine)
    }

    fn load_config_dto_with_assets(&self, assets: &AssetPaths) -> LoadConfigDto {
        let abs_diag = resolve_path_against_base(&self.base_dir, &self.config.diagnostics_dir);
        let abs_logs = resolve_path_against_base(&self.base_dir, &self.config.logs_dir);
        LoadConfigDto {
            config: self.config.clone(),
            config_path: self.config_path.to_string_lossy().into_owned(),
            base_dir: self.base_dir.to_string_lossy().into_owned(),
            resolved_assets: ResolvedAssetsDto {
                templates_dir: assets.templates_dir.to_string_lossy().into_owned(),
                models_dir: assets.models_dir.to_string_lossy().into_owned(),
                ort_dylib: assets
                    .ort_dylib
                    .as_ref()
                    .map(|p| p.to_string_lossy().into_owned()),
                calibration_path: assets
                    .calibration_path
                    .as_ref()
                    .map(|p| p.to_string_lossy().into_owned()),
                ledger_path: assets
                    .ledger_path
                    .as_ref()
                    .map(|p| p.to_string_lossy().into_owned()),
                diagnostics_dir: abs_diag.to_string_lossy().into_owned(),
                logs_dir: abs_logs.to_string_lossy().into_owned(),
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
        if self.pending_start.is_some() || self.config_op_in_flight {
            return Err(BridgeError::new(
                "engine_busy",
                "engine startup or configuration update is already in progress",
                serde_json::json!({ "starting": self.pending_start.is_some() }),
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

/// RAII guard clearing `BridgeState::pending_start` for a specific `launch_gen` on exit/panic.
pub struct PendingStartGuard {
    state: Arc<Mutex<BridgeState>>,
    launch_gen: u64,
}

impl Drop for PendingStartGuard {
    fn drop(&mut self) {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if guard
            .pending_start
            .as_ref()
            .is_some_and(|p| p.launch_gen == self.launch_gen)
        {
            guard.pending_start = None;
        }
    }
}

/// RAII guard clearing `BridgeState::config_op_in_flight` on exit/panic.
struct ConfigOpGuard {
    state: Arc<Mutex<BridgeState>>,
}

impl Drop for ConfigOpGuard {
    fn drop(&mut self) {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.config_op_in_flight = false;
    }
}

/// R1 + R5: Lightweight launch reservation created on the NSH core thread with ZERO disk I/O.
/// All validation, worker reclamation, atomic config save, Engine rebuild, and `Engine::start`
/// happen off-thread in [`PetitBridgeCore::execute_reserved_start`].
pub struct ReservedStart {
    state: Arc<Mutex<BridgeState>>,
    launch_gen: u64,
    stop_signal: Arc<StopSignal>,
    task_kind: TaskKind,
    parsed_cfg: Option<AppConfig>,
    prev_engine: Arc<Engine>,
    current_config: AppConfig,
    current_assets: AssetPaths,
    config_path: PathBuf,
    base_dir: PathBuf,
    asset_overrides: AssetPathOverrides,
    env_lookup: EnvLookupFn,
    log_ring: Arc<LogRing>,
    fishing_ledger: Arc<FishingLedgerStore>,
    backend_kind: BackendKind,
    #[cfg(any(test, debug_assertions, feature = "mock"))]
    mock_control: Option<Arc<MockControl>>,
    _guard: PendingStartGuard,
}

/// Generation-bound stop target snapshotted under `BridgeState` lock (R1.1).
pub(crate) struct StopTarget {
    deadline: Instant,
    is_sync_quit: bool,
    engine: Arc<Engine>,
    was_pending_start: bool,
    was_active: bool,
    phase_before: EnginePhase,
    target_run_id: Option<u64>,
    backend_kind: BackendKind,
    #[cfg(test)]
    physical_release_count: Arc<AtomicU64>,
    #[cfg(any(test, debug_assertions, feature = "mock"))]
    mock_control: Option<Arc<MockControl>>,
}

/// Snapshot of config + paths for read-only blocking probes (`refreshReadiness` / `validateTask`).
pub struct ProbeContext {
    pub config: AppConfig,
    pub config_load_error: Option<String>,
    pub config_path: PathBuf,
    pub base_dir: PathBuf,
    pub asset_overrides: AssetPathOverrides,
    pub env_lookup: EnvLookupFn,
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
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        let exe_dir = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(Path::to_path_buf));
        let (log_ring, tracing_degraded) = init_global_log_ring();
        Self::new_with_env_and_tracing(
            exe_dir.as_deref(),
            &cwd,
            default_env_lookup(),
            AssetPathOverrides::default(),
            log_ring,
            tracing_degraded,
        )
    }

    /// Production environment-resolution entry point accepting an explicit `env_lookup` closure
    /// (enables deterministic testing of `PETIT_BRIDGE_MOCK`, `PETIT_CONFIG_PATH`, and asset env
    /// vars without mutating global process environment).
    #[cfg(test)]
    pub(crate) fn new_with_env(
        exe_dir: Option<&Path>,
        cwd: &Path,
        env_lookup: EnvLookupFn,
        asset_overrides: AssetPathOverrides,
        log_ring: Arc<LogRing>,
    ) -> Self {
        Self::new_with_env_and_tracing(exe_dir, cwd, env_lookup, asset_overrides, log_ring, false)
    }

    fn new_with_env_and_tracing(
        exe_dir: Option<&Path>,
        cwd: &Path,
        env_lookup: EnvLookupFn,
        asset_overrides: AssetPathOverrides,
        log_ring: Arc<LogRing>,
        tracing_degraded: bool,
    ) -> Self {
        let env_cfg = env_lookup("PETIT_CONFIG_PATH");
        let resolved = resolve_base_paths(env_cfg.as_deref(), exe_dir, cwd);

        #[cfg(any(test, debug_assertions, feature = "mock"))]
        if mock_env_enabled_with(&env_lookup) {
            let scenario = env_lookup("PETIT_BRIDGE_MOCK_SCENARIO")
                .map(|s| MockScenario::parse(&s))
                .unwrap_or_else(MockScenario::from_env);
            let control = MockControl::new(scenario);
            return Self::build_internal(
                resolved,
                asset_overrides,
                env_lookup,
                log_ring,
                tracing_degraded,
                BackendKind::Mock,
                Some(control),
            );
        }

        // Only install process-level physical panic/Ctrl+C hooks in Live mode (R4).
        install_panic_emergency_hook();
        install_console_ctrl_emergency_handler();

        Self::build_internal(
            resolved,
            asset_overrides,
            env_lookup,
            log_ring,
            tracing_degraded,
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
        Self::new_live_for_test_with_tracing(base_dir, config_path, overrides, log_ring, false)
    }

    #[cfg(test)]
    pub(crate) fn new_live_for_test_with_tracing(
        base_dir: PathBuf,
        config_path: PathBuf,
        overrides: AssetPathOverrides,
        log_ring: Arc<LogRing>,
        tracing_degraded: bool,
    ) -> Self {
        Self::build_internal(
            ResolvedBasePaths {
                base_dir,
                config_path,
            },
            overrides,
            Arc::new(|_| None),
            log_ring,
            tracing_degraded,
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
        Self::build_internal(
            ResolvedBasePaths {
                base_dir,
                config_path,
            },
            overrides,
            Arc::new(|_| None),
            log_ring,
            false,
            BackendKind::Mock,
            Some(control),
        )
    }

    #[cfg(test)]
    pub(crate) fn physical_release_count(&self) -> u64 {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .physical_release_count
            .load(Ordering::SeqCst)
    }

    fn build_internal(
        resolved: ResolvedBasePaths,
        asset_overrides: AssetPathOverrides,
        env_lookup: EnvLookupFn,
        log_ring: Arc<LogRing>,
        tracing_degraded: bool,
        backend_kind: BackendKind,
        #[cfg(any(test, debug_assertions, feature = "mock"))] mock_control: Option<Arc<MockControl>>,
    ) -> Self {
        // R7: Clearly distinguish "file absent" (Ok(default)) from "read/parse failed" (Err).
        let (config, config_load_error) = match AppConfig::load_or_default(&resolved.config_path) {
            Ok(cfg) => (cfg, None),
            Err(err) => {
                let msg = err.to_string();
                tracing::error!(
                    path = %resolved.config_path.display(),
                    error = %msg,
                    "failed to load existing petit-kit.json on bridge startup; failing closed until explicit saveConfig/resetConfig"
                );
                (AppConfig::default(), Some(msg))
            }
        };

        let (assets, _) = resolve_absolute_assets_with_env(
            &resolved.base_dir,
            &resolved.config_path,
            &asset_overrides,
            &env_lookup,
        );

        let fishing_ledger =
            open_bridge_fishing_ledger(backend_kind, config_load_error.as_deref(), &assets);

        let engine = BridgeState::build_idle_engine_from_parts(
            &resolved.base_dir,
            &config,
            &assets,
            &log_ring,
            &fishing_ledger,
            #[cfg(any(test, debug_assertions, feature = "mock"))]
            mock_control.as_ref(),
        );

        reconfigure_file_log_sink(
            &log_ring,
            backend_kind,
            config_load_error.as_deref(),
            &resolved.base_dir,
            &config,
        );

        Self {
            state: Arc::new(Mutex::new(BridgeState {
                engine,
                engine_gen: 1,
                log_ring,
                fishing_ledger,
                overlay: Arc::new(OverlayController::new()),
                overlay_preview: false,
                config,
                config_load_error,
                config_path: resolved.config_path,
                base_dir: resolved.base_dir,
                assets,
                asset_overrides,
                env_lookup,
                next_launch_gen: 0,
                pending_start: None,
                config_op_in_flight: false,
                wedged: false,
                tracing_degraded,
                backend_kind,
                #[cfg(test)]
                physical_release_count: Arc::new(AtomicU64::new(0)),
                #[cfg(any(test, debug_assertions, feature = "mock"))]
                mock_control,
            })),
        }
    }

    /// Synchronous status snapshot JSON envelope (also drives the Live-mode native overlay off-lock).
    pub fn status_snapshot_json(&self) -> String {
        let (dto_base, backend_kind, config_load_error, overlay, overlay_cfg, ledger, snap_clone, preview) = {
            let mut guard = self
                .state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let snap = guard.engine.status_snapshot();
            let starting = guard.pending_start.is_some();
            if starting || is_active_phase(&snap.phase) {
                guard.overlay_preview = false;
            }
            let preview = guard.overlay_preview;
            let dto = StatusSnapshotDto {
                phase: snap.phase.clone(),
                estop_vk: snap.estop_vk,
                freeze_threshold_ms: snap.freeze_threshold_ms,
                telemetry: snap.telemetry.clone(),
                starting,
                wedged: guard.wedged,
                tracing_degraded: guard.tracing_degraded,
                backend: guard.backend_kind,
                config_path: guard.config_path.to_string_lossy().into_owned(),
                base_dir: guard.base_dir.to_string_lossy().into_owned(),
                config_load_error: guard.config_load_error.clone(),
                overlay_preview: preview,
                overlay_dragged_custom: None,
            };
            (
                dto,
                guard.backend_kind,
                guard.config_load_error.clone(),
                Arc::clone(&guard.overlay),
                guard.config.overlay.clone(),
                Arc::clone(&guard.fishing_ledger),
                snap,
                preview,
            )
        };

        let dragged = if backend_kind == BackendKind::Live && config_load_error.is_none() {
            overlay.take_dragged_custom_position().map(|(x, y)| [x, y])
        } else {
            None
        };
        sync_overlay_if_live(
            backend_kind,
            config_load_error.as_deref(),
            &overlay,
            overlay_cfg,
            snap_clone,
            &ledger,
            preview,
        );

        let mut dto = dto_base;
        dto.overlay_dragged_custom = dragged;
        ok_json(dto)
    }

    /// Enable or disable the idle/stopped draggable overlay preview (R1 / R2 / R3).
    ///
    /// Rejected with `engine_busy` / `engine_wedged` / `config_io` when enabling during an active
    /// run or corrupt config state. In Mock mode, toggles the preview flag only without spawning
    /// any Win32 thread or window.
    pub fn set_overlay_preview_json(&self, enabled: bool) -> String {
        let (backend_kind, config_load_error, overlay, overlay_cfg, engine, ledger, preview_active) = {
            let mut guard = self
                .state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if enabled {
                if let Err(err) = guard.reject_if_not_mutable() {
                    return err_json(err);
                }
                if let Some(ref load_err) = guard.config_load_error {
                    return err_json(BridgeError::new(
                        "config_io",
                        format!(
                            "cannot enable overlay preview while petit-kit.json failed to load: {load_err}"
                        ),
                        Value::Null,
                    ));
                }
            }
            guard.overlay_preview = enabled;
            (
                guard.backend_kind,
                guard.config_load_error.clone(),
                Arc::clone(&guard.overlay),
                guard.config.overlay.clone(),
                Arc::clone(&guard.engine),
                Arc::clone(&guard.fishing_ledger),
                guard.overlay_preview,
            )
        };

        let dragged = if backend_kind == BackendKind::Live && config_load_error.is_none() {
            overlay.take_dragged_custom_position()
        } else {
            None
        };
        let snap = engine.status_snapshot();
        sync_overlay_if_live(
            backend_kind,
            config_load_error.as_deref(),
            &overlay,
            overlay_cfg,
            snap,
            &ledger,
            preview_active,
        );

        ok_json(OverlayPreviewDto {
            preview_active,
            dragged_custom_x: dragged.map(|(x, _)| x),
            dragged_custom_y: dragged.map(|(_, y)| y),
        })
    }

    /// Synchronous zero-disk-I/O daily fishing report from the shared in-memory ledger store.
    pub fn fishing_daily_report_json(&self) -> String {
        let ledger = {
            let guard = self
                .state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            Arc::clone(&guard.fishing_ledger)
        };
        ok_json(ledger.daily_report(current_wall_time_ms()))
    }

    /// Synchronous config + resolved paths JSON envelope.
    /// R7: Fails closed with `config_io` when an existing `petit-kit.json` failed to load on startup.
    /// R2.1: Releases `BridgeState` lock BEFORE running filesystem canonicalize / asset resolution.
    pub fn load_config_json(&self) -> String {
        let (config, base_dir, config_path, asset_overrides, env_lookup) = {
            let guard = self
                .state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if let Some(ref msg) = guard.config_load_error {
                return err_json(BridgeError::new(
                    "config_io",
                    msg.clone(),
                    serde_json::json!({
                        "config_path": guard.config_path.to_string_lossy(),
                        "base_dir": guard.base_dir.to_string_lossy(),
                        "recoverable_with_reset": true
                    }),
                ));
            }
            (
                guard.config.clone(),
                guard.base_dir.clone(),
                guard.config_path.clone(),
                guard.asset_overrides.clone(),
                Arc::clone(&guard.env_lookup),
            )
        };
        // R2.1 & R8: Resolve assets live strictly outside `BridgeState` lock.
        let (assets, _) = resolve_absolute_assets_with_env(
            &base_dir,
            &config_path,
            &asset_overrides,
            &env_lookup,
        );
        let abs_diag = resolve_path_against_base(&base_dir, &config.diagnostics_dir);
        let abs_logs = resolve_path_against_base(&base_dir, &config.logs_dir);
        ok_json(LoadConfigDto {
            config,
            config_path: config_path.to_string_lossy().into_owned(),
            base_dir: base_dir.to_string_lossy().into_owned(),
            resolved_assets: ResolvedAssetsDto {
                templates_dir: assets.templates_dir.to_string_lossy().into_owned(),
                models_dir: assets.models_dir.to_string_lossy().into_owned(),
                ort_dylib: assets
                    .ort_dylib
                    .as_ref()
                    .map(|p| p.to_string_lossy().into_owned()),
                calibration_path: assets
                    .calibration_path
                    .as_ref()
                    .map(|p| p.to_string_lossy().into_owned()),
                ledger_path: assets
                    .ledger_path
                    .as_ref()
                    .map(|p| p.to_string_lossy().into_owned()),
                diagnostics_dir: abs_diag.to_string_lossy().into_owned(),
                logs_dir: abs_logs.to_string_lossy().into_owned(),
            },
        })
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
        if let Err(err) = new_cfg.validate_invariants() {
            return err_json(BridgeError::new("invalid_json", err, Value::Null));
        }
        self.apply_config_update(new_cfg)
    }

    /// Synchronously reset `AppConfig` to defaults, persist atomically, and rebuild the idle
    /// `Engine` preserving the shared `Arc<LogRing>`. Rejected when `starting || wedged || active`.
    pub fn reset_config_json(&self) -> String {
        self.apply_config_update(AppConfig::default())
    }

    fn apply_config_update(&self, new_cfg: AppConfig) -> String {
        // R10: Reject empty/whitespace diagnostics_dir and logs_dir upfront before touching state or disk.
        if new_cfg
            .diagnostics_dir
            .to_string_lossy()
            .trim()
            .is_empty()
        {
            return err_json(BridgeError::new(
                "invalid_json",
                "diagnostics_dir must not be empty or whitespace-only",
                serde_json::json!({ "field": "diagnostics_dir" }),
            ));
        }
        if new_cfg.logs_dir.to_string_lossy().trim().is_empty() {
            return err_json(BridgeError::new(
                "invalid_json",
                "logs_dir must not be empty or whitespace-only",
                serde_json::json!({ "field": "logs_dir" }),
            ));
        }

        // Phase 1 (short lock): validate mutability and reserve `config_op_in_flight`.
        let (old_engine, base_dir, config_path, asset_overrides, env_lookup, backend_kind, current_ledger) = {
            let mut guard = self
                .state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if let Err(err) = guard.reject_if_not_mutable() {
                return err_json(err);
            }
            guard.config_op_in_flight = true;
            (
                Arc::clone(&guard.engine),
                guard.base_dir.clone(),
                guard.config_path.clone(),
                guard.asset_overrides.clone(),
                Arc::clone(&guard.env_lookup),
                guard.backend_kind,
                Arc::clone(&guard.fishing_ledger),
            )
        };
        let _op_guard = ConfigOpGuard {
            state: Arc::clone(&self.state),
        };

        // Phase 2 (off-lock, R6): confirm previous OS worker thread (including TLS destructors)
        // has actually exited BEFORE writing disk or dropping the old `Engine`.
        match old_engine.try_reclaim_exited_worker(WORKER_RECLAIM_TIMEOUT) {
            ReclaimWorkerOutcome::Exited => {}
            ReclaimWorkerOutcome::Active => {
                return err_json(BridgeError::new(
                    "engine_busy",
                    "engine worker is still active; stop the task before modifying configuration",
                    Value::Null,
                ));
            }
            ReclaimWorkerOutcome::TimedOutDetached { run_id } => {
                let mut guard = self
                    .state
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                guard.wedged = true;
                return err_json(BridgeError::new(
                    "engine_wedged",
                    format!(
                        "previous run_id={run_id} worker thread did not exit (e.g. blocked in TLS destructor); refusing to overwrite configuration or drop Engine"
                    ),
                    serde_json::json!({ "run_id": run_id }),
                ));
            }
        }

        // Phase 3 (off-lock, R8 & R10): live path-conflict + diagnostics_dir checks, atomic save.
        let (assets, conflict) = resolve_absolute_assets_with_env(
            &base_dir,
            &config_path,
            &asset_overrides,
            &env_lookup,
        );
        if let Some(msg) = conflict {
            return err_json(BridgeError::new("path_conflict", msg, Value::Null));
        }
        if let Err(msg) = validate_and_resolve_diagnostics_dir(&base_dir, &new_cfg.diagnostics_dir) {
            return err_json(BridgeError::new(
                "path_conflict",
                msg,
                serde_json::json!({ "diagnostics_dir": new_cfg.diagnostics_dir.to_string_lossy() }),
            ));
        }
        if let Err(msg) = validate_and_resolve_output_dir("logs_dir", &base_dir, &new_cfg.logs_dir)
        {
            return err_json(BridgeError::new(
                "path_conflict",
                msg,
                serde_json::json!({ "logs_dir": new_cfg.logs_dir.to_string_lossy() }),
            ));
        }
        if let Err(err) = new_cfg.save(&config_path) {
            return err_json(BridgeError::new(
                "config_io",
                err.to_string(),
                serde_json::json!({ "config_path": config_path.to_string_lossy() }),
            ));
        }

        // Upgrade `MemoryOnly` ledger to `ReadWrite` off-lock when recovering from startup
        // `config_load_error` or an R8 conflict in Live mode; otherwise preserve the exact shared
        // `Arc<FishingLedgerStore>`.
        let upgraded_ledger = upgrade_ledger_if_needed(backend_kind, &current_ledger, &assets);

        // Phase 4 (short lock, R6): install rebuilt idle Engine, move old Engine out, drop
        // `BridgeState` lock FIRST, then hot-swap file log sink, update overlay in-place, and
        // drop `old_engine` outside lock.
        let (dto, replaced_engine, log_ring, backend_kind, saved_cfg, overlay, ledger, new_engine, preview) = {
            let mut guard = self
                .state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if guard.wedged {
                return err_json(BridgeError::new(
                    "engine_wedged",
                    "engine became wedged during configuration save",
                    Value::Null,
                ));
            }
            if let Some(ledger) = upgraded_ledger {
                guard.fishing_ledger = ledger;
            }
            let rebuilt = guard.rebuild_idle_engine(&new_cfg, &assets);
            let new_engine = Arc::clone(&rebuilt);
            let replaced = guard.replace_engine(rebuilt);
            guard.config = new_cfg.clone();
            guard.assets = assets.clone();
            guard.config_load_error = None;
            (
                guard.load_config_dto_with_assets(&assets),
                replaced,
                Arc::clone(&guard.log_ring),
                guard.backend_kind,
                new_cfg,
                Arc::clone(&guard.overlay),
                Arc::clone(&guard.fishing_ledger),
                new_engine,
                guard.overlay_preview,
            )
        };
        reconfigure_file_log_sink(&log_ring, backend_kind, None, &base_dir, &saved_cfg);
        sync_overlay_if_live(
            backend_kind,
            None,
            &overlay,
            saved_cfg.overlay,
            new_engine.status_snapshot(),
            &ledger,
            preview,
        );
        drop(replaced_engine);
        drop(old_engine);
        ok_json(dto)
    }

    /// R10: Validate and resolve `diagnostics_dir` against `base_dir` (rejecting empty paths and
    /// symlink/reparse-point traversal), create missing segments safely, and return absolute path.
    pub fn ensure_diagnostics_dir_json(&self) -> String {
        let (base_dir, raw_diag) = {
            let guard = self
                .state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            (guard.base_dir.clone(), guard.config.diagnostics_dir.clone())
        };
        match ensure_diagnostics_dir_no_symlink(&base_dir, &raw_diag) {
            Ok(abs_dir) => ok_json(EnsureDiagnosticsDirDto {
                path: abs_dir.to_string_lossy().into_owned(),
            }),
            Err(err) => err_json(err),
        }
    }

    /// Snapshot the diagnostics directory configuration and active backend for blocking
    /// `openDiagnosticsDir()` execution off the NSH core thread.
    pub fn open_diagnostics_context(&self) -> OpenDiagnosticsContext {
        let guard = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        OpenDiagnosticsContext {
            base_dir: guard.base_dir.clone(),
            raw_diag: guard.config.diagnostics_dir.clone(),
            backend_kind: guard.backend_kind,
        }
    }

    /// Validate/create `diagnostics_dir` via `ensure_diagnostics_dir_no_symlink` and open it in
    /// the OS file manager (Live backend only; Mock backend never spawns an OS process).
    pub fn compute_open_diagnostics_dir_json(ctx: OpenDiagnosticsContext) -> String {
        Self::compute_open_diagnostics_dir_json_with_launcher(ctx, spawn_system_file_manager)
    }

    fn compute_open_diagnostics_dir_json_with_launcher<F>(
        ctx: OpenDiagnosticsContext,
        launch: F,
    ) -> String
    where
        F: FnOnce(&Path) -> io::Result<()>,
    {
        let abs_dir = match ensure_diagnostics_dir_no_symlink(&ctx.base_dir, &ctx.raw_diag) {
            Ok(dir) => dir,
            Err(err) => return err_json(err),
        };
        let open_target = normalize_dir_for_file_manager(&abs_dir);
        let path_str = open_target.to_string_lossy().into_owned();

        if ctx.backend_kind == BackendKind::Mock {
            return ok_json(OpenDiagnosticsDirDto {
                path: path_str,
                opened: true,
            });
        }

        match launch(&open_target) {
            Ok(()) => ok_json(OpenDiagnosticsDirDto {
                path: path_str,
                opened: true,
            }),
            Err(err) => err_json(BridgeError::new(
                "io_error",
                format!(
                    "failed to open diagnostics directory '{}': {err}",
                    open_target.display()
                ),
                serde_json::json!({
                    "path": path_str,
                    "opened": false
                }),
            )),
        }
    }

    /// Validate and resolve `logs_dir` against `base_dir` (rejecting empty paths and
    /// symlink/reparse-point traversal), create missing segments safely, and return absolute path.
    pub fn ensure_logs_dir_json(&self) -> String {
        let (base_dir, raw_logs) = {
            let guard = self
                .state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            (guard.base_dir.clone(), guard.config.logs_dir.clone())
        };
        match ensure_logs_dir_no_symlink(&base_dir, &raw_logs) {
            Ok(abs_dir) => ok_json(EnsureDiagnosticsDirDto {
                path: abs_dir.to_string_lossy().into_owned(),
            }),
            Err(err) => err_json(err),
        }
    }

    /// Snapshot the logs directory configuration and active backend for blocking `openLogsDir()`
    /// execution off the NSH core thread.
    pub fn open_logs_context(&self) -> OpenLogsContext {
        let guard = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        OpenLogsContext {
            base_dir: guard.base_dir.clone(),
            raw_logs: guard.config.logs_dir.clone(),
            backend_kind: guard.backend_kind,
        }
    }

    /// Validate/create `logs_dir` via `ensure_logs_dir_no_symlink` and open it in the OS file
    /// manager (Live backend only; Mock backend never spawns an OS process).
    pub fn compute_open_logs_dir_json(ctx: OpenLogsContext) -> String {
        Self::compute_open_logs_dir_json_with_launcher(ctx, spawn_system_file_manager)
    }

    fn compute_open_logs_dir_json_with_launcher<F>(ctx: OpenLogsContext, launch: F) -> String
    where
        F: FnOnce(&Path) -> io::Result<()>,
    {
        let abs_dir = match ensure_logs_dir_no_symlink(&ctx.base_dir, &ctx.raw_logs) {
            Ok(dir) => dir,
            Err(err) => return err_json(err),
        };
        let open_target = normalize_dir_for_file_manager(&abs_dir);
        let path_str = open_target.to_string_lossy().into_owned();

        if ctx.backend_kind == BackendKind::Mock {
            return ok_json(OpenDiagnosticsDirDto {
                path: path_str,
                opened: true,
            });
        }

        match launch(&open_target) {
            Ok(()) => ok_json(OpenDiagnosticsDirDto {
                path: path_str,
                opened: true,
            }),
            Err(err) => err_json(BridgeError::new(
                "io_error",
                format!(
                    "failed to open logs directory '{}': {err}",
                    open_target.display()
                ),
                serde_json::json!({
                    "path": path_str,
                    "opened": false
                }),
            )),
        }
    }

    /// R1 + R5 Step 1 (runs on NSH core thread with ZERO disk I/O):
    /// Parse `taskKind` and optional `configJson` (R9 strict), verify mutability & R7 fail-closed
    /// config state, allocate a launch generation + pre-created `Arc<StopSignal>`, and release
    /// `BridgeState` lock immediately.
    pub fn reserve_start_task(
        &self,
        task_kind_raw: &str,
        config_json: Option<&str>,
    ) -> Result<ReservedStart, BridgeError> {
        let task_kind = TaskKind::parse(task_kind_raw)?;
        let parsed_cfg = parse_optional_config_json(config_json)?;
        if let Some(ref cfg) = parsed_cfg {
            if cfg.diagnostics_dir.to_string_lossy().trim().is_empty() {
                return Err(BridgeError::new(
                    "invalid_json",
                    "diagnostics_dir must not be empty or whitespace-only",
                    serde_json::json!({ "field": "diagnostics_dir" }),
                ));
            }
            if cfg.logs_dir.to_string_lossy().trim().is_empty() {
                return Err(BridgeError::new(
                    "invalid_json",
                    "logs_dir must not be empty or whitespace-only",
                    serde_json::json!({ "field": "logs_dir" }),
                ));
            }
        }

        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.reject_if_not_mutable()?;

        // R7 / R7.1: Refuse ALL `startTask` calls (whether or not `configJson` was passed) while
        // `config_load_error` is active so broken/deprecated config files can only be cleared by
        // explicit `saveConfig()` or `resetConfig()`.
        if let Some(ref load_err) = guard.config_load_error {
            return Err(BridgeError::new(
                "config_io",
                format!(
                    "cannot start task while petit-kit.json failed to load: {load_err}; call saveConfig or resetConfig to recover explicitly"
                ),
                serde_json::json!({
                    "config_path": guard.config_path.to_string_lossy(),
                    "recoverable_with_reset": true
                }),
            ));
        }

        guard.next_launch_gen = guard.next_launch_gen.saturating_add(1);
        let launch_gen = guard.next_launch_gen;
        let stop_signal = Arc::new(StopSignal::new());
        let prev_engine_gen_at_reserve = guard.engine_gen;
        let (_, prev_run_id_at_reserve) = guard.engine.current_phase_and_run_id();
        // R1: Immediately disarm any idle draggable overlay preview when reserving a run.
        let had_preview = std::mem::replace(&mut guard.overlay_preview, false);
        let overlay = Arc::clone(&guard.overlay);
        let preview_sync_cfg = guard.config.overlay.clone();
        guard.pending_start = Some(PendingStart {
            launch_gen,
            stop: Arc::clone(&stop_signal),
            prev_engine_gen_at_reserve,
            prev_run_id_at_reserve,
        });

        let reserved = ReservedStart {
            state: Arc::clone(&self.state),
            launch_gen,
            stop_signal,
            task_kind,
            parsed_cfg,
            prev_engine: Arc::clone(&guard.engine),
            current_config: guard.config.clone(),
            current_assets: guard.assets.clone(),
            config_path: guard.config_path.clone(),
            base_dir: guard.base_dir.clone(),
            asset_overrides: guard.asset_overrides.clone(),
            env_lookup: Arc::clone(&guard.env_lookup),
            log_ring: Arc::clone(&guard.log_ring),
            fishing_ledger: Arc::clone(&guard.fishing_ledger),
            backend_kind: guard.backend_kind,
            #[cfg(any(test, debug_assertions, feature = "mock"))]
            mock_control: guard.mock_control.clone(),
            _guard: PendingStartGuard {
                state: Arc::clone(&self.state),
                launch_gen,
            },
        };
        let prev_engine_for_sync = Arc::clone(&reserved.prev_engine);
        let ledger_for_sync = Arc::clone(&reserved.fishing_ledger);
        let backend_for_sync = reserved.backend_kind;
        drop(guard);
        if had_preview {
            sync_overlay_if_live(
                backend_for_sync,
                None,
                &overlay,
                preview_sync_cfg,
                prev_engine_for_sync.status_snapshot(),
                &ledger_for_sync,
                false,
            );
        }
        Ok(reserved)
    }

    /// R1 + R5 + R6 + R8 + R10 Step 2 (runs on `nsh_core::prelude::blocking` thread pool):
    /// Reclaims previous worker, performs live path-conflict and diagnostics_dir checks,
    /// atomically saves optional config & rebuilds idle `Engine` off the UI thread, and invokes
    /// `Engine::start_with_stop_signal` with the generation's pre-created `Arc<StopSignal>`.
    pub fn execute_reserved_start(reserved: ReservedStart) -> String {
        Self::execute_reserved_start_inner(reserved).0
    }

    fn execute_reserved_start_inner(reserved: ReservedStart) -> (String, PendingStartGuard) {
        let ReservedStart {
            state,
            launch_gen,
            stop_signal,
            task_kind,
            parsed_cfg,
            prev_engine,
            current_config,
            current_assets,
            config_path,
            base_dir,
            asset_overrides,
            env_lookup,
            log_ring,
            fishing_ledger,
            backend_kind,
            #[cfg(any(test, debug_assertions, feature = "mock"))]
            mock_control,
            _guard,
        } = reserved;

        // R1: Fast-abort if stop arrived between `reserve_start_task` and blocking thread entry.
        if stop_signal.is_stopped() {
            return (
                err_json(BridgeError::from_engine_error(EngineError::Stopped(
                    stop_signal.reason(),
                ))),
                _guard,
            );
        }

        // R6: Ensure previous run's OS worker thread (including TLS destructors) has exited
        // before touching disk or rebuilding/dropping the old `Engine`.
        match prev_engine.try_reclaim_exited_worker(WORKER_RECLAIM_TIMEOUT) {
            ReclaimWorkerOutcome::Exited => {}
            ReclaimWorkerOutcome::Active => {
                return (
                    err_json(BridgeError::new(
                        "engine_busy",
                        "previous engine worker is still active",
                        Value::Null,
                    )),
                    _guard,
                );
            }
            ReclaimWorkerOutcome::TimedOutDetached { run_id } => {
                let mut guard = state
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                guard.wedged = true;
                return (
                    err_json(BridgeError::new(
                        "engine_wedged",
                        format!(
                            "previous run_id={run_id} worker thread did not exit (e.g. blocked in TLS destructor); restart app before starting"
                        ),
                        serde_json::json!({ "run_id": run_id }),
                    )),
                    _guard,
                );
            }
        }

        if stop_signal.is_stopped() {
            return (
                err_json(BridgeError::from_engine_error(EngineError::Stopped(
                    stop_signal.reason(),
                ))),
                _guard,
            );
        }

        // R8: Always resolve assets & calibration path conflict live (never stale cached state).
        let (live_assets, conflict) = resolve_absolute_assets_with_env(
            &base_dir,
            &config_path,
            &asset_overrides,
            &env_lookup,
        );
        if let Some(msg) = conflict {
            return (
                err_json(BridgeError::new("path_conflict", msg, Value::Null)),
                _guard,
            );
        }

        let effective_cfg = parsed_cfg.as_ref().unwrap_or(&current_config);
        // R10: Validate diagnostics_dir and logs_dir before saving or starting.
        if let Err(msg) =
            validate_and_resolve_diagnostics_dir(&base_dir, &effective_cfg.diagnostics_dir)
        {
            return (
                err_json(BridgeError::new(
                    "path_conflict",
                    msg,
                    serde_json::json!({
                        "diagnostics_dir": effective_cfg.diagnostics_dir.to_string_lossy()
                    }),
                )),
                _guard,
            );
        }
        if let Err(msg) = validate_and_resolve_output_dir("logs_dir", &base_dir, &effective_cfg.logs_dir)
        {
            return (
                err_json(BridgeError::new(
                    "path_conflict",
                    msg,
                    serde_json::json!({
                        "logs_dir": effective_cfg.logs_dir.to_string_lossy()
                    }),
                )),
                _guard,
            );
        }

        // R5 + R8: Off-lock Live-mode ledger upgrade if startup began in `MemoryOnly` due to a
        // now-resolved R8 symlink/path conflict (without requiring a prior `saveConfig`).
        let upgraded_ledger = upgrade_ledger_if_needed(backend_kind, &fishing_ledger, &live_assets);
        let effective_ledger = upgraded_ledger.as_ref().unwrap_or(&fishing_ledger);

        // R5: Atomic disk save + idle Engine rebuild happens off the NSH core thread.
        let target_engine = if let Some(new_cfg) = parsed_cfg {
            if stop_signal.is_stopped() {
                return (
                    err_json(BridgeError::from_engine_error(EngineError::Stopped(
                        stop_signal.reason(),
                    ))),
                    _guard,
                );
            }
            if let Err(err) = new_cfg.save(&config_path) {
                return (
                    err_json(BridgeError::new(
                        "config_io",
                        err.to_string(),
                        serde_json::json!({ "config_path": config_path.to_string_lossy() }),
                    )),
                    _guard,
                );
            }

            let rebuilt = BridgeState::build_idle_engine_from_parts(
                &base_dir,
                &new_cfg,
                &live_assets,
                &log_ring,
                effective_ledger,
                #[cfg(any(test, debug_assertions, feature = "mock"))]
                mock_control.as_ref(),
            );

            // Commit rebuilt idle Engine under short lock, then drop replaced Engine off-lock (R6).
            let (replaced, cancelled_or_wedged) = {
                let mut guard = state
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                let still_owner = guard
                    .pending_start
                    .as_ref()
                    .is_some_and(|p| p.launch_gen == launch_gen);
                let replaced = guard.replace_engine(Arc::clone(&rebuilt));
                if let Some(ledger) = upgraded_ledger {
                    guard.fishing_ledger = ledger;
                }
                guard.config = new_cfg.clone();
                guard.assets = live_assets.clone();
                guard.config_load_error = None;
                let abort_err = if guard.wedged {
                    Some(BridgeError::new(
                        "engine_wedged",
                        "engine became wedged before start could launch",
                        Value::Null,
                    ))
                } else if !still_owner || stop_signal.is_stopped() {
                    Some(BridgeError::from_engine_error(EngineError::Stopped(
                        stop_signal.reason(),
                    )))
                } else {
                    None
                };
                (replaced, abort_err)
            };
            reconfigure_file_log_sink(&log_ring, backend_kind, None, &base_dir, &new_cfg);
            drop(replaced);
            drop(prev_engine);

            if let Some(err) = cancelled_or_wedged {
                return (err_json(err), _guard);
            }
            rebuilt
        } else if live_assets != current_assets || upgraded_ledger.is_some() {
            // R8: If asset paths (e.g. resolved calibration_path / ledger_path) changed since
            // startup or the Live ledger upgraded from `MemoryOnly` -> `ReadWrite`, refresh the
            // idle Engine and shared ledger before starting.
            let rebuilt = BridgeState::build_idle_engine_from_parts(
                &base_dir,
                &current_config,
                &live_assets,
                &log_ring,
                effective_ledger,
                #[cfg(any(test, debug_assertions, feature = "mock"))]
                mock_control.as_ref(),
            );
            let (replaced, abort_err) = {
                let mut guard = state
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                let still_owner = guard
                    .pending_start
                    .as_ref()
                    .is_some_and(|p| p.launch_gen == launch_gen);
                let replaced = guard.replace_engine(Arc::clone(&rebuilt));
                if let Some(ledger) = upgraded_ledger {
                    guard.fishing_ledger = ledger;
                }
                guard.assets = live_assets.clone();
                let err = if guard.wedged {
                    Some(BridgeError::new(
                        "engine_wedged",
                        "engine became wedged before start could launch",
                        Value::Null,
                    ))
                } else if !still_owner || stop_signal.is_stopped() {
                    Some(BridgeError::from_engine_error(EngineError::Stopped(
                        stop_signal.reason(),
                    )))
                } else {
                    None
                };
                (replaced, err)
            };
            drop(replaced);
            drop(prev_engine);
            if let Some(err) = abort_err {
                return (err_json(err), _guard);
            }
            rebuilt
        } else {
            prev_engine
        };

        let task = {
            let guard = state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if guard.wedged {
                return (
                    err_json(BridgeError::new(
                        "engine_wedged",
                        "engine became wedged before start could launch",
                        Value::Null,
                    )),
                    _guard,
                );
            }
            if stop_signal.is_stopped() {
                return (
                    err_json(BridgeError::from_engine_error(EngineError::Stopped(
                        stop_signal.reason(),
                    ))),
                    _guard,
                );
            }
            task_kind.build_task_config(&guard.config)
        };

        // R1: Bind the exact pre-created `stop_signal` into `Engine`'s `RunHandle`.
        let out = match target_engine.start_with_stop_signal(task, stop_signal) {
            Ok(run_id) => ok_json(StartTaskDto { run_id }),
            Err(err) => err_json(BridgeError::from_engine_error(err)),
        };
        (out, _guard)
    }

    /// Convenience blocking start helper for pure-Rust tests.
    #[cfg(test)]
    pub fn start_task_blocking(&self, task_kind: &str, config_json: Option<&str>) -> String {
        match self.reserve_start_task(task_kind, config_json) {
            Ok(reserved) => Self::execute_reserved_start(reserved),
            Err(err) => err_json(err),
        }
    }

    /// Snapshot a generation-bound stop target under a short `BridgeState` lock
    /// (R1.1 / R1.1a / R1.1b / R1.1c).
    ///
    /// Ordering invariant (R1.1c): when a `pending_start` exists, `pending.stop.trigger(...)` MUST
    /// execute BEFORE reading `guard.engine.current_phase_and_run_id()`.
    /// - If `start_with_stop_signal()` has not yet published `RunHandle` under `lifecycle`, it is
    ///   guaranteed to observe `handle.stop.is_stopped() == true` right after publishing and abort
    ///   with zero side effects.
    /// - If `start_with_stop_signal()` already published `RunHandle`, `current_phase_and_run_id()`
    ///   is guaranteed to observe the new `run_id` and route through full Engine stop/drain/timeout.
    pub(crate) fn snapshot_stop_target(&self, timeout: Duration, is_sync_quit: bool) -> StopTarget {
        self.snapshot_stop_target_with_post_trigger_hook(timeout, is_sync_quit, || {})
    }

    fn snapshot_stop_target_with_post_trigger_hook(
        &self,
        timeout: Duration,
        is_sync_quit: bool,
        after_pending_trigger: impl FnOnce(),
    ) -> StopTarget {
        let deadline = Instant::now() + timeout;
        let guard = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let cur_engine_gen = guard.engine_gen;
        let pending_snapshot = guard.pending_start.as_ref().map(|pending| {
            // R1 / R1.1c: Trigger pending launch's `StopSignal` BEFORE snapshotting `lifecycle`.
            pending.stop.trigger(StopReason::UserRequested);
            (
                pending.prev_engine_gen_at_reserve,
                pending.prev_run_id_at_reserve,
            )
        });
        if pending_snapshot.is_some() {
            after_pending_trigger();
        }
        let (phase, cur_run_id) = guard.engine.current_phase_and_run_id();
        let (was_pending_start, target_run_id) =
            if let Some((prev_engine_gen, prev_run_id)) = pending_snapshot {
                // R1.1 / R1.1b: Only target `Engine` if the pending launch has ALREADY installed a
                // newer `RunHandle` (comparing `(engine_gen, run_id)` so a rebuilt Engine whose
                // `run_id` restarts at `1` is still recognized as a new run, while an idle rebuilt
                // Engine with `cur_run_id == None` or an unchanged historical run is never mis-targeted).
                let is_new_run = cur_run_id.is_some()
                    && (cur_engine_gen, cur_run_id) != (prev_engine_gen, prev_run_id);
                let target = if is_new_run { cur_run_id } else { None };
                (true, target)
            } else {
                (false, cur_run_id)
            };
        let active = was_pending_start || is_active_phase(&phase);
        StopTarget {
            deadline,
            is_sync_quit,
            engine: Arc::clone(&guard.engine),
            was_pending_start,
            was_active: active,
            phase_before: phase,
            target_run_id,
            backend_kind: guard.backend_kind,
            #[cfg(test)]
            physical_release_count: Arc::clone(&guard.physical_release_count),
            #[cfg(any(test, debug_assertions, feature = "mock"))]
            mock_control: guard.mock_control.clone(),
        }
    }

    /// Execute a previously snapshotted generation-bound stop target outside `BridgeState` lock.
    pub(crate) fn execute_stop_target(&self, snap: StopTarget) -> String {
        // R2 + R4: Backend-isolated immediate non-blocking emergency release for active Preflight
        // (before `start_capture_and_safety` registered `handle.input`).
        // - Live mode: lock-free raw OS whitelist release (ZERO blocking callbacks / drain_cv waits).
        // - Mock mode: pure mock counter increment (ZERO physical OS SendInput calls).
        if snap.is_sync_quit
            && snap.was_active
            && matches!(snap.phase_before, EnginePhase::Preflight | EnginePhase::Idle)
        {
            match snap.backend_kind {
                BackendKind::Live => {
                    #[cfg(test)]
                    snap.physical_release_count.fetch_add(1, Ordering::SeqCst);
                    trigger_raw_whitelist_release_nonblocking();
                }
                BackendKind::Mock => {
                    #[cfg(any(test, debug_assertions, feature = "mock"))]
                    if let Some(ref ctrl) = snap.mock_control {
                        ctrl.record_mock_preflight_release();
                    }
                }
            }
        }

        // R1.1 + R2 + R3: Stop ONLY the exact snapshotted `target_run_id` under the single
        // `deadline` so a delayed stop request can never kill a newer run generation or return
        // a historical run's `Completed` reason.
        let outcome = match snap.target_run_id {
            Some(expected_run_id) => snap
                .engine
                .stop_run_with_outcome_until(expected_run_id, snap.deadline),
            None => EngineStopOutcome::NoRun,
        };
        let after_phase = snap.engine.status_snapshot().phase;

        let (stopped, timed_out, reason) = match outcome {
            EngineStopOutcome::Completed { reason, .. } => (true, false, Some(reason)),
            EngineStopOutcome::NoRun => {
                if snap.was_pending_start {
                    // Pending launch was cancelled via `pending_start.stop` before `RunHandle`
                    // publication; `start_with_stop_signal` will observe `Stopped` immediately.
                    (true, false, Some(StopReason::UserRequested))
                } else {
                    (true, false, None)
                }
            }
            EngineStopOutcome::SelfStop { .. } => (false, false, Some(StopReason::UserRequested)),
            EngineStopOutcome::TimedOut { .. } => (false, true, None),
        };

        let (wedged, log_ring) = {
            let mut guard = self
                .state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if timed_out {
                guard.wedged = true;
            }
            (guard.wedged, Arc::clone(&guard.log_ring))
        };

        // Non-blocking flush covers both async graceful stops (`stopTask` / `quitRequest`) and
        // synchronous `stopSync` without ever consuming the 100 ms stop deadline.
        log_ring.request_file_flush();

        ok_json(StopTaskDto {
            stopped,
            timed_out,
            wedged,
            reason,
            phase: after_phase,
        })
    }

    /// R1 + R1.1 + R2 + R3 + R4: Single-deadline, generation-bound stop with backend-isolated
    /// emergency release and structured `EngineStopOutcome` timeout/wedged detection.
    pub fn stop_with_budget_json(&self, timeout: Duration, is_sync_quit: bool) -> String {
        let target = self.snapshot_stop_target(timeout, is_sync_quit);
        self.execute_stop_target(target)
    }

    /// Synchronous bounded stop dedicated to `Application.on("quit")` / window close
    /// (guaranteed to stay safely inside NSH's 200 ms quit budget).
    /// Non-blocking file log flush and overlay shutdown (`< 0.1 ms`, never joined) are signaled
    /// strictly AFTER the 100 ms input/worker stop path completes (R2).
    pub fn stop_sync_json(&self) -> String {
        let out = self.stop_with_budget_json(SYNC_STOP_TIMEOUT, true);
        let overlay = {
            let mut guard = self
                .state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.overlay_preview = false;
            Arc::clone(&guard.overlay)
        };
        overlay.request_shutdown_nonblocking();
        out
    }

    /// Snapshot current config/paths under lock for read-only blocking probes.
    pub fn probe_context(&self) -> ProbeContext {
        let guard = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        ProbeContext {
            config: guard.config.clone(),
            config_load_error: guard.config_load_error.clone(),
            config_path: guard.config_path.clone(),
            base_dir: guard.base_dir.clone(),
            asset_overrides: guard.asset_overrides.clone(),
            env_lookup: Arc::clone(&guard.env_lookup),
            wedged: guard.wedged,
        }
    }

    /// Read-only readiness check (ZERO ONNX initialization, ZERO disk writes).
    /// R8 + R10: Re-evaluates calibration path conflict and diagnostics_dir safety live.
    pub fn compute_readiness_json(ctx: ProbeContext) -> String {
        let (assets, _sidecar_conflict) = resolve_absolute_assets_with_env(
            &ctx.base_dir,
            &ctx.config_path,
            &ctx.asset_overrides,
            &ctx.env_lookup,
        );
        let bag_full_path = assets
            .templates_dir
            .join("cooking")
            .join("cook_bag_full.png");
        let (embedded_core_count, embedded_ready) = match CookingVision::from_embedded_only() {
            Ok(v) => (v.embedded_template_count(), true),
            Err(_) => (10, false),
        };
        let (bag_full_present, bag_full_error) =
            match CookingVision::load_optional_bag_full_template(&assets.templates_dir) {
                Ok(Some(_)) => (true, None),
                Ok(None) => (false, None),
                Err(err) => (false, Some(err.to_string())),
            };

        let pond_models = probe_model_pool(
            &assets.models_dir,
            &ALL_POND_MODELS,
            validate_pond_model_files(&assets.models_dir),
        );
        let coastal_models = probe_model_pool(
            &assets.models_dir,
            &ALL_COASTAL_MODELS,
            validate_coastal_model_files(&assets.models_dir),
        );

        let ort_dylib =
            probe_ort_dylib_readiness(assets.ort_dylib.as_deref(), assets.ort_dylib_source);

        let cal_conflict = check_calibration_path_conflict(&ctx.config_path);
        let cal_path = if cal_conflict.is_some() {
            None
        } else {
            assets
                .calibration_path
                .clone()
                .or_else(|| Some(calibration_path_beside(&ctx.config_path)))
        };
        let calibration = PathStatusDto {
            path: cal_path.as_ref().map(|p| p.to_string_lossy().into_owned()),
            exists: cal_path.as_ref().is_some_and(|p| p.is_file()),
            conflict: cal_conflict,
        };

        let ledger_conflict = check_ledger_path_conflict(&ctx.config_path);
        let ledger_path = if ledger_conflict.is_some() {
            None
        } else {
            assets
                .ledger_path
                .clone()
                .or_else(|| Some(ledger_path_beside(&ctx.config_path)))
        };
        let ledger = PathStatusDto {
            path: ledger_path
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned()),
            exists: ledger_path.as_ref().is_some_and(|p| p.is_file()),
            conflict: ledger_conflict,
        };

        // R10 / R10.1: Share the exact same `validate_and_resolve_output_dir` rule as
        // `ensureDiagnosticsDir` / `ensureLogsDir`, populating conflicts truthfully.
        let diagnostics_dir =
            probe_output_dir_status("diagnostics_dir", &ctx.base_dir, &ctx.config.diagnostics_dir);
        let logs_dir = probe_output_dir_status("logs_dir", &ctx.base_dir, &ctx.config.logs_dir);

        ok_json(ReadinessDto {
            templates: TemplatesReadinessDto {
                dir: assets.templates_dir.to_string_lossy().into_owned(),
                embedded_core_count,
                embedded_ready,
                bag_full_path: bag_full_path.to_string_lossy().into_owned(),
                bag_full_present,
                bag_full_error,
            },
            pond_models,
            coastal_models,
            ort_dylib,
            calibration,
            ledger,
            diagnostics_dir,
            logs_dir,
        })
    }

    /// Read-only task validation reusing `petit-engine`'s `validate_prestart` and model-file
    /// validators so PR-10b TSX never duplicates business rules.
    /// R7 + R8 + R9 + R10: Strict optional JSON, live path conflict, fail-closed config_load_error,
    /// and diagnostics_dir safety checks.
    pub fn compute_validate_task_json(
        ctx: ProbeContext,
        task_kind_raw: &str,
        config_json: Option<&str>,
    ) -> String {
        let task_kind = match TaskKind::parse(task_kind_raw) {
            Ok(k) => k,
            Err(err) => return err_json(err),
        };
        let parsed_override = match parse_optional_config_json(config_json) {
            Ok(opt) => opt,
            Err(err) => return err_json(err),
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

        // R7 / R7.1: Whenever startup failed to load existing `petit-kit.json`, surface
        // `config_load_error` blocker unconditionally (even when `configJson` is passed) so the
        // UI reflects that explicit `saveConfig`/`resetConfig` recovery is required first.
        if let Some(ref load_err) = ctx.config_load_error {
            blockers.push(ValidationIssueDto {
                code: "config_load_error".into(),
                message: load_err.clone(),
            });
        }

        let cfg = parsed_override.unwrap_or_else(|| ctx.config.clone());

        // R8: Live calibration path-conflict resolution.
        let (assets, cal_conflict) = resolve_absolute_assets_with_env(
            &ctx.base_dir,
            &ctx.config_path,
            &ctx.asset_overrides,
            &ctx.env_lookup,
        );
        if let Some(conflict) = cal_conflict {
            blockers.push(ValidationIssueDto {
                code: "path_conflict".into(),
                message: conflict,
            });
        }

        // R10: Live diagnostics_dir and logs_dir validation.
        if let Err(msg) = validate_and_resolve_diagnostics_dir(&ctx.base_dir, &cfg.diagnostics_dir) {
            blockers.push(ValidationIssueDto {
                code: "diagnostics_dir_invalid".into(),
                message: msg,
            });
        }
        if let Err(msg) = validate_and_resolve_output_dir("logs_dir", &ctx.base_dir, &cfg.logs_dir)
        {
            blockers.push(ValidationIssueDto {
                code: "logs_dir_invalid".into(),
                message: msg,
            });
        }
        if let Err(msg) = cfg.validate_invariants() {
            blockers.push(ValidationIssueDto {
                code: "overlay_config_invalid".into(),
                message: msg,
            });
        }

        match task_kind {
            TaskKind::Cooking => {
                match petit_engine::tasks::cooking::validate_prestart(&cfg.cooking, &assets) {
                    Ok(vision) => {
                        if !vision.has_bag_full_template() {
                            let message = if cfg.cooking.max_rounds == 0 {
                                "未检测到 cook_bag_full.png，将持续烹饪至材料耗尽或手动停机（运行期仍启用连续无奖励两轮异常兜底停机）。"
                            } else {
                                "未检测到 cook_bag_full.png，运行期仅依赖连续无奖励两轮异常兜底停机。"
                            };
                            warnings.push(ValidationIssueDto {
                                code: "bag_full_template_missing".into(),
                                message: message.into(),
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
                if let Err(err) = validate_pond_model_files(&assets.models_dir) {
                    blockers.push(ValidationIssueDto {
                        code: "model_files_missing".into(),
                        message: err.to_string(),
                    });
                }
                check_ort_dylib_blocker(&assets, &mut blockers);
                check_gold_only_short_timeout_warning(
                    cfg.pond.target_quality,
                    cfg.pond.no_catch_timeout_min,
                    &mut warnings,
                );
            }
            TaskKind::Coastal => {
                if let Err(err) = petit_engine::tasks::coastal::validate_prestart(&cfg.coastal) {
                    blockers.push(ValidationIssueDto {
                        code: "unbounded_run".into(),
                        message: err.to_string(),
                    });
                }
                if let Err(err) = validate_coastal_model_files(&assets.models_dir) {
                    blockers.push(ValidationIssueDto {
                        code: "model_files_missing".into(),
                        message: err.to_string(),
                    });
                }
                check_ort_dylib_blocker(&assets, &mut blockers);
                check_gold_only_short_timeout_warning(
                    cfg.coastal.target_quality,
                    cfg.coastal.no_catch_timeout_min,
                    &mut warnings,
                );
            }
        }

        ok_json(TaskValidationDto {
            valid: blockers.is_empty(),
            blockers,
            warnings,
        })
    }
}

impl Drop for PetitBridgeCore {
    fn drop(&mut self) {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .overlay
            .request_shutdown_nonblocking();
    }
}

fn check_gold_only_short_timeout_warning(
    target_quality: petit_engine::tasks::fishing::TargetFishQuality,
    no_catch_timeout_min: u32,
    warnings: &mut Vec<ValidationIssueDto>,
) {
    if target_quality == petit_engine::tasks::fishing::TargetFishQuality::GoldOnly
        && (1..=10).contains(&no_catch_timeout_min)
    {
        warnings.push(ValidationIssueDto {
            code: "gold_only_short_no_catch_timeout".into(),
            message: format!(
                "当前仅钓金框鱼（GoldOnly）且无鱼超时为 {no_catch_timeout_min} 分钟，金框鱼刷新间隔较长，容易误触发无鱼超时停机；建议将无鱼超时调大至 15 分钟以上（或设为 0 并配合最大时长/钓获上限）。"
            ),
        });
    }
}

fn probe_ort_dylib_readiness(
    ort_dylib: Option<&Path>,
    source: OrtDylibSource,
) -> OrtDylibReadinessDto {
    match (source, ort_dylib) {
        (OrtDylibSource::Bundled, Some(path)) => match validate_ort_dylib_file(Some(path)) {
            Ok(()) => OrtDylibReadinessDto {
                status: "bundled_ready".into(),
                path: Some(path.to_string_lossy().into_owned()),
                ready: true,
                detail: Some("Using bundled ONNX Runtime dynamic library".into()),
            },
            Err(err) => OrtDylibReadinessDto {
                status: "bundled_missing".into(),
                path: Some(path.to_string_lossy().into_owned()),
                ready: false,
                detail: Some(format!("bundled ort_dylib unavailable: {err}")),
            },
        },
        (OrtDylibSource::Bundled, None) => OrtDylibReadinessDto {
            status: "bundled_missing".into(),
            path: None,
            ready: false,
            detail: Some("bundled ort_dylib path was not resolved".into()),
        },
        (OrtDylibSource::Custom, Some(path)) => match validate_ort_dylib_file(Some(path)) {
            Ok(()) => OrtDylibReadinessDto {
                status: "custom_ready".into(),
                path: Some(path.to_string_lossy().into_owned()),
                ready: true,
                detail: None,
            },
            Err(err) => OrtDylibReadinessDto {
                status: "custom_missing".into(),
                path: Some(path.to_string_lossy().into_owned()),
                ready: false,
                detail: Some(format!("configured ort_dylib unavailable: {err}")),
            },
        },
        (OrtDylibSource::Custom, None) => OrtDylibReadinessDto {
            status: "custom_missing".into(),
            path: None,
            ready: false,
            detail: Some("configured ort_dylib path is empty".into()),
        },
        (OrtDylibSource::SystemDefault, _) => OrtDylibReadinessDto {
            status: "system_default".into(),
            path: None,
            ready: true,
            detail: Some(
                "Using system/default ONNX Runtime library resolution (no custom override set)"
                    .into(),
            ),
        },
    }
}

fn check_ort_dylib_blocker(assets: &AssetPaths, blockers: &mut Vec<ValidationIssueDto>) {
    match assets.ort_dylib_source {
        OrtDylibSource::SystemDefault => {}
        OrtDylibSource::Bundled | OrtDylibSource::Custom => {
            if let Err(err) = validate_ort_dylib_file(assets.ort_dylib.as_deref()) {
                let label = if assets.ort_dylib_source == OrtDylibSource::Bundled {
                    "内置 ONNX Runtime 动态库缺失或损坏"
                } else {
                    "自定义 ONNX Runtime 动态库缺失或损坏"
                };
                blockers.push(ValidationIssueDto {
                    code: "ort_dylib_missing".into(),
                    message: format!("{label}：{err}"),
                });
            } else if assets.ort_dylib.is_none() {
                blockers.push(ValidationIssueDto {
                    code: "ort_dylib_missing".into(),
                    message: "ONNX Runtime 动态库路径未解析".into(),
                });
            }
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
    use petit_engine::platform::InputController;
    use std::thread;
    use std::time::{SystemTime, UNIX_EPOCH};

    static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

    fn temp_workspace(prefix: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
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

        let snap = parse_json(&core.status_snapshot_json());
        assert_eq!(snap["ok"], true);
        assert_eq!(snap["data"]["phase"]["kind"], "preflight");
        assert_eq!(snap["data"]["starting"], true);
        assert_eq!(snap["data"]["wedged"], false);
        assert_eq!(snap["data"]["backend"], "mock");

        let save_res = parse_json(&core.save_config_json(&make_valid_cooking_config_json()));
        assert_eq!(save_res["ok"], false);
        assert_eq!(save_res["error"]["code"], "engine_busy");

        let reset_res = parse_json(&core.reset_config_json());
        assert_eq!(reset_res["ok"], false);
        assert_eq!(reset_res["error"]["code"], "engine_busy");

        let dup_start = parse_json(&core.start_task_blocking("cooking", None));
        assert_eq!(dup_start["ok"], false);
        assert_eq!(dup_start["error"]["code"], "engine_busy");

        let t_stop = Instant::now();
        let stop_res = parse_json(&core.stop_with_budget_json(ASYNC_STOP_TIMEOUT, false));
        assert_eq!(stop_res["ok"], true);
        assert_eq!(stop_res["data"]["stopped"], true);
        assert_eq!(stop_res["data"]["timed_out"], false);
        assert_eq!(stop_res["data"]["wedged"], false);
        assert!(t_stop.elapsed() < Duration::from_millis(500));

        let start_res = parse_json(&start_handle.join().unwrap());
        assert_eq!(start_res["ok"], false);
        assert_eq!(start_res["error"]["code"], "stopped");

        let snap_after = parse_json(&core.status_snapshot_json());
        assert_eq!(snap_after["data"]["starting"], false);
        assert_eq!(snap_after["data"]["wedged"], false);
        let save_after = parse_json(&core.save_config_json(&make_valid_cooking_config_json()));
        assert_eq!(save_after["ok"], true);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn c3_stop_sync_bounded_in_running_preflight_and_wedged_with_emergency_release() {
        // 1. Running scenario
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
            assert!(elapsed < Duration::from_millis(150), "took {elapsed:?}");
            assert_eq!(stop_res["ok"], true);
            assert_eq!(stop_res["data"]["stopped"], true);
            assert_eq!(stop_res["data"]["wedged"], false);
            assert!(ctrl.release_count() > rel_before);
            let _ = fs::remove_dir_all(&dir);
        }

        // 2. Preflight scenario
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
            assert!(elapsed < Duration::from_millis(150), "took {elapsed:?}");
            assert_eq!(stop_res["ok"], true);
            assert_eq!(stop_res["data"]["stopped"], true);
            assert_eq!(stop_res["data"]["wedged"], false);
            assert!(ctrl.release_count() > rel_before);
            let _ = start_handle.join().unwrap();
            let _ = fs::remove_dir_all(&dir);
        }

        // 3. Wedged scenario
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
            assert!(elapsed < Duration::from_millis(150), "took {elapsed:?}");
            assert_eq!(stop_res["ok"], true);
            assert_eq!(stop_res["data"]["stopped"], false);
            assert_eq!(stop_res["data"]["timed_out"], true);
            assert_eq!(stop_res["data"]["wedged"], true);
            assert!(ctrl.release_count() > rel_before);

            let snap = parse_json(&core.status_snapshot_json());
            assert_eq!(snap["data"]["wedged"], true);

            let start_blocked = parse_json(&core.start_task_blocking("cooking", None));
            assert_eq!(start_blocked["ok"], false);
            assert_eq!(start_blocked["error"]["code"], "engine_wedged");

            let save_blocked =
                parse_json(&core.save_config_json(&make_valid_cooking_config_json()));
            assert_eq!(save_blocked["ok"], false);
            assert_eq!(save_blocked["error"]["code"], "engine_wedged");

            ctrl.unblock_wedged();
            let _ = fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn c4_relative_paths_resolve_against_base_dir_without_mutating_persisted_json() {
        let dir = temp_workspace("c4_paths");
        let cfg_path = dir.join("petit-kit.json");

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

        let on_disk: Value =
            serde_json::from_str(&fs::read_to_string(&cfg_path).unwrap()).unwrap();
        assert_eq!(on_disk["diagnostics_dir"], "rel_diag");

        let ensured = parse_json(&core.ensure_diagnostics_dir_json());
        assert_eq!(ensured["ok"], true);
        let ensured_path = PathBuf::from(ensured["data"]["path"].as_str().unwrap());
        assert!(ensured_path.is_absolute());
        assert_eq!(ensured_path, dir.join("rel_diag"));
        assert!(ensured_path.is_dir());

        let _ = fs::remove_dir_all(&dir);
    }

    /// Hardened H2 test: exercises the production `new_with_env` resolution path rather than
    /// passing a hard-coded `BackendKind::Live`.
    #[test]
    fn h2_production_env_resolution_never_enables_mock_unless_explicitly_set() {
        let dir = temp_workspace("h2_prod_env");
        for val in [None, Some(""), Some("0"), Some("false"), Some("live")] {
            let env_val = val.map(ToOwned::to_owned);
            let core = PetitBridgeCore::new_with_env(
                None,
                &dir,
                Arc::new(move |k| {
                    if k == "PETIT_BRIDGE_MOCK" {
                        env_val.clone()
                    } else {
                        None
                    }
                }),
                AssetPathOverrides::default(),
                LogRing::new(16),
            );
            let snap = parse_json(&core.status_snapshot_json());
            assert_eq!(snap["ok"], true);
            assert_eq!(
                snap["data"]["backend"], "live",
                "PETIT_BRIDGE_MOCK={val:?} must stay on live backend"
            );
        }

        // Explicitly setting PETIT_BRIDGE_MOCK=1 in debug/test activates mock backend.
        let core_mock = PetitBridgeCore::new_with_env(
            None,
            &dir,
            Arc::new(|k| {
                if k == "PETIT_BRIDGE_MOCK" {
                    Some("1".into())
                } else {
                    None
                }
            }),
            AssetPathOverrides::default(),
            LogRing::new(16),
        );
        let snap_mock = parse_json(&core_mock.status_snapshot_json());
        assert_eq!(snap_mock["data"]["backend"], "mock");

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

        let snap = parse_json(&core.status_snapshot_json());
        assert_eq!(snap["ok"], true);
        for key in [
            "phase",
            "estop_vk",
            "freeze_threshold_ms",
            "telemetry",
            "starting",
            "wedged",
            "backend",
            "config_path",
            "base_dir",
            "config_load_error",
        ] {
            assert!(snap["data"].get(key).is_some(), "missing statusSnapshot.{key}");
        }

        let daily = parse_json(&core.fishing_daily_report_json());
        assert_eq!(daily["ok"], true);
        for key in [
            "game_day",
            "reset_hour",
            "sessions",
            "pond_catches",
            "coastal_catches",
            "stats",
            "active_secs",
            "catches_per_hour",
            "catch_rate_pct",
            "hourly_slots",
        ] {
            assert!(
                daily["data"].get(key).is_some(),
                "missing fishingDailyReport.{key}"
            );
        }

        let expect_bundled_default =
            AssetPaths::resolve_with_env(&AssetPathOverrides::default(), &dir, |_| None)
                .ort_dylib_source
                == OrtDylibSource::Bundled;
        if expect_bundled_default {
            let bundled_dll = dir.join(petit_engine::runtime::BUNDLED_WIN_X64_ORT_REL_PATH);
            fs::create_dir_all(bundled_dll.parent().unwrap()).unwrap();
            fs::write(&bundled_dll, b"MZ-stub").unwrap();
        }

        let loaded = parse_json(&core.load_config_json());
        assert_eq!(loaded["ok"], true);
        for key in ["config", "config_path", "base_dir", "resolved_assets"] {
            assert!(loaded["data"].get(key).is_some(), "missing loadConfig.{key}");
        }
        if expect_bundled_default {
            assert!(loaded["data"]["resolved_assets"]["ort_dylib"].is_string());
        } else {
            assert!(loaded["data"]["resolved_assets"]["ort_dylib"].is_null());
        }

        let logs0 = parse_json(&core.logs_after_json(0, 10));
        assert_eq!(logs0["ok"], true);
        assert_eq!(logs0["data"]["entries"].as_array().unwrap().len(), 2);
        let seq1 = logs0["data"]["entries"][0]["seq"].as_u64().unwrap();
        let latest = logs0["data"]["latest_seq"].as_u64().unwrap();
        assert_eq!(latest, seq1 + 1);
        let logs_delta = parse_json(&core.logs_after_json(seq1, 10));
        assert_eq!(logs_delta["data"]["entries"].as_array().unwrap().len(), 1);
        assert_eq!(logs_delta["data"]["entries"][0]["message"], "sample warning");

        let start_ok = parse_json(&core.start_task_blocking(
            "cooking",
            Some(&make_valid_cooking_config_json()),
        ));
        assert_eq!(start_ok["ok"], true);
        assert!(start_ok["data"]["run_id"].as_u64().unwrap() >= 1);
        for _ in 0..50 {
            let s = parse_json(&core.status_snapshot_json());
            if s["data"]["phase"]["kind"] == "stopped" {
                break;
            }
            thread::sleep(Duration::from_millis(10));
        }

        ctrl.set_scenario(MockScenario::PreflightError);
        let start_err = parse_json(&core.start_task_blocking("cooking", None));
        assert_eq!(start_err["ok"], false);
        assert_eq!(start_err["error"]["code"], "hdr_unsupported");
        assert_eq!(start_err["error"]["detail"]["white_nits"], 400.0);
        assert!(!start_err["error"]["message"].as_str().unwrap().is_empty());

        let val = parse_json(&PetitBridgeCore::compute_validate_task_json(
            core.probe_context(),
            "cooking",
            None,
        ));
        assert_eq!(val["ok"], true);
        assert_eq!(val["data"]["valid"], true);

        let ready = parse_json(&PetitBridgeCore::compute_readiness_json(
            core.probe_context(),
        ));
        assert_eq!(ready["ok"], true);
        assert_eq!(ready["data"]["templates"]["embedded_core_count"], 10);
        let expected_ort_status = if expect_bundled_default {
            "bundled_ready"
        } else {
            "system_default"
        };
        assert_eq!(ready["data"]["ort_dylib"]["status"], expected_ort_status);
        assert_eq!(ready["data"]["ort_dylib"]["ready"], true);

        let stop_sync = parse_json(&core.stop_sync_json());
        assert_eq!(stop_sync["ok"], true);
        for key in ["stopped", "timed_out", "wedged", "reason", "phase"] {
            assert!(stop_sync["data"].get(key).is_some(), "missing stopSync.{key}");
        }

        let bad = parse_json(&core.save_config_json("{not json"));
        assert_eq!(bad["ok"], false);
        assert_eq!(bad["error"]["code"], "invalid_json");

        let _ = fs::remove_dir_all(&dir);
    }

    /// Hardened H5 test: uses deterministic isolated `env_lookup` (`|_| None`) so host
    /// `PETIT_ORT_DYLIB` / `ORT_DYLIB_PATH` env vars can never affect results.
    #[test]
    fn h5_validate_task_reuses_engine_validators_and_handles_five_state_ort_and_cooking_unlimited() {
        let dir = temp_workspace("h5_validate");
        let models_dir = dir.join("assets").join("models");
        for spec in &ALL_POND_MODELS {
            let p = models_dir.join(spec.rel_path);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(&p, b"onnx-stub").unwrap();
        }
        let expect_bundled_default =
            AssetPaths::resolve_with_env(&AssetPathOverrides::default(), &dir, |_| None)
                .ort_dylib_source
                == OrtDylibSource::Bundled;
        if expect_bundled_default {
            let bundled_dll = dir.join(petit_engine::runtime::BUNDLED_WIN_X64_ORT_REL_PATH);
            fs::create_dir_all(bundled_dll.parent().unwrap()).unwrap();
            fs::write(&bundled_dll, b"MZ-stub").unwrap();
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

        // 1. Cooking with max_rounds = 0 without cook_bag_full.png is ALLOWED (valid: true)
        //    and produces only a non-blocking `bag_full_template_missing` warning.
        let mut cook_unlimited = AppConfig::default();
        assert_eq!(cook_unlimited.cooking.max_rounds, 20);
        cook_unlimited.cooking.max_rounds = 0;
        let cook_res = parse_json(&PetitBridgeCore::compute_validate_task_json(
            core.probe_context(),
            "cooking",
            Some(&serde_json::to_string(&cook_unlimited).unwrap()),
        ));
        assert_eq!(cook_res["ok"], true);
        assert_eq!(cook_res["data"]["valid"], true);
        assert!(cook_res["data"]["blockers"].as_array().unwrap().is_empty());
        assert!(
            cook_res["data"]["warnings"]
                .as_array()
                .unwrap()
                .iter()
                .any(|w| w["code"] == "bag_full_template_missing")
        );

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

        let pond_ok = parse_json(&PetitBridgeCore::compute_validate_task_json(
            core.probe_context(),
            "pond",
            None,
        ));
        assert_eq!(pond_ok["ok"], true);
        assert_eq!(pond_ok["data"]["valid"], true);

        let coastal_res = parse_json(&PetitBridgeCore::compute_validate_task_json(
            core.probe_context(),
            "coastal",
            None,
        ));
        assert_eq!(coastal_res["ok"], true);
        assert_eq!(coastal_res["data"]["valid"], false);
        assert!(
            coastal_res["data"]["blockers"]
                .as_array()
                .unwrap()
                .iter()
                .any(|b| b["code"] == "model_files_missing")
        );

        let ready = parse_json(&PetitBridgeCore::compute_readiness_json(
            core.probe_context(),
        ));
        let expected_ort_status = if expect_bundled_default {
            "bundled_ready"
        } else {
            "system_default"
        };
        assert_eq!(ready["data"]["ort_dylib"]["status"], expected_ort_status);
        assert_eq!(ready["data"]["ort_dylib"]["ready"], true);
        assert_eq!(ready["data"]["pond_models"]["ready"], true);
        assert_eq!(ready["data"]["coastal_models"]["ready"], false);

        // 2. Verify all 5 OrtDylibReadinessDto states + bundled/custom missing blocker on pond/coastal (zero on cooking).
        let valid_dll = dir.join("valid_ort.dll");
        let empty_dll = dir.join("empty_ort.dll");
        let missing_dll = dir.join("missing_ort.dll");
        fs::write(&valid_dll, b"MZ-stub").unwrap();
        fs::write(&empty_dll, b"").unwrap();

        assert_eq!(
            probe_ort_dylib_readiness(Some(&valid_dll), OrtDylibSource::Bundled).status,
            "bundled_ready"
        );
        assert!(probe_ort_dylib_readiness(Some(&valid_dll), OrtDylibSource::Bundled).ready);
        assert_eq!(
            probe_ort_dylib_readiness(Some(&missing_dll), OrtDylibSource::Bundled).status,
            "bundled_missing"
        );
        assert!(!probe_ort_dylib_readiness(Some(&missing_dll), OrtDylibSource::Bundled).ready);
        assert_eq!(
            probe_ort_dylib_readiness(Some(&empty_dll), OrtDylibSource::Bundled).status,
            "bundled_missing"
        );
        assert_eq!(
            probe_ort_dylib_readiness(Some(&valid_dll), OrtDylibSource::Custom).status,
            "custom_ready"
        );
        assert!(probe_ort_dylib_readiness(Some(&valid_dll), OrtDylibSource::Custom).ready);
        assert_eq!(
            probe_ort_dylib_readiness(Some(&empty_dll), OrtDylibSource::Custom).status,
            "custom_missing"
        );
        assert!(!probe_ort_dylib_readiness(Some(&empty_dll), OrtDylibSource::Custom).ready);
        assert_eq!(
            probe_ort_dylib_readiness(None, OrtDylibSource::SystemDefault).status,
            "system_default"
        );
        assert!(probe_ort_dylib_readiness(None, OrtDylibSource::SystemDefault).ready);

        let mut bundled_missing_blockers = Vec::new();
        check_ort_dylib_blocker(
            &AssetPaths {
                ort_dylib: Some(missing_dll.clone()),
                ort_dylib_source: OrtDylibSource::Bundled,
                ..AssetPaths::default()
            },
            &mut bundled_missing_blockers,
        );
        assert!(
            bundled_missing_blockers
                .iter()
                .any(|b| b.code == "ort_dylib_missing")
        );

        // Missing custom DLL blocks pond & coastal, NEVER cooking.
        let core_missing_ort = PetitBridgeCore::new_live_for_test(
            dir.clone(),
            dir.join("petit-kit.json"),
            AssetPathOverrides {
                templates_dir: Some(dir.join("assets").join("templates")),
                models_dir: Some(models_dir),
                ort_dylib: Some(missing_dll),
            },
            LogRing::new(16),
        );
        let cook_with_missing_ort = parse_json(&PetitBridgeCore::compute_validate_task_json(
            core_missing_ort.probe_context(),
            "cooking",
            None,
        ));
        assert_eq!(cook_with_missing_ort["data"]["valid"], true);
        let pond_with_missing_ort = parse_json(&PetitBridgeCore::compute_validate_task_json(
            core_missing_ort.probe_context(),
            "pond",
            None,
        ));
        assert_eq!(pond_with_missing_ort["data"]["valid"], false);
        assert!(
            pond_with_missing_ort["data"]["blockers"]
                .as_array()
                .unwrap()
                .iter()
                .any(|b| b["code"] == "ort_dylib_missing")
        );

        // 3. resolve_base_paths dev fallback covers `<repo>/app` and `<repo>/app/.nsh/out/petit-kit`.
        let repo = dir.join("fake_repo");
        fs::create_dir_all(repo.join("assets").join("models")).unwrap();
        fs::create_dir_all(repo.join("engine")).unwrap();
        fs::write(repo.join("engine").join("Cargo.toml"), "[package]\n").unwrap();
        let app_dir = repo.join("app");
        let nsh_out_exe = app_dir.join(".nsh").join("out").join("petit-kit");
        let unrelated_cwd = dir.join("unrelated_cwd");
        fs::create_dir_all(&nsh_out_exe).unwrap();
        fs::create_dir_all(&unrelated_cwd).unwrap();
        assert_eq!(resolve_base_paths(None, None, &app_dir).base_dir, repo);
        assert_eq!(
            resolve_base_paths(None, Some(&nsh_out_exe), &unrelated_cwd).base_dir,
            repo
        );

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

    // === Astra Round 1 Regression Tests (R1–R10) ===

    /// R1: Exact interleaving — reserve start -> stopSync while Engine is still Idle ->
    /// execute_reserved_start MUST abort with `stopped` and NEVER enter `Running`.
    #[test]
    fn r1_staged_start_cancelled_before_execute_never_runs() {
        let dir = temp_workspace("r1_staged_cancel");
        let cfg_path = dir.join("petit-kit.json");
        let ctrl = MockControl::new(MockScenario::RunningHold);
        let core = PetitBridgeCore::new_mock_for_test(
            dir.clone(),
            cfg_path.clone(),
            AssetPathOverrides::default(),
            LogRing::new(32),
            Arc::clone(&ctrl),
        );

        let reserved = core
            .reserve_start_task("cooking", Some(&make_valid_cooking_config_json()))
            .expect("reserve start succeeds");

        // While reserved (starting == true) and Engine is still Idle, call stopSync().
        let snap_mid = parse_json(&core.status_snapshot_json());
        assert_eq!(snap_mid["data"]["starting"], true);
        assert_eq!(snap_mid["data"]["phase"]["kind"], "idle");

        let stop_res = parse_json(&core.stop_sync_json());
        assert_eq!(stop_res["ok"], true);
        assert_eq!(stop_res["data"]["stopped"], true);
        assert_eq!(stop_res["data"]["timed_out"], false);
        assert_eq!(stop_res["data"]["wedged"], false);

        // Now execute the reserved start: MUST fail with `stopped` and NEVER enter `Running` or
        // write `petit-kit.json` after cancellation.
        let exec_res = parse_json(&PetitBridgeCore::execute_reserved_start(reserved));
        assert_eq!(exec_res["ok"], false);
        assert_eq!(exec_res["error"]["code"], "stopped");
        assert!(
            !cfg_path.exists(),
            "cancelled launch must not write petit-kit.json to disk"
        );
        assert!(
            !ctrl.wait_running_entered(Duration::from_millis(50)),
            "cancelled launch must never enter Running"
        );
        let snap_after = parse_json(&core.status_snapshot_json());
        assert_eq!(snap_after["data"]["starting"], false);
        assert_ne!(snap_after["data"]["phase"]["kind"], "running");

        let _ = fs::remove_dir_all(&dir);
    }

    /// R1.1: A delayed stop snapshot for run A MUST NOT stop a subsequent run B on the same
    /// Engine, and cancelling a reserved launch C after a prior completed run MUST NOT return
    /// the historical run's `Completed` reason.
    #[test]
    fn r1_1_stale_stop_snapshot_does_not_stop_next_run_or_leak_historical_completed_reason() {
        let dir = temp_workspace("r1_1_cross_gen_stop");
        let cfg_path = dir.join("petit-kit.json");
        let ctrl = MockControl::new(MockScenario::RunningHold);
        let core = PetitBridgeCore::new_mock_for_test(
            dir.clone(),
            cfg_path.clone(),
            AssetPathOverrides::default(),
            LogRing::new(32),
            Arc::clone(&ctrl),
        );

        // Save valid cooking config so subsequent `startTask(kind, None)` reuses the same Engine.
        assert_eq!(
            parse_json(&core.save_config_json(&make_valid_cooking_config_json()))["ok"],
            true
        );

        // 1. Start run A and snapshot a stop target for run A.
        let run_a = parse_json(&core.start_task_blocking("cooking", None));
        assert_eq!(run_a["ok"], true);
        let run_a_id = run_a["data"]["run_id"].as_u64().unwrap();
        assert!(ctrl.wait_running_entered(Duration::from_secs(2)));
        let stale_stop_a = core.snapshot_stop_target(ASYNC_STOP_TIMEOUT, false);

        // 2. Stop run A cleanly, then start run B on the SAME Engine.
        assert_eq!(
            parse_json(&core.stop_with_budget_json(ASYNC_STOP_TIMEOUT, false))["data"]["stopped"],
            true
        );
        ctrl.set_scenario(MockScenario::RunningHold);
        let run_b = parse_json(&core.start_task_blocking("cooking", None));
        assert_eq!(run_b["ok"], true);
        let run_b_id = run_b["data"]["run_id"].as_u64().unwrap();
        assert_ne!(run_a_id, run_b_id);
        assert!(ctrl.wait_running_entered(Duration::from_secs(2)));

        // 3. Execute the stale stop snapshot from run A -> MUST NOT stop run B!
        let stale_res = parse_json(&core.execute_stop_target(stale_stop_a));
        assert_eq!(stale_res["ok"], true);
        let snap_b = parse_json(&core.status_snapshot_json());
        assert_eq!(
            snap_b["data"]["phase"]["kind"], "running",
            "stale stop for run A must never stop run B"
        );
        assert_eq!(snap_b["data"]["phase"]["run_id"], run_b_id);

        // 4. Finish run B cleanly, run a QuickComplete run so `lc.current` holds `Completed`.
        assert_eq!(
            parse_json(&core.stop_with_budget_json(ASYNC_STOP_TIMEOUT, false))["data"]["stopped"],
            true
        );
        ctrl.set_scenario(MockScenario::QuickComplete);
        assert_eq!(
            parse_json(&core.start_task_blocking("cooking", None))["ok"],
            true
        );
        for _ in 0..50 {
            if parse_json(&core.status_snapshot_json())["data"]["phase"]["kind"] == "stopped" {
                break;
            }
            thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(
            parse_json(&core.status_snapshot_json())["data"]["phase"]["reason"]["kind"],
            "completed"
        );

        // 5. Reserve launch C (before C installs a new RunHandle) and cancel via stopSync() ->
        //    MUST report `user_requested`, NEVER historical `completed`!
        ctrl.set_scenario(MockScenario::RunningHold);
        let reserved_c = core.reserve_start_task("cooking", None).unwrap();
        let cancel_c = parse_json(&core.stop_sync_json());
        assert_eq!(cancel_c["ok"], true);
        assert_eq!(cancel_c["data"]["stopped"], true);
        assert_eq!(cancel_c["data"]["reason"]["kind"], "user_requested");
        let exec_c = parse_json(&PetitBridgeCore::execute_reserved_start(reserved_c));
        assert_eq!(exec_c["ok"], false);
        assert_eq!(exec_c["error"]["code"], "stopped");

        let _ = fs::remove_dir_all(&dir);
    }

    /// R1.1a: `stopTask()` snapshots `StopTarget` and anchors `deadline` synchronously at entry
    /// BEFORE queueing onto `blocking(...)`. Queueing delay during which A finishes and B starts
    /// MUST NOT stop B, and an already-expired deadline on a wedged run MUST NOT add another full
    /// timeout window.
    #[test]
    fn r1_1a_stop_task_entry_snapshot_survives_queue_delay_and_anchors_deadline() {
        let dir = temp_workspace("r1_1a_entry_snapshot");
        let cfg_path = dir.join("petit-kit.json");
        let ctrl = MockControl::new(MockScenario::RunningHold);
        let core = PetitBridgeCore::new_mock_for_test(
            dir.clone(),
            cfg_path,
            AssetPathOverrides::default(),
            LogRing::new(32),
            Arc::clone(&ctrl),
        );
        assert_eq!(
            parse_json(&core.save_config_json(&make_valid_cooking_config_json()))["ok"],
            true
        );

        // 1. Run A is active; mirror `PetitBridge::stop_task()` by snapshotting synchronously at
        //    entry BEFORE queueing execution onto a background worker thread.
        let run_a_id = parse_json(&core.start_task_blocking("cooking", None))["data"]["run_id"]
            .as_u64()
            .unwrap();
        assert!(ctrl.wait_running_entered(Duration::from_secs(2)));
        let queued_stop_a = core.snapshot_stop_target(ASYNC_STOP_TIMEOUT, false);

        // Simulate blocking pool queueing delay: A finishes and B enters Running before the queued
        // stop closure runs.
        assert_eq!(
            parse_json(&core.stop_with_budget_json(ASYNC_STOP_TIMEOUT, false))["data"]["stopped"],
            true
        );
        ctrl.set_scenario(MockScenario::RunningHold);
        let run_b_id = parse_json(&core.start_task_blocking("cooking", None))["data"]["run_id"]
            .as_u64()
            .unwrap();
        assert_ne!(run_a_id, run_b_id);
        assert!(ctrl.wait_running_entered(Duration::from_secs(2)));

        let stale_out = parse_json(&core.execute_stop_target(queued_stop_a));
        assert_eq!(stale_out["ok"], true);
        assert_eq!(stale_out["data"]["stopped"], true);
        assert!(stale_out["data"]["reason"].is_null());
        let snap_b = parse_json(&core.status_snapshot_json());
        assert_eq!(snap_b["data"]["phase"]["kind"], "running");
        assert_eq!(snap_b["data"]["phase"]["run_id"], run_b_id);

        // 2. Finish B, start a Wedged run, snapshot with a 40ms budget, wait 55ms to simulate
        //    thread-pool queueing consuming the deadline, then execute -> must return immediately
        //    as timed_out (< 30ms execution time) rather than waiting another 40ms!
        assert_eq!(
            parse_json(&core.stop_with_budget_json(ASYNC_STOP_TIMEOUT, false))["data"]["stopped"],
            true
        );
        ctrl.set_scenario(MockScenario::Wedged);
        assert_eq!(
            parse_json(&core.start_task_blocking("cooking", None))["ok"],
            true
        );
        assert!(ctrl.wait_running_entered(Duration::from_secs(2)));

        let anchored = core.snapshot_stop_target(Duration::from_millis(40), false);
        thread::sleep(Duration::from_millis(55));
        let t_exec = Instant::now();
        let out = parse_json(&core.execute_stop_target(anchored));
        let exec_elapsed = t_exec.elapsed();
        assert_eq!(out["data"]["timed_out"], true);
        assert_eq!(out["data"]["wedged"], true);
        assert!(
            exec_elapsed < Duration::from_millis(35),
            "anchored deadline should have already elapsed during queue delay, execution took {exec_elapsed:?}"
        );

        ctrl.unblock_wedged();
        let _ = fs::remove_dir_all(&dir);
    }

    /// R1.1b: When Mock Engine A completes `run_id = 1` and a config-bearing `startTask` rebuilds
    /// Mock Engine B (whose fresh `RunLock` reuses `run_id = 1`), calling `stopSync()` while
    /// `pending_start` is still active MUST still target Engine B's `run_id = 1` (closing frames,
    /// disarming/releasing input, and reporting timeout/wedged on `SyscallDrainHold`) instead of
    /// confusing Engine B's `run_id = 1` with Engine A's historical `run_id = 1`.
    #[test]
    fn r1_1b_rebuilt_mock_engine_reusing_run_id_is_still_targeted_by_stop_sync() {
        let dir = temp_workspace("r1_1b_reused_run_id");
        let cfg_path = dir.join("petit-kit.json");
        let ctrl = MockControl::new(MockScenario::QuickComplete);
        let core = PetitBridgeCore::new_mock_for_test(
            dir.clone(),
            cfg_path,
            AssetPathOverrides::default(),
            LogRing::new(32),
            Arc::clone(&ctrl),
        );

        // 1. Engine A (engine_gen=1) completes `run_id = 1`.
        let run_a = parse_json(&core.start_task_blocking(
            "cooking",
            Some(&make_valid_cooking_config_json()),
        ));
        assert_eq!(run_a["ok"], true);
        assert_eq!(run_a["data"]["run_id"], 1);
        for _ in 0..50 {
            if parse_json(&core.status_snapshot_json())["data"]["phase"]["kind"] == "stopped" {
                break;
            }
            thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(
            parse_json(&core.status_snapshot_json())["data"]["phase"]["run_id"],
            1
        );

        // 2. Reserve config-bearing startTask -> rebuilds Mock Engine B (engine_gen=2) whose fresh
        //    `RunLock` ALSO assigns `run_id = 1`. Keep `_held_guard` alive to reproduce the exact
        //    window where Engine B is already running `SyscallDrainHold` while `pending_start` is
        //    still `Some`.
        ctrl.set_scenario(MockScenario::SyscallDrainHold);
        let reserved = core
            .reserve_start_task("cooking", Some(&make_valid_cooking_config_json()))
            .expect("reserve on idle Engine A must succeed");
        let (run_b_raw, _held_guard) = PetitBridgeCore::execute_reserved_start_inner(reserved);
        let run_b = parse_json(&run_b_raw);
        assert_eq!(run_b["ok"], true);
        assert_eq!(
            run_b["data"]["run_id"], 1,
            "rebuilt Mock Engine B reuses run_id=1"
        );
        assert!(ctrl.wait_syscall_entered(Duration::from_secs(2)));

        // 3. Call `stopSync()` while `pending_start` is still active: MUST target Engine B's
        //    `run_id = 1` (NOT skip with `target_run_id = None`!).
        let rel_before = ctrl.release_count();
        let stop_res = parse_json(&core.stop_sync_json());
        assert_eq!(stop_res["ok"], true);
        assert_eq!(stop_res["data"]["stopped"], false);
        assert_eq!(stop_res["data"]["timed_out"], true);
        assert_eq!(stop_res["data"]["wedged"], true);
        assert!(
            ctrl.is_frame_source_closed(),
            "stopSync must close Engine B's FrameSource even when run_id=1 was reused"
        );
        assert!(!ctrl.input.is_armed());
        assert!(ctrl.release_count() > rel_before);

        drop(_held_guard);
        ctrl.unblock_syscall();
        let _ = fs::remove_dir_all(&dir);
    }

    /// R1.1c: In `snapshot_stop_target`, `pending.stop.trigger(...)` MUST happen BEFORE reading
    /// `engine.current_phase_and_run_id()`. Verifies both deterministic interleaving halves and
    /// concurrent `SyscallDrainHold` races: a stop can NEVER return a false
    /// `stopped=true, timed_out=false` while an active run is running or stuck in an input syscall.
    #[test]
    fn r1_1c_pending_stop_triggered_before_lifecycle_snapshot_never_misses_published_run() {
        // Part 1a: Deterministic hook placed strictly AFTER `pending.stop.trigger()` and BEFORE
        // `current_phase_and_run_id()`. Verifies `start_signal.is_stopped()` is ALREADY `true`
        // before lifecycle snapshot runs, and launching `start_with_stop_signal` on the shared
        // `StopSignal` during that exact window MUST abort with zero side effects (never arming
        // input or entering the syscall).
        let dir1 = temp_workspace("r1_1c_post_trigger");
        let ctrl1 = MockControl::new(MockScenario::SyscallDrainHold);
        let core1 = PetitBridgeCore::new_mock_for_test(
            dir1.clone(),
            dir1.join("petit-kit.json"),
            AssetPathOverrides::default(),
            LogRing::new(32),
            Arc::clone(&ctrl1),
        );
        assert_eq!(
            parse_json(&core1.save_config_json(&make_valid_cooking_config_json()))["ok"],
            true
        );

        let reserved = core1.reserve_start_task("cooking", None).unwrap();
        let start_engine = Arc::clone(&reserved.prev_engine);
        let start_signal = Arc::clone(&reserved.stop_signal);
        let start_task = reserved.task_kind.build_task_config(&reserved.current_config);
        let mut signal_stopped_before_snapshot = false;
        let mut start_outcome: Option<Result<u64, EngineError>> = None;

        let target = core1.snapshot_stop_target_with_post_trigger_hook(
            SYNC_STOP_TIMEOUT,
            true,
            || {
                // Verify `pending.stop.trigger(...)` ALREADY fired before `current_phase_and_run_id()`.
                signal_stopped_before_snapshot = start_signal.is_stopped();
                // `BridgeState` lock is held by `snapshot_stop_target`, while `Engine::start_with_stop_signal`
                // only takes `Engine`'s own `lifecycle` lock — reproducing the exact race window!
                start_outcome = Some(start_engine.start_with_stop_signal(start_task, start_signal));
            },
        );
        let stop_res = parse_json(&core1.execute_stop_target(target));
        drop(reserved);

        assert!(
            signal_stopped_before_snapshot,
            "pending.stop must already be triggered before current_phase_and_run_id() executes"
        );
        assert!(
            matches!(start_outcome, Some(Err(EngineError::Stopped(_)))),
            "start_with_stop_signal invoked after pending.stop.trigger must abort with Stopped, got {start_outcome:?}"
        );
        assert!(
            !ctrl1.input.is_armed(),
            "aborted start must never arm MockInputController"
        );
        assert!(
            !ctrl1.wait_syscall_entered(Duration::from_millis(20)),
            "aborted start must never enter blocked input syscall"
        );
        assert_eq!(stop_res["ok"], true);
        assert_eq!(stop_res["data"]["stopped"], true);
        assert_eq!(stop_res["data"]["timed_out"], false);
        let _ = fs::remove_dir_all(&dir1);

        // Part 1b: Deterministic pre-snapshot publication — when a pending start ALREADY published
        // `RunHandle` and entered `SyscallDrainHold` before `snapshot_stop_target` runs (while
        // `pending_start` is still active), the snapshot MUST observe `target_run_id == Some(run_id)`
        // and execute full Engine stop/close/disarm/timeout (NEVER false `stopped=true, timed_out=false`).
        let dir1b = temp_workspace("r1_1c_pre_snapshot_published");
        let ctrl1b = MockControl::new(MockScenario::SyscallDrainHold);
        let core1b = PetitBridgeCore::new_mock_for_test(
            dir1b.clone(),
            dir1b.join("petit-kit.json"),
            AssetPathOverrides::default(),
            LogRing::new(32),
            Arc::clone(&ctrl1b),
        );
        assert_eq!(
            parse_json(&core1b.save_config_json(&make_valid_cooking_config_json()))["ok"],
            true
        );

        let reserved_pub = core1b.reserve_start_task("cooking", None).unwrap();
        let (pub_start_raw, _held_guard) =
            PetitBridgeCore::execute_reserved_start_inner(reserved_pub);
        let pub_start = parse_json(&pub_start_raw);
        assert_eq!(pub_start["ok"], true);
        let pub_run_id = pub_start["data"]["run_id"].as_u64().unwrap();
        assert!(ctrl1b.wait_syscall_entered(Duration::from_secs(2)));

        let pub_target = core1b.snapshot_stop_target(SYNC_STOP_TIMEOUT, true);
        assert!(pub_target.was_pending_start);
        assert_eq!(
            pub_target.target_run_id,
            Some(pub_run_id),
            "snapshot must observe published run_id rather than None while pending_start is still active"
        );
        let pub_stop_res = parse_json(&core1b.execute_stop_target(pub_target));
        assert_eq!(pub_stop_res["ok"], true);
        assert_eq!(pub_stop_res["data"]["stopped"], false);
        assert_eq!(pub_stop_res["data"]["timed_out"], true);
        assert_eq!(pub_stop_res["data"]["wedged"], true);
        assert!(ctrl1b.is_frame_source_closed());
        assert!(!ctrl1b.input.is_armed());

        drop(_held_guard);
        ctrl1b.unblock_syscall();
        let _ = fs::remove_dir_all(&dir1b);

        // Part 2: Concurrent `SyscallDrainHold` race — run `execute_reserved_start` concurrently
        // with bounded stop right after `reserve_start_task` across multiple iterations. Either:
        // - start aborts with `stopped` (zero side effects);
        // - start publishes `RunHandle` and worker observes cancellation early & finishes normal
        //   teardown (`stopped=true, timed_out=false, !is_armed, phase=stopped`); OR
        // - worker enters the blocked syscall and stop closes frames + disarms input + reports
        //   `stopped=false, timed_out=true, wedged=true`.
        for iter in 0..8 {
            let dir = temp_workspace(&format!("r1_1c_race_{iter}"));
            let ctrl = MockControl::new(MockScenario::SyscallDrainHold);
            let core = Arc::new(PetitBridgeCore::new_mock_for_test(
                dir.clone(),
                dir.join("petit-kit.json"),
                AssetPathOverrides::default(),
                LogRing::new(32),
                Arc::clone(&ctrl),
            ));
            assert_eq!(
                parse_json(&core.save_config_json(&make_valid_cooking_config_json()))["ok"],
                true
            );

            let reserved = core.reserve_start_task("cooking", None).unwrap();
            let barrier = Arc::new(std::sync::Barrier::new(2));
            let b_start = Arc::clone(&barrier);
            let start_thread = thread::spawn(move || {
                b_start.wait();
                parse_json(&PetitBridgeCore::execute_reserved_start(reserved))
            });

            barrier.wait();
            // Small staggered spin on alternating iterations to hit both sides of RunHandle publish.
            if iter % 2 == 1 {
                thread::yield_now();
            }
            let stop_res = parse_json(&core.stop_with_budget_json(Duration::from_millis(25), true));
            let start_res = start_thread.join().expect("start thread should not panic");

            if start_res["ok"] == true {
                assert!(
                    !ctrl.input.is_armed(),
                    "iter {iter}: when start succeeded, input must be disarmed after stop; stop_res={stop_res}"
                );
                let entered_syscall = ctrl.wait_syscall_entered(Duration::from_millis(15));
                if entered_syscall {
                    assert!(
                        ctrl.is_frame_source_closed(),
                        "iter {iter}: active SyscallDrainHold must have FrameSource closed by stop; stop_res={stop_res}"
                    );
                    assert_eq!(
                        stop_res["data"]["stopped"], false,
                        "iter {iter}: active SyscallDrainHold must not report stopped=true; stop_res={stop_res}"
                    );
                    assert_eq!(
                        stop_res["data"]["timed_out"], true,
                        "iter {iter}: active SyscallDrainHold must never report false timed_out=false; stop_res={stop_res}"
                    );
                    assert_eq!(stop_res["data"]["wedged"], true);
                } else if stop_res["data"]["timed_out"] == true {
                    // Worker exited before entering syscall, but OS thread teardown exceeded the
                    // short 25 ms stop budget (`mark_done()` may have already released `frames`).
                    assert_eq!(
                        stop_res["data"]["stopped"], false,
                        "iter {iter}: timed-out stop must report stopped=false; stop_res={stop_res}"
                    );
                    assert_eq!(stop_res["data"]["wedged"], true);
                } else {
                    // Worker observed cancellation before entering syscall and completed clean
                    // teardown (`mark_done()` legitimately released `frames` before stop took I/O).
                    assert_eq!(
                        stop_res["data"]["stopped"], true,
                        "iter {iter}: early-exit worker must complete stop cleanly; stop_res={stop_res}"
                    );
                    assert_eq!(stop_res["data"]["timed_out"], false);
                    assert_eq!(
                        stop_res["data"]["phase"]["kind"], "stopped",
                        "iter {iter}: early-exit worker must reach stopped phase; stop_res={stop_res}"
                    );
                }
            } else {
                assert_eq!(
                    start_res["error"]["code"], "stopped",
                    "iter {iter}: cancelled start must fail with stopped; start_res={start_res}"
                );
                assert!(!ctrl.input.is_armed());
            }

            ctrl.unblock_syscall();
            let _ = fs::remove_dir_all(&dir);
        }
    }

    /// R2.2 / R2.2a: Dropping `PetitBridgeCore` (and its `Engine`) after `stopSync()` timed out
    /// during a blocked input syscall MUST NOT re-enter unbounded input drain (drop finishes
    /// < 150 ms). Once the syscall unblocks while the worker is STILL frozen inside
    /// `after_syscall_hook` (before `execute_intent` can run any self-cleanup or teardown), the
    /// background `petit-emergency-drain-*` thread independently executes the trailing whitelist
    /// release and reaches a cleanly released state.
    #[test]
    fn r2_2_drop_bridge_after_syscall_drain_timeout_does_not_hang_and_bg_drain_finishes_independently() {
        let dir = temp_workspace("r2_2_drop_no_hang");
        let ctrl = MockControl::new(MockScenario::SyscallDrainHold);
        ctrl.set_hold_after_syscall(true);
        let core = PetitBridgeCore::new_mock_for_test(
            dir.clone(),
            dir.join("petit-kit.json"),
            AssetPathOverrides::default(),
            LogRing::new(32),
            Arc::clone(&ctrl),
        );

        assert_eq!(
            parse_json(&core.start_task_blocking(
                "cooking",
                Some(&make_valid_cooking_config_json()),
            ))["ok"],
            true
        );
        assert!(ctrl.wait_syscall_entered(Duration::from_secs(2)));

        let rel_before = ctrl.release_count();
        let stop_res = parse_json(&core.stop_sync_json());
        assert_eq!(stop_res["data"]["timed_out"], true);
        assert_eq!(stop_res["data"]["wedged"], true);
        let rel_after_first = ctrl.release_count();
        assert!(rel_after_first > rel_before);

        // Drop bridge/Engine BEFORE unblocking the syscall: MUST return < 150ms without hanging!
        let t_drop = Instant::now();
        drop(core);
        let drop_elapsed = t_drop.elapsed();
        assert!(
            drop_elapsed < Duration::from_millis(150),
            "Engine::drop() after timeout must not re-enter unbounded drain, took {drop_elapsed:?}"
        );

        // Unblock syscall while worker remains frozen inside `after_syscall_hook` (BEFORE
        // `execute_intent` executes its own disarm cleanup): ONLY the background
        // `petit-emergency-drain-*` thread can emit the trailing release and mark cleanly released!
        ctrl.unblock_syscall();
        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline {
            if ctrl.release_count() > rel_after_first && ctrl.input.is_released_cleanly() {
                break;
            }
            thread::sleep(Duration::from_millis(10));
        }
        assert!(
            ctrl.release_count() > rel_after_first,
            "background drain thread must emit trailing whitelist release while worker is frozen in after_syscall_hook"
        );
        assert!(ctrl.input.is_released_cleanly());
        let release_threads = ctrl.input.emergency_release_thread_names();
        assert!(
            release_threads
                .iter()
                .any(|name| name.starts_with("petit-emergency-drain-")),
            "expected trailing whitelist release from petit-emergency-drain-* thread, saw {release_threads:?}"
        );

        ctrl.unblock_post_syscall();
        let _ = fs::remove_dir_all(&dir);
    }

    /// R4.1 / R4.1a: Active Mock run NEVER registers in the global process-wide emergency registry
    /// and is never invoked when registered callbacks fire — tested via the zero-OS-input
    /// `registered_emergency_callback_count` + `trigger_registered_emergency_callbacks_only` entry
    /// points so Windows tests NEVER send physical `SendInput` events.
    #[test]
    fn r4_1_mock_run_never_registers_in_process_emergency_registry() {
        let dir = temp_workspace("r4_1_no_global_reg");
        let ctrl = MockControl::new(MockScenario::RunningHold);
        let core = PetitBridgeCore::new_mock_for_test(
            dir.clone(),
            dir.join("petit-kit.json"),
            AssetPathOverrides::default(),
            LogRing::new(32),
            Arc::clone(&ctrl),
        );

        let reg_count_before =
            petit_engine::platform::emergency::registered_emergency_callback_count();
        assert_eq!(
            parse_json(&core.start_task_blocking(
                "cooking",
                Some(&make_valid_cooking_config_json()),
            ))["ok"],
            true
        );
        assert!(ctrl.wait_running_entered(Duration::from_secs(2)));
        assert!(ctrl.input.is_armed());
        assert_eq!(
            petit_engine::platform::emergency::registered_emergency_callback_count(),
            reg_count_before,
            "active Mock run must not add any callback to the global emergency registry"
        );

        let rel_before = ctrl.release_count();
        let _ = petit_engine::platform::emergency::trigger_registered_emergency_callbacks_only();
        assert_eq!(
            ctrl.release_count(),
            rel_before,
            "trigger_registered_emergency_callbacks_only must never hit MockInputController"
        );
        assert!(
            ctrl.input.is_armed(),
            "MockInputController must remain armed when global emergency callbacks fire"
        );

        let _ = core.stop_sync_json();
        let _ = fs::remove_dir_all(&dir);
    }

    /// R2: Worker blocked inside OS input syscall window (> 200 ms) — `stopSync()` MUST stay
    /// strictly inside budget (< 150 ms), trigger stop, close FrameSource, disarm & emit first
    /// whitelist release immediately, report timed_out=true/wedged=true, AND finish the
    /// unconditional trailing whitelist release in background once the syscall exits.
    #[test]
    fn r2_stop_sync_bounded_during_blocked_input_syscall_closes_frames_and_completes_trailing_release() {
        let dir = temp_workspace("r2_syscall_drain");
        let ctrl = MockControl::new(MockScenario::SyscallDrainHold);
        let core = PetitBridgeCore::new_mock_for_test(
            dir.clone(),
            dir.join("petit-kit.json"),
            AssetPathOverrides::default(),
            LogRing::new(32),
            Arc::clone(&ctrl),
        );

        let start_res = parse_json(&core.start_task_blocking(
            "cooking",
            Some(&make_valid_cooking_config_json()),
        ));
        assert_eq!(start_res["ok"], true);
        assert!(
            ctrl.wait_syscall_entered(Duration::from_secs(2)),
            "worker should enter blocked input syscall"
        );

        let rel_before = ctrl.release_count();
        let t0 = Instant::now();
        let stop_res = parse_json(&core.stop_sync_json());
        let elapsed = t0.elapsed();

        assert!(
            elapsed < Duration::from_millis(160),
            "stopSync must stay bounded even when another thread is blocked inside input syscall, took {elapsed:?}"
        );
        assert_eq!(stop_res["ok"], true);
        assert_eq!(stop_res["data"]["stopped"], false);
        assert_eq!(stop_res["data"]["timed_out"], true);
        assert_eq!(stop_res["data"]["wedged"], true);

        // Immediate safety actions MUST have completed BEFORE stopSync returned:
        assert!(
            ctrl.is_frame_source_closed(),
            "FrameSource::close() must run immediately without waiting on input drain"
        );
        assert!(!ctrl.input.is_armed(), "input gate must be disarmed");
        let rel_after_first = ctrl.release_count();
        assert!(
            rel_after_first > rel_before,
            "first whitelist release must execute before stopSync returns"
        );

        // Now let the blocked OS syscall finish -> background drain thread must run trailing
        // whitelist release and clean up input state (Invariant 1 preserved!).
        ctrl.unblock_syscall();
        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline {
            if ctrl.release_count() > rel_after_first && ctrl.input.is_released_cleanly() {
                break;
            }
            thread::sleep(Duration::from_millis(10));
        }
        assert!(
            ctrl.release_count() > rel_after_first,
            "background drain must emit unconditional trailing whitelist release after syscall exits"
        );
        assert!(
            ctrl.input.is_released_cleanly(),
            "input controller must reach cleanly released state after background drain"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    /// R3: Worker publishes `Stopped` + `mark_done()` then hangs in TLS destructor —
    /// `stopSync()` and `stopTask()` MUST report `stopped=false, timed_out=true, wedged=true`
    /// via structured `EngineStopOutcome::TimedOut` instead of misreading `after_phase == Stopped`.
    #[test]
    fn r3_tls_destructor_hang_after_stopped_marks_timed_out_and_wedged() {
        let dir = temp_workspace("r3_tls_drop");
        let ctrl = MockControl::new(MockScenario::TlsDropHold);
        let core = PetitBridgeCore::new_mock_for_test(
            dir.clone(),
            dir.join("petit-kit.json"),
            AssetPathOverrides::default(),
            LogRing::new(32),
            Arc::clone(&ctrl),
        );

        let start_res = parse_json(&core.start_task_blocking(
            "cooking",
            Some(&make_valid_cooking_config_json()),
        ));
        assert_eq!(start_res["ok"], true);
        assert!(
            ctrl.wait_tls_drop_entered(Duration::from_secs(2)),
            "worker should enter blocked TLS destructor after mark_done()"
        );

        // Engine phase ALREADY shows `stopped` while the OS thread is stuck in TLS Drop!
        let snap_before = parse_json(&core.status_snapshot_json());
        assert_eq!(snap_before["data"]["phase"]["kind"], "stopped");

        let t0 = Instant::now();
        let stop_res = parse_json(&core.stop_sync_json());
        let elapsed = t0.elapsed();
        assert!(elapsed < Duration::from_millis(160), "took {elapsed:?}");
        assert_eq!(stop_res["ok"], true);
        assert_eq!(stop_res["data"]["stopped"], false);
        assert_eq!(stop_res["data"]["timed_out"], true);
        assert_eq!(stop_res["data"]["wedged"], true);

        let snap_after = parse_json(&core.status_snapshot_json());
        assert_eq!(snap_after["data"]["wedged"], true);

        ctrl.unblock_tls_drop();
        let _ = fs::remove_dir_all(&dir);
    }

    /// R4: Mock backend `stopSync()` MUST never invoke physical OS whitelist release, while
    /// still incrementing mock release counts across Preflight and Running phases.
    #[test]
    fn r4_mock_stop_sync_never_triggers_physical_release_and_counts_mock_releases() {
        let dir = temp_workspace("r4_mock_no_physical");
        let ctrl = MockControl::new(MockScenario::PreflightHold);
        let core = Arc::new(PetitBridgeCore::new_mock_for_test(
            dir.clone(),
            dir.join("petit-kit.json"),
            AssetPathOverrides::default(),
            LogRing::new(32),
            Arc::clone(&ctrl),
        ));

        let core_bg = Arc::clone(&core);
        let cfg_json = make_valid_cooking_config_json();
        let h = thread::spawn(move || core_bg.start_task_blocking("cooking", Some(&cfg_json)));
        assert!(ctrl.wait_preflight_entered(Duration::from_secs(2)));

        let rel_before = ctrl.release_count();
        let stop_res = parse_json(&core.stop_sync_json());
        assert_eq!(stop_res["ok"], true);
        assert_eq!(
            core.physical_release_count(),
            0,
            "Mock stopSync must NEVER invoke physical OS release"
        );
        assert!(
            ctrl.release_count() > rel_before,
            "Mock stopSync must record mock release count"
        );
        let _ = h.join().unwrap();
        let _ = fs::remove_dir_all(&dir);
    }

    /// R5: `reserve_start_task(configJson)` performs ZERO disk I/O on the NSH core thread;
    /// atomic config persistence happens only inside `execute_reserved_start` on the blocking pool.
    #[test]
    fn r5_reserve_start_task_performs_zero_disk_io_until_execute_on_blocking_thread() {
        let dir = temp_workspace("r5_no_core_disk_io");
        let cfg_path = dir.join("petit-kit.json");
        let ctrl = MockControl::new(MockScenario::QuickComplete);
        let core = PetitBridgeCore::new_mock_for_test(
            dir.clone(),
            cfg_path.clone(),
            AssetPathOverrides::default(),
            LogRing::new(32),
            Arc::clone(&ctrl),
        );

        assert!(!cfg_path.exists());
        let reserved = core
            .reserve_start_task("cooking", Some(&make_valid_cooking_config_json()))
            .expect("reserve succeeds");

        // Still ZERO disk write on the core thread!
        assert!(
            !cfg_path.exists(),
            "reserve_start_task must not write petit-kit.json on NSH core thread"
        );

        // Execute off-thread step -> persists config atomically and starts task.
        let res = parse_json(&PetitBridgeCore::execute_reserved_start(reserved));
        assert_eq!(res["ok"], true);
        assert!(
            cfg_path.is_file(),
            "execute_reserved_start must atomically persist petit-kit.json"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    /// R6: Natural completion whose worker hangs in TLS `Drop` (without prior `stop*`) —
    /// `saveConfig()` MUST NOT deadlock `BridgeState`, MUST NOT overwrite `petit-kit.json`,
    /// MUST return `engine_wedged`, and `statusSnapshot()` / `stopSync()` remain responsive.
    #[test]
    fn r6_save_config_when_worker_stuck_in_tls_drop_never_deadlocks_or_overwrites_disk() {
        let dir = temp_workspace("r6_tls_save_no_deadlock");
        let cfg_path = dir.join("petit-kit.json");
        let ctrl = MockControl::new(MockScenario::TlsDropHold);
        let core = PetitBridgeCore::new_mock_for_test(
            dir.clone(),
            cfg_path.clone(),
            AssetPathOverrides::default(),
            LogRing::new(32),
            Arc::clone(&ctrl),
        );

        // Persist initial config cleanly.
        let mut initial = AppConfig::default();
        initial.cooking.max_rounds = 3;
        assert_eq!(
            parse_json(&core.save_config_json(&serde_json::to_string(&initial).unwrap()))["ok"],
            true
        );
        let initial_bytes = fs::read(&cfg_path).unwrap();

        // Start task -> publishes Stopped -> hangs in TLS destructor (NO stopTask/stopSync called!).
        assert_eq!(
            parse_json(&core.start_task_blocking("cooking", None))["ok"],
            true
        );
        assert!(ctrl.wait_tls_drop_entered(Duration::from_secs(2)));
        assert_eq!(
            parse_json(&core.status_snapshot_json())["data"]["phase"]["kind"],
            "stopped"
        );

        // Now call saveConfig(): must return bounded `engine_wedged`, never deadlock, never touch disk!
        let mut modified = initial.clone();
        modified.cooking.max_rounds = 99;
        let t0 = Instant::now();
        let save_res = parse_json(&core.save_config_json(&serde_json::to_string(&modified).unwrap()));
        let elapsed = t0.elapsed();
        assert!(
            elapsed < Duration::from_millis(500),
            "saveConfig must not hang on blocked TLS Drop, took {elapsed:?}"
        );
        assert_eq!(save_res["ok"], false);
        assert_eq!(save_res["error"]["code"], "engine_wedged");
        assert_eq!(
            fs::read(&cfg_path).unwrap(),
            initial_bytes,
            "refused saveConfig must not overwrite petit-kit.json"
        );

        // BridgeState lock remains completely unblocked for statusSnapshot & stopSync.
        let snap = parse_json(&core.status_snapshot_json());
        assert_eq!(snap["data"]["wedged"], true);

        ctrl.unblock_tls_drop();
        let _ = fs::remove_dir_all(&dir);
    }

    /// R7: Corrupt or deprecated `petit-kit.json` fails closed on `loadConfig`, `startTask(None)`,
    /// and `validateTask(None)`, and recovers cleanly after explicit `resetConfig()` or `saveConfig()`.
    #[test]
    fn r7_corrupt_or_deprecated_config_fails_closed_until_explicit_recovery() {
        let dir = temp_workspace("r7_bad_cfg");
        let cfg_path = dir.join("petit-kit.json");
        // Write deprecated `cooking.max_batches` field (rejected by CookingConfig::deserialize).
        let bad_json = r#"{"cooking":{"max_batches":5}}"#;
        fs::write(&cfg_path, bad_json).unwrap();

        let ctrl = MockControl::new(MockScenario::QuickComplete);
        let core = PetitBridgeCore::new_mock_for_test(
            dir.clone(),
            cfg_path.clone(),
            AssetPathOverrides::default(),
            LogRing::new(32),
            Arc::clone(&ctrl),
        );

        // 1. statusSnapshot surfaces config_load_error.
        let snap = parse_json(&core.status_snapshot_json());
        assert!(snap["data"]["config_load_error"].as_str().is_some());

        // 2. loadConfig fails closed with config_io (never silently returns defaults).
        let load_res = parse_json(&core.load_config_json());
        assert_eq!(load_res["ok"], false);
        assert_eq!(load_res["error"]["code"], "config_io");
        assert_eq!(load_res["error"]["detail"]["recoverable_with_reset"], true);

        // 3. startTask(kind, None) AND startTask(kind, Some(valid_cfg)) BOTH refuse to run
        //    while config_load_error is active (R7 & R7.1), leaving original file untouched!
        let start_res = parse_json(&core.start_task_blocking("cooking", None));
        assert_eq!(start_res["ok"], false);
        assert_eq!(start_res["error"]["code"], "config_io");

        let valid_override = make_valid_cooking_config_json();
        let start_with_cfg = parse_json(&core.start_task_blocking("cooking", Some(&valid_override)));
        assert_eq!(start_with_cfg["ok"], false);
        assert_eq!(start_with_cfg["error"]["code"], "config_io");

        // 4. validateTask(kind, None) AND validateTask(kind, Some(valid_cfg)) BOTH report
        //    config_load_error blocker (R7 & R7.1).
        for opt in [None, Some(valid_override.as_str())] {
            let val_res = parse_json(&PetitBridgeCore::compute_validate_task_json(
                core.probe_context(),
                "cooking",
                opt,
            ));
            assert_eq!(val_res["ok"], true);
            assert_eq!(val_res["data"]["valid"], false);
            assert!(
                val_res["data"]["blockers"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|b| b["code"] == "config_load_error")
            );
        }

        // Original file on disk is still untouched before explicit recovery.
        assert_eq!(fs::read_to_string(&cfg_path).unwrap(), bad_json);

        // 5. Explicit resetConfig() recovers cleanly and clears config_load_error.
        let reset_res = parse_json(&core.reset_config_json());
        assert_eq!(reset_res["ok"], true);
        let snap_after = parse_json(&core.status_snapshot_json());
        assert!(snap_after["data"]["config_load_error"].is_null());
        let load_after = parse_json(&core.load_config_json());
        assert_eq!(load_after["ok"], true);

        let _ = fs::remove_dir_all(&dir);
    }

    /// R8: Dynamically introducing and removing a symlink aliasing `petit-kit.json` ->
    /// `fishing_calibration.json` after construction is detected live by `validateTask`,
    /// `startTask(kind, None)`, and `refreshReadiness`.
    #[cfg(unix)]
    #[test]
    fn r8_dynamic_calibration_symlink_conflict_detected_and_cleared_live() {
        use std::os::unix::fs::symlink;

        let dir = temp_workspace("r8_live_conflict");
        let cfg_path = dir.join("petit-kit.json");
        let cal_path = dir.join("fishing_calibration.json");
        fs::write(&cfg_path, make_valid_cooking_config_json()).unwrap();
        fs::write(&cal_path, "{}").unwrap();

        let ctrl = MockControl::new(MockScenario::QuickComplete);
        let core = PetitBridgeCore::new_mock_for_test(
            dir.clone(),
            cfg_path.clone(),
            AssetPathOverrides::default(),
            LogRing::new(32),
            Arc::clone(&ctrl),
        );

        // Initially no conflict.
        let v_clean = parse_json(&PetitBridgeCore::compute_validate_task_json(
            core.probe_context(),
            "cooking",
            None,
        ));
        assert_eq!(v_clean["data"]["valid"], true);

        // Externally replace petit-kit.json with a symlink pointing to fishing_calibration.json.
        fs::remove_file(&cfg_path).unwrap();
        symlink(&cal_path, &cfg_path).unwrap();

        let v_conflict = parse_json(&PetitBridgeCore::compute_validate_task_json(
            core.probe_context(),
            "cooking",
            None,
        ));
        assert_eq!(v_conflict["data"]["valid"], false);
        assert!(
            v_conflict["data"]["blockers"]
                .as_array()
                .unwrap()
                .iter()
                .any(|b| b["code"] == "path_conflict")
        );

        let start_conflict = parse_json(&core.start_task_blocking("cooking", None));
        assert_eq!(start_conflict["ok"], false);
        assert_eq!(start_conflict["error"]["code"], "path_conflict");

        let ready_conflict = parse_json(&PetitBridgeCore::compute_readiness_json(
            core.probe_context(),
        ));
        assert!(ready_conflict["data"]["calibration"]["conflict"].is_string());

        // Remove symlink and restore distinct file -> conflict clears live!
        fs::remove_file(&cfg_path).unwrap();
        fs::write(&cfg_path, make_valid_cooking_config_json()).unwrap();

        let v_restored = parse_json(&PetitBridgeCore::compute_validate_task_json(
            core.probe_context(),
            "cooking",
            None,
        ));
        assert_eq!(v_restored["data"]["valid"], true);
        let start_ok = parse_json(&core.start_task_blocking("cooking", None));
        assert_eq!(start_ok["ok"], true);

        let _ = fs::remove_dir_all(&dir);
    }

    /// R9: Unknown top-level AppConfig keys and blank `Some("   ")` config strings are
    /// consistently rejected with `invalid_json` across `saveConfig`, `startTask`, and `validateTask`.
    #[test]
    fn r9_unknown_top_level_field_and_blank_config_strings_rejected_consistently() {
        let dir = temp_workspace("r9_strict_json");
        let ctrl = MockControl::new(MockScenario::QuickComplete);
        let core = PetitBridgeCore::new_mock_for_test(
            dir.clone(),
            dir.join("petit-kit.json"),
            AssetPathOverrides::default(),
            LogRing::new(32),
            Arc::clone(&ctrl),
        );

        let unknown_key = r#"{"estop_vkk":122}"#;
        assert_eq!(
            parse_json(&core.save_config_json(unknown_key))["error"]["code"],
            "invalid_json"
        );
        assert_eq!(
            parse_json(&core.start_task_blocking("cooking", Some(unknown_key)))["error"]["code"],
            "invalid_json"
        );
        assert_eq!(
            parse_json(&PetitBridgeCore::compute_validate_task_json(
                core.probe_context(),
                "cooking",
                Some(unknown_key),
            ))["error"]["code"],
            "invalid_json"
        );

        for blank in ["", "   ", "\n\t"] {
            assert_eq!(
                parse_json(&core.save_config_json(blank))["error"]["code"],
                "invalid_json"
            );
            assert_eq!(
                parse_json(&core.start_task_blocking("cooking", Some(blank)))["error"]["code"],
                "invalid_json"
            );
            assert_eq!(
                parse_json(&PetitBridgeCore::compute_validate_task_json(
                    core.probe_context(),
                    "cooking",
                    Some(blank),
                ))["error"]["code"],
                "invalid_json"
            );
        }

        let _ = fs::remove_dir_all(&dir);
    }

    /// R10: Empty/whitespace `diagnostics_dir` and symlinked ancestor/target directories are
    /// consistently rejected across `saveConfig`, `ensureDiagnosticsDir`, `refreshReadiness`,
    /// and `validateTask`, never creating subdirectories outside the symlink target.
    #[cfg(unix)]
    #[test]
    fn r10_empty_and_symlink_diagnostics_dir_rejected_consistently() {
        use std::os::unix::fs::symlink;

        let dir = temp_workspace("r10_diag_safety");
        let outside = temp_workspace("r10_outside");
        let cfg_path = dir.join("petit-kit.json");

        // 1. Empty & whitespace diagnostics_dir rejected by saveConfig.
        let core = PetitBridgeCore::new_live_for_test(
            dir.clone(),
            cfg_path.clone(),
            AssetPathOverrides::default(),
            LogRing::new(32),
        );
        for bad_diag in ["", "   "] {
            let mut cfg = AppConfig::default();
            cfg.diagnostics_dir = PathBuf::from(bad_diag);
            let cfg_json = serde_json::to_string(&cfg).unwrap();
            assert_eq!(
                parse_json(&core.save_config_json(&cfg_json))["error"]["code"],
                "invalid_json"
            );
            let val = parse_json(&PetitBridgeCore::compute_validate_task_json(
                core.probe_context(),
                "cooking",
                Some(&cfg_json),
            ));
            assert_eq!(val["data"]["valid"], false);
            assert!(
                val["data"]["blockers"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|b| b["code"] == "diagnostics_dir_invalid")
            );
        }

        // Load a pre-existing config file containing empty diagnostics_dir -> ensureDiagnosticsDir
        // and refreshReadiness both reject and report diagnostics_dir.conflict!
        let mut empty_cfg = AppConfig::default();
        empty_cfg.diagnostics_dir = PathBuf::from("");
        empty_cfg.save(&cfg_path).unwrap();
        let core_empty = PetitBridgeCore::new_live_for_test(
            dir.clone(),
            cfg_path.clone(),
            AssetPathOverrides::default(),
            LogRing::new(32),
        );
        assert_eq!(
            parse_json(&core_empty.ensure_diagnostics_dir_json())["error"]["code"],
            "path_conflict"
        );
        let ready_empty = parse_json(&PetitBridgeCore::compute_readiness_json(
            core_empty.probe_context(),
        ));
        assert!(ready_empty["data"]["diagnostics_dir"]["conflict"].is_string());

        // 2. Symlink ancestor `diagnostics -> outside`: diagnostics_dir = "diagnostics/sub" MUST
        //    be rejected and `outside/sub` MUST NOT be created.
        symlink(&outside, dir.join("diagnostics")).unwrap();
        let mut sym_cfg = AppConfig::default();
        sym_cfg.diagnostics_dir = PathBuf::from("diagnostics/sub");
        sym_cfg.cooking.max_rounds = 3;
        sym_cfg.save(&cfg_path).unwrap();

        let core_sym = PetitBridgeCore::new_live_for_test(
            dir.clone(),
            cfg_path.clone(),
            AssetPathOverrides::default(),
            LogRing::new(32),
        );
        let ensured = parse_json(&core_sym.ensure_diagnostics_dir_json());
        assert_eq!(ensured["ok"], false);
        assert_eq!(ensured["error"]["code"], "path_conflict");
        assert!(
            !outside.join("sub").exists(),
            "ensureDiagnosticsDir must NEVER traverse a symlink to create subdirectories outside"
        );

        let ready_sym = parse_json(&PetitBridgeCore::compute_readiness_json(
            core_sym.probe_context(),
        ));
        assert!(ready_sym["data"]["diagnostics_dir"]["conflict"].is_string());

        let val_sym = parse_json(&PetitBridgeCore::compute_validate_task_json(
            core_sym.probe_context(),
            "cooking",
            None,
        ));
        assert_eq!(val_sym["data"]["valid"], false);
        assert!(
            val_sym["data"]["blockers"]
                .as_array()
                .unwrap()
                .iter()
                .any(|b| b["code"] == "diagnostics_dir_invalid")
        );

        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&outside);
    }

    /// R10.1: Symlinked `base_dir` (`PETIT_CONFIG_PATH=ws/linked-config-dir/petit-kit.json`) is
    /// rejected without traversing outside, and a `PETIT_CONFIG_PATH` whose parent directories do
    /// not yet exist safely creates missing parent segments in `ensureDiagnosticsDir()`.
    #[cfg(unix)]
    #[test]
    fn r10_1_symlink_base_dir_rejected_and_nonexistent_parent_created_safely() {
        use std::os::unix::fs::symlink;

        let ws = temp_workspace("r10_1_ws");
        let outside = temp_workspace("r10_1_outside");

        // 1. Symlinked base_dir -> MUST be rejected everywhere, never creating outside/diagnostics.
        let linked_base = ws.join("linked-config-dir");
        symlink(&outside, &linked_base).unwrap();
        let core_linked = PetitBridgeCore::new_live_for_test(
            linked_base.clone(),
            linked_base.join("petit-kit.json"),
            AssetPathOverrides::default(),
            LogRing::new(16),
        );

        let ensured = parse_json(&core_linked.ensure_diagnostics_dir_json());
        assert_eq!(ensured["ok"], false);
        assert_eq!(ensured["error"]["code"], "path_conflict");
        assert!(
            !outside.join("diagnostics").exists(),
            "symlinked base_dir must never allow creating diagnostics outside"
        );

        let ready = parse_json(&PetitBridgeCore::compute_readiness_json(
            core_linked.probe_context(),
        ));
        assert!(ready["data"]["diagnostics_dir"]["conflict"].is_string());

        let val = parse_json(&PetitBridgeCore::compute_validate_task_json(
            core_linked.probe_context(),
            "cooking",
            Some(&make_valid_cooking_config_json()),
        ));
        assert_eq!(val["data"]["valid"], false);
        assert!(
            val["data"]["blockers"]
                .as_array()
                .unwrap()
                .iter()
                .any(|b| b["code"] == "diagnostics_dir_invalid")
        );

        // 2. Non-existent parent directories under PETIT_CONFIG_PATH -> safely created step-by-step.
        let future_base = ws.join("new_parent").join("nested");
        assert!(!future_base.exists());
        let core_new = PetitBridgeCore::new_live_for_test(
            future_base.clone(),
            future_base.join("petit-kit.json"),
            AssetPathOverrides::default(),
            LogRing::new(16),
        );
        let ensured_new = parse_json(&core_new.ensure_diagnostics_dir_json());
        assert_eq!(ensured_new["ok"], true);
        let expected = future_base.join("diagnostics");
        assert_eq!(
            ensured_new["data"]["path"],
            expected.to_string_lossy().as_ref()
        );
        assert!(expected.is_dir());

        let _ = fs::remove_dir_all(&ws);
        let _ = fs::remove_dir_all(&outside);
    }

    #[test]
    fn f1_directory_config_path_fails_closed_instead_of_defaulting() {
        let dir = temp_workspace("f1_dir_cfg");
        let cfg_dir = dir.join("petit-kit.json");
        fs::create_dir(&cfg_dir).unwrap();

        let core = PetitBridgeCore::new_live_for_test(
            dir.clone(),
            cfg_dir.clone(),
            AssetPathOverrides::default(),
            LogRing::new(16),
        );

        let snap = parse_json(&core.status_snapshot_json());
        assert_eq!(snap["ok"], true);
        assert!(
            snap["data"]["config_load_error"].as_str().is_some(),
            "directory at config_path must record config_load_error rather than defaulting"
        );

        let load_res = parse_json(&core.load_config_json());
        assert_eq!(load_res["ok"], false);
        assert_eq!(load_res["error"]["code"], "config_io");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn r2_exe_dir_directory_config_does_not_fallback_to_cwd_default() {
        let ws = temp_workspace("r2_exe_dir_cfg");
        let exe_dir = ws.join("exe_dir");
        let cwd_dir = ws.join("cwd_dir");
        fs::create_dir_all(&exe_dir).unwrap();
        fs::create_dir_all(&cwd_dir).unwrap();

        // Directory placeholder at `exe_dir/petit-kit.json` (no `exe_dir/assets/`, and `cwd != exe_dir`).
        let exe_cfg_dir = exe_dir.join(DEFAULT_CONFIG_FILENAME);
        fs::create_dir(&exe_cfg_dir).unwrap();

        let resolved = resolve_base_paths(None, Some(&exe_dir), &cwd_dir);
        assert_eq!(resolved.base_dir, exe_dir);
        assert_eq!(resolved.config_path, exe_cfg_dir);

        // Production startup path-resolution entry (`new_with_env`) MUST fail closed with
        // `config_load_error` instead of falling back to `cwd_dir` default config.
        let core = PetitBridgeCore::new_with_env(
            Some(&exe_dir),
            &cwd_dir,
            Arc::new(|_| None),
            AssetPathOverrides::default(),
            LogRing::new(16),
        );
        let snap = parse_json(&core.status_snapshot_json());
        assert_eq!(snap["ok"], true);
        assert_eq!(
            snap["data"]["base_dir"].as_str(),
            Some(exe_dir.to_string_lossy().as_ref())
        );
        assert!(
            snap["data"]["config_load_error"].as_str().is_some(),
            "exe_dir/petit-kit.json directory must surface config_load_error instead of falling back to cwd"
        );

        let load_res = parse_json(&core.load_config_json());
        assert_eq!(load_res["ok"], false);
        assert_eq!(load_res["error"]["code"], "config_io");

        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn f2_corrupt_bag_full_template_keeps_embedded_ready_true_and_reports_bag_full_error() {
        let dir = temp_workspace("f2_corrupt_bag_full");
        let tpl_dir = dir.join("assets").join("templates");
        let cooking_tpl_dir = tpl_dir.join("cooking");
        fs::create_dir_all(&cooking_tpl_dir).unwrap();
        fs::write(
            cooking_tpl_dir.join("cook_bag_full.png"),
            b"definitely-not-a-valid-png",
        )
        .unwrap();

        let core = PetitBridgeCore::new_live_for_test(
            dir.clone(),
            dir.join("petit-kit.json"),
            AssetPathOverrides {
                templates_dir: Some(tpl_dir),
                models_dir: None,
                ort_dylib: None,
            },
            LogRing::new(16),
        );

        let readiness = parse_json(&PetitBridgeCore::compute_readiness_json(
            core.probe_context(),
        ));
        assert_eq!(readiness["ok"], true);
        assert_eq!(readiness["data"]["templates"]["embedded_core_count"], 10);
        assert_eq!(readiness["data"]["templates"]["embedded_ready"], true);
        assert_eq!(readiness["data"]["templates"]["bag_full_present"], false);
        let err_msg = readiness["data"]["templates"]["bag_full_error"]
            .as_str()
            .expect("corrupt cook_bag_full.png must populate bag_full_error");
        assert!(!err_msg.is_empty());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn r6_directory_bag_full_template_keeps_embedded_ready_true_and_reports_bag_full_error() {
        let dir = temp_workspace("r6_dir_bag_full");
        let tpl_dir = dir.join("assets").join("templates");
        let bag_as_dir = tpl_dir.join("cooking").join("cook_bag_full.png");
        fs::create_dir_all(&bag_as_dir).unwrap();

        let core = PetitBridgeCore::new_live_for_test(
            dir.clone(),
            dir.join("petit-kit.json"),
            AssetPathOverrides {
                templates_dir: Some(tpl_dir),
                models_dir: None,
                ort_dylib: None,
            },
            LogRing::new(16),
        );

        let readiness = parse_json(&PetitBridgeCore::compute_readiness_json(
            core.probe_context(),
        ));
        assert_eq!(readiness["ok"], true);
        assert_eq!(readiness["data"]["templates"]["embedded_core_count"], 10);
        assert_eq!(readiness["data"]["templates"]["embedded_ready"], true);
        assert_eq!(readiness["data"]["templates"]["bag_full_present"], false);
        let err_msg = readiness["data"]["templates"]["bag_full_error"]
            .as_str()
            .expect("directory at cook_bag_full.png must populate bag_full_error rather than reporting absent");
        assert!(!err_msg.is_empty());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn r6_oversized_bag_full_template_keeps_embedded_ready_true_and_reports_size_error() {
        let dir = temp_workspace("r6_oversized_bag_full");
        let tpl_dir = dir.join("assets").join("templates");
        let cooking_tpl_dir = tpl_dir.join("cooking");
        fs::create_dir_all(&cooking_tpl_dir).unwrap();

        // Write a valid grayscale 551x135 PNG (> BACKPACK_TOAST_ROI 550x135) with zero extra deps.
        let bag_path = cooking_tpl_dir.join("cook_bag_full.png");
        let png_bytes = encode_valid_gray_png(551, 135);
        fs::write(&bag_path, &png_bytes).unwrap();

        let core = PetitBridgeCore::new_live_for_test(
            dir.clone(),
            dir.join("petit-kit.json"),
            AssetPathOverrides {
                templates_dir: Some(tpl_dir),
                models_dir: None,
                ort_dylib: None,
            },
            LogRing::new(16),
        );

        let readiness = parse_json(&PetitBridgeCore::compute_readiness_json(
            core.probe_context(),
        ));
        assert_eq!(readiness["ok"], true);
        assert_eq!(readiness["data"]["templates"]["embedded_core_count"], 10);
        assert_eq!(readiness["data"]["templates"]["embedded_ready"], true);
        assert_eq!(readiness["data"]["templates"]["bag_full_present"], false);
        let err_msg = readiness["data"]["templates"]["bag_full_error"]
            .as_str()
            .expect("oversized cook_bag_full.png must populate bag_full_error rather than reporting absent");
        assert!(
            err_msg.contains("551x135") && err_msg.contains("550x135"),
            "bag_full_error must include actual (551x135) and max ROI (550x135) dimensions, got: {err_msg}"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    fn encode_valid_gray_png(width: u32, height: u32) -> Vec<u8> {
        fn crc32(bytes: &[u8]) -> u32 {
            let mut crc: u32 = 0xffff_ffff;
            for &b in bytes {
                crc ^= u32::from(b);
                for _ in 0..8 {
                    let mask = (crc & 1).wrapping_neg();
                    crc = (crc >> 1) ^ (0xedb8_8320 & mask);
                }
            }
            !crc
        }
        fn adler32(bytes: &[u8]) -> u32 {
            let mut a: u32 = 1;
            let mut b: u32 = 0;
            for &x in bytes {
                a = (a + u32::from(x)) % 65521;
                b = (b + a) % 65521;
            }
            (b << 16) | a
        }
        fn push_chunk(out: &mut Vec<u8>, chunk_type: &[u8; 4], data: &[u8]) {
            out.extend_from_slice(&(data.len() as u32).to_be_bytes());
            let start = out.len();
            out.extend_from_slice(chunk_type);
            out.extend_from_slice(data);
            let crc = crc32(&out[start..]);
            out.extend_from_slice(&crc.to_be_bytes());
        }

        let mut raw = Vec::with_capacity((height as usize) * (width as usize + 1));
        for _ in 0..height {
            raw.push(0u8); // filter type 0 (None)
            raw.resize(raw.len() + width as usize, 128u8);
        }
        // Uncompressed zlib stream (stored deflate blocks, max 65535 bytes per block).
        let mut zlib = Vec::with_capacity(raw.len() + 64);
        zlib.push(0x78);
        zlib.push(0x01);
        let chunks: Vec<&[u8]> = raw.chunks(65535).collect();
        for (idx, chunk) in chunks.iter().enumerate() {
            let is_last = idx + 1 == chunks.len();
            zlib.push(if is_last { 0x01 } else { 0x00 });
            let len = chunk.len() as u16;
            zlib.extend_from_slice(&len.to_le_bytes());
            zlib.extend_from_slice(&(!len).to_le_bytes());
            zlib.extend_from_slice(chunk);
        }
        zlib.extend_from_slice(&adler32(&raw).to_be_bytes());

        let mut ihdr = Vec::with_capacity(13);
        ihdr.extend_from_slice(&width.to_be_bytes());
        ihdr.extend_from_slice(&height.to_be_bytes());
        ihdr.extend_from_slice(&[8, 0, 0, 0, 0]); // 8-bit grayscale

        let mut png = Vec::new();
        png.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);
        push_chunk(&mut png, b"IHDR", &ihdr);
        push_chunk(&mut png, b"IDAT", &zlib);
        push_chunk(&mut png, b"IEND", &[]);
        png
    }

    #[test]
    fn f3_tracing_init_degradation_logs_warn_and_sets_status_snapshot_flag() {
        let ok_ring = LogRing::new(16);
        assert!(!record_tracing_init_result::<&str>(&ok_ring, Ok(())));
        assert!(ok_ring.recent(10).is_empty());

        let degraded_ring = LogRing::new(16);
        assert!(record_tracing_init_result(
            &degraded_ring,
            Err("a global default trace dispatcher has already been set"),
        ));
        let entries = degraded_ring.recent(10);
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].level, "WARN");
        assert!(entries[0].message.contains("tracing_degraded=true"));

        let dir = temp_workspace("f3_tracing_degraded");
        let core = PetitBridgeCore::new_live_for_test_with_tracing(
            dir.clone(),
            dir.join("petit-kit.json"),
            AssetPathOverrides::default(),
            Arc::clone(&degraded_ring),
            true,
        );
        let snap = parse_json(&core.status_snapshot_json());
        assert_eq!(snap["ok"], true);
        assert_eq!(snap["data"]["tracing_degraded"], true);

        let logs = parse_json(&core.logs_after_json(0, 10));
        assert_eq!(logs["ok"], true);
        assert_eq!(logs["data"]["entries"][0]["level"], "WARN");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn f4_windows_drive_and_root_relative_diagnostics_dir_rejected_cross_platform() {
        let dir = temp_workspace("f4_drive_relative");
        let cfg_path = dir.join("petit-kit.json");
        let core = PetitBridgeCore::new_live_for_test(
            dir.clone(),
            cfg_path.clone(),
            AssetPathOverrides::default(),
            LogRing::new(16),
        );

        for bad_diag in ["C:foo", "D:sub\\dir", "c:rel/path", "\\foo", "\\"] {
            let mut cfg = AppConfig::default();
            cfg.diagnostics_dir = PathBuf::from(bad_diag);
            cfg.cooking.max_rounds = 3;
            let cfg_json = serde_json::to_string(&cfg).unwrap();

            // saveConfig rejects with path_conflict (never joins onto base_dir).
            let save_res = parse_json(&core.save_config_json(&cfg_json));
            assert_eq!(save_res["ok"], false, "saveConfig must reject '{bad_diag}'");
            assert_eq!(save_res["error"]["code"], "path_conflict");

            // validateTask surfaces diagnostics_dir_invalid blocker.
            let val_res = parse_json(&PetitBridgeCore::compute_validate_task_json(
                core.probe_context(),
                "cooking",
                Some(&cfg_json),
            ));
            assert_eq!(val_res["data"]["valid"], false);
            assert!(
                val_res["data"]["blockers"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|b| b["code"] == "diagnostics_dir_invalid"),
                "validateTask must block '{bad_diag}', got {val_res}"
            );

            // Persisted config with bad_diag -> ensureDiagnosticsDir rejects and refreshReadiness
            // reports diagnostics_dir.conflict without mutating `dir` contents (Windows-safe:
            // never calls `dir.join("\\").exists()` which resolves to drive root on Windows).
            cfg.save(&cfg_path).unwrap();
            let list_dir_entries = |root: &Path| -> Vec<String> {
                let mut names: Vec<String> = fs::read_dir(root)
                    .unwrap()
                    .flatten()
                    .map(|e| e.file_name().to_string_lossy().into_owned())
                    .collect();
                names.sort();
                names
            };
            let entries_before = list_dir_entries(&dir);
            let loaded_core = PetitBridgeCore::new_live_for_test(
                dir.clone(),
                cfg_path.clone(),
                AssetPathOverrides::default(),
                LogRing::new(16),
            );
            let ensured = parse_json(&loaded_core.ensure_diagnostics_dir_json());
            assert_eq!(ensured["ok"], false);
            assert_eq!(ensured["error"]["code"], "path_conflict");
            assert_eq!(
                list_dir_entries(&dir),
                entries_before,
                "rejected ensureDiagnosticsDir('{bad_diag}') must leave workspace directory unchanged"
            );

            let readiness = parse_json(&PetitBridgeCore::compute_readiness_json(
                loaded_core.probe_context(),
            ));
            assert!(
                readiness["data"]["diagnostics_dir"]["conflict"].is_string(),
                "refreshReadiness must report conflict for '{bad_diag}'"
            );
            assert_eq!(
                readiness["data"]["diagnostics_dir"]["path"].as_str(),
                Some(bad_diag)
            );
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn open_diagnostics_dir_live_launches_mock_never_spawns_and_failures_include_path_detail() {
        let dir = temp_workspace("open_diag_dir");
        let cfg_path = dir.join("petit-kit.json");

        // 1. Live backend: creates directory, invokes launcher with exact validated path, returns opened=true.
        let live_core = PetitBridgeCore::new_live_for_test(
            dir.clone(),
            cfg_path.clone(),
            AssetPathOverrides::default(),
            LogRing::new(16),
        );
        let launched_paths: Arc<Mutex<Vec<PathBuf>>> = Arc::new(Mutex::new(Vec::new()));
        let lp = Arc::clone(&launched_paths);
        let ok_res = parse_json(&PetitBridgeCore::compute_open_diagnostics_dir_json_with_launcher(
            live_core.open_diagnostics_context(),
            move |p| {
                lp.lock().unwrap().push(p.to_path_buf());
                Ok(())
            },
        ));
        assert_eq!(ok_res["ok"], true);
        assert_eq!(ok_res["data"]["opened"], true);
        let expected_dir = normalize_dir_for_file_manager(&dir.join("diagnostics"));
        assert_eq!(
            ok_res["data"]["path"].as_str(),
            Some(expected_dir.to_string_lossy().as_ref())
        );
        assert!(expected_dir.is_dir());
        assert_eq!(*launched_paths.lock().unwrap(), vec![expected_dir.clone()]);

        // 2. Live backend launcher failure: returns structured io_error with detail.path for copy fallback.
        let err_res = parse_json(&PetitBridgeCore::compute_open_diagnostics_dir_json_with_launcher(
            live_core.open_diagnostics_context(),
            |_| Err(io::Error::new(io::ErrorKind::NotFound, "explorer.exe missing")),
        ));
        assert_eq!(err_res["ok"], false);
        assert_eq!(err_res["error"]["code"], "io_error");
        assert_eq!(
            err_res["error"]["detail"]["path"].as_str(),
            Some(expected_dir.to_string_lossy().as_ref())
        );
        assert_eq!(err_res["error"]["detail"]["opened"], false);

        // 3. Mock backend: validates/creates dir, returns opened=true, and NEVER invokes OS launcher.
        let mock_dir = temp_workspace("open_diag_dir_mock");
        let mock_ctrl = MockControl::new(MockScenario::RunningHold);
        let mock_core = PetitBridgeCore::new_mock_for_test(
            mock_dir.clone(),
            mock_dir.join("petit-kit.json"),
            AssetPathOverrides::default(),
            LogRing::new(16),
            mock_ctrl,
        );
        let launcher_called = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let lc = Arc::clone(&launcher_called);
        let mock_res = parse_json(&PetitBridgeCore::compute_open_diagnostics_dir_json_with_launcher(
            mock_core.open_diagnostics_context(),
            move |_| {
                lc.store(true, Ordering::SeqCst);
                Ok(())
            },
        ));
        assert_eq!(mock_res["ok"], true);
        assert_eq!(mock_res["data"]["opened"], true);
        assert!(
            !launcher_called.load(Ordering::SeqCst),
            "Mock backend must NEVER spawn an OS file manager process"
        );
        assert!(mock_dir.join("diagnostics").is_dir());

        // 4. Invalid path (Windows drive-relative) rejected with path_conflict without invoking launcher.
        let mut bad_cfg = AppConfig::default();
        bad_cfg.diagnostics_dir = PathBuf::from("C:rel_diag");
        bad_cfg.save(&cfg_path).unwrap();
        let bad_core = PetitBridgeCore::new_live_for_test(
            dir.clone(),
            cfg_path.clone(),
            AssetPathOverrides::default(),
            LogRing::new(16),
        );
        let bad_called = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let bc = Arc::clone(&bad_called);
        let bad_res = parse_json(&PetitBridgeCore::compute_open_diagnostics_dir_json_with_launcher(
            bad_core.open_diagnostics_context(),
            move |_| {
                bc.store(true, Ordering::SeqCst);
                Ok(())
            },
        ));
        assert_eq!(bad_res["ok"], false);
        assert_eq!(bad_res["error"]["code"], "path_conflict");
        assert!(!bad_called.load(Ordering::SeqCst));

        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&mock_dir);
    }

    #[test]
    fn r1_normalize_dir_is_purely_lexical_strips_verbatim_unc_and_quotes_explorer_args() {
        // 1. Lexical `.` / `..` folding NEVER follows symlinks (zero `fs::canonicalize` TOCTOU).
        let dir = temp_workspace("r1_lexical_norm");
        let real_target = dir.join("real_target");
        fs::create_dir_all(&real_target).unwrap();
        #[cfg(unix)]
        {
            let link_path = dir.join("link_sub");
            std::os::unix::fs::symlink(&real_target, &link_path).unwrap();
            let with_dotdot = link_path.join("nested").join("..").join(".");
            let normalized = normalize_dir_for_file_manager(&with_dotdot);
            assert_eq!(
                normalized, link_path,
                "normalize_dir_for_file_manager must fold lexically without calling fs::canonicalize into symlink target"
            );
            assert_ne!(normalized, real_target);
        }
        let _ = fs::remove_dir_all(&dir);

        // 2. Verbatim disk and Verbatim UNC prefix stripping.
        assert_eq!(
            normalize_windows_verbatim_os_str(OsStr::new(r"\\?\C:\lo\petit-kit\diagnostics")),
            OsString::from(r"C:\lo\petit-kit\diagnostics")
        );
        assert_eq!(
            normalize_windows_verbatim_os_str(OsStr::new(
                r"\\?\UNC\server\share\petit-kit\diagnostics"
            )),
            OsString::from(r"\\server\share\petit-kit\diagnostics")
        );

        // 3. Unconditional quoting for explorer.exe raw_arg protects `,` and `=` paths.
        for path_str in [
            r"C:\Work\2026,Q4\petit-kit\diagnostics",
            r"C:\Games\petit-kit\diag,calc.exe",
            r"C:\Users\run=1\diagnostics",
        ] {
            let quoted = build_windows_explorer_quoted_arg(Path::new(path_str)).unwrap();
            assert_eq!(quoted, OsString::from(format!("\"{path_str}\"")));
        }
        // Reject empty, quote, and control characters.
        assert!(build_windows_explorer_quoted_arg(Path::new("")).is_err());
        assert!(build_windows_explorer_quoted_arg(Path::new(r#"C:\bad"dir"#)).is_err());
        assert!(build_windows_explorer_quoted_arg(Path::new("C:\\bad\ndir")).is_err());
        assert!(build_windows_explorer_quoted_arg(Path::new("C:\\bad\tdir")).is_err());

        // 4. `<SystemRoot>\explorer.exe` preferred over bare `explorer.exe`.
        let resolved = resolve_windows_explorer_exe(
            Some(OsStr::new("/win_root")),
            Some(OsStr::new("/win_dir")),
            |p| p == Path::new("/win_root/explorer.exe"),
        );
        assert_eq!(resolved, PathBuf::from("/win_root/explorer.exe"));
        let fallback_windir = resolve_windows_explorer_exe(
            Some(OsStr::new("/missing_root")),
            Some(OsStr::new("/win_dir")),
            |p| p == Path::new("/win_dir/explorer.exe"),
        );
        assert_eq!(fallback_windir, PathBuf::from("/win_dir/explorer.exe"));
        let fallback_bare = resolve_windows_explorer_exe(None, None, |_| false);
        assert_eq!(fallback_bare, PathBuf::from("explorer.exe"));
    }

    #[test]
    fn pr2_validate_task_warns_non_blocking_for_gold_only_short_no_catch_timeout() {
        let dir = temp_workspace("pr2_gold_only_warn");
        let models_dir = dir.join("assets").join("models");
        for spec in ALL_POND_MODELS.iter().chain(ALL_COASTAL_MODELS.iter()) {
            let p = models_dir.join(spec.rel_path);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(&p, b"onnx-stub").unwrap();
        }
        let expect_bundled_default =
            AssetPaths::resolve_with_env(&AssetPathOverrides::default(), &dir, |_| None)
                .ort_dylib_source
                == OrtDylibSource::Bundled;
        if expect_bundled_default {
            let bundled_dll = dir.join(petit_engine::runtime::BUNDLED_WIN_X64_ORT_REL_PATH);
            fs::create_dir_all(bundled_dll.parent().unwrap()).unwrap();
            fs::write(&bundled_dll, b"MZ-stub").unwrap();
        }

        let core = PetitBridgeCore::new_live_for_test(
            dir.clone(),
            dir.join("petit-kit.json"),
            AssetPathOverrides {
                templates_dir: Some(dir.join("assets").join("templates")),
                models_dir: Some(models_dir),
                ort_dylib: None,
            },
            LogRing::new(16),
        );

        // 1. GoldOnly + no_catch_timeout_min in 1..=10 emits non-blocking warning for BOTH pond and coastal.
        for timeout_min in [1u32, 5, 10] {
            let mut cfg = AppConfig::default();
            cfg.pond.target_quality = petit_engine::tasks::fishing::TargetFishQuality::GoldOnly;
            cfg.pond.no_catch_timeout_min = timeout_min;
            cfg.coastal.target_quality = petit_engine::tasks::fishing::TargetFishQuality::GoldOnly;
            cfg.coastal.no_catch_timeout_min = timeout_min;
            let cfg_json = serde_json::to_string(&cfg).unwrap();

            for kind in ["pond", "coastal"] {
                let res = parse_json(&PetitBridgeCore::compute_validate_task_json(
                    core.probe_context(),
                    kind,
                    Some(&cfg_json),
                ));
                assert_eq!(res["ok"], true);
                assert_eq!(
                    res["data"]["valid"], true,
                    "{kind} GoldOnly timeout={timeout_min} warning must be non-blocking"
                );
                assert!(res["data"]["blockers"].as_array().unwrap().is_empty());
                assert!(
                    res["data"]["warnings"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .any(|w| w["code"] == "gold_only_short_no_catch_timeout"),
                    "{kind} GoldOnly timeout={timeout_min} must emit gold_only_short_no_catch_timeout warning"
                );
            }
        }

        // 2. GoldOnly with timeout 0 (plus max_catches) or >= 11, or non-GoldOnly with timeout 5 -> NO warning.
        for (quality, timeout_min, max_catches) in [
            (petit_engine::tasks::fishing::TargetFishQuality::GoldOnly, 0, 5),
            (petit_engine::tasks::fishing::TargetFishQuality::GoldOnly, 11, 0),
            (petit_engine::tasks::fishing::TargetFishQuality::All, 5, 0),
            (petit_engine::tasks::fishing::TargetFishQuality::NormalOnly, 5, 0),
        ] {
            let mut cfg = AppConfig::default();
            cfg.pond.target_quality = quality;
            cfg.pond.no_catch_timeout_min = timeout_min;
            cfg.pond.max_catches = max_catches;
            cfg.coastal.target_quality = quality;
            cfg.coastal.no_catch_timeout_min = timeout_min;
            cfg.coastal.max_catches = max_catches;
            let cfg_json = serde_json::to_string(&cfg).unwrap();

            for kind in ["pond", "coastal"] {
                let res = parse_json(&PetitBridgeCore::compute_validate_task_json(
                    core.probe_context(),
                    kind,
                    Some(&cfg_json),
                ));
                assert_eq!(res["ok"], true);
                assert_eq!(res["data"]["valid"], true);
                assert!(
                    !res["data"]["warnings"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .any(|w| w["code"] == "gold_only_short_no_catch_timeout"),
                    "{kind} quality={quality:?} timeout={timeout_min} must NOT emit gold_only_short_no_catch_timeout warning"
                );
            }
        }

        // 3. `auto_eat` defaults to true on legacy config JSON and round-trips cleanly via saveConfig/loadConfig.
        let legacy_json = r#"{
            "estop_vk": 121,
            "freeze_threshold_ms": 1500,
            "diagnostic_max_files": 50,
            "diagnostics_dir": "diagnostics",
            "cooking": {"max_rounds": 20, "max_quality": "blue", "auto_max_batch": true},
            "pond": {"max_catches": 5, "no_catch_timeout_min": 5},
            "coastal": {"max_catches": 5, "no_catch_timeout_min": 5}
        }"#;
        let parsed_legacy: AppConfig =
            serde_json::from_str(legacy_json).expect("legacy AppConfig without auto_eat");
        assert!(parsed_legacy.pond.auto_eat);
        assert!(parsed_legacy.coastal.auto_eat);

        let mut toggled = AppConfig::default();
        toggled.pond.auto_eat = false;
        toggled.coastal.auto_eat = false;
        let saved = parse_json(&core.save_config_json(&serde_json::to_string(&toggled).unwrap()));
        assert_eq!(saved["ok"], true);
        let loaded = parse_json(&core.load_config_json());
        assert_eq!(loaded["ok"], true);
        assert_eq!(loaded["data"]["config"]["pond"]["auto_eat"], false);
        assert_eq!(loaded["data"]["config"]["coastal"]["auto_eat"], false);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn pr1_file_log_sink_lifecycle_isolation_hot_swap_and_stop_sync_budget() {
        let dir = temp_workspace("pr1_log_sink");

        // 1. Mock backend MUST NOT attach a file log sink or create logs/.
        let mock_ws = dir.join("mock_ws");
        fs::create_dir_all(&mock_ws).unwrap();
        let mock_ring = LogRing::new(64);
        let mock_core = PetitBridgeCore::new_mock_for_test(
            mock_ws.clone(),
            mock_ws.join("petit-kit.json"),
            AssetPathOverrides::default(),
            Arc::clone(&mock_ring),
            MockControl::new(MockScenario::QuickComplete),
        );
        assert!(
            mock_ring.file_sink().is_none(),
            "Mock bridge must never attach FileLogWriter"
        );
        mock_ring.push("INFO", "mock_only_entry");
        assert!(!dir.join("mock_ws").join("logs").exists());
        drop(mock_core);

        // 2. Live backend with corrupt petit-kit.json (R7 config_load_error) MUST stay detached
        //    until explicit saveConfig/resetConfig recovery.
        let corrupt_ws = dir.join("corrupt_ws");
        fs::create_dir_all(&corrupt_ws).unwrap();
        let corrupt_cfg = corrupt_ws.join("petit-kit.json");
        fs::write(&corrupt_cfg, "{corrupt json").unwrap();
        let corrupt_ring = LogRing::new(64);
        let corrupt_core = PetitBridgeCore::build_internal(
            ResolvedBasePaths {
                base_dir: corrupt_ws.clone(),
                config_path: corrupt_cfg,
            },
            AssetPathOverrides::default(),
            Arc::new(|_| None),
            Arc::clone(&corrupt_ring),
            false,
            BackendKind::Live,
            None,
        );
        assert!(
            corrupt_ring.file_sink().is_none(),
            "Live bridge must keep file log sink detached while config_load_error is active"
        );
        corrupt_ring.push("WARN", "during_corrupt_startup");
        assert!(!corrupt_ws.join("logs").exists());

        // Explicit resetConfig clears config_load_error and attaches lazy sink.
        let reset_res = parse_json(&corrupt_core.reset_config_json());
        assert_eq!(reset_res["ok"], true);
        assert!(
            corrupt_ring.file_sink().is_some(),
            "resetConfig recovery must attach FileLogWriter"
        );
        // Lazy: still zero logs/ dir until a log entry is actually pushed!
        assert!(
            !corrupt_ws.join("logs").exists(),
            "newly attached FileLogWriter must stay lazy before first log record"
        );

        // Push a record -> logs/ created and written.
        corrupt_ring.push("WARN", "first_persisted_line");
        let sink1 = corrupt_ring.file_sink().unwrap();
        assert!(sink1.flush_wait(Duration::from_secs(2)));
        assert!(corrupt_ws.join("logs").is_dir());

        // 3. Hot-swap to a new logs_dir on saveConfig without breaking LogRing seq continuity.
        let mut moved_cfg = AppConfig::default();
        moved_cfg.logs_dir = PathBuf::from("logs_alt");
        moved_cfg.log_max_files = 7;
        let save_res =
            parse_json(&corrupt_core.save_config_json(&serde_json::to_string(&moved_cfg).unwrap()));
        assert_eq!(save_res["ok"], true);
        assert_eq!(
            save_res["data"]["resolved_assets"]["logs_dir"],
            corrupt_ws.join("logs_alt").to_string_lossy().as_ref()
        );
        corrupt_ring.push("ERROR", "second_dir_line");
        let sink2 = corrupt_ring.file_sink().unwrap();
        assert!(sink2.flush_wait(Duration::from_secs(2)));
        assert!(corrupt_ws.join("logs_alt").is_dir());

        // 4. stop_sync_json stays strictly within 100 ms budget even with queued logs.
        for i in 0..32 {
            corrupt_ring.push("INFO", format!("queued_{i}"));
        }
        let started = Instant::now();
        let stop_res = parse_json(&corrupt_core.stop_sync_json());
        assert_eq!(stop_res["ok"], true);
        assert!(
            started.elapsed() < Duration::from_millis(100),
            "stop_sync_json must stay well below 100 ms budget"
        );

        if let Some(prev) = corrupt_ring.set_file_sink(None) {
            prev.flush_and_shutdown();
        }
        drop(corrupt_core);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn pr1_open_logs_dir_validation_and_bounds() {
        let dir = temp_workspace("pr1_open_logs");
        let ring = LogRing::new(32);
        let core = PetitBridgeCore::new_mock_for_test(
            dir.clone(),
            dir.join("petit-kit.json"),
            AssetPathOverrides::default(),
            ring,
            MockControl::new(MockScenario::QuickComplete),
        );

        // 1. Out-of-range log_max_files (0 / 91) rejected fail-closed by saveConfig.
        for bad_max in [0usize, 91] {
            let bad_json = format!(r#"{{"log_max_files": {bad_max}}}"#);
            let res = parse_json(&core.save_config_json(&bad_json));
            assert_eq!(res["ok"], false);
            assert_eq!(res["error"]["code"], "invalid_json");
        }

        // 2. Empty or Windows drive-relative logs_dir rejected across saveConfig & validateTask.
        for bad_dir in ["", "   ", "C:rel_logs", "\\root_logs"] {
            let mut cfg = AppConfig::default();
            cfg.logs_dir = PathBuf::from(bad_dir);
            let cfg_json = serde_json::to_string(&cfg).unwrap();
            let save_res = parse_json(&core.save_config_json(&cfg_json));
            assert_eq!(save_res["ok"], false);
            let val_res = parse_json(&PetitBridgeCore::compute_validate_task_json(
                core.probe_context(),
                "cooking",
                Some(&cfg_json),
            ));
            assert_eq!(val_res["ok"], true);
            assert_eq!(val_res["data"]["valid"], false);
            assert!(
                val_res["data"]["blockers"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|b| b["code"] == "logs_dir_invalid"),
                "expected logs_dir_invalid blocker for '{bad_dir}', got {val_res}"
            );
        }

        // 3. openLogsDir: Live launches launcher, Mock never spawns launcher, failure includes path detail.
        let launched = Arc::new(Mutex::new(Vec::<PathBuf>::new()));
        let launched_c = Arc::clone(&launched);
        let live_ok = parse_json(&PetitBridgeCore::compute_open_logs_dir_json_with_launcher(
            OpenLogsContext {
                base_dir: dir.clone(),
                raw_logs: PathBuf::from("my_logs"),
                backend_kind: BackendKind::Live,
            },
            move |p| {
                launched_c.lock().unwrap().push(p.to_path_buf());
                Ok(())
            },
        ));
        assert_eq!(live_ok["ok"], true);
        assert_eq!(live_ok["data"]["opened"], true);
        assert_eq!(launched.lock().unwrap().len(), 1);
        assert!(dir.join("my_logs").is_dir());

        let mock_spawned = Arc::new(Mutex::new(false));
        let mock_spawned_c = Arc::clone(&mock_spawned);
        let mock_ok = parse_json(&PetitBridgeCore::compute_open_logs_dir_json_with_launcher(
            OpenLogsContext {
                base_dir: dir.clone(),
                raw_logs: PathBuf::from("mock_logs"),
                backend_kind: BackendKind::Mock,
            },
            move |_| {
                *mock_spawned_c.lock().unwrap() = true;
                Ok(())
            },
        ));
        assert_eq!(mock_ok["ok"], true);
        assert!(!*mock_spawned.lock().unwrap(), "Mock must never spawn OS file manager");

        let live_err = parse_json(&PetitBridgeCore::compute_open_logs_dir_json_with_launcher(
            OpenLogsContext {
                base_dir: dir.clone(),
                raw_logs: PathBuf::from("my_logs"),
                backend_kind: BackendKind::Live,
            },
            |_| Err(io::Error::other("simulated launch error")),
        ));
        assert_eq!(live_err["ok"], false);
        assert_eq!(live_err["error"]["code"], "io_error");
        assert!(live_err["error"]["detail"]["path"].is_string());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn pr2b_fishing_daily_report_shares_store_across_engine_rebuilds_and_isolates_mock() {
        let dir = temp_workspace("pr2b_daily_report");
        let cfg_path = dir.join("petit-kit.json");
        let ring = LogRing::new(32);

        // Mock mode: runs populate in-memory ledger & telemetry, persist across saveConfig rebuild,
        // and leave ZERO fishing_ledger.json file on disk.
        let ctrl = MockControl::new(MockScenario::QuickComplete);
        let core = PetitBridgeCore::new_mock_for_test(
            dir.clone(),
            cfg_path.clone(),
            AssetPathOverrides::default(),
            Arc::clone(&ring),
            Arc::clone(&ctrl),
        );

        let before = parse_json(&core.fishing_daily_report_json());
        assert_eq!(before["ok"], true);
        assert_eq!(before["data"]["stats"]["catches"], 0);

        let reserved = core.reserve_start_task("pond", None).expect("reserve pond");
        let start_res = parse_json(&PetitBridgeCore::execute_reserved_start(reserved));
        assert_eq!(start_res["ok"], true);
        assert!(
            ctrl.wait_running_entered(Duration::from_secs(2)),
            "mock worker should enter runner"
        );
        let _ = core.stop_with_budget_json(Duration::from_secs(2), false);

        let snap = parse_json(&core.status_snapshot_json());
        assert_eq!(snap["data"]["telemetry"]["kind"], "fishing");
        assert_eq!(snap["data"]["telemetry"]["stats"]["gold_shadow_catches"], 1);

        let after_run = parse_json(&core.fishing_daily_report_json());
        assert_eq!(after_run["data"]["stats"]["catches"], 1);
        assert_eq!(after_run["data"]["stats"]["gold_shadow_catches"], 1);
        assert_eq!(after_run["data"]["pond_catches"], 1);
        assert!(
            !dir.join("fishing_ledger.json").exists(),
            "Mock backend must never write fishing_ledger.json to disk"
        );

        // Rebuilding idle Engine via saveConfig preserves the exact shared in-memory ledger store.
        let mut cfg = AppConfig::default();
        cfg.pond.max_catches = 25;
        let saved = parse_json(&core.save_config_json(&serde_json::to_string(&cfg).unwrap()));
        assert_eq!(saved["ok"], true);
        assert!(saved["data"]["resolved_assets"]["ledger_path"].is_string());

        let after_save = parse_json(&core.fishing_daily_report_json());
        assert_eq!(
            after_save["data"]["stats"]["catches"], 1,
            "shared in-memory ledger must survive idle Engine rebuild"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn pr2b_ledger_path_conflict_reported_independently_in_readiness_and_blocked_in_validate() {
        let dir = temp_workspace("pr2b_ledger_conflict");
        let bad_cfg_path = dir.join("fishing_ledger.json");
        let core = PetitBridgeCore::new_live_for_test(
            dir.clone(),
            bad_cfg_path,
            AssetPathOverrides::default(),
            LogRing::new(16),
        );

        let readiness = parse_json(&PetitBridgeCore::compute_readiness_json(
            core.probe_context(),
        ));
        assert_eq!(readiness["ok"], true);
        assert!(
            readiness["data"]["calibration"]["conflict"].is_null(),
            "calibration conflict must stay null when only ledger path collided"
        );
        assert!(
            readiness["data"]["ledger"]["conflict"]
                .as_str()
                .is_some_and(|s| s.contains("fishing ledger")),
            "ledger conflict must be surfaced independently: {:?}",
            readiness["data"]["ledger"]
        );

        let val = parse_json(&PetitBridgeCore::compute_validate_task_json(
            core.probe_context(),
            "pond",
            None,
        ));
        assert_eq!(val["ok"], true);
        assert_eq!(val["data"]["valid"], false);
        assert!(
            val["data"]["blockers"]
                .as_array()
                .unwrap()
                .iter()
                .any(|b| b["code"] == "path_conflict"),
            "validateTask must block on ledger path_conflict"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn pr2b_live_start_upgrades_memory_only_ledger_after_symlink_conflict_cleared() {
        use std::os::unix::fs::symlink;

        let dir = temp_workspace("pr2b_live_ledger_upgrade");
        let cfg_path = dir.join("petit-kit.json");
        AppConfig::default().save(&cfg_path).unwrap();
        let ledger_path = dir.join("fishing_ledger.json");
        // Startup conflict: symlink `fishing_ledger.json -> petit-kit.json` forces `MemoryOnly`.
        symlink(&cfg_path, &ledger_path).unwrap();

        let core = PetitBridgeCore::new_live_for_test(
            dir.clone(),
            cfg_path.clone(),
            AssetPathOverrides::default(),
            LogRing::new(16),
        );
        {
            let guard = core.state.lock().unwrap();
            assert!(
                matches!(guard.fishing_ledger.mode(), FishingLedgerMode::MemoryOnly),
                "startup conflict must initialize fishing_ledger as MemoryOnly"
            );
        }

        // Remove conflict symlink and invoke `startTask` directly WITHOUT calling `saveConfig`.
        // Even if `Engine::start` fails later on macOS (`UnsupportedOs`) or missing models, the
        // off-lock ledger upgrade must have promoted `BridgeState.fishing_ledger` to `ReadWrite`.
        fs::remove_file(&ledger_path).unwrap();
        let reserved = core.reserve_start_task("pond", None).expect("reserve pond");
        let _ = PetitBridgeCore::execute_reserved_start(reserved);

        {
            let guard = core.state.lock().unwrap();
            assert_eq!(
                guard.fishing_ledger.mode(),
                &FishingLedgerMode::ReadWrite(ledger_path.clone()),
                "direct Live startTask after R8 conflict removal must upgrade fishing_ledger to ReadWrite"
            );
            assert_eq!(
                guard
                    .engine
                    .fishing_ledger()
                    .as_ref()
                    .map(|l| l.mode().clone()),
                Some(FishingLedgerMode::ReadWrite(ledger_path)),
                "rebuilt idle Engine must share the upgraded ReadWrite FishingLedgerStore"
            );
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn pr3_overlay_config_validation_and_toggle_vk_collision_fail_closed() {
        let dir = temp_workspace("pr3_overlay_validation");
        let cfg_path = dir.join("petit-kit.json");
        let core = PetitBridgeCore::new_live_for_test(
            dir.clone(),
            cfg_path.clone(),
            AssetPathOverrides::default(),
            LogRing::new(16),
        );

        // 1. Out-of-range opacity_pct (49 or 96) rejected fail-closed in saveConfig & validateTask.
        let mut bad_opacity = AppConfig::default();
        bad_opacity.overlay.opacity_pct = 96;
        let bad_opacity_json = serde_json::to_string(&bad_opacity).unwrap();
        let save_bad_opacity = parse_json(&core.save_config_json(&bad_opacity_json));
        assert_eq!(save_bad_opacity["ok"], false);
        assert_eq!(save_bad_opacity["error"]["code"], "invalid_json");

        let val_bad_opacity = parse_json(&PetitBridgeCore::compute_validate_task_json(
            core.probe_context(),
            "cooking",
            Some(&bad_opacity_json),
        ));
        assert_eq!(val_bad_opacity["ok"], false);
        assert_eq!(val_bad_opacity["error"]["code"], "invalid_json");

        // 2. toggle_vk colliding with estop_vk (0x79) or game LogicalKey::Interact ('F' = 0x46) rejected.
        let mut collide_estop = AppConfig::default();
        collide_estop.overlay.toggle_vk = Some(collide_estop.estop_vk);
        let save_collide_estop =
            parse_json(&core.save_config_json(&serde_json::to_string(&collide_estop).unwrap()));
        assert_eq!(save_collide_estop["ok"], false);
        assert_eq!(save_collide_estop["error"]["code"], "invalid_json");

        let mut collide_game = AppConfig::default();
        collide_game.overlay.toggle_vk = Some(0x46); // 'F'
        let save_collide_game =
            parse_json(&core.save_config_json(&serde_json::to_string(&collide_game).unwrap()));
        assert_eq!(save_collide_game["ok"], false);
        assert_eq!(save_collide_game["error"]["code"], "invalid_json");

        // 3. Valid non-colliding toggle_vk (F8 = 0x77) + opacity 75% persists and reloads cleanly.
        let mut valid_cfg = AppConfig::default();
        valid_cfg.overlay.opacity_pct = 75;
        valid_cfg.overlay.toggle_vk = Some(0x77);
        valid_cfg.overlay.anti_capture = false;
        let save_ok =
            parse_json(&core.save_config_json(&serde_json::to_string(&valid_cfg).unwrap()));
        assert_eq!(save_ok["ok"], true);
        assert_eq!(save_ok["data"]["config"]["overlay"]["opacity_pct"], 75);
        assert_eq!(save_ok["data"]["config"]["overlay"]["toggle_vk"], 0x77);
        assert_eq!(save_ok["data"]["config"]["overlay"]["anti_capture"], false);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn pr3_overlay_preview_lifecycle_mock_isolation_and_stop_sync_budget() {
        let dir = temp_workspace("pr3_overlay_preview");
        let ctrl = MockControl::new(MockScenario::RunningHold);
        let core = PetitBridgeCore::new_mock_for_test(
            dir.clone(),
            dir.join("petit-kit.json"),
            AssetPathOverrides::default(),
            LogRing::new(32),
            Arc::clone(&ctrl),
        );

        // Idle preview toggles cleanly in Mock mode without spawning any OS window.
        let on = parse_json(&core.set_overlay_preview_json(true));
        assert_eq!(on["ok"], true);
        assert_eq!(on["data"]["preview_active"], true);
        assert_eq!(
            parse_json(&core.status_snapshot_json())["data"]["overlay_preview"],
            true
        );

        // Starting a task automatically clears `overlay_preview = false` (R1).
        let start_res = parse_json(&core.start_task_blocking(
            "cooking",
            Some(&make_valid_cooking_config_json()),
        ));
        assert_eq!(start_res["ok"], true);
        assert!(ctrl.wait_running_entered(Duration::from_secs(2)));
        assert_eq!(
            parse_json(&core.status_snapshot_json())["data"]["overlay_preview"],
            false
        );

        // Enabling preview while Running is strictly rejected with `engine_busy` (R1).
        let busy_preview = parse_json(&core.set_overlay_preview_json(true));
        assert_eq!(busy_preview["ok"], false);
        assert_eq!(busy_preview["error"]["code"], "engine_busy");

        // `stopSync` completes well inside 100 ms budget and signals non-blocking overlay shutdown.
        let t0 = Instant::now();
        let stop_res = parse_json(&core.stop_sync_json());
        assert!(t0.elapsed() < Duration::from_millis(150));
        assert_eq!(stop_res["ok"], true);
        assert_eq!(stop_res["data"]["stopped"], true);

        let _ = fs::remove_dir_all(&dir);
    }
}

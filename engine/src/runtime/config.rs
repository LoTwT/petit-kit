//! Persistent `petit-kit.json` application configuration and CLI > env > default asset resolution.

use crate::runtime::overlay::{validate_overlay_opacity_pct, validate_overlay_toggle_vk, OverlayConfig};
use crate::runtime::RuntimeError;
use crate::tasks::coastal::CoastalFishingConfig;
use crate::tasks::cooking::CookingConfig;
use crate::tasks::pond::PondFishingConfig;
use serde::{Deserialize, Serialize};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::Duration;

/// Default emergency-stop hotkey (`VK_F10` = `0x79`).
pub const DEFAULT_ESTOP_VK: u32 = 0x79;
/// Default frame freeze threshold in milliseconds.
pub const DEFAULT_FREEZE_THRESHOLD_MS: u64 = 1500;
/// Default rolling diagnostic PNG retention cap per directory.
pub const DEFAULT_DIAGNOSTIC_MAX_FILES: usize = 50;
/// Default rolling runtime log file retention cap per directory.
pub const DEFAULT_LOG_MAX_FILES: usize = 14;
/// Minimum allowed rolling runtime log file retention cap.
pub const MIN_LOG_MAX_FILES: usize = 1;
/// Maximum allowed rolling runtime log file retention cap.
pub const MAX_LOG_MAX_FILES: usize = 90;
/// Default runtime logs directory name (resolved relative to `base_dir`).
pub const DEFAULT_LOGS_DIR: &str = "logs";
/// Default config file name.
pub const DEFAULT_CONFIG_FILENAME: &str = "petit-kit.json";
/// Repository-relative path to the bundled pure-CPU Windows x64 ONNX Runtime dynamic library.
pub const BUNDLED_WIN_X64_ORT_REL_PATH: &str = "assets/runtime/win-x64/onnxruntime.dll";
/// Maximum ancestor depth probed when discovering the repository root fingerprint.
pub const MAX_REPO_ROOT_DISCOVERY_DEPTH: usize = 5;

/// Persistent engine configuration stored in `petit-kit.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AppConfig {
    /// Global emergency-stop virtual-key code (default `0x79` = `F10`).
    pub estop_vk: u32,
    /// Maximum frame gap before triggering freeze emergency stop (default `1500` ms).
    pub freeze_threshold_ms: u64,
    /// Maximum number of diagnostic PNG files retained per directory (default `50`).
    pub diagnostic_max_files: usize,
    /// Directory where UID-masked diagnostic screenshots are stored.
    pub diagnostics_dir: PathBuf,
    /// Directory where rolling runtime log files (`petit_kit_*.log`) are persisted (default `"logs"`).
    pub logs_dir: PathBuf,
    /// Maximum number of rolling runtime log files retained (`1..=90`, default `14`).
    #[serde(deserialize_with = "deserialize_log_max_files")]
    pub log_max_files: usize,
    /// Default cooking task settings.
    pub cooking: CookingConfig,
    /// Default pond fishing task settings.
    pub pond: PondFishingConfig,
    /// Default coastal fishing task settings.
    pub coastal: CoastalFishingConfig,
    /// Native Windows in-game overlay preferences.
    pub overlay: OverlayConfig,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            estop_vk: DEFAULT_ESTOP_VK,
            freeze_threshold_ms: DEFAULT_FREEZE_THRESHOLD_MS,
            diagnostic_max_files: DEFAULT_DIAGNOSTIC_MAX_FILES,
            diagnostics_dir: PathBuf::from("diagnostics"),
            logs_dir: PathBuf::from(DEFAULT_LOGS_DIR),
            log_max_files: DEFAULT_LOG_MAX_FILES,
            cooking: CookingConfig::default(),
            pond: PondFishingConfig::default(),
            coastal: CoastalFishingConfig::default(),
            overlay: OverlayConfig::default(),
        }
    }
}

impl AppConfig {
    /// Validate cross-field configuration invariants (fail-closed on load, save, and prestart).
    pub fn validate_invariants(&self) -> Result<(), String> {
        validate_log_max_files(self.log_max_files)?;
        validate_overlay_opacity_pct(self.overlay.opacity_pct)?;
        validate_overlay_toggle_vk(self.estop_vk, self.overlay.toggle_vk)?;
        Ok(())
    }

    /// Load `AppConfig` from `path`, returning `AppConfig::default()` ONLY when the file does not
    /// exist (`ErrorKind::NotFound`). Any other I/O error (such as permission denied, directory
    /// occupying the path, or read failure) is returned as `Err(RuntimeError::ConfigIo(...))`.
    pub fn load_or_default(path: &Path) -> Result<Self, RuntimeError> {
        let raw = match fs::read_to_string(path) {
            Ok(raw) => raw,
            Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(Self::default()),
            Err(err) => {
                return Err(RuntimeError::ConfigIo(format!(
                    "read {}: {err}",
                    path.display()
                )));
            }
        };
        let cfg: Self = serde_json::from_str(&raw).map_err(|e| {
            RuntimeError::ConfigIo(format!("parse {}: {e}", path.display()))
        })?;
        cfg.validate_invariants().map_err(|e| {
            RuntimeError::ConfigIo(format!("validate {}: {e}", path.display()))
        })?;
        Ok(cfg)
    }

    /// Atomically persist `AppConfig` as pretty-printed JSON to `path`.
    ///
    /// Writes to an exclusively created sibling temp file (`create_new(true)`), calls
    /// `sync_all()`, closes the handle, and atomically replaces `path` via `fs::rename`
    /// (with bounded retry on transient `PermissionDenied` contention on Windows). Any failure
    /// cleans up the temp file and leaves the existing file at `path` intact.
    pub fn save(&self, path: &Path) -> Result<(), RuntimeError> {
        self.save_with_hooks(
            path,
            || CONFIG_TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed) + 1,
            |src, dst| rename_with_transient_retry(src, dst, CONFIG_RENAME_MAX_ATTEMPTS, CONFIG_RENAME_RETRY_BACKOFF),
        )
    }

    pub(crate) fn save_with_hooks<FSeq, FRename>(
        &self,
        path: &Path,
        next_seq: FSeq,
        mut rename_fn: FRename,
    ) -> Result<(), RuntimeError>
    where
        FSeq: FnMut() -> u64,
        FRename: FnMut(&Path, &Path) -> io::Result<()>,
    {
        self.validate_invariants()
            .map_err(|e| RuntimeError::ConfigIo(format!("validate config before save: {e}")))?;

        let json = serde_json::to_string_pretty(self)
            .map_err(|e| RuntimeError::ConfigIo(format!("serialize config: {e}")))?;

        let parent = match path.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        };
        fs::create_dir_all(parent).map_err(|e| {
            RuntimeError::ConfigIo(format!("create_dir_all {}: {e}", parent.display()))
        })?;

        // Exclusively create a new sibling temp file BEFORE arming cleanup so an existing
        // colliding file owned by another writer can never be deleted on error.
        let (tmp_path, file) = create_unique_config_temp(parent, path, next_seq)?;
        let mut cleanup = ConfigTempCleanup::arm(tmp_path.clone());

        {
            let mut file = file;
            file.write_all(json.as_bytes()).map_err(|e| {
                RuntimeError::ConfigIo(format!("write temp {}: {e}", tmp_path.display()))
            })?;
            file.sync_all().map_err(|e| {
                RuntimeError::ConfigIo(format!("sync temp {}: {e}", tmp_path.display()))
            })?;
            // Explicitly drop/close file handle before rename (required on Windows).
        }

        rename_fn(&tmp_path, path).map_err(|e| {
            RuntimeError::ConfigIo(format!(
                "atomic replace {} -> {}: {e}",
                tmp_path.display(),
                path.display()
            ))
        })?;
        cleanup.disarm();
        Ok(())
    }
}

static CONFIG_TEMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);
const MAX_CONFIG_TEMP_CREATE_ATTEMPTS: usize = 64;
const CONFIG_RENAME_MAX_ATTEMPTS: usize = 5;
const CONFIG_RENAME_RETRY_BACKOFF: Duration = Duration::from_millis(15);

struct ConfigTempCleanup {
    path: Option<PathBuf>,
}

impl ConfigTempCleanup {
    fn arm(path: PathBuf) -> Self {
        Self { path: Some(path) }
    }

    fn disarm(&mut self) {
        self.path = None;
    }
}

impl Drop for ConfigTempCleanup {
    fn drop(&mut self) {
        if let Some(ref p) = self.path {
            let _ = fs::remove_file(p);
        }
    }
}

fn create_unique_config_temp<F>(
    parent: &Path,
    target: &Path,
    mut next_seq: F,
) -> Result<(PathBuf, File), RuntimeError>
where
    F: FnMut() -> u64,
{
    let stem = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(DEFAULT_CONFIG_FILENAME);
    let pid = std::process::id();
    for _ in 0..MAX_CONFIG_TEMP_CREATE_ATTEMPTS {
        let seq = next_seq();
        let candidate = parent.join(format!(".{stem}.{pid}.{seq}.tmp"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => return Ok((candidate, file)),
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(err) => {
                return Err(RuntimeError::ConfigIo(format!(
                    "create temp {}: {err}",
                    candidate.display()
                )));
            }
        }
    }
    Err(RuntimeError::ConfigIo(format!(
        "failed to create unique sibling temp file beside {} after {MAX_CONFIG_TEMP_CREATE_ATTEMPTS} attempts",
        target.display()
    )))
}

pub(crate) fn rename_with_transient_retry(
    src: &Path,
    dst: &Path,
    max_attempts: usize,
    backoff: Duration,
) -> io::Result<()> {
    let attempts = max_attempts.max(1);
    let mut last_err = None;
    for attempt in 0..attempts {
        match fs::rename(src, dst) {
            Ok(()) => return Ok(()),
            Err(err) => {
                let retryable = cfg!(windows) && err.kind() == io::ErrorKind::PermissionDenied;
                last_err = Some(err);
                if retryable && attempt + 1 < attempts {
                    thread::sleep(backoff);
                    continue;
                }
                break;
            }
        }
    }
    Err(last_err.unwrap_or_else(|| io::Error::other("rename failed")))
}

/// Provenance of the resolved ONNX Runtime dynamic library path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OrtDylibSource {
    Custom,
    Bundled,
    #[default]
    SystemDefault,
}

/// Optional CLI overrides for asset locations.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AssetPathOverrides {
    pub templates_dir: Option<PathBuf>,
    pub models_dir: Option<PathBuf>,
    pub ort_dylib: Option<PathBuf>,
}

/// Resolved runtime asset paths (`CLI > env > default`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AssetPaths {
    pub templates_dir: PathBuf,
    pub models_dir: PathBuf,
    pub ort_dylib: Option<PathBuf>,
    /// Source of `ort_dylib` (`custom` | `bundled` | `system_default`).
    #[serde(default)]
    pub ort_dylib_source: OrtDylibSource,
    /// Optional path to `fishing_calibration.json` (beside `petit-kit.json` in live runs;
    /// `None` in offline replays and default test contexts so no disk writes occur).
    #[serde(default)]
    pub calibration_path: Option<PathBuf>,
    /// Optional path to `fishing_ledger.json` (beside `petit-kit.json` in live runs;
    /// `None` in offline replays and default test contexts so no disk writes occur).
    #[serde(default)]
    pub ledger_path: Option<PathBuf>,
}

/// Returns `true` when `dir` matches the strong repository root fingerprint:
/// `dir/assets/models` is a directory AND `dir/engine/Cargo.toml` is a file.
pub fn is_repo_root_fingerprint(dir: &Path) -> bool {
    dir.join("assets").join("models").is_dir() && dir.join("engine").join("Cargo.toml").is_file()
}

/// Probe up to `MAX_REPO_ROOT_DISCOVERY_DEPTH` (5) ancestor directories of `start` and return the
/// first ancestor satisfying [`is_repo_root_fingerprint`].
pub fn find_repo_root_ancestor(start: &Path) -> Option<PathBuf> {
    start
        .ancestors()
        .skip(1)
        .take(MAX_REPO_ROOT_DISCOVERY_DEPTH)
        .find(|anc| is_repo_root_fingerprint(anc))
        .map(Path::to_path_buf)
}

/// Unified asset base directory discovery shared across CLI, probe, and desktop bridge:
/// 1. `exe_dir` if `exe_dir/assets` is a directory (standalone packaged distribution);
/// 2. `cwd` if `cwd/assets` is a directory;
/// 3. Up to 5 ancestor levels from `cwd`, then from `exe_dir`, matching the strong repository root
///    fingerprint (`anc/assets/models` is a dir AND `anc/engine/Cargo.toml` is a file);
/// 4. Fallback to `cwd`.
pub fn discover_assets_base_dir(exe_dir: Option<&Path>, cwd: &Path) -> PathBuf {
    if let Some(dir) = exe_dir {
        if dir.join("assets").is_dir() {
            return dir.to_path_buf();
        }
    }
    if cwd.join("assets").is_dir() {
        return cwd.to_path_buf();
    }
    if let Some(repo_root) = find_repo_root_ancestor(cwd) {
        return repo_root;
    }
    if let Some(dir) = exe_dir {
        if let Some(repo_root) = find_repo_root_ancestor(dir) {
            return repo_root;
        }
    }
    cwd.to_path_buf()
}

impl Default for AssetPaths {
    fn default() -> Self {
        Self::resolve(&AssetPathOverrides::default(), Path::new("."))
    }
}

impl AssetPaths {
    /// Attach an explicit calibration JSON file path (`None` keeps calibration in memory only).
    pub fn with_calibration_path(mut self, path: Option<PathBuf>) -> Self {
        self.calibration_path = path;
        self
    }

    /// Attach an explicit fishing ledger JSON file path (`None` keeps ledger in memory only).
    pub fn with_ledger_path(mut self, path: Option<PathBuf>) -> Self {
        self.ledger_path = path;
        self
    }

    /// Derive the default `fishing_calibration.json` and `fishing_ledger.json` paths beside
    /// `config_path` (`petit-kit.json`), refusing when `config_path` itself resolves to either
    /// sidecar file (including Windows case-insensitive filename collisions and symlinks) so
    /// persistence can never overwrite the user's configuration file.
    pub fn try_with_config_path(mut self, config_path: &Path) -> Result<Self, RuntimeError> {
        let cal_path = crate::tasks::fishing::calibration_path_beside(config_path);
        if paths_conflict_for_calibration(config_path, &cal_path) {
            return Err(RuntimeError::PreflightFailed(format!(
                "config path '{}' conflicts with fishing calibration path '{}'; rename the config file so calibration persistence cannot overwrite it",
                config_path.display(),
                cal_path.display()
            )));
        }
        let ledger_path = crate::tasks::fishing::ledger_path_beside(config_path);
        if paths_conflict_for_ledger(config_path, &ledger_path) {
            return Err(RuntimeError::PreflightFailed(format!(
                "config path '{}' conflicts with fishing ledger path '{}'; rename the config file so ledger persistence cannot overwrite it",
                config_path.display(),
                ledger_path.display()
            )));
        }
        self.calibration_path = Some(cal_path);
        self.ledger_path = Some(ledger_path);
        Ok(self)
    }

    /// Derive the default `fishing_calibration.json` and `fishing_ledger.json` paths beside
    /// `config_path` (`petit-kit.json`), explicitly clearing both to `None` if either conflicts.
    pub fn with_config_path(mut self, config_path: &Path) -> Self {
        match self.clone().try_with_config_path(config_path) {
            Ok(updated) => updated,
            Err(_) => {
                self.calibration_path = None;
                self.ledger_path = None;
                self
            }
        }
    }

    /// Resolve a configured `diagnostics_dir` against `base_dir`, rejecting empty/whitespace
    /// values as well as Windows drive-relative (`C:foo`, `D:sub\dir`) and drive-less
    /// single-leading-backslash (`\foo`) paths so they are never silently joined onto `base_dir`.
    pub fn resolve_diagnostics_dir(
        base_dir: &Path,
        raw_diag: &Path,
    ) -> Result<PathBuf, RuntimeError> {
        Self::resolve_output_dir("diagnostics_dir", base_dir, raw_diag)
    }

    /// Resolve a configured `logs_dir` against `base_dir` using the exact same syntax and
    /// drive/root-relative safety checks as `resolve_diagnostics_dir`.
    pub fn resolve_logs_dir(base_dir: &Path, raw_logs: &Path) -> Result<PathBuf, RuntimeError> {
        Self::resolve_output_dir("logs_dir", base_dir, raw_logs)
    }

    /// Resolve a configured output directory (`diagnostics_dir` / `logs_dir`) against `base_dir`.
    pub fn resolve_output_dir(
        field_name: &str,
        base_dir: &Path,
        raw_dir: &Path,
    ) -> Result<PathBuf, RuntimeError> {
        validate_output_dir_syntax(field_name, raw_dir).map_err(RuntimeError::PreflightFailed)?;
        if raw_dir.is_absolute() {
            Ok(raw_dir.to_path_buf())
        } else {
            Ok(base_dir.join(raw_dir))
        }
    }

    /// Resolve asset locations using `CLI > env > default` precedence relative to `base_dir`.
    ///
    /// Environment variables consulted:
    /// - `PETIT_TEMPLATES_DIR`
    /// - `PETIT_MODELS_DIR`
    /// - `PETIT_ORT_DYLIB` (falls back to `ORT_DYLIB_PATH`)
    pub fn resolve(overrides: &AssetPathOverrides, base_dir: &Path) -> Self {
        Self::resolve_with_env(overrides, base_dir, |k| std::env::var(k).ok())
    }

    /// Deterministic resolver accepting a custom environment lookup closure for unit tests.
    pub fn resolve_with_env(
        overrides: &AssetPathOverrides,
        base_dir: &Path,
        env_lookup: impl Fn(&str) -> Option<String>,
    ) -> Self {
        Self::resolve_with_env_for_platform(
            overrides,
            base_dir,
            env_lookup,
            cfg!(all(
                target_os = "windows",
                target_arch = "x86_64",
                not(feature = "ort-download")
            )),
        )
    }

    /// Platform-parameterized deterministic resolver:
    /// 1. Non-empty `CLI --ort-dylib` / `PETIT_ORT_DYLIB` / `ORT_DYLIB_PATH` -> `Custom` + `Some(path)`.
    /// 2. Else if `bundle_win_x64_default` -> unconditionally `Bundled` + `Some(base_dir/assets/runtime/win-x64/onnxruntime.dll)`
    ///    (never silently falls back to `SystemDefault` when the bundled file is absent or empty).
    /// 3. Else -> `SystemDefault` + `None`.
    pub fn resolve_with_env_for_platform(
        overrides: &AssetPathOverrides,
        base_dir: &Path,
        env_lookup: impl Fn(&str) -> Option<String>,
        bundle_win_x64_default: bool,
    ) -> Self {
        let non_empty_env = |key: &str| -> Option<PathBuf> {
            env_lookup(key)
                .map(|v| v.trim().to_string())
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
        };

        let non_empty_override = |opt: &Option<PathBuf>| -> Option<PathBuf> {
            opt.as_ref().and_then(|p| {
                if p.to_string_lossy().trim().is_empty() {
                    None
                } else {
                    Some(p.clone())
                }
            })
        };

        let templates_dir = non_empty_override(&overrides.templates_dir)
            .or_else(|| non_empty_env("PETIT_TEMPLATES_DIR"))
            .unwrap_or_else(|| base_dir.join("assets").join("templates"));

        let models_dir = non_empty_override(&overrides.models_dir)
            .or_else(|| non_empty_env("PETIT_MODELS_DIR"))
            .unwrap_or_else(|| base_dir.join("assets").join("models"));

        let custom_ort = non_empty_override(&overrides.ort_dylib)
            .or_else(|| non_empty_env("PETIT_ORT_DYLIB"))
            .or_else(|| non_empty_env("ORT_DYLIB_PATH"));

        let (ort_dylib, ort_dylib_source) = if let Some(path) = custom_ort {
            (Some(path), OrtDylibSource::Custom)
        } else if bundle_win_x64_default {
            (
                Some(base_dir.join(BUNDLED_WIN_X64_ORT_REL_PATH)),
                OrtDylibSource::Bundled,
            )
        } else {
            (None, OrtDylibSource::SystemDefault)
        };

        Self {
            templates_dir,
            models_dir,
            ort_dylib,
            ort_dylib_source,
            calibration_path: None,
            ledger_path: None,
        }
    }
}

fn normalize_path_components(path: &Path) -> Vec<String> {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else if let Ok(cwd) = std::env::current_dir() {
        cwd.join(path)
    } else {
        path.to_path_buf()
    };
    let mut parts: Vec<String> = Vec::new();
    for comp in abs.components() {
        match comp {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                if let Some(last) = parts.last() {
                    if last != "/" && !last.ends_with(':') {
                        parts.pop();
                    }
                }
            }
            std::path::Component::RootDir => parts.push("/".to_string()),
            std::path::Component::Prefix(p) => {
                parts.push(p.as_os_str().to_string_lossy().to_ascii_lowercase());
            }
            std::path::Component::Normal(s) => {
                parts.push(s.to_string_lossy().to_ascii_lowercase());
            }
        }
    }
    parts
}

/// Returns `true` for Windows drive-relative paths (`C:`, `C:foo`, `D:sub\dir`) and drive-less
/// root-relative paths:
/// - single leading backslash (`\`, `\foo`, `\sub\dir`) on ALL platforms (while permitting UNC /
///   verbatim prefixes `\\server\share`, `\\?\...`, `\\.\...`);
/// - when `target_windows == true`, also single leading forward slash (`/`, `/logs`, `/sub/dir`)
///   which on Windows is drive-less root-relative (`has_root() && !is_absolute()`), while still
///   permitting Windows UNC forward-slash (`//server/share`) and drive-absolute (`C:/...`, `C:\...`)
///   paths, and permitting Unix absolute paths (`/tmp/...`) when `target_windows == false`.
pub fn is_windows_drive_or_root_relative_for_platform(raw: &str, target_windows: bool) -> bool {
    let s = raw.trim();
    let bytes = s.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return bytes.len() == 2 || (bytes[2] != b'\\' && bytes[2] != b'/');
    }
    if s.starts_with('\\') && !s.starts_with("\\\\") {
        return true;
    }
    if target_windows && s.starts_with('/') && !s.starts_with("//") {
        return true;
    }
    false
}

/// Platform-aware wrapper over [`is_windows_drive_or_root_relative_for_platform`] using
/// `cfg!(windows)` for the active host OS.
pub fn is_windows_drive_or_root_relative(raw: &str) -> bool {
    is_windows_drive_or_root_relative_for_platform(raw, cfg!(windows))
}

/// Validate that `log_max_files` lies within `[MIN_LOG_MAX_FILES, MAX_LOG_MAX_FILES]` (`1..=90`).
pub fn validate_log_max_files(value: usize) -> Result<(), String> {
    if !(MIN_LOG_MAX_FILES..=MAX_LOG_MAX_FILES).contains(&value) {
        return Err(format!(
            "log_max_files must be between {MIN_LOG_MAX_FILES} and {MAX_LOG_MAX_FILES} (got {value})"
        ));
    }
    Ok(())
}

fn deserialize_log_max_files<'de, D>(deserializer: D) -> Result<usize, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = usize::deserialize(deserializer)?;
    validate_log_max_files(value).map_err(serde::de::Error::custom)?;
    Ok(value)
}

/// Validate that an output directory (`diagnostics_dir` / `logs_dir`) is non-empty/non-whitespace
/// and is neither a Windows drive-relative path (`C:foo`, `D:sub\dir`) nor a drive-less
/// root-relative path (`\foo`, and on Windows also `/foo` / `has_root() && !is_absolute()`).
pub fn validate_output_dir_syntax(field_name: &str, raw_dir: &Path) -> Result<(), String> {
    let raw_str = raw_dir.to_string_lossy();
    let trimmed = raw_str.trim();
    if trimmed.is_empty() {
        return Err(format!("{field_name} must not be empty or whitespace-only"));
    }
    if is_windows_drive_or_root_relative(trimmed) {
        return Err(format!(
            "{field_name} refuses Windows drive-relative or root-relative path '{trimmed}'"
        ));
    }
    #[cfg(windows)]
    if raw_dir.has_root() && !raw_dir.is_absolute() {
        return Err(format!(
            "{field_name} refuses Windows drive-less root-relative path '{trimmed}'"
        ));
    }
    Ok(())
}

/// Validate `diagnostics_dir` syntax (wrapper over [`validate_output_dir_syntax`]).
pub fn validate_diagnostics_dir_syntax(raw_diag: &Path) -> Result<(), String> {
    validate_output_dir_syntax("diagnostics_dir", raw_diag)
}

/// Validate `logs_dir` syntax (wrapper over [`validate_output_dir_syntax`]).
pub fn validate_logs_dir_syntax(raw_logs: &Path) -> Result<(), String> {
    validate_output_dir_syntax("logs_dir", raw_logs)
}

/// Returns `true` if `config_path` and `calibration_path` could refer to the same file on either
/// case-sensitive Unix or case-insensitive Windows filesystems (including symlinks).
pub fn paths_conflict_for_calibration(config_path: &Path, calibration_path: &Path) -> bool {
    paths_conflict_for_sidecar(config_path, calibration_path)
}

/// Returns `true` if `config_path` and `ledger_path` could refer to the same file on either
/// case-sensitive Unix or case-insensitive Windows filesystems (including symlinks).
pub fn paths_conflict_for_ledger(config_path: &Path, ledger_path: &Path) -> bool {
    paths_conflict_for_sidecar(config_path, ledger_path)
}

fn paths_conflict_for_sidecar(config_path: &Path, sidecar_path: &Path) -> bool {
    if let (Ok(c1), Ok(c2)) = (fs::canonicalize(config_path), fs::canonicalize(sidecar_path)) {
        if c1 == c2 || normalize_path_components(&c1) == normalize_path_components(&c2) {
            return true;
        }
    }
    normalize_path_components(config_path) == normalize_path_components(sidecar_path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn unique_temp_dir(prefix: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "petit_cfg_{prefix}_{}_{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn app_config_save_atomically_overwrites_existing_file_without_leftover_temps() {
        let dir = unique_temp_dir("atomic_overwrite");
        let cfg_path = dir.join("petit-kit.json");

        let mut initial = AppConfig::default();
        initial.estop_vk = 0x79;
        initial.cooking.max_rounds = 3;
        initial.save(&cfg_path).expect("initial save");

        let mut updated = AppConfig::default();
        updated.estop_vk = 0x7A;
        updated.cooking.max_rounds = 12;
        updated.pond.max_catches = 42;
        updated.save(&cfg_path).expect("atomic overwrite");

        let reloaded = AppConfig::load_or_default(&cfg_path).expect("reload");
        assert_eq!(reloaded, updated);

        let entries: Vec<String> = fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(entries, vec!["petit-kit.json".to_string()]);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn app_config_save_failure_preserves_existing_file_and_cleans_up_temp() {
        let dir = unique_temp_dir("atomic_failure");
        let cfg_path = dir.join("petit-kit.json");

        let mut initial = AppConfig::default();
        initial.cooking.max_rounds = 5;
        initial.save(&cfg_path).expect("initial save");
        let original_bytes = fs::read(&cfg_path).unwrap();

        let mut updated = initial.clone();
        updated.cooking.max_rounds = 99;
        let err = updated
            .save_with_hooks(
                &cfg_path,
                || 1,
                |_src, _dst| Err(io::Error::new(io::ErrorKind::PermissionDenied, "simulated lock")),
            )
            .unwrap_err();
        assert!(matches!(err, RuntimeError::ConfigIo(_)));

        assert_eq!(
            fs::read(&cfg_path).unwrap(),
            original_bytes,
            "failed atomic save must leave previous config intact"
        );
        let entries: Vec<String> = fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            entries,
            vec!["petit-kit.json".to_string()],
            "failed atomic save must clean up its sibling temp file"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn app_config_save_skips_colliding_temp_without_deleting_foreign_file() {
        let dir = unique_temp_dir("temp_collision");
        let cfg_path = dir.join("petit-kit.json");
        let foreign_tmp = dir.join(format!(".petit-kit.json.{}.1.tmp", std::process::id()));
        fs::write(&foreign_tmp, b"foreign-writer").unwrap();

        let seq = AtomicUsize::new(0);
        let cfg = AppConfig::default();
        cfg.save_with_hooks(
            &cfg_path,
            || (seq.fetch_add(1, Ordering::Relaxed) + 1) as u64,
            |src, dst| fs::rename(src, dst),
        )
        .expect("should advance past colliding temp file");

        assert_eq!(
            fs::read(&foreign_tmp).unwrap(),
            b"foreign-writer",
            "colliding temp file owned by another writer must never be deleted"
        );
        assert_eq!(AppConfig::load_or_default(&cfg_path).unwrap(), cfg);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn app_config_rejects_unknown_top_level_fields() {
        let err = serde_json::from_str::<AppConfig>(r#"{"estop_vkk": 122}"#).unwrap_err();
        assert!(
            err.to_string().contains("unknown field"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn app_config_load_or_default_only_falls_back_on_not_found() {
        let dir = unique_temp_dir("load_or_default_errors");

        // 1. Missing file -> default config.
        let missing = dir.join("does_not_exist.json");
        assert_eq!(
            AppConfig::load_or_default(&missing).expect("missing file should return default"),
            AppConfig::default()
        );

        // 2. Directory occupying config path -> MUST return ConfigIo (never default).
        let dir_as_cfg = dir.join("dir_config.json");
        fs::create_dir(&dir_as_cfg).unwrap();
        let dir_err = AppConfig::load_or_default(&dir_as_cfg).unwrap_err();
        assert!(
            matches!(dir_err, RuntimeError::ConfigIo(_)),
            "directory at config path must return ConfigIo, got {dir_err:?}"
        );

        // 3. Unreadable parent directory or file on Unix -> MUST return ConfigIo (never folded
        //    into NotFound by `path.exists()`).
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;

            let locked_dir = dir.join("locked_parent");
            fs::create_dir(&locked_dir).unwrap();
            let locked_cfg = locked_dir.join("petit-kit.json");
            fs::write(&locked_cfg, "{}").unwrap();
            fs::set_permissions(&locked_dir, fs::Permissions::from_mode(0o000)).unwrap();

            // When running as a non-root user, reading inside a 000 directory fails with
            // PermissionDenied; confirm load_or_default surfaces ConfigIo rather than Default.
            let probe = fs::read_to_string(&locked_cfg);
            let res = AppConfig::load_or_default(&locked_cfg);

            // Restore permissions before assertions/cleanup so temp_dir removal always succeeds.
            fs::set_permissions(&locked_dir, fs::Permissions::from_mode(0o755)).unwrap();

            if probe.is_err() {
                assert!(
                    matches!(res, Err(RuntimeError::ConfigIo(_))),
                    "unreadable config path must return ConfigIo rather than default, got {res:?}"
                );
            }
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn windows_drive_or_root_relative_paths_detected_cross_platform() {
        // Drive-relative & single-backslash root-relative paths are rejected on ALL platforms.
        for rejected in [
            "C:",
            "C:foo",
            "c:foo/bar",
            "D:sub\\dir",
            "\\",
            "\\foo",
            "\\sub\\dir",
            "  E:rel ",
        ] {
            assert!(
                is_windows_drive_or_root_relative_for_platform(rejected, true),
                "Windows semantics must reject '{rejected}'"
            );
            assert!(
                is_windows_drive_or_root_relative_for_platform(rejected, false),
                "Unix semantics must reject '{rejected}'"
            );
            assert!(is_windows_drive_or_root_relative(rejected));
            let err = AssetPaths::resolve_diagnostics_dir(Path::new("/base"), Path::new(rejected))
                .unwrap_err();
            assert!(
                matches!(err, RuntimeError::PreflightFailed(_)),
                "expected PreflightFailed for '{rejected}', got {err:?}"
            );
        }

        // Single-leading forward slash (`/` / `/logs`) is drive-less root-relative on Windows,
        // while remaining a valid absolute path on Unix.
        for slash_root in ["/", "/logs", "/abs/diagnostics", "  /logs/sub "] {
            assert!(
                is_windows_drive_or_root_relative_for_platform(slash_root, true),
                "Windows semantics must reject forward-slash root-relative path '{slash_root}'"
            );
            assert!(
                !is_windows_drive_or_root_relative_for_platform(slash_root, false),
                "Unix semantics must allow Unix absolute path '{slash_root}'"
            );
            #[cfg(windows)]
            assert!(
                validate_diagnostics_dir_syntax(Path::new(slash_root)).is_err(),
                "native Windows validation must reject '{slash_root}'"
            );
            #[cfg(not(windows))]
            assert!(
                validate_diagnostics_dir_syntax(Path::new(slash_root)).is_ok(),
                "native Unix validation must allow '{slash_root}'"
            );
        }

        // Relative, Windows drive-absolute, UNC (both `\\` and `//`), and verbatim (`\\?\`) paths
        // are allowed under both Windows and Unix semantics.
        for allowed in [
            "diagnostics",
            "sub/diagnostics",
            "./diagnostics",
            "C:\\diagnostics",
            "C:/diagnostics",
            "\\\\server\\share\\diag",
            "//server/share/diag",
            "\\\\?\\C:\\diagnostics",
        ] {
            assert!(
                !is_windows_drive_or_root_relative_for_platform(allowed, true),
                "Windows semantics must allow '{allowed}'"
            );
            assert!(
                !is_windows_drive_or_root_relative_for_platform(allowed, false),
                "Unix semantics must allow '{allowed}'"
            );
            assert!(
                validate_diagnostics_dir_syntax(Path::new(allowed)).is_ok(),
                "expected '{allowed}' to pass diagnostics syntax validation"
            );
        }
    }

    #[test]
    fn resolve_with_env_for_platform_enforces_precedence_and_unconditional_win_x64_bundle() {
        let base = Path::new("/nonexistent/base_dir");

        // 1. Windows x64 default unconditionally resolves to Bundled path (even when file is absent).
        let win_default = AssetPaths::resolve_with_env_for_platform(
            &AssetPathOverrides::default(),
            base,
            |_| None,
            true,
        );
        assert_eq!(win_default.ort_dylib_source, OrtDylibSource::Bundled);
        assert_eq!(
            win_default.ort_dylib,
            Some(base.join(BUNDLED_WIN_X64_ORT_REL_PATH))
        );

        // 2. Non-Windows / ort-download default resolves to SystemDefault + None.
        let sys_default = AssetPaths::resolve_with_env_for_platform(
            &AssetPathOverrides::default(),
            base,
            |_| None,
            false,
        );
        assert_eq!(sys_default.ort_dylib_source, OrtDylibSource::SystemDefault);
        assert_eq!(sys_default.ort_dylib, None);

        // 3. CLI > PETIT_ORT_DYLIB > ORT_DYLIB_PATH -> Custom (takes precedence over Bundled).
        let from_ort_env = AssetPaths::resolve_with_env_for_platform(
            &AssetPathOverrides::default(),
            base,
            |k| match k {
                "ORT_DYLIB_PATH" => Some("/env/ort.dll".into()),
                _ => None,
            },
            true,
        );
        assert_eq!(from_ort_env.ort_dylib_source, OrtDylibSource::Custom);
        assert_eq!(from_ort_env.ort_dylib, Some(PathBuf::from("/env/ort.dll")));

        let from_petit_env = AssetPaths::resolve_with_env_for_platform(
            &AssetPathOverrides::default(),
            base,
            |k| match k {
                "PETIT_ORT_DYLIB" => Some("/env/petit_ort.dll".into()),
                "ORT_DYLIB_PATH" => Some("/env/ort.dll".into()),
                _ => None,
            },
            true,
        );
        assert_eq!(from_petit_env.ort_dylib_source, OrtDylibSource::Custom);
        assert_eq!(
            from_petit_env.ort_dylib,
            Some(PathBuf::from("/env/petit_ort.dll"))
        );

        let from_cli = AssetPaths::resolve_with_env_for_platform(
            &AssetPathOverrides {
                ort_dylib: Some(PathBuf::from("/cli/custom.dll")),
                ..Default::default()
            },
            base,
            |k| match k {
                "PETIT_ORT_DYLIB" => Some("/env/petit_ort.dll".into()),
                _ => None,
            },
            true,
        );
        assert_eq!(from_cli.ort_dylib_source, OrtDylibSource::Custom);
        assert_eq!(from_cli.ort_dylib, Some(PathBuf::from("/cli/custom.dll")));
    }

    #[test]
    fn discover_assets_base_dir_handles_packaged_cwd_bounded_repo_root_and_fallback() {
        let ws = unique_temp_dir("discover_assets");

        // 1. Packaged distribution: exe_dir/assets wins over cwd/assets.
        let pkg_exe = ws.join("pkg");
        let other_cwd = ws.join("other_cwd");
        fs::create_dir_all(pkg_exe.join("assets")).unwrap();
        fs::create_dir_all(other_cwd.join("assets")).unwrap();
        assert_eq!(
            discover_assets_base_dir(Some(&pkg_exe), &other_cwd),
            pkg_exe
        );

        // 2. cwd/assets wins when exe_dir has no assets/.
        let bare_exe = ws.join("bare_exe");
        fs::create_dir_all(&bare_exe).unwrap();
        assert_eq!(
            discover_assets_base_dir(Some(&bare_exe), &other_cwd),
            other_cwd
        );

        // 3. Repo root dual-fingerprint probe from cwd (`<repo>/app`) and exe_dir
        //    (`<repo>/app/.nsh/out/petit-kit`, depth 4 <= 5).
        let repo = ws.join("repo");
        fs::create_dir_all(repo.join("assets").join("models")).unwrap();
        fs::create_dir_all(repo.join("engine")).unwrap();
        fs::write(repo.join("engine").join("Cargo.toml"), "[package]\n").unwrap();
        let app_dir = repo.join("app");
        let nsh_out_exe = app_dir.join(".nsh").join("out").join("petit-kit");
        fs::create_dir_all(&nsh_out_exe).unwrap();
        assert_eq!(discover_assets_base_dir(None, &app_dir), repo);
        assert_eq!(discover_assets_base_dir(Some(&nsh_out_exe), &bare_exe), repo);

        // 4. Depth > 5 must NOT match repo root (falls back to cwd).
        let too_deep = app_dir.join("a").join("b").join("c").join("d").join("e");
        fs::create_dir_all(&too_deep).unwrap();
        assert_eq!(discover_assets_base_dir(None, &too_deep), too_deep);

        // 5. Partial fingerprint (missing engine/Cargo.toml) must NOT match (falls back to cwd).
        let fake_repo = ws.join("fake_repo");
        fs::create_dir_all(fake_repo.join("assets").join("models")).unwrap();
        let fake_sub = fake_repo.join("sub");
        fs::create_dir_all(&fake_sub).unwrap();
        assert_eq!(discover_assets_base_dir(None, &fake_sub), fake_sub);

        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn app_config_validates_log_max_files_and_logs_dir_fail_closed() {
        // Defaults & backward compatibility when new fields are omitted.
        let legacy: AppConfig = serde_json::from_str(r#"{"estop_vk": 121}"#).unwrap();
        assert_eq!(legacy.logs_dir, PathBuf::from(DEFAULT_LOGS_DIR));
        assert_eq!(legacy.log_max_files, DEFAULT_LOG_MAX_FILES);

        // Bounds check: 1 and 90 are valid; 0 and 91 must fail closed.
        let ok_min: AppConfig = serde_json::from_str(r#"{"log_max_files": 1}"#).unwrap();
        assert_eq!(ok_min.log_max_files, 1);
        let ok_max: AppConfig = serde_json::from_str(r#"{"log_max_files": 90}"#).unwrap();
        assert_eq!(ok_max.log_max_files, 90);

        for invalid in [0usize, 91, 999] {
            let err = serde_json::from_str::<AppConfig>(&format!(
                r#"{{"log_max_files": {invalid}}}"#
            ))
            .unwrap_err();
            assert!(
                err.to_string().contains("log_max_files"),
                "expected log_max_files range error for {invalid}, got: {err}"
            );
        }

        // logs_dir syntax validation mirrors diagnostics_dir.
        assert!(validate_logs_dir_syntax(Path::new("")).is_err());
        assert!(validate_logs_dir_syntax(Path::new("   ")).is_err());
        assert!(validate_logs_dir_syntax(Path::new("C:rel")).is_err());
        assert!(validate_logs_dir_syntax(Path::new("\\root_rel")).is_err());
        assert!(validate_logs_dir_syntax(Path::new("logs")).is_ok());
    }

    #[test]
    fn try_with_config_path_derives_and_guards_fishing_ledger_collision() {
        let dir = unique_temp_dir("ledger_conflict");

        let ok = AssetPaths::default()
            .try_with_config_path(&dir.join("petit-kit.json"))
            .expect("normal config path must succeed");
        assert_eq!(ok.calibration_path, Some(dir.join("fishing_calibration.json")));
        assert_eq!(ok.ledger_path, Some(dir.join("fishing_ledger.json")));

        let err_ledger = AssetPaths::default()
            .try_with_config_path(&dir.join("fishing_ledger.json"))
            .expect_err("fishing_ledger.json as config_path must fail closed");
        assert!(
            err_ledger.to_string().contains("fishing ledger"),
            "unexpected error: {err_ledger}"
        );

        let err_case = AssetPaths::default()
            .try_with_config_path(&dir.join("FISHING_LEDGER.JSON"))
            .expect_err("case-variant FISHING_LEDGER.JSON must fail closed");
        assert!(err_case.to_string().contains("fishing ledger"));

        let cleared = AssetPaths::default().with_config_path(&dir.join("fishing_ledger.json"));
        assert!(cleared.calibration_path.is_none());
        assert!(cleared.ledger_path.is_none());

        let _ = fs::remove_dir_all(&dir);
    }
}

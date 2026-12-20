//! Persistent `petit-kit.json` application configuration and CLI > env > default asset resolution.

use crate::runtime::RuntimeError;
use crate::tasks::coastal::CoastalFishingConfig;
use crate::tasks::cooking::CookingConfig;
use crate::tasks::pond::PondFishingConfig;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

/// Default emergency-stop hotkey (`VK_F10` = `0x79`).
pub const DEFAULT_ESTOP_VK: u32 = 0x79;
/// Default frame freeze threshold in milliseconds.
pub const DEFAULT_FREEZE_THRESHOLD_MS: u64 = 1500;
/// Default rolling diagnostic PNG retention cap per directory.
pub const DEFAULT_DIAGNOSTIC_MAX_FILES: usize = 50;
/// Default config file name.
pub const DEFAULT_CONFIG_FILENAME: &str = "petit-kit.json";

/// Persistent engine configuration stored in `petit-kit.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    /// Global emergency-stop virtual-key code (default `0x79` = `F10`).
    pub estop_vk: u32,
    /// Maximum frame gap before triggering freeze emergency stop (default `1500` ms).
    pub freeze_threshold_ms: u64,
    /// Maximum number of diagnostic PNG files retained per directory (default `50`).
    pub diagnostic_max_files: usize,
    /// Directory where UID-masked diagnostic screenshots are stored.
    pub diagnostics_dir: PathBuf,
    /// Default cooking task settings.
    pub cooking: CookingConfig,
    /// Default pond fishing task settings.
    pub pond: PondFishingConfig,
    /// Default coastal fishing task settings.
    pub coastal: CoastalFishingConfig,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            estop_vk: DEFAULT_ESTOP_VK,
            freeze_threshold_ms: DEFAULT_FREEZE_THRESHOLD_MS,
            diagnostic_max_files: DEFAULT_DIAGNOSTIC_MAX_FILES,
            diagnostics_dir: PathBuf::from("diagnostics"),
            cooking: CookingConfig::default(),
            pond: PondFishingConfig::default(),
            coastal: CoastalFishingConfig::default(),
        }
    }
}

impl AppConfig {
    /// Load `AppConfig` from `path`, returning `AppConfig::default()` if the file does not exist.
    pub fn load_or_default(path: &Path) -> Result<Self, RuntimeError> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let raw = fs::read_to_string(path).map_err(|e| {
            RuntimeError::ConfigIo(format!("read {}: {e}", path.display()))
        })?;
        serde_json::from_str(&raw).map_err(|e| {
            RuntimeError::ConfigIo(format!("parse {}: {e}", path.display()))
        })
    }

    /// Persist `AppConfig` as pretty-printed JSON to `path`.
    pub fn save(&self, path: &Path) -> Result<(), RuntimeError> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| {
                    RuntimeError::ConfigIo(format!("create_dir_all {}: {e}", parent.display()))
                })?;
            }
        }
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| RuntimeError::ConfigIo(format!("serialize config: {e}")))?;
        fs::write(path, json).map_err(|e| {
            RuntimeError::ConfigIo(format!("write {}: {e}", path.display()))
        })
    }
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
    /// Optional path to `fishing_calibration.json` (beside `petit-kit.json` in live runs;
    /// `None` in offline replays and default test contexts so no disk writes occur).
    #[serde(default)]
    pub calibration_path: Option<PathBuf>,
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

    /// Derive the default `fishing_calibration.json` path beside `config_path` (`petit-kit.json`),
    /// refusing when `config_path` itself resolves to that same calibration file (including
    /// Windows case-insensitive filename collisions and symlinks) so calibration persistence can
    /// never overwrite the user's configuration file.
    pub fn try_with_config_path(mut self, config_path: &Path) -> Result<Self, RuntimeError> {
        let cal_path = crate::tasks::fishing::calibration_path_beside(config_path);
        if paths_conflict_for_calibration(config_path, &cal_path) {
            return Err(RuntimeError::PreflightFailed(format!(
                "config path '{}' conflicts with fishing calibration path '{}'; rename the config file so calibration persistence cannot overwrite it",
                config_path.display(),
                cal_path.display()
            )));
        }
        self.calibration_path = Some(cal_path);
        Ok(self)
    }

    /// Derive the default `fishing_calibration.json` path beside `config_path` (`petit-kit.json`),
    /// explicitly clearing `calibration_path` to `None` if the two paths conflict.
    pub fn with_config_path(mut self, config_path: &Path) -> Self {
        match self.clone().try_with_config_path(config_path) {
            Ok(updated) => updated,
            Err(_) => {
                self.calibration_path = None;
                self
            }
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
        let non_empty_env = |key: &str| -> Option<PathBuf> {
            env_lookup(key)
                .map(|v| v.trim().to_string())
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
        };

        let templates_dir = overrides
            .templates_dir
            .clone()
            .or_else(|| non_empty_env("PETIT_TEMPLATES_DIR"))
            .unwrap_or_else(|| base_dir.join("assets").join("templates"));

        let models_dir = overrides
            .models_dir
            .clone()
            .or_else(|| non_empty_env("PETIT_MODELS_DIR"))
            .unwrap_or_else(|| base_dir.join("assets").join("models"));

        let ort_dylib = overrides
            .ort_dylib
            .clone()
            .or_else(|| non_empty_env("PETIT_ORT_DYLIB"))
            .or_else(|| non_empty_env("ORT_DYLIB_PATH"));

        Self {
            templates_dir,
            models_dir,
            ort_dylib,
            calibration_path: None,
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

/// Returns `true` if `config_path` and `calibration_path` could refer to the same file on either
/// case-sensitive Unix or case-insensitive Windows filesystems (including symlinks).
pub fn paths_conflict_for_calibration(config_path: &Path, calibration_path: &Path) -> bool {
    if let (Ok(c1), Ok(c2)) = (fs::canonicalize(config_path), fs::canonicalize(calibration_path)) {
        if c1 == c2 || normalize_path_components(&c1) == normalize_path_components(&c2) {
            return true;
        }
    }
    normalize_path_components(config_path) == normalize_path_components(calibration_path)
}

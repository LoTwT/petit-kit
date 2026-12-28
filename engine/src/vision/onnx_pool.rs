//! `ort` ONNX model pools for pond (`inland_seg`, `fish_det`, `reticle_cls`) and coastal
//! (`coastal_seg`, `fish_det`, `reticle_cls`) fishing tasks.
//!
//! Enforces Invariant 4:
//! - Loaded & warmed up once on fishing task startup (never loaded for cooking);
//! - Explicit intra-op & inter-op thread caps so inference does not starve the game CPU;
//! - Loads weights via `commit_from_memory` so non-ASCII Windows paths work reliably.

pub use crate::vision::VisionError;
use ort::environment::Environment;
use ort::session::Session;
use ort::value::TensorRef;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};

#[cfg(all(windows, not(feature = "ort-download")))]
struct RetainedDllHandle(#[allow(dead_code)] isize);

#[cfg(all(windows, not(feature = "ort-download")))]
struct PreloadedDllGuard(Option<windows::Win32::Foundation::HMODULE>);

#[cfg(all(windows, not(feature = "ort-download")))]
impl PreloadedDllGuard {
    fn into_retained(mut self) -> Option<RetainedDllHandle> {
        self.0.take().map(|h| RetainedDllHandle(h.0 as isize))
    }
}

#[cfg(all(windows, not(feature = "ort-download")))]
impl Drop for PreloadedDllGuard {
    fn drop(&mut self) {
        if let Some(h) = self.0.take() {
            let _ = unsafe { windows::Win32::Foundation::FreeLibrary(h) };
        }
    }
}

#[derive(Clone)]
struct CachedOrtEnvValue {
    env: Environment,
    #[cfg(all(windows, not(feature = "ort-download")))]
    _dll_handle: Option<std::sync::Arc<RetainedDllHandle>>,
}

struct CachedOrtEnv<T> {
    value: T,
    dylib_path: Option<PathBuf>,
}

/// Process-level cache holding the single `ort::environment::Environment` permitted per process
/// by `ort = 2.0.0-rc.15` (`CURRENT_ENV` is a single-shot `OnceLock<Weak<EnvironmentInner>>`).
///
/// Kept alive only after the first successful fishing model initialization (never touched by
/// `cooking`), while individual task `Session` pools still drop cleanly at the end of every run.
/// On Windows, also retains any preloaded `onnxruntime.dll` `HMODULE` for the process lifetime so
/// the DLL stays resident and never unloads while ORT sessions run.
static PROCESS_ORT_ENV: Mutex<Option<CachedOrtEnv<CachedOrtEnvValue>>> = Mutex::new(None);

/// Pure filesystem pre-start validation verifying that an optional ONNX Runtime dynamic library
/// path exists as a non-empty regular file (`None` -> `Ok(())`, zero ORT initialization).
pub fn validate_ort_dylib_file(dylib_path: Option<&Path>) -> Result<(), VisionError> {
    let Some(path) = dylib_path else {
        return Ok(());
    };
    let meta = fs::metadata(path).map_err(|err| {
        if err.kind() == std::io::ErrorKind::NotFound {
            VisionError::ModelMissing(path.to_path_buf())
        } else {
            VisionError::Io {
                path: path.to_path_buf(),
                source: err,
            }
        }
    })?;
    if !meta.is_file() {
        return Err(VisionError::ModelMissing(path.to_path_buf()));
    }
    if meta.len() == 0 {
        return Err(VisionError::Ort {
            model: "ort_init",
            message: format!(
                "ONNX Runtime dynamic library file is empty (0 bytes): {}",
                path.display()
            ),
        });
    }
    Ok(())
}

/// Normalize a Windows DLL path string for `LoadLibraryExW(..., LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR)`:
/// - Strips `\\?\` on drive-letter verbatim paths (`\\?\C:\...` / `\\?\C:/...`) and rewrites
///   `\\?\UNC\...` (case-insensitive) to standard UNC `\\...`;
/// - Converts all forward slashes `/` to Windows backslashes `\`;
/// - Collapses redundant separators, `.` segments, and `..` segments cleanly while preserving
///   drive (`C:\`, `C:`), root (`\`), or UNC (`\\server\share\`) prefixes.
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
fn normalize_windows_load_library_path(raw: &str) -> String {
    let stripped_verbatim: String = if let Some(rest) = raw.strip_prefix(r"\\?\") {
        let rest_bytes = rest.as_bytes();
        if rest_bytes.len() >= 4
            && rest_bytes[..3].eq_ignore_ascii_case(b"UNC")
            && (rest_bytes[3] == b'\\' || rest_bytes[3] == b'/')
        {
            format!(r"\\{}", &rest[4..])
        } else if rest_bytes.len() >= 2
            && rest_bytes[0].is_ascii_alphabetic()
            && rest_bytes[1] == b':'
        {
            rest.to_string()
        } else {
            raw.to_string()
        }
    } else {
        raw.to_string()
    };

    let unified = stripped_verbatim.replace('/', "\\");

    let (prefix, is_rooted, rest) = if let Some(after_unc) = unified.strip_prefix(r"\\") {
        if let Some(after_q) = after_unc.strip_prefix(r"?\") {
            (r"\\?\".to_string(), true, after_q)
        } else if let Some(after_dot) = after_unc.strip_prefix(r".\") {
            (r"\\.\".to_string(), true, after_dot)
        } else {
            let mut iter = after_unc.split('\\').filter(|s| !s.is_empty());
            match (iter.next(), iter.next()) {
                (Some(server), Some(share)) => {
                    let unc_prefix = format!(r"\\{server}\{share}\");
                    let mut skipped = 0usize;
                    let mut idx = 0usize;
                    let bytes = after_unc.as_bytes();
                    while idx < bytes.len() && skipped < 2 {
                        while idx < bytes.len() && bytes[idx] == b'\\' {
                            idx += 1;
                        }
                        let seg_start = idx;
                        while idx < bytes.len() && bytes[idx] != b'\\' {
                            idx += 1;
                        }
                        if idx > seg_start {
                            skipped += 1;
                        }
                    }
                    (unc_prefix, true, &after_unc[idx..])
                }
                _ => (r"\\".to_string(), true, after_unc),
            }
        }
    } else {
        let bytes = unified.as_bytes();
        if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
            if bytes.len() >= 3 && bytes[2] == b'\\' {
                (format!("{}\\", &unified[..2]), true, &unified[3..])
            } else {
                (unified[..2].to_string(), false, &unified[2..])
            }
        } else if let Some(after_root) = unified.strip_prefix('\\') {
            ("\\".to_string(), true, after_root)
        } else {
            (String::new(), false, unified.as_str())
        }
    };

    let mut parts: Vec<&str> = Vec::new();
    for seg in rest.split('\\') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            if let Some(&last) = parts.last() {
                if last != ".." {
                    parts.pop();
                    continue;
                }
            }
            if !is_rooted {
                parts.push("..");
            }
        } else {
            parts.push(seg);
        }
    }

    if parts.is_empty() {
        prefix
    } else {
        format!("{prefix}{}", parts.join("\\"))
    }
}

fn resolve_ort_dylib_abs_path(path: &Path) -> Result<PathBuf, VisionError> {
    #[cfg(windows)]
    {
        let prepped: PathBuf = match path.to_str() {
            Some(s) => PathBuf::from(normalize_windows_load_library_path(s)),
            None => path.to_path_buf(),
        };
        let abs = std::path::absolute(&prepped).map_err(|source| VisionError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        match abs.to_str() {
            Some(s) => Ok(PathBuf::from(normalize_windows_load_library_path(s))),
            None => Ok(abs),
        }
    }
    #[cfg(not(windows))]
    {
        std::path::absolute(path).map_err(|source| VisionError::Io {
            path: path.to_path_buf(),
            source,
        })
    }
}

#[cfg_attr(not(all(windows, not(feature = "ort-download"))), allow(dead_code))]
fn format_win32_load_library_error(path: &Path, win32_code: u32, detail: &str) -> String {
    match win32_code {
        126 | 127 | 1114 => format!(
            "failed to preload {} via LoadLibraryExW (Win32 error {win32_code}: {detail}); please install or repair Microsoft Visual C++ Redistributable x64 (https://aka.ms/vc14/vc_redist.x64.exe) and verify onnxruntime_providers_shared.dll is beside onnxruntime.dll",
            path.display()
        ),
        193 => format!(
            "failed to preload {} via LoadLibraryExW (Win32 error 193: {detail}); the DLL file appears corrupted or has an architecture mismatch (Windows x64 required)",
            path.display()
        ),
        other => format!(
            "failed to preload {} via LoadLibraryExW (Win32 error {other}: {detail}); please verify the file or set PETIT_ORT_DYLIB to a valid Windows x64 onnxruntime.dll >= 1.19.x",
            path.display()
        ),
    }
}

#[cfg(all(windows, not(feature = "ort-download")))]
fn preload_ort_dll_windows(abs_path: &Path) -> Result<PreloadedDllGuard, VisionError> {
    use std::os::windows::ffi::OsStrExt;
    use windows::core::PCWSTR;
    use windows::Win32::Foundation::GetLastError;
    use windows::Win32::System::LibraryLoader::{
        LoadLibraryExW, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR,
    };

    let wide: Vec<u16> = abs_path
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let flags = LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS;
    match unsafe { LoadLibraryExW(PCWSTR(wide.as_ptr()), None, flags) } {
        Ok(hmodule) => Ok(PreloadedDllGuard(Some(hmodule))),
        Err(err) => {
            let hr = err.code().0 as u32;
            let win32_code = if (hr & 0xFFFF_0000) == 0x8007_0000 {
                hr & 0xFFFF
            } else {
                unsafe { GetLastError().0 }
            };
            Err(VisionError::Ort {
                model: "ort_init",
                message: format_win32_load_library_error(abs_path, win32_code, &err.to_string()),
            })
        }
    }
}

fn get_or_init_cached_env<T: Clone, F>(
    slot: &Mutex<Option<CachedOrtEnv<T>>>,
    dylib_path: Option<&Path>,
    init_fn: F,
) -> Result<T, VisionError>
where
    F: FnOnce(Option<&Path>) -> Result<T, VisionError>,
{
    let mut guard = slot
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(cached) = guard.as_ref() {
        if let Some(req_path) = dylib_path {
            if cached.dylib_path.as_deref() != Some(req_path) {
                tracing::debug!(
                    requested_dylib = %req_path.display(),
                    cached_dylib = ?cached.dylib_path,
                    "reusing already-initialized process-level ORT Environment"
                );
            }
        }
        return Ok(cached.value.clone());
    }

    validate_ort_dylib_file(dylib_path)?;

    let env = init_fn(dylib_path)?;
    *guard = Some(CachedOrtEnv {
        value: env.clone(),
        dylib_path: dylib_path.map(Path::to_path_buf),
    });
    Ok(env)
}

fn extract_ort_panic_message(payload: &Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "unknown panic payload".to_string()
    }
}

fn run_ort_init_guarded<T, F>(dylib_path: Option<&Path>, init_fn: F) -> Result<T, VisionError>
where
    F: FnOnce() -> Result<T, VisionError>,
{
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(init_fn)) {
        Ok(res) => res,
        Err(payload) => {
            let panic_msg = extract_ort_panic_message(&payload);
            let path_hint = match dylib_path {
                Some(path) => format!(" (dylib: {})", path.display()),
                None => String::new(),
            };
            Err(VisionError::Ort {
                model: "ort_init",
                message: format!(
                    "ONNX Runtime initialization panicked{path_hint}: {panic_msg}; please check or set PETIT_ORT_DYLIB to point to an onnxruntime dynamic library >= 1.19.x"
                ),
            })
        }
    }
}

/// Initialize (once per process) and return a cached ONNX Runtime `Environment`.
///
/// `ort 2.0.0-rc.15` only allows a single `EnvironmentBuilder::build()` per process. On the first
/// successful initialization the `Environment` is stored in a process-level cache and cloned on
/// subsequent fishing runs (while per-task `Session` pools are still dropped when each task ends).
/// Initialization failures never populate the cache, allowing retries after fixing `PETIT_ORT_DYLIB`.
///
/// If `dylib_path` is provided (when dynamically loading), loads that specific `.dll`/`.dylib`/`.so`;
/// otherwise `ort` reads `ORT_DYLIB_PATH` or looks beside the executable.
///
/// Guards `ort::init()` / `ort::init_from()` and `.build()` with `catch_unwind` so an incompatible
/// system `onnxruntime.dll` (e.g. Windows System32 1.10.0) returns a structured `VisionError::Ort`
/// instead of panicking the caller thread.
pub fn create_ort_environment(dylib_path: Option<&Path>) -> Result<Environment, VisionError> {
    let abs_path = match dylib_path {
        Some(path) => Some(resolve_ort_dylib_abs_path(path)?),
        None => None,
    };
    let cached = get_or_init_cached_env(&PROCESS_ORT_ENV, abs_path.as_deref(), |path_opt| {
        run_ort_init_guarded(path_opt, || {
            #[cfg(all(windows, not(feature = "ort-download")))]
            let preloaded_dll = match path_opt {
                Some(path) => Some(preload_ort_dll_windows(path)?),
                None => None,
            };

            let builder = if let Some(path) = path_opt {
                #[cfg(not(feature = "ort-download"))]
                {
                    ort::init_from(path).map_err(|e| VisionError::Ort {
                        model: "ort_init",
                        message: format!(
                            "failed to load {}: {e}; please check or set PETIT_ORT_DYLIB to an onnxruntime dynamic library >= 1.19.x",
                            path.display()
                        ),
                    })?
                }
                #[cfg(feature = "ort-download")]
                {
                    let _ = path;
                    ort::init()
                }
            } else {
                ort::init()
            };

            let env = builder
                .with_telemetry(false)
                .build()
                .map_err(|e| VisionError::Ort {
                    model: "ort_init",
                    message: format!("failed to build ORT environment: {e}"),
                })?;

            Ok(CachedOrtEnvValue {
                env,
                #[cfg(all(windows, not(feature = "ort-download")))]
                _dll_handle: preloaded_dll
                    .and_then(PreloadedDllGuard::into_retained)
                    .map(std::sync::Arc::new),
            })
        })
    })?;
    Ok(cached.env)
}

/// Static specification of one reusable ONNX weight file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelSpec {
    pub name: &'static str,
    pub rel_path: &'static str,
    pub input_h: usize,
    pub input_w: usize,
}

pub const INLAND_SEG_SPEC: ModelSpec = ModelSpec {
    name: "inland_seg",
    rel_path: "inland/inland_seg.onnx",
    input_h: 288,
    input_w: 480,
};

pub const COASTAL_SEG_SPEC: ModelSpec = ModelSpec {
    name: "coastal_seg",
    rel_path: "coastal/coastal_seg.onnx",
    input_h: 192,
    input_w: 320,
};

pub const FISH_DET_SPEC: ModelSpec = ModelSpec {
    name: "fish_det",
    rel_path: "fish/fish_det.onnx",
    input_h: 384,
    input_w: 640,
};

pub const RETICLE_CLS_SPEC: ModelSpec = ModelSpec {
    name: "reticle_cls",
    rel_path: "coastal/reticle_cls.onnx",
    input_h: 96,
    input_w: 96,
};

pub const ALL_POND_MODELS: [ModelSpec; 3] = [INLAND_SEG_SPEC, FISH_DET_SPEC, RETICLE_CLS_SPEC];
pub const ALL_COASTAL_MODELS: [ModelSpec; 3] = [COASTAL_SEG_SPEC, FISH_DET_SPEC, RETICLE_CLS_SPEC];

/// Pure filesystem pre-start validation verifying that every model file in `specs` exists as a
/// non-empty regular file under `model_dir` (fail-fast before input arming, zero ORT init).
fn validate_model_files(model_dir: &Path, specs: &[ModelSpec]) -> Result<(), VisionError> {
    for spec in specs {
        let full_path = model_dir.join(spec.rel_path);
        let meta = fs::metadata(&full_path).map_err(|err| {
            if err.kind() == std::io::ErrorKind::NotFound {
                VisionError::ModelMissing(full_path.clone())
            } else {
                VisionError::Io {
                    path: full_path.clone(),
                    source: err,
                }
            }
        })?;
        if !meta.is_file() {
            return Err(VisionError::ModelMissing(full_path));
        }
        if meta.len() == 0 {
            return Err(VisionError::Ort {
                model: spec.name,
                message: format!("model file is empty: {}", full_path.display()),
            });
        }
    }
    Ok(())
}

/// Pure filesystem pre-start check for all 3 pond fishing ONNX model files.
pub fn validate_pond_model_files(model_dir: &Path) -> Result<(), VisionError> {
    validate_model_files(model_dir, &ALL_POND_MODELS)
}

/// Pure filesystem pre-start check for all 3 coastal fishing ONNX model files.
pub fn validate_coastal_model_files(model_dir: &Path) -> Result<(), VisionError> {
    validate_model_files(model_dir, &ALL_COASTAL_MODELS)
}

/// Extracted primary `f32` output tensor from one `LoadedModel` forward pass.
#[derive(Debug, Clone, PartialEq)]
pub struct TensorOutput {
    pub shape: Vec<i64>,
    pub data: Vec<f32>,
    pub elapsed: Duration,
}

impl TensorOutput {
    /// Validate and construct a `TensorOutput` from extracted ONNX shape and `f32` data.
    ///
    /// Rejects empty shapes, negative or zero dimensions (empty tensors), element-count overflow,
    /// and any mismatch between the shape product and `data.len()`.
    pub fn from_raw(
        model: &'static str,
        shape: Vec<i64>,
        data: Vec<f32>,
        elapsed: Duration,
    ) -> Result<Self, VisionError> {
        if shape.is_empty() {
            return Err(VisionError::Ort {
                model,
                message: "output tensor shape must not be empty".into(),
            });
        }
        let mut expected_len: usize = 1;
        for &dim in &shape {
            if dim <= 0 {
                return Err(VisionError::Ort {
                    model,
                    message: format!(
                        "output tensor shape {shape:?} contains non-positive dimension {dim}"
                    ),
                });
            }
            let dim_u = usize::try_from(dim).map_err(|_| VisionError::Ort {
                model,
                message: format!(
                    "output tensor dimension {dim} in shape {shape:?} exceeds usize range"
                ),
            })?;
            expected_len = expected_len.checked_mul(dim_u).ok_or_else(|| VisionError::Ort {
                model,
                message: format!(
                    "output tensor shape {shape:?} element count overflows usize"
                ),
            })?;
        }
        if data.len() != expected_len {
            return Err(VisionError::Ort {
                model,
                message: format!(
                    "output tensor data length {} does not match shape {shape:?} ({expected_len} elements)",
                    data.len()
                ),
            });
        }
        Ok(Self {
            shape,
            data,
            elapsed,
        })
    }
}

/// Validate that a flat NCHW `f32` input buffer matches `1 × 3 × spec.input_h × spec.input_w`.
pub fn validate_nchw_input_len(spec: ModelSpec, data_len: usize) -> Result<[usize; 4], VisionError> {
    let expected = 3usize
        .checked_mul(spec.input_h)
        .and_then(|v| v.checked_mul(spec.input_w))
        .ok_or_else(|| VisionError::Ort {
            model: spec.name,
            message: format!(
                "input dimensions 3x{}x{} overflow usize",
                spec.input_h, spec.input_w
            ),
        })?;
    if data_len != expected {
        return Err(VisionError::Ort {
            model: spec.name,
            message: format!(
                "input tensor length {data_len} does not match expected 1x3x{}x{} ({expected})",
                spec.input_h, spec.input_w
            ),
        });
    }
    Ok([1usize, 3, spec.input_h, spec.input_w])
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct OrtPoolConfig {
    pub intra_threads: usize,
    pub inter_threads: usize,
    pub use_directml: bool,
}

impl Default for OrtPoolConfig {
    fn default() -> Self {
        Self {
            intra_threads: 4,
            inter_threads: 1,
            use_directml: false,
        }
    }
}

/// Summary statistics for a single model or combined patrol pass benchmark.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkStats {
    pub label: String,
    pub ep: String,
    pub intra_threads: usize,
    pub inter_threads: usize,
    pub load_ms: f64,
    pub warmup_ms: f64,
    pub iters: usize,
    pub min_ms: f64,
    pub mean_ms: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
    pub max_ms: f64,
    pub output_shapes: Vec<Vec<i64>>,
}

/// One loaded and warmed-up ONNX model session.
pub struct LoadedModel {
    pub spec: ModelSpec,
    pub session: Session,
    pub load_time: Duration,
    pub warmup_time: Duration,
    pub output_shapes: Vec<Vec<i64>>,
}

impl LoadedModel {
    pub fn load_and_warmup(
        env: &Environment,
        model_dir: &Path,
        spec: ModelSpec,
        cfg: OrtPoolConfig,
        warmup_runs: usize,
    ) -> Result<Self, VisionError> {
        let full_path = model_dir.join(spec.rel_path);
        if !full_path.is_file() {
            return Err(VisionError::ModelMissing(full_path));
        }
        let bytes = fs::read(&full_path).map_err(|source| VisionError::Io {
            path: full_path.clone(),
            source,
        })?;
        if bytes.is_empty() {
            return Err(VisionError::Ort {
                model: spec.name,
                message: format!("model file is empty: {}", full_path.display()),
            });
        }

        let t_load = Instant::now();
        let mut builder = Session::builder(env)
            .map_err(|e| VisionError::Ort {
                model: spec.name,
                message: e.to_string(),
            })?
            .with_intra_threads(cfg.intra_threads.max(1))
            .map_err(|e| VisionError::Ort {
                model: spec.name,
                message: e.to_string(),
            })?
            .with_inter_threads(cfg.inter_threads.max(1))
            .map_err(|e| VisionError::Ort {
                model: spec.name,
                message: e.to_string(),
            })?;

        if cfg.use_directml {
            #[cfg(feature = "directml")]
            {
                let dml = ort::ep::DirectML::default().build();
                builder = builder
                    .with_execution_providers([dml])
                    .map_err(|e| VisionError::Ort {
                        model: spec.name,
                        message: format!("register DirectML EP: {e}"),
                    })?;
            }
            #[cfg(not(feature = "directml"))]
            {
                return Err(VisionError::DirectMlNotCompiled);
            }
        }

        let mut session = builder
            .commit_from_memory(&bytes)
            .map_err(|e| VisionError::Ort {
                model: spec.name,
                message: e.to_string(),
            })?;
        let load_time = t_load.elapsed();

        let dummy = vec![0.5f32; 3 * spec.input_h * spec.input_w];
        let shape = [1usize, 3, spec.input_h, spec.input_w];
        let mut output_shapes = Vec::new();
        let t_warm = Instant::now();
        for run_idx in 0..warmup_runs.max(1) {
            let input_ref = TensorRef::from_array_view((shape, dummy.as_slice())).map_err(|e| {
                VisionError::Ort {
                    model: spec.name,
                    message: e.to_string(),
                }
            })?;
            let outputs = session
                .run(ort::inputs![input_ref])
                .map_err(|e| VisionError::Ort {
                    model: spec.name,
                    message: e.to_string(),
                })?;
            if run_idx == 0 {
                for (_, val) in outputs.iter() {
                    if let Some(sh) = val.dtype().tensor_shape() {
                        output_shapes.push(sh.iter().copied().collect());
                    }
                }
            }
        }
        let warmup_time = t_warm.elapsed();

        Ok(Self {
            spec,
            session,
            load_time,
            warmup_time,
            output_shapes,
        })
    }

    /// Execute one forward pass on a pre-formatted NCHW `f32` slice (`1 × 3 × H × W`) and
    /// extract the primary output tensor's real shape and `f32` values.
    pub fn run_nchw_f32_output(&mut self, data: &[f32]) -> Result<TensorOutput, VisionError> {
        let shape = validate_nchw_input_len(self.spec, data.len())?;
        let input_ref =
            TensorRef::from_array_view((shape, data)).map_err(|e| VisionError::Ort {
                model: self.spec.name,
                message: e.to_string(),
            })?;
        let t0 = Instant::now();
        let outputs = self
            .session
            .run(ort::inputs![input_ref])
            .map_err(|e| VisionError::Ort {
                model: self.spec.name,
                message: e.to_string(),
            })?;
        let elapsed = t0.elapsed();

        let Some((_, primary_output)) = outputs.iter().next() else {
            return Err(VisionError::Ort {
                model: self.spec.name,
                message: "ONNX session returned 0 outputs".into(),
            });
        };
        let (out_shape, out_slice) = primary_output
            .try_extract_tensor::<f32>()
            .map_err(|e| VisionError::Ort {
                model: self.spec.name,
                message: format!("failed to extract primary f32 output tensor: {e}"),
            })?;

        TensorOutput::from_raw(
            self.spec.name,
            out_shape.iter().copied().collect(),
            out_slice.to_vec(),
            elapsed,
        )
    }

    /// Execute one forward pass on a pre-formatted NCHW `f32` slice (`1 × 3 × H × W`),
    /// returning pure session execution latency (used by `petit-probe onnx` benchmarks).
    pub fn run_nchw_f32(&mut self, data: &[f32]) -> Result<Duration, VisionError> {
        let shape = validate_nchw_input_len(self.spec, data.len())?;
        let input_ref =
            TensorRef::from_array_view((shape, data)).map_err(|e| VisionError::Ort {
                model: self.spec.name,
                message: e.to_string(),
            })?;
        let t0 = Instant::now();
        let _outputs = self
            .session
            .run(ort::inputs![input_ref])
            .map_err(|e| VisionError::Ort {
                model: self.spec.name,
                message: e.to_string(),
            })?;
        Ok(t0.elapsed())
    }
}

/// Pond fishing ONNX model pool owning all 3 pre-warmed sessions
/// (`inland_seg` 480×288, `fish_det` 640×384, `reticle_cls` 96×96).
pub struct PondModelPool {
    pub inland_seg: LoadedModel,
    pub fish_det: LoadedModel,
    pub reticle_cls: LoadedModel,
    pub config: OrtPoolConfig,
}

impl PondModelPool {
    pub fn load(
        env: &Environment,
        model_dir: &Path,
        config: OrtPoolConfig,
        warmup_runs: usize,
    ) -> Result<Self, VisionError> {
        let inland_seg =
            LoadedModel::load_and_warmup(env, model_dir, INLAND_SEG_SPEC, config, warmup_runs)?;
        let fish_det =
            LoadedModel::load_and_warmup(env, model_dir, FISH_DET_SPEC, config, warmup_runs)?;
        let reticle_cls =
            LoadedModel::load_and_warmup(env, model_dir, RETICLE_CLS_SPEC, config, warmup_runs)?;
        Ok(Self {
            inland_seg,
            fish_det,
            reticle_cls,
            config,
        })
    }
}

/// Coastal fishing ONNX model pool owning all 3 pre-warmed sessions
/// (`coastal_seg` 320×192, `fish_det` 640×384, `reticle_cls` 96×96).
pub struct CoastalModelPool {
    pub coastal_seg: LoadedModel,
    pub fish_det: LoadedModel,
    pub reticle_cls: LoadedModel,
    pub config: OrtPoolConfig,
}

impl CoastalModelPool {
    pub fn load(
        env: &Environment,
        model_dir: &Path,
        config: OrtPoolConfig,
        warmup_runs: usize,
    ) -> Result<Self, VisionError> {
        let coastal_seg =
            LoadedModel::load_and_warmup(env, model_dir, COASTAL_SEG_SPEC, config, warmup_runs)?;
        let fish_det =
            LoadedModel::load_and_warmup(env, model_dir, FISH_DET_SPEC, config, warmup_runs)?;
        let reticle_cls =
            LoadedModel::load_and_warmup(env, model_dir, RETICLE_CLS_SPEC, config, warmup_runs)?;
        Ok(Self {
            coastal_seg,
            fish_det,
            reticle_cls,
            config,
        })
    }
}

/// Discriminant tag for [`TaskModels`] (useful for logging and deterministic runtime checks).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TaskModelKind {
    None,
    Pond,
    Coastal,
}

impl TaskModelKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Pond => "pond",
            Self::Coastal => "coastal",
        }
    }
}

/// Unified task-scoped ONNX model pool passed into `TaskRunnerFn`.
pub enum TaskModels {
    None,
    Pond(Box<PondModelPool>),
    Coastal(Box<CoastalModelPool>),
}

impl TaskModels {
    pub const fn kind(&self) -> TaskModelKind {
        match self {
            Self::None => TaskModelKind::None,
            Self::Pond(_) => TaskModelKind::Pond,
            Self::Coastal(_) => TaskModelKind::Coastal,
        }
    }

    pub const fn is_none(&self) -> bool {
        matches!(self, Self::None)
    }

    pub const fn is_some(&self) -> bool {
        !self.is_none()
    }

    pub const fn kind_name(&self) -> &'static str {
        self.kind().as_str()
    }
}

impl fmt::Debug for TaskModels {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::None => f.write_str("TaskModels::None"),
            Self::Pond(pool) => f
                .debug_struct("TaskModels::Pond")
                .field("config", &pool.config)
                .finish(),
            Self::Coastal(pool) => f
                .debug_struct("TaskModels::Coastal")
                .field("config", &pool.config)
                .finish(),
        }
    }
}

/// Compute latency percentiles in milliseconds from raw sample durations.
pub fn summarize_latencies(
    label: String,
    cfg: OrtPoolConfig,
    load_time: Duration,
    warmup_time: Duration,
    samples: &[Duration],
    output_shapes: Vec<Vec<i64>>,
) -> BenchmarkStats {
    let mut ms: Vec<f64> = samples
        .iter()
        .map(|d| d.as_secs_f64() * 1000.0)
        .collect();
    ms.sort_by(|a, b| a.total_cmp(b));
    let n = ms.len();
    let pct = |p: f64| -> f64 {
        if n == 0 {
            return 0.0;
        }
        let idx = ((n as f64 - 1.0) * p).round() as usize;
        ms[idx.min(n - 1)]
    };
    let mean_ms = if n == 0 {
        0.0
    } else {
        ms.iter().sum::<f64>() / n as f64
    };
    BenchmarkStats {
        label,
        ep: if cfg.use_directml {
            "DirectML".into()
        } else {
            "CPU".into()
        },
        intra_threads: cfg.intra_threads,
        inter_threads: cfg.inter_threads,
        load_ms: load_time.as_secs_f64() * 1000.0,
        warmup_ms: warmup_time.as_secs_f64() * 1000.0,
        iters: n,
        min_ms: ms.first().copied().unwrap_or(0.0),
        mean_ms,
        p50_ms: pct(0.50),
        p95_ms: pct(0.95),
        p99_ms: pct(0.99),
        max_ms: ms.last().copied().unwrap_or(0.0),
        output_shapes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn latency_summary_computes_percentiles() {
        let samples: Vec<Duration> = (1..=100).map(Duration::from_millis).collect();
        let stats = summarize_latencies(
            "test".into(),
            OrtPoolConfig::default(),
            Duration::from_millis(10),
            Duration::from_millis(20),
            &samples,
            vec![],
        );
        assert_eq!(stats.iters, 100);
        assert!((stats.min_ms - 1.0).abs() < 1e-6);
        assert!((stats.max_ms - 100.0).abs() < 1e-6);
        assert!((stats.p50_ms - 50.0).abs() <= 1.0);
        assert!((stats.p95_ms - 95.0).abs() <= 1.0);
    }

    #[test]
    fn coastal_seg_spec_uses_320x192_distinct_from_inland_seg() {
        assert_eq!(COASTAL_SEG_SPEC.name, "coastal_seg");
        assert_eq!(COASTAL_SEG_SPEC.rel_path, "coastal/coastal_seg.onnx");
        assert_eq!(COASTAL_SEG_SPEC.input_w, 320);
        assert_eq!(COASTAL_SEG_SPEC.input_h, 192);
        assert_eq!(INLAND_SEG_SPEC.input_w, 480);
        assert_eq!(INLAND_SEG_SPEC.input_h, 288);
    }

    #[test]
    fn validate_nchw_input_len_enforces_exact_tensor_size() {
        assert_eq!(
            validate_nchw_input_len(COASTAL_SEG_SPEC, 3 * 192 * 320).unwrap(),
            [1, 3, 192, 320]
        );
        assert_eq!(
            validate_nchw_input_len(INLAND_SEG_SPEC, 3 * 288 * 480).unwrap(),
            [1, 3, 288, 480]
        );
        assert!(matches!(
            validate_nchw_input_len(COASTAL_SEG_SPEC, 3 * 288 * 480),
            Err(VisionError::Ort { model: "coastal_seg", .. })
        ));
        assert!(matches!(
            validate_nchw_input_len(RETICLE_CLS_SPEC, 0),
            Err(VisionError::Ort { model: "reticle_cls", .. })
        ));
    }

    #[test]
    fn validate_pond_and_coastal_model_files_detect_missing_empty_and_valid() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let root = std::env::temp_dir().join(format!(
            "petit_onnx_validate_{}_{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&root).unwrap();

        // Missing files -> ModelMissing
        assert!(matches!(
            validate_pond_model_files(&root),
            Err(VisionError::ModelMissing(_))
        ));
        assert!(matches!(
            validate_coastal_model_files(&root),
            Err(VisionError::ModelMissing(_))
        ));

        let write_file = |rel: &str, bytes: &[u8]| {
            let p = root.join(rel);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(p, bytes).unwrap();
        };

        // Populate all pond files, leaving fish_det empty -> rejected as empty
        write_file(INLAND_SEG_SPEC.rel_path, b"dummy-inland");
        write_file(FISH_DET_SPEC.rel_path, b"");
        write_file(RETICLE_CLS_SPEC.rel_path, b"dummy-reticle");
        assert!(matches!(
            validate_pond_model_files(&root),
            Err(VisionError::Ort { model: "fish_det", ref message }) if message.contains("empty")
        ));

        // Non-empty pond files -> pond passes, coastal still fails missing coastal_seg.onnx
        write_file(FISH_DET_SPEC.rel_path, b"dummy-fish");
        assert!(validate_pond_model_files(&root).is_ok());
        assert!(matches!(
            validate_coastal_model_files(&root),
            Err(VisionError::ModelMissing(ref p)) if p.ends_with("coastal_seg.onnx")
        ));

        // Empty coastal_seg.onnx -> rejected as empty; non-empty -> passes
        write_file(COASTAL_SEG_SPEC.rel_path, b"");
        assert!(matches!(
            validate_coastal_model_files(&root),
            Err(VisionError::Ort { model: "coastal_seg", ref message }) if message.contains("empty")
        ));
        write_file(COASTAL_SEG_SPEC.rel_path, b"dummy-coastal");
        assert!(validate_coastal_model_files(&root).is_ok());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn tensor_output_from_raw_validates_shape_non_empty_bounds_and_length_r3() {
        let dur = Duration::from_millis(7);

        // 1. Empty shape rejected (both with empty and non-empty data).
        assert!(matches!(
            TensorOutput::from_raw("fish_det", vec![], vec![], dur),
            Err(VisionError::Ort { model: "fish_det", ref message }) if message.contains("empty")
        ));
        assert!(matches!(
            TensorOutput::from_raw("fish_det", vec![], vec![1.0], dur),
            Err(VisionError::Ort { model: "fish_det", .. })
        ));

        // 2. Negative dimension rejected.
        assert!(matches!(
            TensorOutput::from_raw("fish_det", vec![1, -1, 6], vec![], dur),
            Err(VisionError::Ort { model: "fish_det", ref message }) if message.contains("non-positive")
        ));

        // 3. Zero dimension / empty tensor (e.g. [1, 0, 6]) rejected.
        assert!(matches!(
            TensorOutput::from_raw("fish_det", vec![1, 0, 6], vec![], dur),
            Err(VisionError::Ort { model: "fish_det", ref message }) if message.contains("non-positive")
        ));

        // 4. Product overflow rejected without panicking (`(2^63-1)*3 > u64::MAX`, `2^32*2^32 > u64::MAX`).
        assert!(matches!(
            TensorOutput::from_raw("coastal_seg", vec![i64::MAX, 3], vec![], dur),
            Err(VisionError::Ort { model: "coastal_seg", ref message }) if message.contains("overflow")
        ));
        assert!(matches!(
            TensorOutput::from_raw("coastal_seg", vec![1i64 << 32, 1i64 << 32], vec![], dur),
            Err(VisionError::Ort { model: "coastal_seg", ref message }) if message.contains("overflow")
        ));

        // 5. Element count mismatch rejected.
        assert!(matches!(
            TensorOutput::from_raw("reticle_cls", vec![1, 2, 3], vec![0.0; 5], dur),
            Err(VisionError::Ort { model: "reticle_cls", ref message }) if message.contains("does not match shape")
        ));
        assert!(matches!(
            TensorOutput::from_raw("reticle_cls", vec![1, 2, 3], vec![0.0; 7], dur),
            Err(VisionError::Ort { model: "reticle_cls", ref message }) if message.contains("does not match shape")
        ));

        // 6. Valid 4D, 3D, and 2D tensors succeed with exact fields preserved.
        let out_4d =
            TensorOutput::from_raw("coastal_seg", vec![1, 1, 2, 3], vec![0.5; 6], dur).unwrap();
        assert_eq!(out_4d.shape, vec![1, 1, 2, 3]);
        assert_eq!(out_4d.data.len(), 6);
        assert_eq!(out_4d.elapsed, dur);

        let out_3d =
            TensorOutput::from_raw("fish_det", vec![1, 2, 6], vec![1.0; 12], dur).unwrap();
        assert_eq!(out_3d.shape, vec![1, 2, 6]);
        assert_eq!(out_3d.data.len(), 12);

        let out_2d =
            TensorOutput::from_raw("reticle_cls", vec![1, 2], vec![0.2, 0.8], dur).unwrap();
        assert_eq!(out_2d.shape, vec![1, 2]);
        assert_eq!(out_2d.data, vec![0.2, 0.8]);
    }

    #[test]
    fn ort_init_guarded_converts_str_and_string_panics_into_actionable_vision_error() {
        // 1. Static str panic (mirrors ort::init() incompatible System32 onnxruntime.dll panic)
        let err_str = run_ort_init_guarded::<(), _>(None, || {
            panic!("onnxruntime.dll version 1.10.0 is too old; requires >= 1.19")
        })
        .unwrap_err();
        match err_str {
            VisionError::Ort { model, message } => {
                assert_eq!(model, "ort_init");
                assert!(message.contains("1.10.0"), "got: {message}");
                assert!(message.contains("PETIT_ORT_DYLIB"), "got: {message}");
                assert!(message.contains("1.19.x"), "got: {message}");
            }
            other => panic!("expected VisionError::Ort, got {other:?}"),
        }

        // 2. Owned String panic with explicit dylib path hint
        let fake_dll = Path::new("/custom/onnxruntime.dll");
        let err_string = run_ort_init_guarded::<(), _>(Some(fake_dll), || {
            panic!("{}", "ABI mismatch in custom dll".to_string())
        })
        .unwrap_err();
        match err_string {
            VisionError::Ort { model, message } => {
                assert_eq!(model, "ort_init");
                assert!(message.contains("ABI mismatch in custom dll"), "got: {message}");
                assert!(message.contains("onnxruntime.dll"), "got: {message}");
                assert!(message.contains("PETIT_ORT_DYLIB"), "got: {message}");
                assert!(message.contains("1.19.x"), "got: {message}");
            }
            other => panic!("expected VisionError::Ort, got {other:?}"),
        }

        // 3. Normal Ok and Err pass through untouched
        let ok_val = run_ort_init_guarded(None, || Ok(42usize)).unwrap();
        assert_eq!(ok_val, 42);
    }

    #[test]
    fn ort_env_cache_does_not_poison_on_failure_and_reuses_after_success() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let root = std::env::temp_dir().join(format!(
            "petit_ort_env_cache_{}_{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&root).unwrap();
        let missing_dll = root.join("missing_onnxruntime.dll");
        let valid_dll = root.join("onnxruntime.dll");
        let other_dll = root.join("other_onnxruntime.dll");
        fs::write(&valid_dll, b"dummy").unwrap();
        fs::write(&other_dll, b"dummy").unwrap();

        let slot: Mutex<Option<CachedOrtEnv<u64>>> = Mutex::new(None);
        let mut init_calls = 0usize;

        // 1. Missing dylib path fails fast and must NOT poison the cache.
        let err1 = get_or_init_cached_env(&slot, Some(&missing_dll), |_| {
            init_calls += 1;
            Ok(1)
        })
        .unwrap_err();
        assert!(matches!(err1, VisionError::ModelMissing(_)));
        assert_eq!(init_calls, 0);
        assert!(slot.lock().unwrap().is_none());

        // 2. Init error (or caught panic converted to VisionError::Ort) must NOT poison the cache.
        let err2 = get_or_init_cached_env(&slot, Some(&valid_dll), |p| {
            init_calls += 1;
            run_ort_init_guarded(p, || panic!("incompatible onnxruntime.dll 1.10.0"))
        })
        .unwrap_err();
        assert!(matches!(err2, VisionError::Ort { model: "ort_init", .. }));
        assert_eq!(init_calls, 1);
        assert!(slot.lock().unwrap().is_none());

        // 3. Retry after fixing dylib succeeds and populates the cache.
        let env1 = get_or_init_cached_env(&slot, Some(&valid_dll), |_| {
            init_calls += 1;
            Ok(99u64)
        })
        .unwrap();
        assert_eq!(env1, 99);
        assert_eq!(init_calls, 2);

        // 4. Subsequent calls reuse cached environment (never invoking init_fn again),
        //    even across None or a different dylib path.
        let env2 = get_or_init_cached_env(&slot, Some(&valid_dll), |_| {
            init_calls += 1;
            Ok(100u64)
        })
        .unwrap();
        let env3 = get_or_init_cached_env(&slot, Some(&other_dll), |_| {
            init_calls += 1;
            Ok(101u64)
        })
        .unwrap();
        let env4 = get_or_init_cached_env(&slot, None, |_| {
            init_calls += 1;
            Ok(102u64)
        })
        .unwrap();
        assert_eq!(env2, 99);
        assert_eq!(env3, 99);
        assert_eq!(env4, 99);
        assert_eq!(init_calls, 2);

        // 5. Public `create_ort_environment` with a non-existent dylib returns ModelMissing
        //    without poisoning `PROCESS_ORT_ENV`.
        let pub_err = create_ort_environment(Some(&missing_dll)).unwrap_err();
        assert!(matches!(pub_err, VisionError::ModelMissing(_)));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn validate_ort_dylib_file_checks_none_missing_dir_empty_and_valid() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let root = std::env::temp_dir().join(format!(
            "petit_ort_dylib_validate_{}_{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&root).unwrap();

        // None -> Ok
        assert!(validate_ort_dylib_file(None).is_ok());

        // Missing file -> ModelMissing
        let missing = root.join("missing.dll");
        assert!(matches!(
            validate_ort_dylib_file(Some(&missing)),
            Err(VisionError::ModelMissing(ref p)) if p == &missing
        ));

        // Directory -> ModelMissing
        assert!(matches!(
            validate_ort_dylib_file(Some(&root)),
            Err(VisionError::ModelMissing(ref p)) if p == &root
        ));

        // 0-byte file -> VisionError::Ort
        let empty = root.join("empty.dll");
        fs::write(&empty, b"").unwrap();
        assert!(matches!(
            validate_ort_dylib_file(Some(&empty)),
            Err(VisionError::Ort { model: "ort_init", ref message }) if message.contains("empty")
        ));

        // Non-empty file -> Ok
        let ok_file = root.join("onnxruntime.dll");
        fs::write(&ok_file, b"MZ-stub").unwrap();
        assert!(validate_ort_dylib_file(Some(&ok_file)).is_ok());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn normalize_windows_load_library_path_handles_slashes_dots_and_verbatim_prefixes() {
        // 1. Mixed forward slashes (matches `base_dir.join("assets/runtime/win-x64/onnxruntime.dll")`).
        assert_eq!(
            normalize_windows_load_library_path(r"C:\petit\assets/runtime/win-x64/onnxruntime.dll"),
            r"C:\petit\assets\runtime\win-x64\onnxruntime.dll"
        );

        // 2. `.` / `..` folding and redundant separators + root clamping.
        assert_eq!(
            normalize_windows_load_library_path(
                r"C:\petit\app\..\assets\.\runtime//win-x64/onnxruntime.dll"
            ),
            r"C:\petit\assets\runtime\win-x64\onnxruntime.dll"
        );
        assert_eq!(
            normalize_windows_load_library_path(r"C:\..\..\ort\onnxruntime.dll"),
            r"C:\ort\onnxruntime.dll"
        );

        // 3. Drive verbatim prefix `\\?\C:\...` stripped so GetFullPathNameW & LoadLibraryExW accept it
        //    (including non-ASCII/CJK directories immediately after `C:\` so UTF-8 boundaries never panic).
        assert_eq!(
            normalize_windows_load_library_path(
                r"\\?\C:\petit/assets/../assets/runtime/win-x64/onnxruntime.dll"
            ),
            r"C:\petit\assets\runtime\win-x64\onnxruntime.dll"
        );
        assert_eq!(
            normalize_windows_load_library_path(
                r"\\?\C:\星布谷地/assets/../assets/runtime/win-x64/onnxruntime.dll"
            ),
            r"C:\星布谷地\assets\runtime\win-x64\onnxruntime.dll"
        );

        // 4. Verbatim UNC prefix `\\?\UNC\...` and standard UNC paths (ASCII & CJK).
        assert_eq!(
            normalize_windows_load_library_path(r"\\?\UNC\server\share\dir/../onnxruntime.dll"),
            r"\\server\share\onnxruntime.dll"
        );
        assert_eq!(
            normalize_windows_load_library_path(
                r"\\?\UNC\服务器\共享\星布谷地/./dir/../onnxruntime.dll"
            ),
            r"\\服务器\共享\星布谷地\onnxruntime.dll"
        );
        assert_eq!(
            normalize_windows_load_library_path(r"\\server\share/a/./b/../onnxruntime.dll"),
            r"\\server\share\a\onnxruntime.dll"
        );

        // 5. Drive-relative path preserves unrooted leading `..` for GetFullPathNameW expansion.
        assert_eq!(
            normalize_windows_load_library_path(r"C:../ort/sub/../onnxruntime.dll"),
            r"C:..\ort\onnxruntime.dll"
        );
    }

    #[test]
    fn format_win32_load_library_error_includes_actionable_hints() {
        let p = Path::new("C:\\petit\\assets\\runtime\\win-x64\\onnxruntime.dll");
        for code in [126u32, 127, 1114] {
            let msg = format_win32_load_library_error(p, code, "os error");
            assert!(
                msg.contains("https://aka.ms/vc14/vc_redist.x64.exe"),
                "Win32 error {code} must include VC++ Redist URL: {msg}"
            );
        }
        let msg_193 = format_win32_load_library_error(p, 193, "bad exe format");
        assert!(
            msg_193.contains("corrupted") && msg_193.contains("architecture"),
            "Win32 error 193 must mention corruption/architecture mismatch: {msg_193}"
        );
    }
}

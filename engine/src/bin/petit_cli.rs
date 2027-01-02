//! Headless CLI (`petit-cli`) for running tasks, recording UID-masked Windows WGC replay
//! sequences, and replaying recorded frame directories offline across platforms.
//!
//! Subcommands:
//! - `run <cooking|pond|coastal>`: Runs `Engine::new()` with periodic status & incremental
//!   `LogRing` output and graceful Ctrl+C shutdown (`engine.stop()`), including during
//!   preflight/startup.
//! - `record`: Captures a UID-masked PNG frame sequence + `ReplayFrameSource`-compatible
//!   `manifest.json` using `WgcSdrCapturer` (Windows only), refusing to overwrite non-empty dirs.
//! - `replay --dir <path> --task <cooking|pond|coastal>`: Cross-platform offline replay via
//!   `ReplayFrameSource::from_dir` + `MockInputController` + `Engine::with_backend`.

use clap::{Parser, Subcommand, ValueEnum};
use petit_engine::platform::emergency::{
    install_console_ctrl_emergency_handler, install_panic_emergency_hook,
};
use petit_engine::platform::{
    Clock, Frame, FrameSource, HdrStatus, InputController, MockClock, MockInputController,
    PlatformError, ReplayFrameEntry, ReplayFrameSource, ReplayManifest, WindowState,
};
use petit_engine::runtime::config::{discover_assets_base_dir, DEFAULT_CONFIG_FILENAME};
use petit_engine::runtime::{
    load_task_models, save_uid_masked_png_exclusive, validate_task_models_match, AppConfig,
    AssetPathOverrides, AssetPaths, Engine, EngineBackend, EngineError, EnginePhase, EngineStatus,
    LogEntry, LogRing, LogRingLayer, PreflightResult, PreparedRun, RuntimeError, StopReason,
    StopSignal, TaskRunnerFn, DEFAULT_LOG_RING_CAPACITY,
};
use petit_engine::tasks::cooking::vision::{CookMaxQuality, CookingFrameReport, CookingVision};
use petit_engine::tasks::cooking::CookingConfig;
use petit_engine::tasks::fishing::ai::{
    analyze_pier_obstacle, build_fish_hud_mask, run_coastal_seg, run_fish_det_with_lighting_norm,
    run_inland_seg, run_reticle_cls, CoastalSegOptions, FishDetOptions, InlandSegOptions,
};
use petit_engine::tasks::fishing::vision::{
    FishingFrameReport, FishingModelSummary, FishingVisionBundle,
};
use petit_engine::tasks::fishing::TargetFishQuality;
use petit_engine::tasks::pond::{PondAimMode, PondPatrolMode, PondRouteMode};
use petit_engine::tasks::TaskConfig;
use petit_engine::vision::cv::FrameView;
use petit_engine::vision::onnx_pool::{
    validate_coastal_model_files, validate_ort_dylib_file, validate_pond_model_files, TaskModels,
};
use serde::Serialize;
use std::fs::{self, OpenOptions};
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;
use tracing_subscriber::EnvFilter;

static CTRL_C_REQUESTED: AtomicBool = AtomicBool::new(false);

fn is_ctrl_c_requested() -> bool {
    CTRL_C_REQUESTED.load(Ordering::SeqCst)
}

/// Shareable cancellation flag backed either by the process-wide `CTRL_C_REQUESTED` static
/// (in production CLI subcommands) or an isolated `Arc<AtomicBool>` (in unit tests).
#[derive(Clone)]
enum CancelFlag {
    Static(&'static AtomicBool),
    #[cfg(test)]
    Owned(Arc<AtomicBool>),
}

impl CancelFlag {
    fn as_atomic(&self) -> &AtomicBool {
        match self {
            Self::Static(flag) => flag,
            #[cfg(test)]
            Self::Owned(flag) => flag.as_ref(),
        }
    }

    fn is_cancelled(&self) -> bool {
        self.as_atomic().load(Ordering::SeqCst)
    }
}

#[cfg(windows)]
fn install_graceful_ctrl_c_handler() {
    use petit_engine::platform::emergency::trigger_process_emergency_release;
    use std::sync::atomic::AtomicU32;
    use std::sync::Once;
    use windows::core::BOOL;
    use windows::Win32::System::Console::{
        SetConsoleCtrlHandler, CTRL_BREAK_EVENT, CTRL_C_EVENT,
    };

    static ONCE: Once = Once::new();
    static CTRL_COUNT: AtomicU32 = AtomicU32::new(0);

    unsafe extern "system" fn handler(ctrl_type: u32) -> BOOL {
        // Always release physical inputs lock-free before signaling graceful shutdown.
        trigger_process_emergency_release();
        CTRL_C_REQUESTED.store(true, Ordering::SeqCst);

        if ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_BREAK_EVENT {
            // Handle the first Ctrl+C gracefully so supervised run/record/replay loops can call
            // engine.stop() / flush and report StopReason. A second Ctrl+C falls through to OS exit.
            if CTRL_COUNT.fetch_add(1, Ordering::SeqCst) == 0 {
                return BOOL(1);
            }
        }
        BOOL(0)
    }

    ONCE.call_once(|| {
        let _ = unsafe { SetConsoleCtrlHandler(Some(handler), true) };
    });
}

#[cfg(not(windows))]
fn install_graceful_ctrl_c_handler() {}

/// Background cancellation supervisor that forwards Ctrl+C (or an injected cancellation predicate)
/// to `engine.stop()` (live runs) or `engine.stop_with_timeout(grace)` (offline replay)
/// immediately — including while `engine.start()` is blocked in foreground handover or ONNX model
/// warmup, and while `replay` is executing.
struct CancelWatcher {
    done: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl CancelWatcher {
    fn spawn_with_stop_timeout(
        engine: Arc<Engine>,
        is_cancelled: Arc<dyn Fn() -> bool + Send + Sync>,
        stop_timeout: Option<Duration>,
    ) -> Self {
        let done = Arc::new(AtomicBool::new(false));
        let t_done = Arc::clone(&done);
        let handle = std::thread::Builder::new()
            .name("petit-cli-cancel".into())
            .spawn(move || {
                while !t_done.load(Ordering::Acquire) {
                    if is_cancelled() {
                        match stop_timeout {
                            None => {
                                engine.stop();
                                if matches!(
                                    engine.status_snapshot().phase,
                                    EnginePhase::Stopped { .. }
                                ) {
                                    break;
                                }
                            }
                            Some(grace) => {
                                let phase_before = engine.status_snapshot().phase;
                                let _ = engine.stop_with_timeout(grace);
                                // Once an active replay run has received bounded stop +
                                // emergency release + frame closure (setting
                                // `detached_on_timeout` if wedged), exit watcher cleanly so
                                // `CancelWatcher::drop()` never deadlocks on a wedged worker.
                                if !matches!(phase_before, EnginePhase::Idle)
                                    || matches!(
                                        engine.status_snapshot().phase,
                                        EnginePhase::Stopped { .. }
                                    )
                                {
                                    break;
                                }
                            }
                        }
                    }
                    std::thread::sleep(Duration::from_millis(15));
                }
            })
            .expect("spawn petit-cli-cancel watcher");
        Self {
            done,
            handle: Some(handle),
        }
    }
}

impl Drop for CancelWatcher {
    fn drop(&mut self) {
        self.done.store(true, Ordering::SeqCst);
        if let Some(h) = self.handle.take() {
            if h.thread().id() != std::thread::current().id() {
                let _ = h.join();
            }
        }
    }
}

#[derive(Parser, Debug)]
#[command(
    name = "petit-cli",
    about = "Headless automation, replay recording, and offline verification CLI for petit-kit"
)]
struct Cli {
    /// Path to persistent JSON configuration (loaded if present, otherwise defaults).
    #[arg(long, global = true, default_value = DEFAULT_CONFIG_FILENAME)]
    config: PathBuf,

    /// Override template assets directory (precedence: CLI > PETIT_TEMPLATES_DIR > ./assets/templates).
    #[arg(long, global = true)]
    templates_dir: Option<PathBuf>,

    /// Override ONNX models directory (precedence: CLI > PETIT_MODELS_DIR > ./assets/models).
    #[arg(long, global = true)]
    models_dir: Option<PathBuf>,

    /// Override ONNX Runtime dynamic library path (precedence: CLI > PETIT_ORT_DYLIB > ORT_DYLIB_PATH).
    #[arg(long, global = true)]
    ort_dylib: Option<PathBuf>,

    #[command(subcommand)]
    command: Commands,
}

#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq)]
enum CliTask {
    Cooking,
    Pond,
    Coastal,
}

impl CliTask {
    fn into_task_config(self, config: &AppConfig) -> TaskConfig {
        match self {
            Self::Cooking => TaskConfig::Cooking(config.cooking.clone()),
            Self::Pond => TaskConfig::PondFishing(config.pond.clone()),
            Self::Coastal => TaskConfig::CoastalFishing(config.coastal.clone()),
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Cooking => "cooking",
            Self::Pond => "pond",
            Self::Coastal => "coastal",
        }
    }
}

#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq)]
enum CliCookMaxQuality {
    White,
    Blue,
    Purple,
    Gold,
}

impl From<CliCookMaxQuality> for CookMaxQuality {
    fn from(value: CliCookMaxQuality) -> Self {
        match value {
            CliCookMaxQuality::White => Self::White,
            CliCookMaxQuality::Blue => Self::Blue,
            CliCookMaxQuality::Purple => Self::Purple,
            CliCookMaxQuality::Gold => Self::Gold,
        }
    }
}

#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq)]
enum CliTargetFishQuality {
    All,
    #[value(alias = "gold_only")]
    GoldOnly,
    #[value(alias = "normal_only")]
    NormalOnly,
}

impl From<CliTargetFishQuality> for TargetFishQuality {
    fn from(value: CliTargetFishQuality) -> Self {
        match value {
            CliTargetFishQuality::All => Self::All,
            CliTargetFishQuality::GoldOnly => Self::GoldOnly,
            CliTargetFishQuality::NormalOnly => Self::NormalOnly,
        }
    }
}

#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq)]
enum CliPondPatrolMode {
    Auto,
    #[value(alias = "white_line")]
    WhiteLine,
    #[value(alias = "water_edge")]
    WaterEdge,
    #[value(alias = "inner_bank")]
    InnerBank,
}

impl From<CliPondPatrolMode> for PondPatrolMode {
    fn from(value: CliPondPatrolMode) -> Self {
        match value {
            CliPondPatrolMode::Auto => Self::Auto,
            CliPondPatrolMode::WhiteLine => Self::WhiteLine,
            CliPondPatrolMode::WaterEdge => Self::WaterEdge,
            CliPondPatrolMode::InnerBank => Self::InnerBank,
        }
    }
}

#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq)]
enum CliPondRouteMode {
    Loop,
    Turnaround,
}

impl From<CliPondRouteMode> for PondRouteMode {
    fn from(value: CliPondRouteMode) -> Self {
        match value {
            CliPondRouteMode::Loop => Self::Loop,
            CliPondRouteMode::Turnaround => Self::Turnaround,
        }
    }
}

#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq)]
enum CliPondAimMode {
    #[value(alias = "predictive_flick", alias = "predictive-flick")]
    Predictive,
    #[value(alias = "direct_flick", alias = "direct-flick")]
    Direct,
}

impl From<CliPondAimMode> for PondAimMode {
    fn from(value: CliPondAimMode) -> Self {
        match value {
            CliPondAimMode::Predictive => Self::PredictiveFlick,
            CliPondAimMode::Direct => Self::DirectFlick,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct RunTaskOverrides {
    max_rounds: Option<u32>,
    max_quality: Option<CliCookMaxQuality>,
    no_auto_max_batch: bool,
    max_catches: Option<u32>,
    max_duration_min: Option<u32>,
    no_catch_timeout_min: Option<u32>,
    target_quality: Option<CliTargetFishQuality>,
    patrol_mode: Option<CliPondPatrolMode>,
    route_mode: Option<CliPondRouteMode>,
    aim_mode: Option<CliPondAimMode>,
    no_auto_eat: bool,
}

fn resolve_run_task_config(
    task: CliTask,
    config: &AppConfig,
    overrides: RunTaskOverrides,
) -> Result<TaskConfig, String> {
    let has_cooking_only = overrides.max_rounds.is_some()
        || overrides.max_quality.is_some()
        || overrides.no_auto_max_batch;
    let has_fishing_only = overrides.max_catches.is_some()
        || overrides.max_duration_min.is_some()
        || overrides.no_catch_timeout_min.is_some()
        || overrides.target_quality.is_some()
        || overrides.no_auto_eat;
    let has_pond_only = overrides.patrol_mode.is_some()
        || overrides.route_mode.is_some()
        || overrides.aim_mode.is_some();

    match task {
        CliTask::Cooking => {
            if has_fishing_only || has_pond_only {
                return Err(
                    "--max-catches, --max-duration-min, --no-catch-timeout-min, --target-quality, --no-auto-eat, --patrol-mode, --route-mode, and --aim-mode are only valid for fishing tasks, not 'cooking'".into(),
                );
            }
            let mut cooking = config.cooking.clone();
            if let Some(r) = overrides.max_rounds {
                cooking.max_rounds = r;
            }
            if let Some(q) = overrides.max_quality {
                cooking.max_quality = q.into();
            }
            if overrides.no_auto_max_batch {
                cooking.auto_max_batch = false;
            }
            Ok(TaskConfig::Cooking(cooking))
        }
        CliTask::Pond => {
            if has_cooking_only {
                return Err(
                    "--max-rounds, --max-quality, and --no-auto-max-batch are only valid for the 'cooking' task, not 'pond'".into(),
                );
            }
            let mut pond = config.pond.clone();
            if let Some(v) = overrides.max_catches {
                pond.max_catches = v;
            }
            if let Some(v) = overrides.max_duration_min {
                pond.max_duration_min = v;
            }
            if let Some(v) = overrides.no_catch_timeout_min {
                pond.no_catch_timeout_min = v;
            }
            if let Some(q) = overrides.target_quality {
                pond.target_quality = q.into();
            }
            if let Some(m) = overrides.patrol_mode {
                pond.patrol_mode = m.into();
            }
            if let Some(r) = overrides.route_mode {
                pond.route_mode = r.into();
            }
            if let Some(a) = overrides.aim_mode {
                pond.aim_mode = a.into();
            }
            if overrides.no_auto_eat {
                pond.auto_eat = false;
            }
            Ok(TaskConfig::PondFishing(pond))
        }
        CliTask::Coastal => {
            if has_cooking_only {
                return Err(
                    "--max-rounds, --max-quality, and --no-auto-max-batch are only valid for the 'cooking' task, not 'coastal'".into(),
                );
            }
            if has_pond_only {
                return Err(
                    "--patrol-mode, --route-mode, and --aim-mode are only valid for the 'pond' task, not 'coastal'".into(),
                );
            }
            let mut coastal = config.coastal.clone();
            if let Some(v) = overrides.max_catches {
                coastal.max_catches = v;
            }
            if let Some(v) = overrides.max_duration_min {
                coastal.max_duration_min = v;
            }
            if let Some(v) = overrides.no_catch_timeout_min {
                coastal.no_catch_timeout_min = v;
            }
            if let Some(q) = overrides.target_quality {
                coastal.target_quality = q.into();
            }
            if overrides.no_auto_eat {
                coastal.auto_eat = false;
            }
            Ok(TaskConfig::CoastalFishing(coastal))
        }
    }
}

fn run_exit_code_for_stop_reason(reason: &StopReason) -> ExitCode {
    match reason {
        StopReason::Completed
        | StopReason::SafetyStop { .. }
        | StopReason::UserRequested
        | StopReason::Hotkey
        | StopReason::FocusLost => ExitCode::SUCCESS,
        StopReason::TaskError(_)
        | StopReason::Panic(_)
        | StopReason::Frozen
        | StopReason::DeviceLost
        | StopReason::WindowClosed
        | StopReason::GeometryChanged => ExitCode::FAILURE,
    }
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Run a live Engine task (`cooking`, `pond`, or `coastal`) with periodic status/log snapshots and Ctrl+C graceful stop.
    Run {
        /// Task to run (`cooking` never loads ONNX models; `pond` / `coastal` warm up their ONNX model pools).
        #[arg(value_enum)]
        task: CliTask,

        /// Status/log polling interval in milliseconds.
        #[arg(long, default_value_t = 500)]
        poll_ms: u64,

        /// Optional automatic stop timeout in seconds (default: run until Ctrl+C or safety stop).
        #[arg(long)]
        max_duration: Option<u64>,

        /// Override cooking max rounds (`0` = unlimited; only valid for `cooking`).
        #[arg(long)]
        max_rounds: Option<u32>,

        /// Override cooking max ingredient quality (`white|blue|purple|gold`; only valid for `cooking`).
        #[arg(long, value_enum)]
        max_quality: Option<CliCookMaxQuality>,

        /// Disable automatic per-round batch maximization (only valid for `cooking`; default enabled).
        #[arg(long)]
        no_auto_max_batch: bool,

        /// Override fishing max catches (`0` = unlimited; only valid for `pond`/`coastal`).
        #[arg(long)]
        max_catches: Option<u32>,

        /// Override fishing max duration in minutes (`0` = unlimited; only valid for `pond`/`coastal`).
        #[arg(long)]
        max_duration_min: Option<u32>,

        /// Override fishing no-catch timeout in minutes (`0` = disabled; only valid for `pond`/`coastal`).
        #[arg(long)]
        no_catch_timeout_min: Option<u32>,

        /// Override fishing target quality (`all|gold-only|normal-only`; only valid for `pond`/`coastal`).
        #[arg(long, value_enum)]
        target_quality: Option<CliTargetFishQuality>,

        /// Override pond patrol tracking mode (`auto|white-line|water-edge|inner-bank`; only valid for `pond`).
        #[arg(long, value_enum)]
        patrol_mode: Option<CliPondPatrolMode>,

        /// Override pond route topology (`loop|turnaround`; only valid for `pond`).
        #[arg(long, value_enum)]
        route_mode: Option<CliPondRouteMode>,

        /// Override pond aiming strategy (`predictive|direct`; only valid for `pond`).
        #[arg(long, value_enum)]
        aim_mode: Option<CliPondAimMode>,

        /// Disable automatic portable quick-food eating (`[Z]`) on low stamina (only valid for `pond`/`coastal`; default enabled).
        #[arg(long)]
        no_auto_eat: bool,
    },

    /// Record a Windows WGC 8-bit SDR PNG sequence with mandatory UID masking and `manifest.json`.
    Record {
        /// Sampling frame rate (frames per second).
        #[arg(long, default_value_t = 5.0)]
        fps: f64,

        /// Recording duration in seconds.
        #[arg(long, default_value_t = 5)]
        duration: u64,

        /// Output directory (must not contain existing files; default: `replays/<timestamp_ms>`).
        #[arg(long)]
        out_dir: Option<PathBuf>,

        /// Explicit target HWND (decimal or 0x-prefixed hex).
        #[arg(long, value_parser = parse_hwnd)]
        hwnd: Option<isize>,

        /// Match window by title substring instead of default 《星布谷地》 matcher.
        #[arg(long)]
        title: Option<String>,

        /// Skip 16:9 client aspect ratio enforcement while recording.
        #[arg(long)]
        allow_non_16_9: bool,
    },

    /// Offline cross-platform replay of a recorded frame directory through `Engine::with_backend`.
    Replay {
        /// Path to a replay directory containing `manifest.json` and PNG frames.
        #[arg(long)]
        dir: PathBuf,

        /// Task mode to run against the replayed frames (`cooking`, `pond`, or `coastal`).
        #[arg(long, value_enum)]
        task: CliTask,

        /// Load real ONNX model pools (`PondModelPool` / `CoastalModelPool`) during offline replay.
        /// Defaults to `false` for offline model-free playback; forbidden for `cooking`.
        #[arg(long, default_value_t = false)]
        load_models: bool,
    },
}

fn parse_hwnd(raw: &str) -> Result<isize, String> {
    let s = raw.trim();
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        isize::from_str_radix(hex, 16).map_err(|e| format!("invalid hex HWND '{raw}': {e}"))
    } else {
        s.parse::<isize>()
            .map_err(|e| format!("invalid decimal HWND '{raw}': {e}"))
    }
}

fn init_tracing(log_ring: Arc<LogRing>) {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    let _ = tracing_subscriber::registry()
        .with(filter)
        .with(tracing_subscriber::fmt::layer().with_writer(std::io::stderr))
        .with(LogRingLayer::new(log_ring))
        .try_init();
}

fn print_incremental_logs(entries: &[LogEntry], last_seq: &mut u64) {
    for entry in entries {
        if entry.seq > *last_seq {
            println!("[log #{} {}] {}", entry.seq, entry.level, entry.message);
            *last_seq = entry.seq;
        }
    }
}

fn print_status_snapshot(engine: &Engine) {
    let status = engine.status_snapshot();
    match serde_json::to_string(&status) {
        Ok(json) => println!("[status] {json}"),
        Err(_) => println!("[status] {status:?}"),
    }
}

#[cfg(windows)]
fn unix_timestamp_ms() -> u128 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0)
}

/// Maximum supported sampling interval (24 hours) to keep behavior identical across OS clocks.
const MAX_RECORD_INTERVAL: Duration = Duration::from_secs(86_400);

/// Validate `--fps` and `--duration` using fallible duration & clock range checks so extreme
/// values (e.g. `--fps 1e-30`, `--fps 1e-12`, `--fps 1e12`, or huge `--duration`) never panic.
fn validate_record_timing(fps: f64, duration_secs: u64) -> Result<(Duration, Duration), String> {
    if !fps.is_finite() || fps <= 0.0 {
        return Err(format!(
            "invalid --fps {fps}: must be a positive finite number"
        ));
    }
    if duration_secs == 0 {
        return Err("invalid --duration 0: must be >= 1 second".to_string());
    }
    let total_dur = Duration::from_secs(duration_secs);
    let now = Instant::now();
    if now.checked_add(total_dur).is_none() {
        return Err(format!(
            "invalid --duration {duration_secs}: exceeds representable monotonic clock range"
        ));
    }
    let interval_secs = 1.0 / fps;
    let interval = Duration::try_from_secs_f64(interval_secs).map_err(|e| {
        format!(
            "invalid --fps {fps}: sampling interval ({interval_secs}s) is out of Duration range ({e})"
        )
    })?;
    if interval.is_zero() {
        return Err(format!(
            "invalid --fps {fps}: sampling interval is below 1ns resolution"
        ));
    }
    if interval > MAX_RECORD_INTERVAL || now.checked_add(interval).is_none() {
        return Err(format!(
            "invalid --fps {fps}: sampling interval ({interval:?}) exceeds maximum allowed ({MAX_RECORD_INTERVAL:?})"
        ));
    }
    Ok((interval, total_dur))
}

/// Checked computation of the next sample timestamp (zero panics on arithmetic overflow).
#[cfg_attr(not(windows), allow(dead_code))]
fn compute_next_sample_at(
    started: Instant,
    interval: Duration,
    recorded_frames: usize,
    now: Instant,
) -> Option<Instant> {
    let count = u32::try_from(recorded_frames).ok()?;
    let offset = interval.checked_mul(count)?;
    let scheduled = started.checked_add(offset)?;
    Some(scheduled.max(now))
}

/// Reason why a `record` session terminated.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(not(windows), allow(dead_code))]
enum RecordStopOutcome {
    Completed,
    Cancelled,
    CaptureError(String),
}

impl RecordStopOutcome {
    #[cfg_attr(not(windows), allow(dead_code))]
    fn label(&self) -> String {
        match self {
            Self::Completed => "completed".to_string(),
            Self::Cancelled => "cancelled".to_string(),
            Self::CaptureError(msg) => format!("capture_error: {msg}"),
        }
    }
}

/// Compute exit status for `record`: capture errors ALWAYS fail even if earlier frames were saved.
#[cfg_attr(not(windows), allow(dead_code))]
fn record_exit_code(outcome: &RecordStopOutcome, recorded_count: usize) -> ExitCode {
    match outcome {
        RecordStopOutcome::CaptureError(_) => ExitCode::FAILURE,
        RecordStopOutcome::Completed | RecordStopOutcome::Cancelled => {
            if recorded_count > 0 {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
    }
}

/// Lock file placed atomically via `create_new(true)` inside an active recording directory
/// so two concurrent `petit-cli record` processes targeting the same empty directory cannot race.
#[cfg_attr(not(windows), allow(dead_code))]
const RECORD_LOCK_FILENAME: &str = ".petit_record.lock";

#[cfg_attr(not(windows), allow(dead_code))]
struct RecordDirLock {
    path: PathBuf,
}

impl Drop for RecordDirLock {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

/// Cross-platform writer for `ReplayFrameSource::from_dir()`-compatible replay directories.
///
/// Atomically locks the target directory via `create_new(true)` (`.petit_record.lock`, removed on
/// `Drop`/`finish`), rejects non-empty directories, writes every frame via atomic exclusive
/// `save_uid_masked_png_exclusive`, and writes `manifest.json` via `create_new(true)`.
#[cfg_attr(not(windows), allow(dead_code))]
struct ReplayRecorder {
    out_dir: PathBuf,
    entries: Vec<ReplayFrameEntry>,
    _lock: RecordDirLock,
}

#[cfg_attr(not(windows), allow(dead_code))]
impl ReplayRecorder {
    fn new(out_dir: PathBuf) -> Result<Self, String> {
        let lock = acquire_exclusive_empty_dir(&out_dir)?;
        Ok(Self {
            out_dir,
            entries: Vec::new(),
            _lock: lock,
        })
    }

    fn record_frame(&mut self, frame: &Frame, timestamp_ms: u64) -> Result<PathBuf, String> {
        if let Some(prev) = self.entries.last() {
            if frame.seq <= prev.seq {
                return Err(format!(
                    "non-monotonic frame seq while recording: {} <= {}",
                    frame.seq, prev.seq
                ));
            }
        }
        let idx = self.entries.len() + 1;
        let file = format!("frame_{idx:06}.png");
        let path = self.out_dir.join(&file);
        save_uid_masked_png_exclusive(&path, frame)
            .map_err(|e| format!("save UID-masked frame {}: {e}", path.display()))?;
        self.entries.push(ReplayFrameEntry {
            file,
            seq: frame.seq,
            timestamp_ms,
            geometry_epoch: frame.geometry_epoch,
            system_relative_time_100ns: frame.system_relative_time_100ns,
        });
        Ok(path)
    }

    fn finish(self) -> Result<(PathBuf, usize), String> {
        let count = self.entries.len();
        let manifest = ReplayManifest {
            version: 1,
            frames: self.entries,
        };
        let manifest_path = self.out_dir.join("manifest.json");
        let json = serde_json::to_string_pretty(&manifest)
            .map_err(|e| format!("serialize manifest.json: {e}"))?;
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&manifest_path)
            .map_err(|e| {
                format!(
                    "create {} (refusing to overwrite existing manifest): {e}",
                    manifest_path.display()
                )
            })?;
        file.write_all(json.as_bytes())
            .map_err(|e| format!("write {}: {e}", manifest_path.display()))?;
        file.flush()
            .map_err(|e| format!("flush {}: {e}", manifest_path.display()))?;
        drop(self._lock);
        Ok((manifest_path, count))
    }
}

#[cfg_attr(not(windows), allow(dead_code))]
fn acquire_exclusive_empty_dir(out_dir: &Path) -> Result<RecordDirLock, String> {
    if out_dir.as_os_str().is_empty() {
        return Err("output directory path must not be empty".to_string());
    }
    match fs::symlink_metadata(out_dir) {
        Ok(meta) => {
            if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
                return Err(format!(
                    "output path {} already exists and is not a directory",
                    out_dir.display()
                ));
            }
            let mut entries = fs::read_dir(out_dir)
                .map_err(|e| format!("read output directory {}: {e}", out_dir.display()))?;
            if entries.next().is_some() {
                return Err(format!(
                    "output directory {} already exists and is not empty; refusing to overwrite existing replay data",
                    out_dir.display()
                ));
            }
        }
        Err(err) if err.kind() == ErrorKind::NotFound => {
            if let Some(parent) = out_dir.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent).map_err(|e| {
                        format!("create parent directory {}: {e}", parent.display())
                    })?;
                }
            }
            match fs::create_dir(out_dir) {
                Ok(()) => {}
                Err(e) if e.kind() == ErrorKind::AlreadyExists => {
                    let meta = fs::symlink_metadata(out_dir).map_err(|me| {
                        format!("inspect output directory {}: {me}", out_dir.display())
                    })?;
                    if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
                        return Err(format!(
                            "output path {} already exists and is not a directory",
                            out_dir.display()
                        ));
                    }
                }
                Err(e) => {
                    return Err(format!(
                        "create output directory {}: {e}",
                        out_dir.display()
                    ));
                }
            }
        }
        Err(err) => {
            return Err(format!(
                "inspect output directory {}: {err}",
                out_dir.display()
            ));
        }
    }

    // Atomically claim exclusive ownership of `out_dir` via O_CREAT | O_EXCL lock file.
    let lock_path = out_dir.join(RECORD_LOCK_FILENAME);
    let mut lock_file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&lock_path)
        .map_err(|e| {
            if e.kind() == ErrorKind::AlreadyExists {
                format!(
                    "output directory {} is locked by another active recording or not empty",
                    out_dir.display()
                )
            } else {
                format!("acquire recording lock {}: {e}", lock_path.display())
            }
        })?;
    let _ = writeln!(lock_file, "pid={}", std::process::id());
    let lock = RecordDirLock { path: lock_path };

    // Re-verify under the lock that no other files slipped into `out_dir` concurrently.
    let entries = fs::read_dir(out_dir)
        .map_err(|e| format!("verify output directory {}: {e}", out_dir.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("read dir entry {}: {e}", out_dir.display()))?;
        if entry.file_name() != RECORD_LOCK_FILENAME {
            return Err(format!(
                "output directory {} already exists and is not empty; refusing to overwrite existing replay data",
                out_dir.display()
            ));
        }
    }

    Ok(lock)
}

/// Validate `dir/manifest.json` before launching replay:
/// - Rejects empty manifests (0 frames)
/// - Enforces strictly increasing `seq` so `ReplayFrameSource::wait_frame_after_seq` cannot skip frames
fn validate_replay_manifest(dir: &Path) -> Result<usize, String> {
    let manifest_path = dir.join("manifest.json");
    let text = fs::read_to_string(&manifest_path)
        .map_err(|e| format!("read {}: {e}", manifest_path.display()))?;
    let manifest: ReplayManifest = serde_json::from_str(&text)
        .map_err(|e| format!("parse {}: {e}", manifest_path.display()))?;
    if manifest.frames.is_empty() {
        return Err(format!(
            "replay manifest {} contains 0 frames; refusing empty replay",
            manifest_path.display()
        ));
    }
    let mut prev_seq: Option<u64> = None;
    for (idx, entry) in manifest.frames.iter().enumerate() {
        if let Some(prev) = prev_seq {
            if entry.seq <= prev {
                return Err(format!(
                    "replay manifest {} has non-strictly-increasing seq at frame #{idx} ({}): {} <= {}",
                    manifest_path.display(),
                    entry.file,
                    entry.seq,
                    prev
                ));
            }
        }
        prev_seq = Some(entry.seq);
    }
    Ok(manifest.frames.len())
}

/// Offline `EngineBackend` backed by `ReplayFrameSource`, `MockInputController`, and `MockClock`.
struct ReplayBackend {
    clock: Arc<MockClock>,
    frames: Arc<ReplayFrameSource>,
    input: Arc<MockInputController>,
    client_size: [u32; 2],
    load_models: bool,
}

impl EngineBackend for ReplayBackend {
    fn clock(&self) -> Arc<dyn Clock> {
        Arc::clone(&self.clock) as Arc<dyn Clock>
    }

    fn release_residual_inputs(&self) -> Result<(), PlatformError> {
        self.input.emergency_release_all();
        Ok(())
    }

    fn preflight(&self) -> Result<PreflightResult, RuntimeError> {
        Ok(PreflightResult {
            hwnd: 1,
            client_size: self.client_size,
            hdr: HdrStatus {
                is_hdr: false,
                is_acm_only: false,
                white_nits: 203.0,
            },
        })
    }

    fn ensure_foreground(
        &self,
        _hwnd: isize,
        _stop: &StopSignal,
        _timeout: Duration,
    ) -> Result<(), RuntimeError> {
        Ok(())
    }

    fn start_capture_and_safety(
        &self,
        _preflight: &PreflightResult,
        run_id: u64,
        _config: &AppConfig,
        _stop: Arc<StopSignal>,
    ) -> Result<PreparedRun, RuntimeError> {
        self.input.arm(run_id).map_err(RuntimeError::Platform)?;
        Ok(PreparedRun {
            frames: Arc::clone(&self.frames) as Arc<dyn FrameSource>,
            input: Arc::clone(&self.input) as Arc<dyn InputController>,
            guards: None,
        })
    }

    fn validate_models_prestart(
        &self,
        task: &TaskConfig,
        assets: &AssetPaths,
    ) -> Result<(), RuntimeError> {
        if !self.load_models {
            return Ok(());
        }
        match task {
            TaskConfig::Cooking(_) => Err(RuntimeError::Other(
                "cooking task forbids loaded ONNX models".into(),
            )),
            TaskConfig::PondFishing(_) => {
                validate_pond_model_files(&assets.models_dir)
                    .map_err(|e| RuntimeError::ModelLoad(e.to_string()))?;
                validate_ort_dylib_file(assets.ort_dylib.as_deref())
                    .map_err(|e| RuntimeError::ModelLoad(e.to_string()))
            }
            TaskConfig::CoastalFishing(_) => {
                validate_coastal_model_files(&assets.models_dir)
                    .map_err(|e| RuntimeError::ModelLoad(e.to_string()))?;
                validate_ort_dylib_file(assets.ort_dylib.as_deref())
                    .map_err(|e| RuntimeError::ModelLoad(e.to_string()))
            }
        }
    }

    fn load_models_for_task(
        &self,
        task: &TaskConfig,
        asset_paths: &AssetPaths,
    ) -> Result<TaskModels, RuntimeError> {
        if !self.load_models {
            // Default offline replay exercises frame decoding, CV normalization, and Engine
            // supervision without requiring external ONNX weights or runtime DLLs.
            return Ok(TaskModels::None);
        }
        load_task_models(task, asset_paths)
    }
}

/// Start and supervise an `Arc<Engine>` for live runs with a synchronous `CancelWatcher` active
/// BEFORE `engine.start()` so Ctrl+C cancels foreground handover / model warmup as well as active
/// task execution while preserving the strict synchronous `engine.stop()` contract.
fn start_supervised_run(
    engine: Arc<Engine>,
    task_cfg: TaskConfig,
    is_cancelled: Arc<dyn Fn() -> bool + Send + Sync>,
) -> (Result<u64, EngineError>, CancelWatcher) {
    start_supervised_with_stop_timeout(engine, task_cfg, is_cancelled, None)
}

fn start_supervised_with_stop_timeout(
    engine: Arc<Engine>,
    task_cfg: TaskConfig,
    is_cancelled: Arc<dyn Fn() -> bool + Send + Sync>,
    stop_timeout: Option<Duration>,
) -> (Result<u64, EngineError>, CancelWatcher) {
    let watcher = CancelWatcher::spawn_with_stop_timeout(
        Arc::clone(&engine),
        Arc::clone(&is_cancelled),
        stop_timeout,
    );
    if is_cancelled() {
        return (
            Err(EngineError::Stopped(Some(StopReason::UserRequested))),
            watcher,
        );
    }
    let res = engine.start(task_cfg);
    (res, watcher)
}

fn handle_run_start_error(
    task: CliTask,
    err: EngineError,
    engine: &Engine,
    last_log_seq: &mut u64,
) -> ExitCode {
    match err {
        EngineError::Stopped(reason) => {
            let final_reason = reason.unwrap_or(StopReason::UserRequested);
            println!("startup stopped before running: {final_reason}");
            print_status_snapshot(engine);
            let logs = engine.recent_logs(DEFAULT_LOG_RING_CAPACITY);
            print_incremental_logs(&logs, last_log_seq);
            println!("final_stop_reason: {final_reason}");
            run_exit_code_for_stop_reason(&final_reason)
        }
        other => {
            eprintln!("failed to start task '{}': {other}", task.as_str());
            print_status_snapshot(engine);
            let logs = engine.recent_logs(DEFAULT_LOG_RING_CAPACITY);
            print_incremental_logs(&logs, last_log_seq);
            ExitCode::FAILURE
        }
    }
}

fn resolve_cli_log_base_dir(config_path: &Path) -> PathBuf {
    if let Some(parent) = config_path.parent() {
        if !parent.as_os_str().is_empty() {
            return if parent.is_absolute() {
                parent.to_path_buf()
            } else {
                std::env::current_dir()
                    .unwrap_or_else(|_| PathBuf::from("."))
                    .join(parent)
            };
        }
    }
    std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

fn cmd_run(
    task: CliTask,
    poll_ms: u64,
    max_duration: Option<u64>,
    overrides: RunTaskOverrides,
    config: AppConfig,
    asset_paths: AssetPaths,
    config_path: &Path,
) -> ExitCode {
    let task_cfg = match resolve_run_task_config(task, &config, overrides) {
        Ok(cfg) => cfg,
        Err(err) => {
            eprintln!("invalid run arguments: {err}");
            return ExitCode::FAILURE;
        }
    };

    let cli_ledger = match task {
        CliTask::Pond | CliTask::Coastal => asset_paths
            .ledger_path
            .clone()
            .map(petit_engine::tasks::fishing::FishingLedgerStore::open_read_write),
        CliTask::Cooking => None,
    };
    let engine = Arc::new(
        Engine::new(config.clone(), asset_paths).with_fishing_ledger(cli_ledger.clone()),
    );
    init_tracing(engine.log_ring());

    let mut last_log_seq = 0u64;

    tracing::info!(
        "starting petit-cli run (task={}, estop_vk=0x{:X}, freeze_threshold_ms={})",
        task.as_str(),
        config.estop_vk,
        config.freeze_threshold_ms
    );

    let is_cancelled: Arc<dyn Fn() -> bool + Send + Sync> = Arc::new(is_ctrl_c_requested);
    let (start_res, _cancel_watcher) =
        start_supervised_run(Arc::clone(&engine), task_cfg, Arc::clone(&is_cancelled));

    let run_id = match start_res {
        Ok(id) => id,
        Err(err) => return handle_run_start_error(task, err, &engine, &mut last_log_seq),
    };

    struct FileLogDetachGuard(Arc<petit_engine::runtime::LogRing>);
    impl Drop for FileLogDetachGuard {
        fn drop(&mut self) {
            if let Some(prev) = self.0.set_file_sink(None) {
                prev.flush_and_shutdown();
            }
        }
    }

    let log_base_dir = resolve_cli_log_base_dir(config_path);
    let _file_log_guard = match AssetPaths::resolve_logs_dir(&log_base_dir, &config.logs_dir) {
        Ok(abs_logs_dir) => {
            let writer =
                petit_engine::runtime::FileLogWriter::new(abs_logs_dir, config.log_max_files);
            let _ = engine.log_ring().attach_file_sink_with_replay(writer);
            Some(FileLogDetachGuard(engine.log_ring()))
        }
        Err(err) => {
            eprintln!("warning: file logging disabled ({err})");
            None
        }
    };

    let overlay = petit_engine::platform::OverlayController::new();
    let push_overlay = |status: &EngineStatus| {
        if !config.overlay.enabled {
            return;
        }
        let report = cli_ledger.as_ref().map(|store| {
            let now_ms = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_millis() as u64)
                .unwrap_or(0);
            store.daily_report(now_ms)
        });
        overlay.update(config.overlay.clone(), status.clone(), report, false);
    };

    println!("started run_id={run_id} task={}", task.as_str());
    let initial_status = engine.status_snapshot();
    push_overlay(&initial_status);
    print_status_snapshot(&engine);

    let poll_interval = Duration::from_millis(poll_ms.max(50));
    let started = Instant::now();
    let mut last_poll_print = Instant::now();
    let mut last_overlay_push = Instant::now();

    loop {
        if is_cancelled() {
            println!("Ctrl+C received; stopping engine gracefully...");
            engine.stop();
            break;
        }
        if let Some(secs) = max_duration {
            if started.elapsed() >= Duration::from_secs(secs) {
                println!("max-duration ({secs}s) reached; stopping engine gracefully...");
                engine.stop();
                break;
            }
        }

        let status = engine.status_snapshot();
        let logs = engine.recent_logs(DEFAULT_LOG_RING_CAPACITY);
        print_incremental_logs(&logs, &mut last_log_seq);

        if last_overlay_push.elapsed() >= Duration::from_millis(200) {
            push_overlay(&status);
            last_overlay_push = Instant::now();
        }

        if matches!(status.phase, EnginePhase::Stopped { .. } | EnginePhase::Idle) {
            engine.stop();
            break;
        }

        if last_poll_print.elapsed() >= poll_interval {
            print_status_snapshot(&engine);
            last_poll_print = Instant::now();
        }

        std::thread::sleep(Duration::from_millis(50));
    }

    overlay.request_shutdown_nonblocking();
    let final_status = engine.status_snapshot();
    print_status_snapshot(&engine);
    let final_logs = engine.recent_logs(DEFAULT_LOG_RING_CAPACITY);
    print_incremental_logs(&final_logs, &mut last_log_seq);

    match &final_status.phase {
        EnginePhase::Stopped { run_id, reason } => {
            println!("final_stop_reason (run_id={run_id}): {reason}");
            run_exit_code_for_stop_reason(reason)
        }
        other => {
            println!("final_phase: {other:?}");
            ExitCode::SUCCESS
        }
    }
}

#[cfg(windows)]
fn cmd_record(
    fps: f64,
    duration: u64,
    out_dir: Option<PathBuf>,
    hwnd: Option<isize>,
    title: Option<String>,
    allow_non_16_9: bool,
) -> ExitCode {
    use petit_engine::platform::win_display::{enable_process_pmv2, resolve_target_hwnd};
    use petit_engine::platform::win_wgc::WgcSdrCapturer;

    let log_ring = LogRing::new(DEFAULT_LOG_RING_CAPACITY);
    init_tracing(log_ring);

    let (interval, total_dur) = match validate_record_timing(fps, duration) {
        Ok(v) => v,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::FAILURE;
        }
    };

    let dir = out_dir.unwrap_or_else(|| {
        PathBuf::from("replays").join(format!(
            "{}_{}",
            unix_timestamp_ms(),
            std::process::id()
        ))
    });

    enable_process_pmv2();
    let target = match resolve_target_hwnd(hwnd, title.as_deref()) {
        Ok(t) => t,
        Err(err) => {
            eprintln!("failed to resolve target window: {err}");
            return ExitCode::FAILURE;
        }
    };

    tracing::info!(
        "recording HWND=0x{:X} ('{}', {}x{}) at {fps:.2} fps for {duration}s -> {}",
        target.hwnd,
        target.title,
        target.client_size[0],
        target.client_size[1],
        dir.display()
    );

    let mut recorder = match ReplayRecorder::new(dir.clone()) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::FAILURE;
        }
    };

    let mut capturer = match WgcSdrCapturer::new(target.hwnd, false, !allow_non_16_9) {
        Ok(c) => c,
        Err(err) => {
            eprintln!("failed to initialize WgcSdrCapturer: {err}");
            return ExitCode::FAILURE;
        }
    };

    let started = Instant::now();
    let mut next_sample_at = started;
    let mut recorded_frames: usize = 0;
    let mut last_ts_ms: Option<u64> = None;
    let mut outcome = RecordStopOutcome::Completed;

    while started.elapsed() < total_dur {
        if is_ctrl_c_requested() {
            outcome = RecordStopOutcome::Cancelled;
            break;
        }
        let now = Instant::now();
        if now < next_sample_at {
            let sleep_dur = (next_sample_at - now).min(Duration::from_millis(25));
            std::thread::sleep(sleep_dur);
            continue;
        }

        let remaining = total_dur.saturating_sub(started.elapsed());
        if remaining.is_zero() {
            break;
        }
        let wait_slice = remaining.min(Duration::from_millis(250));
        match capturer.try_capture_next(wait_slice) {
            Ok(Some(frame)) => {
                let raw_ts = started.elapsed().as_millis() as u64;
                let ts_ms = match last_ts_ms {
                    Some(prev) => raw_ts.max(prev.saturating_add(1)),
                    None => raw_ts,
                };
                if let Err(err) = recorder.record_frame(&frame, ts_ms) {
                    eprintln!("recording write failed after {recorded_frames} frames: {err}");
                    outcome = RecordStopOutcome::CaptureError(err);
                    break;
                }
                last_ts_ms = Some(ts_ms);
                recorded_frames += 1;
                match compute_next_sample_at(started, interval, recorded_frames, Instant::now()) {
                    Some(next_at) => next_sample_at = next_at,
                    None => {
                        outcome =
                            RecordStopOutcome::CaptureError("sampling timestamp overflow".into());
                        break;
                    }
                }
            }
            Ok(None) => {}
            Err(err) => {
                eprintln!("capture error after {recorded_frames} frames: {err}");
                outcome = RecordStopOutcome::CaptureError(err.to_string());
                break;
            }
        }
    }

    if recorded_frames == 0 {
        println!(
            "record_outcome: {}\nrecorded_frames: 0\nout_dir: {}",
            outcome.label(),
            dir.display()
        );
        eprintln!("warning: 0 frames captured before recording ended");
        return ExitCode::FAILURE;
    }

    match recorder.finish() {
        Ok((manifest_path, count)) => {
            println!(
                "record_outcome: {}\nrecorded_frames: {count}\nout_dir: {}\nmanifest: {}",
                outcome.label(),
                dir.display(),
                manifest_path.display()
            );
            record_exit_code(&outcome, count)
        }
        Err(err) => {
            eprintln!("failed to finalize manifest.json: {err}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(not(windows))]
fn cmd_record(
    fps: f64,
    duration: u64,
    _out_dir: Option<PathBuf>,
    _hwnd: Option<isize>,
    _title: Option<String>,
    _allow_non_16_9: bool,
) -> ExitCode {
    let log_ring = LogRing::new(DEFAULT_LOG_RING_CAPACITY);
    init_tracing(log_ring);
    if let Err(err) = validate_record_timing(fps, duration) {
        eprintln!("{err}");
        return ExitCode::FAILURE;
    }
    eprintln!(
        "petit-cli record is only supported on Windows 10/11 (WGC SDR capture is unavailable on this OS); use `petit-cli replay` for offline cross-platform playback"
    );
    ExitCode::FAILURE
}

/// Structured per-frame JSONL annotation emitted by `petit-cli replay --task cooking`.
#[derive(Debug, Clone, Serialize)]
struct CookingReplayAnnotation {
    frame_seq: u64,
    captured_at_ms: u64,
    #[serde(flatten)]
    report: CookingFrameReport,
}

/// Structured per-frame JSONL annotation emitted by `petit-cli replay --task pond|coastal`.
#[derive(Debug, Clone, Serialize)]
struct FishingReplayAnnotation {
    frame_seq: u64,
    captured_at_ms: u64,
    task: &'static str,
    #[serde(flatten)]
    report: FishingFrameReport,
}

/// Unified per-frame JSONL annotation output across all `petit-cli replay` tasks.
#[derive(Debug, Clone, Serialize)]
#[serde(untagged)]
enum ReplayAnnotation {
    Cooking(CookingReplayAnnotation),
    Fishing(FishingReplayAnnotation),
}

/// Default per-frame progress stall timeout during offline replay (refreshed after each frame
/// completes so longer recordings with `--load-models` never time out while making progress).
const DEFAULT_REPLAY_PROGRESS_STALL_TIMEOUT: Duration = Duration::from_secs(30);

/// Polling granularity for checking offline replay frame progress against the stall timeout.
const REPLAY_PROGRESS_POLL_SLICE: Duration = Duration::from_millis(50);

/// Bounded grace period to wait for a stalled replay worker to exit after triggering stop +
/// emergency release + frame-source close (R1-5). Prevents permanently wedged workers (e.g.
/// blocked ONNX inference on frame 0 or mid-stream) from hanging `engine.stop()` / `Engine::drop()`.
const REPLAY_STALL_STOP_GRACE: Duration = Duration::from_millis(200);

/// Wait for an offline replay `Engine` to stop, refreshing the stall deadline whenever
/// `replayed_count` advances. If no frame completes for `stall_timeout`, triggers bounded stop
/// (`stop_with_timeout`) and returns an explicit stall timeout error even if the worker is
/// permanently wedged.
fn wait_for_replay_with_progress(
    engine: &Engine,
    replayed_count: &AtomicU64,
    stall_timeout: Duration,
) -> Result<EngineStatus, String> {
    let effective_timeout = stall_timeout.max(Duration::from_millis(1));
    let poll_slice = REPLAY_PROGRESS_POLL_SLICE.min(effective_timeout);
    let mut last_count = replayed_count.load(Ordering::SeqCst);
    let mut last_progress_at = Instant::now();

    loop {
        let elapsed = last_progress_at.elapsed();
        let remaining = effective_timeout.saturating_sub(elapsed);
        let wait = remaining.min(poll_slice);
        if let Some(status) = engine.wait_until_stopped(wait) {
            return Ok(status);
        }
        let current = replayed_count.load(Ordering::SeqCst);
        if current != last_count {
            last_count = current;
            last_progress_at = Instant::now();
        } else if last_progress_at.elapsed() >= effective_timeout {
            let _ = engine.stop_with_timeout(REPLAY_STALL_STOP_GRACE);
            return Err(format!(
                "timed out waiting for offline replay progress (stalled for {:?} after {current} frame(s))",
                effective_timeout
            ));
        }
    }
}

fn run_replay_with_cancel(
    dir: &Path,
    task: CliTask,
    load_models: bool,
    config: AppConfig,
    asset_paths: AssetPaths,
    cancel: CancelFlag,
    per_frame_hook: Option<Arc<dyn Fn(u64) + Send + Sync>>,
) -> Result<(u64, EngineStatus, Vec<LogEntry>, Vec<ReplayAnnotation>), String> {
    run_replay_with_options(
        dir,
        task,
        load_models,
        config,
        asset_paths,
        cancel,
        per_frame_hook,
        true,
        DEFAULT_REPLAY_PROGRESS_STALL_TIMEOUT,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_replay_with_options(
    dir: &Path,
    task: CliTask,
    load_models: bool,
    config: AppConfig,
    asset_paths: AssetPaths,
    cancel: CancelFlag,
    per_frame_hook: Option<Arc<dyn Fn(u64) + Send + Sync>>,
    spawn_watcher: bool,
    stall_timeout: Duration,
) -> Result<(u64, EngineStatus, Vec<LogEntry>, Vec<ReplayAnnotation>), String> {
    if cancel.is_cancelled() {
        return Err("replay cancelled before startup".to_string());
    }

    if load_models && task == CliTask::Cooking {
        return Err(
            "--load-models is forbidden for the 'cooking' task (cooking must never load ONNX models)"
                .to_string(),
        );
    }

    let expected_frames = validate_replay_manifest(dir)?;

    let cooking_vision: Option<Arc<CookingVision>> = if task == CliTask::Cooking {
        let vision = CookingVision::from_templates_dir(&asset_paths.templates_dir)
            .map_err(|e| format!("load cooking vision templates: {e}"))?;
        Some(Arc::new(vision))
    } else {
        None
    };

    let fishing_vision: Option<Arc<FishingVisionBundle>> =
        if matches!(task, CliTask::Pond | CliTask::Coastal) {
            let bundle = FishingVisionBundle::new()
                .map_err(|e| format!("load embedded fishing vision templates: {e}"))?;
            Some(Arc::new(bundle))
        } else {
            None
        };

    let clock = Arc::new(MockClock::new());
    let replay_base_time = clock.now();
    let frames = Arc::new(
        ReplayFrameSource::from_dir_with_cancel(dir, replay_base_time, cancel.as_atomic())
            .map_err(|e| match e {
                PlatformError::ReplayCancelled => "replay cancelled during preload".to_string(),
                other => format!("load replay directory {}: {other}", dir.display()),
            })?,
    );
    if frames.len() != expected_frames {
        return Err(format!(
            "replay source loaded {} frames but manifest declared {expected_frames}",
            frames.len()
        ));
    }

    let first_frame = frames
        .latest_frame()
        .ok_or_else(|| "replay directory contained 0 frames".to_string())?;
    let client_size = [first_frame.width, first_frame.height];
    let initial_epoch = first_frame.geometry_epoch;

    let input = Arc::new(MockInputController::with_window(WindowState {
        hwnd: 1,
        client_origin: [0, 0],
        client_size,
        is_foreground: true,
        is_minimized: false,
        geometry_epoch: initial_epoch,
    }));

    let log_ring = LogRing::new(DEFAULT_LOG_RING_CAPACITY);
    init_tracing(Arc::clone(&log_ring));

    let is_cancelled: Arc<dyn Fn() -> bool + Send + Sync> = {
        let flag = cancel.clone();
        Arc::new(move || flag.is_cancelled())
    };

    let replayed_count = Arc::new(AtomicU64::new(0));
    let runner_count = Arc::clone(&replayed_count);
    let runner_cancel = Arc::clone(&is_cancelled);
    let annotations = Arc::new(Mutex::new(Vec::<ReplayAnnotation>::new()));
    let runner_annotations = Arc::clone(&annotations);
    let task_label = match task {
        CliTask::Cooking => "cooking_replay",
        CliTask::Pond => "pond_replay",
        CliTask::Coastal => "coastal_replay",
    };

    let engine_slot: Arc<OnceLock<Weak<Engine>>> = Arc::new(OnceLock::new());
    let runner_engine = Arc::clone(&engine_slot);

    let runner: TaskRunnerFn = Arc::new(move |task_cfg, ctx, models| {
        if matches!(task_cfg, TaskConfig::Cooking(_)) && models.is_some() {
            return Err(RuntimeError::Other(
                "cooking replay must never load ONNX models".into(),
            ));
        }
        if load_models {
            validate_task_models_match(task_cfg, models)?;
        }
        ctx.set_phase_label(task_label);
        tracing::info!(
            "offline replay started (phase={task_label}, expected_frames={expected_frames}, models={})",
            models.kind_name()
        );

        let trigger_authoritative_cancel = |ctx: &petit_engine::runtime::TaskContext| -> RuntimeError {
            // R2-3: Synchronously invoke `engine.stop()` (self-stop-safe on worker thread) so the
            // authoritative `StopSignal(UserRequested)` is guaranteed active without depending on
            // `CancelWatcher` thread scheduling or fixed sleep polling.
            if !ctx.is_stopped() {
                if let Some(eng) = runner_engine.get().and_then(Weak::upgrade) {
                    eng.stop();
                }
            }
            RuntimeError::Stopped(ctx.stop_reason())
        };

        let mut process_frame = |frame: &Frame| -> Result<(), RuntimeError> {
            if runner_cancel() || ctx.is_stopped() {
                return Err(trigger_authoritative_cancel(ctx));
            }
            let view = FrameView::new(frame)
                .map_err(|e| RuntimeError::Internal(format!("invalid replay frame: {e}")))?;
            let f720 = view.frame_720();
            let captured_at_ms = frame
                .captured_at
                .saturating_duration_since(replay_base_time)
                .as_millis() as u64;
            if let Some(ref vision) = cooking_vision {
                let report = vision.inspect_frame(&view, CookMaxQuality::Blue);
                runner_annotations
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .push(ReplayAnnotation::Cooking(CookingReplayAnnotation {
                        frame_seq: frame.seq,
                        captured_at_ms,
                        report,
                    }));
            } else if let Some(ref bundle) = fishing_vision {
                let mut report = bundle.inspect_frame(&view, None, None, None);
                let reticle_center = report.reticle_template.map(|r| r.center);
                report.models = match models {
                    TaskModels::None => None,
                    TaskModels::Pond(pool) => {
                        let seg =
                            run_inland_seg(&mut pool.inland_seg, f720, InlandSegOptions::default())
                                .map_err(|e| {
                                    RuntimeError::Internal(format!("inland_seg failed: {e}"))
                                })?;
                        let hud = build_fish_hud_mask(f720);
                        let opts = FishDetOptions {
                            hud_mask: Some(&hud),
                            water_mask: Some(&seg.water_mask),
                            max_water_dist_px: Some(28.0),
                            ..Default::default()
                        };
                        let (fishes, lighting) =
                            run_fish_det_with_lighting_norm(&mut pool.fish_det, f720, &opts)
                                .map_err(|e| {
                                    RuntimeError::Internal(format!("fish_det failed: {e}"))
                                })?;
                        let reticle_cls = match reticle_center {
                            Some(pt) => Some(
                                run_reticle_cls(&mut pool.reticle_cls, f720, pt.x as i32, pt.y as i32)
                                    .map_err(|e| {
                                        RuntimeError::Internal(format!("reticle_cls failed: {e}"))
                                    })?,
                            ),
                            None => None,
                        };
                        let bobber_xy = bundle.fishing.detect_inland_bobber(&view, &seg.water_mask);
                        let bobber_ripple = bobber_xy.map(|pt| {
                            bundle
                                .fishing
                                .detect_inland_bobber_ripple(&view, &seg.water_mask, pt)
                        });
                        let gold_fish_count = fishes.iter().filter(|f| f.is_gold).count();
                        let nearest_fish_xy = fishes.first().map(|f| [f.cx, f.cy]);
                        Some(FishingModelSummary {
                            mode: "pond".to_string(),
                            water_px: seg.water_px,
                            white_line_px: Some(seg.white_line_px),
                            soil_px: Some(seg.soil_px),
                            pier_px: None,
                            pier_obstacle: None,
                            fish_count: fishes.len(),
                            gold_fish_count,
                            nearest_fish_xy,
                            bobber_xy,
                            bobber_ripple,
                            reticle_cls,
                            water_lighting: Some(lighting),
                        })
                    }
                    TaskModels::Coastal(pool) => {
                        let seg = run_coastal_seg(
                            &mut pool.coastal_seg,
                            f720,
                            CoastalSegOptions::default(),
                        )
                        .map_err(|e| RuntimeError::Internal(format!("coastal_seg failed: {e}")))?;
                        let pier_obstacle =
                            analyze_pier_obstacle(&seg.pier_mask, f720.width(), f720.height(), 16_000);
                        let hud = build_fish_hud_mask(f720);
                        let opts = FishDetOptions {
                            hud_mask: Some(&hud),
                            water_mask: Some(&seg.ocean_mask),
                            max_water_dist_px: Some(28.0),
                            pier_mask: Some(&seg.pier_mask),
                            ..Default::default()
                        };
                        let (fishes, lighting) =
                            run_fish_det_with_lighting_norm(&mut pool.fish_det, f720, &opts)
                                .map_err(|e| {
                                    RuntimeError::Internal(format!("fish_det failed: {e}"))
                                })?;
                        let reticle_cls = match reticle_center {
                            Some(pt) => Some(
                                run_reticle_cls(&mut pool.reticle_cls, f720, pt.x as i32, pt.y as i32)
                                    .map_err(|e| {
                                        RuntimeError::Internal(format!("reticle_cls failed: {e}"))
                                    })?,
                            ),
                            None => None,
                        };
                        let gold_fish_count = fishes.iter().filter(|f| f.is_gold).count();
                        let nearest_fish_xy = fishes.first().map(|f| [f.cx, f.cy]);
                        Some(FishingModelSummary {
                            mode: "coastal".to_string(),
                            water_px: seg.ocean_px,
                            white_line_px: None,
                            soil_px: None,
                            pier_px: Some(seg.pier_px),
                            pier_obstacle: Some(pier_obstacle),
                            fish_count: fishes.len(),
                            gold_fish_count,
                            nearest_fish_xy,
                            bobber_xy: None,
                            bobber_ripple: None,
                            reticle_cls,
                            water_lighting: Some(lighting),
                        })
                    }
                };
                runner_annotations
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .push(ReplayAnnotation::Fishing(FishingReplayAnnotation {
                        frame_seq: frame.seq,
                        captured_at_ms,
                        task: task.as_str(),
                        report,
                    }));
            }
            let count = runner_count.fetch_add(1, Ordering::SeqCst) + 1;
            tracing::info!(
                "replayed frame #{count}: seq={} raw={}x{} norm={}x{} epoch={}",
                frame.seq,
                frame.width,
                frame.height,
                f720.width(),
                f720.height(),
                frame.geometry_epoch
            );
            if let Some(ref hook) = per_frame_hook {
                hook(count);
            }
            Ok(())
        };

        let mut last_seq = match ctx.latest_frame() {
            Some(first) => {
                process_frame(&first)?;
                first.seq
            }
            None => {
                return Err(RuntimeError::Internal(
                    "replay source became unexpectedly empty".into(),
                ));
            }
        };

        while !ctx.is_stopped() {
            if runner_cancel() {
                return Err(trigger_authoritative_cancel(ctx));
            }
            match ctx.wait_frame_after_seq(last_seq, Duration::from_millis(50)) {
                Ok(next) => {
                    process_frame(&next)?;
                    last_seq = next.seq;
                }
                Err(RuntimeError::Platform(PlatformError::FrozenFrame(_))) => {
                    // ReplayFrameSource reached the end of the recorded sequence.
                    break;
                }
                Err(RuntimeError::Stopped(reason)) => {
                    return Err(RuntimeError::Stopped(reason));
                }
                Err(err) => return Err(err),
            }
        }
        Ok(())
    });

    let backend = Arc::new(ReplayBackend {
        clock,
        frames,
        input,
        client_size,
        load_models,
    });

    let engine = Arc::new(Engine::with_backend(
        config.clone(),
        asset_paths,
        backend,
        log_ring,
        runner,
    ));
    let _ = engine_slot.set(Arc::downgrade(&engine));
    // Offline replay only decodes and visually annotates frames (never emits cooking inputs),
    // so bypass live bag-full/auto_max_batch startup guards while still exercising cooking zero-ONNX.
    let task_cfg = match task {
        CliTask::Cooking => TaskConfig::Cooking(CookingConfig {
            max_rounds: 1,
            max_quality: config.cooking.max_quality,
            auto_max_batch: false,
        }),
        CliTask::Pond | CliTask::Coastal => task.into_task_config(&config),
    };

    let (start_res, _cancel_watcher) = if spawn_watcher {
        let (res, watcher) = start_supervised_with_stop_timeout(
            Arc::clone(&engine),
            task_cfg,
            Arc::clone(&is_cancelled),
            Some(REPLAY_STALL_STOP_GRACE),
        );
        (res, Some(watcher))
    } else {
        let res = if is_cancelled() {
            Err(EngineError::Stopped(Some(StopReason::UserRequested)))
        } else {
            engine.start(task_cfg)
        };
        (res, None)
    };
    if let Err(err) = start_res {
        return Err(format!("engine start failed: {err}"));
    }

    let status = wait_for_replay_with_progress(&engine, &replayed_count, stall_timeout)?;
    let logs = engine.recent_logs(DEFAULT_LOG_RING_CAPACITY);
    let total = replayed_count.load(Ordering::SeqCst);

    if matches!(
        status.phase,
        EnginePhase::Stopped {
            reason: StopReason::Completed,
            ..
        }
    ) && total != expected_frames as u64
    {
        return Err(format!(
            "replay frame count mismatch: processed {total} of {expected_frames} frames"
        ));
    }

    let collected = annotations
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .clone();
    Ok((total, status, logs, collected))
}

fn cmd_replay(
    dir: PathBuf,
    task: CliTask,
    load_models: bool,
    config: AppConfig,
    asset_paths: AssetPaths,
) -> ExitCode {
    match run_replay_with_cancel(
        &dir,
        task,
        load_models,
        config,
        asset_paths,
        CancelFlag::Static(&CTRL_C_REQUESTED),
        None,
    ) {
        Ok((count, status, logs, annotations)) => {
            for ann in &annotations {
                match serde_json::to_string(ann) {
                    Ok(line) => println!("{line}"),
                    Err(err) => eprintln!("failed to serialize replay annotation: {err}"),
                }
            }
            println!("replayed_frames: {count}");
            match serde_json::to_string(&status) {
                Ok(json) => println!("status: {json}"),
                Err(_) => println!("status: {status:?}"),
            }
            println!("recent_logs ({}):", logs.len());
            for entry in &logs {
                println!("  [#{} {}] {}", entry.seq, entry.level, entry.message);
            }
            match status.phase {
                EnginePhase::Stopped {
                    reason: StopReason::Completed,
                    ..
                } => ExitCode::SUCCESS,
                EnginePhase::Stopped {
                    reason: StopReason::UserRequested,
                    ..
                } => {
                    eprintln!("replay cancelled by user");
                    ExitCode::FAILURE
                }
                _ => ExitCode::FAILURE,
            }
        }
        Err(err) => {
            eprintln!("replay failed: {err}");
            ExitCode::FAILURE
        }
    }
}

fn resolve_cli_assets_base_dir(config_path: &Path, exe_dir: Option<&Path>, cwd: &Path) -> PathBuf {
    let abs_cfg = if config_path.is_absolute() {
        config_path.to_path_buf()
    } else {
        cwd.join(config_path)
    };
    if let Some(parent) = abs_cfg.parent().filter(|p| !p.as_os_str().is_empty()) {
        if (abs_cfg.is_file() || parent != cwd) && parent.join("assets").is_dir() {
            return parent.to_path_buf();
        }
    }
    discover_assets_base_dir(exe_dir, cwd)
}

fn absolutize_asset_paths(mut assets: AssetPaths, cwd: &Path) -> AssetPaths {
    if !assets.templates_dir.is_absolute() {
        assets.templates_dir = cwd.join(&assets.templates_dir);
    }
    if !assets.models_dir.is_absolute() {
        assets.models_dir = cwd.join(&assets.models_dir);
    }
    if let Some(ref p) = assets.ort_dylib {
        if !p.is_absolute() {
            assets.ort_dylib = Some(cwd.join(p));
        }
    }
    if let Some(ref p) = assets.calibration_path {
        if !p.is_absolute() {
            assets.calibration_path = Some(cwd.join(p));
        }
    }
    if let Some(ref p) = assets.ledger_path {
        if !p.is_absolute() {
            assets.ledger_path = Some(cwd.join(p));
        }
    }
    assets
}

fn resolve_live_run_assets(
    task: CliTask,
    asset_paths: AssetPaths,
    config_path: &Path,
    cwd: &Path,
) -> Result<(AssetPaths, PathBuf), String> {
    let abs_config_path = if config_path.is_absolute() {
        config_path.to_path_buf()
    } else {
        cwd.join(config_path)
    };
    let live_assets = match task {
        CliTask::Pond | CliTask::Coastal => {
            let with_sidecars = asset_paths
                .try_with_config_path(&abs_config_path)
                .map_err(|e| e.to_string())?;
            absolutize_asset_paths(with_sidecars, cwd)
        }
        CliTask::Cooking => absolutize_asset_paths(asset_paths, cwd),
    };
    Ok((live_assets, abs_config_path))
}

fn main() -> ExitCode {
    install_panic_emergency_hook();
    install_console_ctrl_emergency_handler();
    install_graceful_ctrl_c_handler();

    let cli = Cli::parse();

    let config = match AppConfig::load_or_default(&cli.config) {
        Ok(cfg) => cfg,
        Err(err) => {
            eprintln!("failed to load config {}: {err}", cli.config.display());
            return ExitCode::FAILURE;
        }
    };

    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let abs_config_path = if cli.config.is_absolute() {
        cli.config.clone()
    } else {
        cwd.join(&cli.config)
    };
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf));
    let assets_base_dir = resolve_cli_assets_base_dir(&abs_config_path, exe_dir.as_deref(), &cwd);
    let asset_paths = absolutize_asset_paths(
        AssetPaths::resolve(
            &AssetPathOverrides {
                templates_dir: cli.templates_dir,
                models_dir: cli.models_dir,
                ort_dylib: cli.ort_dylib,
            },
            &assets_base_dir,
        ),
        &cwd,
    );

    match cli.command {
        Commands::Run {
            task,
            poll_ms,
            max_duration,
            max_rounds,
            max_quality,
            no_auto_max_batch,
            max_catches,
            max_duration_min,
            no_catch_timeout_min,
            target_quality,
            patrol_mode,
            route_mode,
            aim_mode,
            no_auto_eat,
        } => {
            // Live fishing runs persist `fishing_calibration.json` and `fishing_ledger.json`
            // atomically beside `petit-kit.json`. Always resolve `abs_config_path` first so both
            // sidecar paths are absolute and ancestor symlink/reparse checks walk from root.
            let (live_assets, resolved_config) =
                match resolve_live_run_assets(task, asset_paths, &cli.config, &cwd) {
                    Ok(pair) => pair,
                    Err(err) => {
                        eprintln!("invalid run configuration: {err}");
                        return ExitCode::FAILURE;
                    }
                };
            cmd_run(
                task,
                poll_ms,
                max_duration,
                RunTaskOverrides {
                    max_rounds,
                    max_quality,
                    no_auto_max_batch,
                    max_catches,
                    max_duration_min,
                    no_catch_timeout_min,
                    target_quality,
                    patrol_mode,
                    route_mode,
                    aim_mode,
                    no_auto_eat,
                },
                config,
                live_assets,
                &resolved_config,
            )
        }
        Commands::Record {
            fps,
            duration,
            out_dir,
            hwnd,
            title,
            allow_non_16_9,
        } => cmd_record(fps, duration, out_dir, hwnd, title, allow_non_16_9),
        Commands::Replay {
            dir,
            task,
            load_models,
        } => cmd_replay(dir, task, load_models, config, asset_paths),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use petit_engine::vision::probe_metrics::verify_uid_mask_zeroed;
    use std::sync::mpsc;
    use std::time::{SystemTime, UNIX_EPOCH};

    struct TempDirGuard(PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn make_temp_dir(tag: &str) -> TempDirGuard {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "petit_cli_test_{tag}_{}_{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("create temp test dir");
        TempDirGuard(dir)
    }

    fn make_synthetic_frame(seq: u64, w: u32, h: u32, fill: [u8; 3], srt: Option<i64>) -> Frame {
        let mut bgr = Vec::with_capacity((w * h * 3) as usize);
        for _ in 0..(w * h) {
            bgr.extend_from_slice(&fill);
        }
        Frame {
            seq,
            captured_at: Instant::now(),
            captured_at_reliable: true,
            system_relative_time_100ns: srt,
            geometry_epoch: 2,
            width: w,
            height: h,
            bgr,
        }
    }

    #[test]
    fn replay_recorder_manifest_roundtrips_with_replay_frame_source_and_masks_uid() {
        let tmp = make_temp_dir("record_roundtrip");
        let mut recorder = ReplayRecorder::new(tmp.0.clone()).expect("init recorder");

        // Record 3 non-zero 1280x720 frames with distinct colors & QPC timestamps.
        let frames = [
            make_synthetic_frame(10, 1280, 720, [20, 40, 200], Some(1_000_000)),
            make_synthetic_frame(11, 1280, 720, [50, 180, 60], Some(3_000_000)),
            make_synthetic_frame(12, 1280, 720, [220, 90, 30], None),
        ];
        recorder.record_frame(&frames[0], 0).unwrap();
        recorder.record_frame(&frames[1], 200).unwrap();
        recorder.record_frame(&frames[2], 400).unwrap();

        let (manifest_path, count) = recorder.finish().expect("write manifest.json");
        assert_eq!(count, 3);
        assert!(manifest_path.is_file());

        // Load back strictly through `ReplayFrameSource::from_dir`.
        let src = ReplayFrameSource::from_dir(&tmp.0).expect("ReplayFrameSource::from_dir");
        assert_eq!(src.len(), 3);

        let f0 = src.latest_frame().expect("frame 0");
        assert_eq!(f0.seq, 10);
        assert_eq!(f0.geometry_epoch, 2);
        assert_eq!(f0.system_relative_time_100ns, Some(1_000_000));
        assert_eq!((f0.width, f0.height), (1280, 720));
        assert_eq!(&f0.bgr[0..3], &[20, 40, 200]);
        assert_eq!(verify_uid_mask_zeroed(&f0.bgr, f0.width, f0.height).1, 0);

        let f1 = src
            .wait_frame_after_seq(f0.seq, Duration::from_millis(50))
            .expect("frame 1");
        assert_eq!(f1.seq, 11);
        assert_eq!(f1.system_relative_time_100ns, Some(3_000_000));
        assert_eq!(&f1.bgr[0..3], &[50, 180, 60]);
        assert_eq!(verify_uid_mask_zeroed(&f1.bgr, f1.width, f1.height).1, 0);
        assert!(f1.captured_at > f0.captured_at);

        let f2 = src
            .wait_frame_after_seq(f1.seq, Duration::from_millis(50))
            .expect("frame 2");
        assert_eq!(f2.seq, 12);
        assert_eq!(f2.system_relative_time_100ns, None);
        assert_eq!(&f2.bgr[0..3], &[220, 90, 30]);
        assert_eq!(verify_uid_mask_zeroed(&f2.bgr, f2.width, f2.height).1, 0);
        assert!(f2.captured_at > f1.captured_at);
    }

    #[test]
    fn replay_recorder_refuses_non_empty_dir_and_preserves_existing_data() {
        let tmp = make_temp_dir("no_overwrite");
        let mut first = ReplayRecorder::new(tmp.0.clone()).expect("first recording into empty dir");
        let f1 = make_synthetic_frame(1, 320, 180, [11, 22, 33], Some(100));
        first.record_frame(&f1, 0).unwrap();
        let (manifest_path, _) = first.finish().unwrap();

        let original_png = fs::read(tmp.0.join("frame_000001.png")).unwrap();
        let original_manifest = fs::read(&manifest_path).unwrap();

        // Second recording into the same directory MUST fail without touching existing files.
        let err = ReplayRecorder::new(tmp.0.clone())
            .err()
            .expect("second recorder must reject non-empty directory");
        assert!(
            err.contains("not empty"),
            "expected non-empty error, got: {err}"
        );
        assert_eq!(fs::read(tmp.0.join("frame_000001.png")).unwrap(), original_png);
        assert_eq!(fs::read(&manifest_path).unwrap(), original_manifest);
    }

    #[test]
    fn record_exit_code_fails_on_capture_error_even_with_partial_frames() {
        assert_eq!(
            record_exit_code(&RecordStopOutcome::Completed, 5),
            ExitCode::SUCCESS
        );
        assert_eq!(
            record_exit_code(&RecordStopOutcome::Completed, 0),
            ExitCode::FAILURE
        );
        assert_eq!(
            record_exit_code(&RecordStopOutcome::Cancelled, 3),
            ExitCode::SUCCESS
        );
        assert_eq!(
            record_exit_code(&RecordStopOutcome::Cancelled, 0),
            ExitCode::FAILURE
        );
        assert_eq!(
            record_exit_code(&RecordStopOutcome::CaptureError("device lost".into()), 3),
            ExitCode::FAILURE
        );
        assert_eq!(
            record_exit_code(&RecordStopOutcome::CaptureError("window closed".into()), 0),
            ExitCode::FAILURE
        );
    }

    #[test]
    fn validate_record_timing_rejects_extreme_fps_and_duration_without_panicking() {
        let (interval, dur) = validate_record_timing(5.0, 5).expect("valid 5fps 5s");
        assert_eq!(interval, Duration::from_millis(200));
        assert_eq!(dur, Duration::from_secs(5));

        for bad_fps in [0.0, -1.0, f64::NAN, f64::INFINITY, 1e-30, 1e-12, 1e12] {
            assert!(
                validate_record_timing(bad_fps, 5).is_err(),
                "expected error for fps={bad_fps}"
            );
        }
        assert!(validate_record_timing(5.0, 0).is_err());
        assert!(validate_record_timing(5.0, u64::MAX).is_err());

        let now = Instant::now();
        assert!(compute_next_sample_at(now, Duration::from_millis(200), 1, now).is_some());
        assert!(compute_next_sample_at(now, Duration::from_secs(u64::MAX / 2), 10, now).is_none());
    }

    #[test]
    fn validate_replay_manifest_rejects_empty_and_non_monotonic_sequences() {
        let empty_dir = make_temp_dir("empty_manifest");
        fs::write(
            empty_dir.0.join("manifest.json"),
            r#"{"version":1,"frames":[]}"#,
        )
        .unwrap();
        let err_empty = validate_replay_manifest(&empty_dir.0).unwrap_err();
        assert!(err_empty.contains("0 frames"), "got: {err_empty}");

        let dup_dir = make_temp_dir("dup_seq_manifest");
        fs::write(
            dup_dir.0.join("manifest.json"),
            r#"{"version":1,"frames":[
                {"file":"frame_000001.png","seq":1,"timestamp_ms":0},
                {"file":"frame_000002.png","seq":1,"timestamp_ms":100},
                {"file":"frame_000003.png","seq":2,"timestamp_ms":200}
            ]}"#,
        )
        .unwrap();
        let err_dup = validate_replay_manifest(&dup_dir.0).unwrap_err();
        assert!(err_dup.contains("non-strictly-increasing"), "got: {err_dup}");
    }

    #[test]
    fn ctrl_c_cancels_startup_foreground_wait_and_disarms_cleanly() {
        struct SlowStartupBackend {
            entered_fg: mpsc::Sender<()>,
            input: Arc<MockInputController>,
        }

        impl EngineBackend for SlowStartupBackend {
            fn clock(&self) -> Arc<dyn Clock> {
                Arc::new(petit_engine::platform::SystemClock)
            }
            fn release_residual_inputs(&self) -> Result<(), PlatformError> {
                Ok(())
            }
            fn preflight(&self) -> Result<PreflightResult, RuntimeError> {
                Ok(PreflightResult {
                    hwnd: 1,
                    client_size: [1280, 720],
                    hdr: HdrStatus {
                        is_hdr: false,
                        is_acm_only: false,
                        white_nits: 203.0,
                    },
                })
            }
            fn ensure_foreground(
                &self,
                _hwnd: isize,
                stop: &StopSignal,
                timeout: Duration,
            ) -> Result<(), RuntimeError> {
                let _ = self.entered_fg.send(());
                if stop.wait_timeout(timeout) {
                    return Err(RuntimeError::Stopped(stop.reason()));
                }
                Ok(())
            }
            fn start_capture_and_safety(
                &self,
                _preflight: &PreflightResult,
                run_id: u64,
                _config: &AppConfig,
                _stop: Arc<StopSignal>,
            ) -> Result<PreparedRun, RuntimeError> {
                self.input.arm(run_id).map_err(RuntimeError::Platform)?;
                Ok(PreparedRun {
                    frames: Arc::new(ReplayFrameSource::from_frames(vec![])),
                    input: Arc::clone(&self.input) as Arc<dyn InputController>,
                    guards: None,
                })
            }
        }

        let (tx, rx) = mpsc::channel();
        let input = Arc::new(MockInputController::new());
        let backend = Arc::new(SlowStartupBackend {
            entered_fg: tx,
            input: Arc::clone(&input),
        });
        let log_ring = LogRing::new(DEFAULT_LOG_RING_CAPACITY);
        let engine = Arc::new(Engine::with_backend(
            AppConfig::default(),
            AssetPaths::default(),
            backend,
            log_ring,
            Arc::new(|_, _, _| Ok(())),
        ));

        let cancelled = Arc::new(AtomicBool::new(false));
        let bg_cancel = Arc::clone(&cancelled);
        let trigger = std::thread::spawn(move || {
            rx.recv_timeout(Duration::from_secs(3))
                .expect("backend should enter ensure_foreground");
            bg_cancel.store(true, Ordering::SeqCst);
        });

        let t0 = Instant::now();
        let (res, _watcher) = start_supervised_run(
            Arc::clone(&engine),
            TaskConfig::Cooking(CookingConfig {
                max_rounds: 1,
                ..Default::default()
            }),
            Arc::new(move || cancelled.load(Ordering::SeqCst)),
        );
        let elapsed = t0.elapsed();
        trigger.join().unwrap();

        assert!(
            matches!(res, Err(EngineError::Stopped(Some(StopReason::UserRequested)))),
            "expected startup cancellation Stopped(UserRequested), got {res:?}"
        );
        assert!(
            elapsed < Duration::from_secs(2),
            "startup cancel should abort promptly (not wait full 5s foreground timeout), took {elapsed:?}"
        );
        assert!(!input.is_armed(), "input must never be armed after cancelled startup");
        assert!(matches!(
            engine.status_snapshot().phase,
            EnginePhase::Stopped {
                reason: StopReason::UserRequested,
                ..
            }
        ));
    }

    #[test]
    fn ctrl_c_cancels_replay_mid_stream_and_stops_with_user_requested() {
        let tmp = make_temp_dir("replay_cancel");
        let mut recorder = ReplayRecorder::new(tmp.0.clone()).unwrap();
        for seq in 1..=5u64 {
            let f = make_synthetic_frame(seq, 320, 180, [40, 80, 120], Some(seq as i64 * 1000));
            recorder.record_frame(&f, seq * 100).unwrap();
        }
        recorder.finish().unwrap();

        let cancelled = Arc::new(AtomicBool::new(false));
        let hook_cancel = Arc::clone(&cancelled);
        let (count, status, _, annotations) = run_replay_with_cancel(
            &tmp.0,
            CliTask::Cooking,
            false,
            AppConfig::default(),
            AssetPaths::default(),
            CancelFlag::Owned(Arc::clone(&cancelled)),
            Some(Arc::new(move |processed| {
                if processed == 2 {
                    hook_cancel.store(true, Ordering::SeqCst);
                }
            })),
        )
        .expect("cancelled replay returns Stopped(UserRequested) status");

        assert_eq!(count, 2, "replay must stop after frame #2 upon Ctrl+C");
        assert_eq!(annotations.len(), 2);
        assert!(
            matches!(
                status.phase,
                EnginePhase::Stopped {
                    reason: StopReason::UserRequested,
                    ..
                }
            ),
            "expected Stopped(UserRequested), got {:?}",
            status.phase
        );
    }

    #[test]
    fn ctrl_c_cancels_replay_deterministically_without_watcher_r2_3() {
        let tmp = make_temp_dir("replay_cancel_no_watcher");
        let mut recorder = ReplayRecorder::new(tmp.0.clone()).unwrap();
        for seq in 1..=5u64 {
            let f = make_synthetic_frame(seq, 320, 180, [40, 80, 120], Some(seq as i64 * 1000));
            recorder.record_frame(&f, seq * 100).unwrap();
        }
        recorder.finish().unwrap();

        // Simulate infinite CancelWatcher scheduling delay by disabling the watcher entirely.
        let cancelled = Arc::new(AtomicBool::new(false));
        let hook_cancel = Arc::clone(&cancelled);
        let (count, status, _, annotations) = run_replay_with_options(
            &tmp.0,
            CliTask::Cooking,
            false,
            AppConfig::default(),
            AssetPaths::default(),
            CancelFlag::Owned(Arc::clone(&cancelled)),
            Some(Arc::new(move |processed| {
                if processed == 2 {
                    hook_cancel.store(true, Ordering::SeqCst);
                }
            })),
            false,
            DEFAULT_REPLAY_PROGRESS_STALL_TIMEOUT,
        )
        .expect("cancelled replay without watcher must still complete cleanly");

        assert_eq!(count, 2);
        assert_eq!(annotations.len(), 2);
        assert!(
            matches!(
                status.phase,
                EnginePhase::Stopped {
                    reason: StopReason::UserRequested,
                    ..
                }
            ),
            "expected authoritative Stopped(UserRequested) even without CancelWatcher, got {:?}",
            status.phase
        );
    }

    #[test]
    fn concurrent_dual_recorders_on_same_empty_dir_reject_second_and_keep_first_intact() {
        let tmp = make_temp_dir("concurrent_recorders");
        let barrier = Arc::new(std::sync::Barrier::new(2));
        let dir_a = tmp.0.clone();
        let dir_b = tmp.0.clone();
        let b_a = Arc::clone(&barrier);
        let b_b = Arc::clone(&barrier);

        let handle_a = std::thread::spawn(move || {
            b_a.wait();
            let mut rec = ReplayRecorder::new(dir_a)?;
            // Hold the directory lock briefly so the sibling thread definitely collides.
            std::thread::sleep(Duration::from_millis(30));
            let f1 = make_synthetic_frame(1, 320, 180, [10, 20, 30], Some(100));
            let f2 = make_synthetic_frame(2, 320, 180, [40, 50, 60], Some(200));
            rec.record_frame(&f1, 0)?;
            rec.record_frame(&f2, 100)?;
            rec.finish()
        });
        let handle_b = std::thread::spawn(move || {
            b_b.wait();
            let mut rec = ReplayRecorder::new(dir_b)?;
            std::thread::sleep(Duration::from_millis(30));
            let f1 = make_synthetic_frame(1, 320, 180, [99, 88, 77], Some(100));
            rec.record_frame(&f1, 0)?;
            rec.finish()
        });

        let res_a = handle_a.join().unwrap();
        let res_b = handle_b.join().unwrap();

        // Exactly one recorder wins exclusive ownership; the other fails immediately.
        assert_ne!(
            res_a.is_ok(),
            res_b.is_ok(),
            "expected exactly one winner (res_a={res_a:?}, res_b={res_b:?})"
        );
        // Lock file must be cleaned up on Drop/finish.
        assert!(
            !tmp.0.join(RECORD_LOCK_FILENAME).exists(),
            "lock file must be removed after recording finishes"
        );

        let src = ReplayFrameSource::from_dir(&tmp.0).expect("winner replay directory must load cleanly");
        if res_a.is_ok() {
            assert_eq!(src.len(), 2);
            assert_eq!(&src.latest_frame().unwrap().bgr[0..3], &[10, 20, 30]);
        } else {
            assert_eq!(src.len(), 1);
            assert_eq!(&src.latest_frame().unwrap().bgr[0..3], &[99, 88, 77]);
        }

        // Also verify save_uid_masked_png_exclusive never truncates an existing file.
        let existing_path = tmp.0.join("frame_000001.png");
        let before = fs::read(&existing_path).unwrap();
        let f_overwrite = make_synthetic_frame(99, 320, 180, [255, 0, 255], None);
        assert!(save_uid_masked_png_exclusive(&existing_path, &f_overwrite).is_err());
        assert_eq!(fs::read(&existing_path).unwrap(), before);
    }

    #[test]
    fn ctrl_c_cancels_replay_before_preload_decodes_frames() {
        let tmp = make_temp_dir("replay_preload_cancel");
        let mut recorder = ReplayRecorder::new(tmp.0.clone()).unwrap();
        let f = make_synthetic_frame(1, 320, 180, [10, 20, 30], None);
        recorder.record_frame(&f, 0).unwrap();
        recorder.finish().unwrap();

        let pre_cancelled = Arc::new(AtomicBool::new(true));
        let err = run_replay_with_cancel(
            &tmp.0,
            CliTask::Cooking,
            false,
            AppConfig::default(),
            AssetPaths::default(),
            CancelFlag::Owned(pre_cancelled),
            None,
        )
        .unwrap_err();
        assert!(err.contains("cancelled"), "expected cancellation error, got: {err}");
    }

    #[test]
    fn run_cli_cooking_overrides_and_rejects_pond_cooking_flags() {
        let cfg = AppConfig::default();

        // `petit-cli run cooking --max-rounds 3 --max-quality purple` keeps default auto_max_batch = true.
        let parsed = Cli::try_parse_from([
            "petit-cli",
            "run",
            "cooking",
            "--max-rounds",
            "3",
            "--max-quality",
            "purple",
        ])
        .expect("parse cooking run flags");
        match parsed.command {
            Commands::Run {
                task,
                max_rounds,
                max_quality,
                no_auto_max_batch,
                ..
            } => {
                assert!(!no_auto_max_batch);
                let tc = resolve_run_task_config(
                    task,
                    &cfg,
                    RunTaskOverrides {
                        max_rounds,
                        max_quality,
                        no_auto_max_batch,
                        ..Default::default()
                    },
                )
                .expect("cooking overrides should succeed");
                match tc {
                    TaskConfig::Cooking(c) => {
                        assert_eq!(c.max_rounds, 3);
                        assert_eq!(c.max_quality, CookMaxQuality::Purple);
                        assert!(c.auto_max_batch);
                    }
                    _ => panic!("expected TaskConfig::Cooking"),
                }
            }
            _ => panic!("expected Commands::Run"),
        }

        // `petit-cli run cooking --no-auto-max-batch` overrides auto_max_batch = false.
        let parsed_no_batch =
            Cli::try_parse_from(["petit-cli", "run", "cooking", "--no-auto-max-batch"])
                .expect("parse cooking --no-auto-max-batch");
        match parsed_no_batch.command {
            Commands::Run {
                task,
                max_rounds,
                max_quality,
                no_auto_max_batch,
                ..
            } => {
                assert!(no_auto_max_batch);
                let tc = resolve_run_task_config(
                    task,
                    &cfg,
                    RunTaskOverrides {
                        max_rounds,
                        max_quality,
                        no_auto_max_batch,
                        ..Default::default()
                    },
                )
                .expect("cooking --no-auto-max-batch should succeed");
                match tc {
                    TaskConfig::Cooking(c) => {
                        assert!(!c.auto_max_batch);
                    }
                    _ => panic!("expected TaskConfig::Cooking"),
                }
            }
            _ => panic!("expected Commands::Run"),
        }

        // `petit-cli run pond` with full pond overrides resolves cleanly.
        let parsed_pond_ok = Cli::try_parse_from([
            "petit-cli",
            "run",
            "pond",
            "--max-catches",
            "12",
            "--max-duration-min",
            "30",
            "--no-catch-timeout-min",
            "4",
            "--target-quality",
            "gold-only",
            "--patrol-mode",
            "water-edge",
            "--route-mode",
            "turnaround",
        ])
        .expect("parse pond run overrides");
        match parsed_pond_ok.command {
            Commands::Run {
                task,
                max_catches,
                max_duration_min,
                no_catch_timeout_min,
                target_quality,
                patrol_mode,
                route_mode,
                ..
            } => {
                let tc = resolve_run_task_config(
                    task,
                    &cfg,
                    RunTaskOverrides {
                        max_catches,
                        max_duration_min,
                        no_catch_timeout_min,
                        target_quality,
                        patrol_mode,
                        route_mode,
                        ..Default::default()
                    },
                )
                .expect("pond overrides should succeed");
                match tc {
                    TaskConfig::PondFishing(p) => {
                        assert_eq!(p.max_catches, 12);
                        assert_eq!(p.max_duration_min, 30);
                        assert_eq!(p.no_catch_timeout_min, 4);
                        assert_eq!(p.target_quality, TargetFishQuality::GoldOnly);
                        assert_eq!(p.patrol_mode, PondPatrolMode::WaterEdge);
                        assert_eq!(p.route_mode, PondRouteMode::Turnaround);
                        assert_eq!(p.aim_mode, PondAimMode::PredictiveFlick);
                    }
                    _ => panic!("expected TaskConfig::PondFishing"),
                }
            }
            _ => panic!("expected Commands::Run"),
        }

        // `petit-cli run pond --aim-mode direct` and `--aim-mode predictive` override `aim_mode`.
        for (raw, expected) in [
            ("direct", PondAimMode::DirectFlick),
            ("predictive", PondAimMode::PredictiveFlick),
        ] {
            let parsed_aim =
                Cli::try_parse_from(["petit-cli", "run", "pond", "--aim-mode", raw])
                    .expect("parse pond --aim-mode");
            match parsed_aim.command {
                Commands::Run { task, aim_mode, .. } => {
                    let tc = resolve_run_task_config(
                        task,
                        &cfg,
                        RunTaskOverrides {
                            aim_mode,
                            ..Default::default()
                        },
                    )
                    .expect("pond --aim-mode should resolve");
                    match tc {
                        TaskConfig::PondFishing(p) => assert_eq!(p.aim_mode, expected),
                        _ => panic!("expected TaskConfig::PondFishing"),
                    }
                }
                _ => panic!("expected Commands::Run"),
            }
        }

        // `petit-cli run pond --no-auto-eat` and `run coastal --no-auto-eat` disable `auto_eat`,
        // while `run cooking --no-auto-eat` MUST fail closed.
        for task_str in ["pond", "coastal"] {
            let parsed_no_eat =
                Cli::try_parse_from(["petit-cli", "run", task_str, "--no-auto-eat"])
                    .expect("parse --no-auto-eat");
            match parsed_no_eat.command {
                Commands::Run {
                    task, no_auto_eat, ..
                } => {
                    assert!(no_auto_eat);
                    let tc = resolve_run_task_config(
                        task,
                        &cfg,
                        RunTaskOverrides {
                            no_auto_eat,
                            ..Default::default()
                        },
                    )
                    .expect("fishing --no-auto-eat must succeed");
                    match tc {
                        TaskConfig::PondFishing(p) => assert!(!p.auto_eat),
                        TaskConfig::CoastalFishing(c) => assert!(!c.auto_eat),
                        _ => panic!("expected fishing TaskConfig"),
                    }
                }
                _ => panic!("expected Commands::Run"),
            }
        }
        let ov_cook_no_eat = RunTaskOverrides {
            no_auto_eat: true,
            ..Default::default()
        };
        let err_cook_no_eat = resolve_run_task_config(CliTask::Cooking, &cfg, ov_cook_no_eat)
            .expect_err("cooking + --no-auto-eat must fail closed");
        assert!(
            err_cook_no_eat.contains("cooking"),
            "unexpected error: {err_cook_no_eat}"
        );
        assert_eq!(
            cmd_run(
                CliTask::Cooking,
                500,
                None,
                ov_cook_no_eat,
                cfg.clone(),
                AssetPaths::default(),
                Path::new("petit-kit.json"),
            ),
            ExitCode::FAILURE
        );

        // Cross-task `--aim-mode` MUST fail closed on both `cooking` and `coastal`.
        for (bad_task, expected_word) in [
            (CliTask::Cooking, "cooking"),
            (CliTask::Coastal, "pond"),
        ] {
            let ov_aim = RunTaskOverrides {
                aim_mode: Some(CliPondAimMode::Direct),
                ..Default::default()
            };
            let err = resolve_run_task_config(bad_task, &cfg, ov_aim)
                .expect_err("cross-task --aim-mode must fail closed");
            assert!(
                err.contains(expected_word),
                "unexpected error for {bad_task:?}: {err}"
            );
            let code = cmd_run(
                bad_task,
                500,
                None,
                ov_aim,
                cfg.clone(),
                AssetPaths::default(),
                Path::new("petit-kit.json"),
            );
            assert_eq!(code, ExitCode::FAILURE);
        }

        // `petit-cli run pond --max-rounds 1` MUST fail validation.
        let parsed_pond_rounds =
            Cli::try_parse_from(["petit-cli", "run", "pond", "--max-rounds", "1"])
                .expect("clap parses pond with option before task validation");
        match parsed_pond_rounds.command {
            Commands::Run {
                task,
                max_rounds,
                max_quality,
                no_auto_max_batch,
                ..
            } => {
                let ov = RunTaskOverrides {
                    max_rounds,
                    max_quality,
                    no_auto_max_batch,
                    ..Default::default()
                };
                let err = resolve_run_task_config(task, &cfg, ov)
                    .expect_err("pond + --max-rounds must be rejected");
                assert!(err.contains("cooking"), "unexpected error: {err}");
                let code = cmd_run(
                    task,
                    500,
                    None,
                    ov,
                    cfg.clone(),
                    AssetPaths::default(),
                    Path::new("petit-kit.json"),
                );
                assert_eq!(code, ExitCode::FAILURE);
            }
            _ => panic!("expected Commands::Run"),
        }

        // `petit-cli run pond --max-quality gold` and `--no-auto-max-batch` MUST also fail validation.
        let err_q = resolve_run_task_config(
            CliTask::Pond,
            &cfg,
            RunTaskOverrides {
                max_quality: Some(CliCookMaxQuality::Gold),
                ..Default::default()
            },
        )
        .expect_err("pond + --max-quality must be rejected");
        assert!(err_q.contains("cooking"), "unexpected error: {err_q}");

        let ov_batch = RunTaskOverrides {
            no_auto_max_batch: true,
            ..Default::default()
        };
        let err_batch = resolve_run_task_config(CliTask::Pond, &cfg, ov_batch)
            .expect_err("pond + --no-auto-max-batch must be rejected");
        assert!(
            err_batch.contains("cooking"),
            "unexpected error: {err_batch}"
        );
        let code_batch = cmd_run(
            CliTask::Pond,
            500,
            None,
            ov_batch,
            cfg.clone(),
            AssetPaths::default(),
            Path::new("petit-kit.json"),
        );
        assert_eq!(code_batch, ExitCode::FAILURE);

        // `petit-cli run cooking` with fishing/pond flags MUST fail validation.
        assert!(resolve_run_task_config(
            CliTask::Cooking,
            &cfg,
            RunTaskOverrides {
                patrol_mode: Some(CliPondPatrolMode::WaterEdge),
                ..Default::default()
            }
        )
        .is_err());

        // `petit-cli run coastal` with cooking-only or pond-only flags MUST fail validation,
        // while plain `petit-cli run coastal` parses into `TaskConfig::CoastalFishing`.
        let parsed_coastal = Cli::try_parse_from(["petit-cli", "run", "coastal"])
            .expect("parse coastal run");
        match parsed_coastal.command {
            Commands::Run { task, .. } => {
                assert_eq!(task, CliTask::Coastal);
                let tc = resolve_run_task_config(task, &cfg, RunTaskOverrides::default())
                    .expect("plain coastal run should resolve");
                assert!(matches!(tc, TaskConfig::CoastalFishing(_)));
            }
            _ => panic!("expected Commands::Run"),
        }
        assert!(resolve_run_task_config(
            CliTask::Coastal,
            &cfg,
            RunTaskOverrides {
                max_rounds: Some(2),
                ..Default::default()
            }
        )
        .unwrap_err()
        .contains("cooking"));
        assert!(resolve_run_task_config(
            CliTask::Coastal,
            &cfg,
            RunTaskOverrides {
                max_quality: Some(CliCookMaxQuality::Purple),
                ..Default::default()
            }
        )
        .unwrap_err()
        .contains("cooking"));
        assert!(resolve_run_task_config(
            CliTask::Coastal,
            &cfg,
            RunTaskOverrides {
                no_auto_max_batch: true,
                ..Default::default()
            }
        )
        .unwrap_err()
        .contains("cooking"));
        assert!(resolve_run_task_config(
            CliTask::Coastal,
            &cfg,
            RunTaskOverrides {
                patrol_mode: Some(CliPondPatrolMode::WhiteLine),
                ..Default::default()
            }
        )
        .unwrap_err()
        .contains("pond"));

        // `petit-cli replay --dir ... --task coastal --load-models` parses `--load-models`.
        let parsed_replay = Cli::try_parse_from([
            "petit-cli",
            "replay",
            "--dir",
            "replays/sample",
            "--task",
            "coastal",
            "--load-models",
        ])
        .expect("parse coastal replay --load-models");
        match parsed_replay.command {
            Commands::Replay {
                task, load_models, ..
            } => {
                assert_eq!(task, CliTask::Coastal);
                assert!(load_models);
            }
            _ => panic!("expected Commands::Replay"),
        }
    }

    #[test]
    fn run_exit_code_matches_stop_reason_contract() {
        assert_eq!(
            run_exit_code_for_stop_reason(&StopReason::Completed),
            ExitCode::SUCCESS
        );
        assert_eq!(
            run_exit_code_for_stop_reason(&StopReason::SafetyStop {
                code: "hq_warning_modal".into(),
                message: "cancelled".into(),
            }),
            ExitCode::SUCCESS
        );
        assert_eq!(
            run_exit_code_for_stop_reason(&StopReason::UserRequested),
            ExitCode::SUCCESS
        );
        assert_eq!(
            run_exit_code_for_stop_reason(&StopReason::Hotkey),
            ExitCode::SUCCESS
        );
        assert_eq!(
            run_exit_code_for_stop_reason(&StopReason::FocusLost),
            ExitCode::SUCCESS
        );

        assert_eq!(
            run_exit_code_for_stop_reason(&StopReason::TaskError("boom".into())),
            ExitCode::FAILURE
        );
        assert_eq!(
            run_exit_code_for_stop_reason(&StopReason::Panic("panic".into())),
            ExitCode::FAILURE
        );
        assert_eq!(
            run_exit_code_for_stop_reason(&StopReason::Frozen),
            ExitCode::FAILURE
        );
        assert_eq!(
            run_exit_code_for_stop_reason(&StopReason::DeviceLost),
            ExitCode::FAILURE
        );
        assert_eq!(
            run_exit_code_for_stop_reason(&StopReason::WindowClosed),
            ExitCode::FAILURE
        );
        assert_eq!(
            run_exit_code_for_stop_reason(&StopReason::GeometryChanged),
            ExitCode::FAILURE
        );

        // R12: Startup-phase EngineError::Stopped(...) must use the exact same exit code mapping.
        let engine = Engine::new(AppConfig::default(), AssetPaths::default());
        let mut last_seq = 0u64;
        for reason in [
            StopReason::Hotkey,
            StopReason::FocusLost,
            StopReason::UserRequested,
            StopReason::Completed,
            StopReason::SafetyStop {
                code: "backpack_full".into(),
                message: "stopped at startup".into(),
            },
        ] {
            assert_eq!(
                handle_run_start_error(
                    CliTask::Cooking,
                    EngineError::Stopped(Some(reason.clone())),
                    &engine,
                    &mut last_seq,
                ),
                ExitCode::SUCCESS,
                "startup Stopped({reason:?}) must exit with SUCCESS"
            );
        }
        for reason in [
            StopReason::Frozen,
            StopReason::WindowClosed,
            StopReason::DeviceLost,
            StopReason::GeometryChanged,
            StopReason::TaskError("startup error".into()),
            StopReason::Panic("startup panic".into()),
        ] {
            assert_eq!(
                handle_run_start_error(
                    CliTask::Cooking,
                    EngineError::Stopped(Some(reason.clone())),
                    &engine,
                    &mut last_seq,
                ),
                ExitCode::FAILURE,
                "startup Stopped({reason:?}) must exit with FAILURE"
            );
        }
        assert_eq!(
            handle_run_start_error(
                CliTask::Cooking,
                EngineError::Internal("auto_max_batch not implemented".into()),
                &engine,
                &mut last_seq,
            ),
            ExitCode::FAILURE
        );
    }

    #[test]
    fn replay_progress_timeout_completes_long_running_multi_frame_playback() {
        let tmp = make_temp_dir("replay_progress_ok");
        let mut recorder = ReplayRecorder::new(tmp.0.clone()).unwrap();
        for seq in 1..=5u64 {
            let f = make_synthetic_frame(seq, 320, 180, [40, 80, 120], Some(seq as i64 * 1000));
            recorder.record_frame(&f, seq * 100).unwrap();
        }
        recorder.finish().unwrap();

        // Each frame sleeps 350 ms (~1.75 s+ total > 1.2 s stall_timeout), so a fixed total timeout
        // of 1.2 s would fail while progress-based timeout refreshes after each frame and preserves
        // all 5 JSONL annotations (margin keeps debug builds under parallel CPU load deterministic).
        let stall_timeout = Duration::from_millis(1_200);
        let started = Instant::now();
        let (count, status, _, annotations) = run_replay_with_options(
            &tmp.0,
            CliTask::Pond,
            false,
            AppConfig::default(),
            AssetPaths::default(),
            CancelFlag::Owned(Arc::new(AtomicBool::new(false))),
            Some(Arc::new(|_processed| {
                std::thread::sleep(Duration::from_millis(350));
            })),
            true,
            stall_timeout,
        )
        .expect("multi-frame replay making steady progress must not time out");

        assert!(
            started.elapsed() >= stall_timeout,
            "total replay duration ({:?}) should exceed single-frame stall timeout ({stall_timeout:?})",
            started.elapsed()
        );
        assert_eq!(count, 5);
        assert_eq!(annotations.len(), 5, "all 5 JSONL annotations must be preserved");
        assert!(matches!(
            status.phase,
            EnginePhase::Stopped {
                reason: StopReason::Completed,
                ..
            }
        ));
    }

    #[test]
    fn replay_progress_timeout_aborts_when_frame_processing_truly_stalls() {
        let tmp = make_temp_dir("replay_progress_stall");
        let mut recorder = ReplayRecorder::new(tmp.0.clone()).unwrap();
        for seq in 1..=5u64 {
            let f = make_synthetic_frame(seq, 320, 180, [40, 80, 120], Some(seq as i64 * 1000));
            recorder.record_frame(&f, seq * 100).unwrap();
        }
        recorder.finish().unwrap();

        let frames_seen = Arc::new(AtomicU64::new(0));
        let hook_seen = Arc::clone(&frames_seen);
        let err = run_replay_with_options(
            &tmp.0,
            CliTask::Pond,
            false,
            AppConfig::default(),
            AssetPaths::default(),
            CancelFlag::Owned(Arc::new(AtomicBool::new(false))),
            Some(Arc::new(move |processed| {
                hook_seen.store(processed, Ordering::SeqCst);
                if processed == 2 {
                    // Simulate a genuinely stalled frame exceeding the 900 ms stall timeout.
                    std::thread::sleep(Duration::from_millis(1_300));
                }
            })),
            true,
            Duration::from_millis(900),
        )
        .expect_err("genuinely stalled replay must time out");

        assert!(
            err.contains("timed out") && err.contains("stalled"),
            "expected progress stall timeout error, got: {err}"
        );
        assert_eq!(
            frames_seen.load(Ordering::SeqCst),
            2,
            "engine.stop() on stall timeout must prevent processing subsequent frames"
        );
    }

    /// PR-9 (Astra R1-5): Both a permanently blocked worker mid-stream (`per_frame_hook` waiting on
    /// an unsignaled channel) AND a permanently blocked worker before frame 1 completes (0 frames
    /// processed) MUST return a bounded stall timeout error AND drop `Engine` without deadlocking,
    /// while disarming inputs cleanly.
    #[test]
    fn pr9_r1_5_permanent_replay_stall_returns_bounded_timeout_without_drop_deadlock() {
        // Case A: Mid-stream permanent block inside `per_frame_hook` (never unblocked until AFTER
        // `run_replay_with_options` + `Engine::drop()` have returned).
        {
            let tmp = make_temp_dir("replay_permanent_stall_mid");
            let mut recorder = ReplayRecorder::new(tmp.0.clone()).unwrap();
            for seq in 1..=4u64 {
                let f = make_synthetic_frame(seq, 320, 180, [40, 80, 120], Some(seq as i64 * 1000));
                recorder.record_frame(&f, seq * 100).unwrap();
            }
            recorder.finish().unwrap();

            let (unblock_tx, unblock_rx) = mpsc::channel::<()>();
            let rx = Arc::new(Mutex::new(unblock_rx));
            let t0 = Instant::now();
            let err = run_replay_with_options(
                &tmp.0,
                CliTask::Cooking,
                false,
                AppConfig::default(),
                AssetPaths::default(),
                CancelFlag::Owned(Arc::new(AtomicBool::new(false))),
                Some(Arc::new(move |processed| {
                    if processed == 1 {
                        // Permanently block until the caller releases after bounded timeout returns.
                        let _ = rx.lock().unwrap().recv();
                    }
                })),
                true,
                Duration::from_millis(600),
            )
            .expect_err("permanently wedged replay worker must return bounded stall timeout error");
            let elapsed = t0.elapsed();

            assert!(
                err.contains("timed out") && err.contains("stalled"),
                "expected stall timeout error, got: {err}"
            );
            assert!(
                elapsed < Duration::from_secs(3),
                "permanent stall must return in bounded time (not hang in Engine::stop/drop), took {elapsed:?}"
            );

            // Release the blocked background test thread cleanly after verifying bounded return.
            let _ = unblock_tx.send(());
        }

        // Case B: Permanent block BEFORE frame 1 completes (`replayed_count == 0`, e.g. wedged
        // first-frame ONNX inference). Verify `wait_for_replay_with_progress` + `Engine::drop()`
        // returns bounded timeout error and disarms inputs.
        {
            let (entered_tx, entered_rx) = mpsc::channel::<()>();
            let (unblock_tx, unblock_rx) = mpsc::channel::<()>();
            let rx = Arc::new(Mutex::new(unblock_rx));

            let clock = Arc::new(MockClock::new());
            let f1 = make_synthetic_frame(1, 320, 180, [10, 20, 30], Some(1000));
            let frames = Arc::new(ReplayFrameSource::from_frames(vec![f1]));
            let input = Arc::new(MockInputController::with_window(WindowState {
                hwnd: 1,
                client_origin: [0, 0],
                client_size: [320, 180],
                is_foreground: true,
                is_minimized: false,
                geometry_epoch: 2,
            }));
            let backend = Arc::new(ReplayBackend {
                clock,
                frames,
                input: Arc::clone(&input),
                client_size: [320, 180],
                load_models: false,
            });
            let replayed = Arc::new(AtomicU64::new(0));
            let engine = Engine::with_backend(
                AppConfig::default(),
                AssetPaths::default(),
                backend,
                LogRing::new(DEFAULT_LOG_RING_CAPACITY),
                Arc::new(move |_, _, _| {
                    let _ = entered_tx.send(());
                    let _ = rx.lock().unwrap().recv();
                    Ok(())
                }),
            );
            engine
                .start(TaskConfig::Cooking(CookingConfig {
                    max_rounds: 1,
                    auto_max_batch: false,
                    ..Default::default()
                }))
                .expect("start wedged first-frame replay engine");
            entered_rx
                .recv_timeout(Duration::from_secs(2))
                .expect("worker must enter permanently blocked first frame");

            let t0 = Instant::now();
            let err = wait_for_replay_with_progress(&engine, &replayed, Duration::from_millis(120))
                .expect_err("wedged frame-0 worker must return stall timeout error");
            drop(engine);
            let elapsed = t0.elapsed();

            assert!(
                err.contains("after 0 frame(s)"),
                "expected 0-frame stall timeout message, got: {err}"
            );
            assert!(
                elapsed < Duration::from_secs(2),
                "frame-0 permanent stall + Engine::drop must stay bounded, took {elapsed:?}"
            );
            assert!(
                !input.is_armed(),
                "bounded timeout stop must still disarm input controller via emergency_release_all"
            );

            // Release the blocked background test thread cleanly after Engine::drop() returned.
            let _ = unblock_tx.send(());
        }
    }

    /// PR-9 (Astra R2-1): When a replay worker is permanently wedged AND Ctrl+C (`CancelFlag`)
    /// fires before the stall timeout elapses, `CancelWatcher` MUST use bounded stop so
    /// `CancelWatcher::drop()` (`join()`) and `Engine::drop()` never deadlock the main thread.
    #[test]
    fn pr9_r2_1_permanent_replay_stall_with_ctrl_c_does_not_deadlock_cancel_watcher() {
        let tmp = make_temp_dir("replay_permanent_stall_ctrl_c");
        let mut recorder = ReplayRecorder::new(tmp.0.clone()).unwrap();
        for seq in 1..=4u64 {
            let f = make_synthetic_frame(seq, 320, 180, [40, 80, 120], Some(seq as i64 * 1000));
            recorder.record_frame(&f, seq * 100).unwrap();
        }
        recorder.finish().unwrap();

        let (entered_tx, entered_rx) = mpsc::channel::<()>();
        let (unblock_tx, unblock_rx) = mpsc::channel::<()>();
        let rx = Arc::new(Mutex::new(unblock_rx));
        let cancelled = Arc::new(AtomicBool::new(false));
        let bg_cancel = Arc::clone(&cancelled);

        // Trigger Ctrl+C right after frame 1 enters its permanent block (well before stall_timeout).
        let trigger = std::thread::spawn(move || {
            entered_rx
                .recv_timeout(Duration::from_secs(3))
                .expect("worker must enter permanently blocked hook");
            bg_cancel.store(true, Ordering::SeqCst);
        });

        let t0 = Instant::now();
        let err = run_replay_with_options(
            &tmp.0,
            CliTask::Cooking,
            false,
            AppConfig::default(),
            AssetPaths::default(),
            CancelFlag::Owned(Arc::clone(&cancelled)),
            Some(Arc::new(move |processed| {
                if processed == 1 {
                    let _ = entered_tx.send(());
                    let _ = rx.lock().unwrap().recv();
                }
            })),
            true,
            Duration::from_millis(500),
        )
        .expect_err("permanently wedged replay with Ctrl+C must still return bounded timeout error");
        let elapsed = t0.elapsed();
        trigger.join().unwrap();

        assert!(
            err.contains("timed out") && err.contains("stalled"),
            "expected stall timeout error, got: {err}"
        );
        assert!(
            elapsed < Duration::from_secs(3),
            "Ctrl+C during permanent replay stall must NOT deadlock CancelWatcher::drop, took {elapsed:?}"
        );

        // Release the blocked background test thread cleanly after verifying bounded return.
        let _ = unblock_tx.send(());
    }

    #[test]
    fn cli_assets_discovery_and_replay_load_models_ort_validation() {
        let ws = make_temp_dir("cli_assets_ort");
        let cfg_dir = ws.0.join("cfg_with_assets");
        fs::create_dir_all(cfg_dir.join("assets")).unwrap();

        // 1. Explicit external config parent with `assets/` wins over `exe_dir/assets` and `cwd/assets`.
        let pkg_exe = ws.0.join("pkg_exe");
        let cwd_with_assets = ws.0.join("cwd_with_assets");
        fs::create_dir_all(pkg_exe.join("assets")).unwrap();
        fs::create_dir_all(cwd_with_assets.join("assets")).unwrap();

        assert_eq!(
            resolve_cli_assets_base_dir(
                &cfg_dir.join("petit-kit.json"),
                Some(&pkg_exe),
                &cwd_with_assets,
            ),
            cfg_dir
        );

        // 1b. Default `--config petit-kit.json` (file absent in cwd) with BOTH `exe_dir/assets` and
        //     `cwd/assets` present -> preserves `exe_dir/assets > cwd/assets` precedence!
        assert_eq!(
            resolve_cli_assets_base_dir(
                Path::new("petit-kit.json"),
                Some(&pkg_exe),
                &cwd_with_assets,
            ),
            pkg_exe
        );

        // 1c. When `cwd/petit-kit.json` actually exists as a file alongside `cwd/assets`, cwd wins.
        fs::write(cwd_with_assets.join("petit-kit.json"), "{}").unwrap();
        assert_eq!(
            resolve_cli_assets_base_dir(
                Path::new("petit-kit.json"),
                Some(&pkg_exe),
                &cwd_with_assets,
            ),
            cwd_with_assets
        );

        // 2. Otherwise delegates to discover_assets_base_dir (e.g. repo root ancestor).
        let repo = ws.0.join("repo");
        fs::create_dir_all(repo.join("assets").join("models")).unwrap();
        fs::create_dir_all(repo.join("engine")).unwrap();
        fs::write(repo.join("engine").join("Cargo.toml"), "[package]\n").unwrap();
        let app_sub = repo.join("app");
        fs::create_dir_all(&app_sub).unwrap();
        assert_eq!(
            resolve_cli_assets_base_dir(Path::new("petit-kit.json"), None, &app_sub),
            repo
        );

        // 3. `replay --load-models` validates `ort_dylib` before starting (rejects 0-byte DLL).
        let replay_dir = ws.0.join("replay_seq");
        let mut rec = ReplayRecorder::new(replay_dir.clone()).unwrap();
        let f = make_synthetic_frame(1, 320, 180, [10, 20, 30], Some(100));
        rec.record_frame(&f, 0).unwrap();
        rec.finish().unwrap();

        let models_dir = ws.0.join("models");
        for spec in petit_engine::vision::onnx_pool::ALL_POND_MODELS {
            let p = models_dir.join(spec.rel_path);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(&p, b"onnx-stub").unwrap();
        }
        let empty_dll = ws.0.join("empty_ort.dll");
        fs::write(&empty_dll, b"").unwrap();
        let err = run_replay_with_cancel(
            &replay_dir,
            CliTask::Pond,
            true,
            AppConfig::default(),
            AssetPaths {
                models_dir,
                ort_dylib: Some(empty_dll),
                ort_dylib_source: petit_engine::runtime::OrtDylibSource::Custom,
                ..AssetPaths::default()
            },
            CancelFlag::Owned(Arc::new(AtomicBool::new(false))),
            None,
        )
        .expect_err("replay --load-models must fail fast on 0-byte ort_dylib");
        assert!(err.contains("empty"), "got: {err}");
    }

    #[test]
    fn resolve_live_run_assets_produces_absolute_sidecar_paths_for_relative_config() {
        let ws = make_temp_dir("cli_abs_sidecars");
        let base = AssetPaths::default();

        // Relative config filename `petit-kit.json` and nested `sub/petit-kit.json` must resolve
        // both `calibration_path` and `ledger_path` to absolute paths under `ws.0`.
        for rel in [Path::new("petit-kit.json"), Path::new("sub/petit-kit.json")] {
            let (assets, abs_cfg) =
                resolve_live_run_assets(CliTask::Pond, base.clone(), rel, &ws.0)
                    .expect("pond live assets should resolve");
            assert!(abs_cfg.is_absolute());
            let cal = assets.calibration_path.expect("calibration_path must be set");
            let ledger = assets.ledger_path.expect("ledger_path must be set");
            assert!(cal.is_absolute(), "calibration_path must be absolute: {cal:?}");
            assert!(ledger.is_absolute(), "ledger_path must be absolute: {ledger:?}");
            assert_eq!(cal.parent(), abs_cfg.parent());
            assert_eq!(ledger.parent(), abs_cfg.parent());
        }

        // Cooking keeps sidecar paths `None`.
        let (cook_assets, _) = resolve_live_run_assets(
            CliTask::Cooking,
            base,
            Path::new("petit-kit.json"),
            &ws.0,
        )
        .expect("cooking live assets should resolve");
        assert!(cook_assets.calibration_path.is_none());
        assert!(cook_assets.ledger_path.is_none());
    }
}

//! Headless CLI (`petit-cli`) for running tasks, recording UID-masked Windows WGC replay
//! sequences, and replaying recorded frame directories offline across platforms.
//!
//! Subcommands:
//! - `run <cooking|pond>`: Runs `Engine::new()` with periodic status & incremental `LogRing`
//!   output and graceful Ctrl+C shutdown (`engine.stop()`).
//! - `record`: Captures a UID-masked PNG frame sequence + `ReplayFrameSource`-compatible
//!   `manifest.json` using `WgcSdrCapturer` (Windows only).
//! - `replay --dir <path> --task <cooking|pond>`: Cross-platform offline replay via
//!   `ReplayFrameSource::from_dir` + `MockInputController` + `Engine::with_backend`.

use clap::{Parser, Subcommand, ValueEnum};
use petit_engine::platform::emergency::{
    install_console_ctrl_emergency_handler, install_panic_emergency_hook,
};
use petit_engine::platform::{
    Clock, Frame, FrameSource, HdrStatus, InputController, MockClock, MockInputController,
    PlatformError, ReplayFrameEntry, ReplayFrameSource, ReplayManifest, WindowState,
};
use petit_engine::runtime::config::DEFAULT_CONFIG_FILENAME;
use petit_engine::runtime::{
    save_uid_masked_png, AppConfig, AssetPathOverrides, AssetPaths, Engine, EngineBackend,
    EnginePhase, LogEntry, LogRing, LogRingLayer, PreflightResult, PreparedRun, RuntimeError,
    StopReason, StopSignal, TaskRunnerFn, DEFAULT_LOG_RING_CAPACITY,
};
use petit_engine::tasks::TaskConfig;
use petit_engine::vision::cv::FrameView;
use petit_engine::vision::onnx_pool::PondModelPool;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;
use tracing_subscriber::EnvFilter;

static CTRL_C_REQUESTED: AtomicBool = AtomicBool::new(false);

fn is_ctrl_c_requested() -> bool {
    CTRL_C_REQUESTED.load(Ordering::SeqCst)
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
            // Handle the first Ctrl+C gracefully so main() can run engine.stop() and print StopReason.
            // A second Ctrl+C falls through to the default handler for immediate termination.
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
}

impl CliTask {
    fn into_task_config(self, config: &AppConfig) -> TaskConfig {
        match self {
            Self::Cooking => TaskConfig::Cooking(config.cooking.clone()),
            Self::Pond => TaskConfig::PondFishing(config.pond.clone()),
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Cooking => "cooking",
            Self::Pond => "pond",
        }
    }
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Run a live Engine task (`cooking` or `pond`) with periodic status/log snapshots and Ctrl+C graceful stop.
    Run {
        /// Task to run (`cooking` never loads ONNX models; `pond` warms up pond ONNX models).
        #[arg(value_enum)]
        task: CliTask,

        /// Status/log polling interval in milliseconds.
        #[arg(long, default_value_t = 500)]
        poll_ms: u64,

        /// Optional automatic stop timeout in seconds (default: run until Ctrl+C or safety stop).
        #[arg(long)]
        max_duration: Option<u64>,
    },

    /// Record a Windows WGC 8-bit SDR PNG sequence with mandatory UID masking and `manifest.json`.
    Record {
        /// Sampling frame rate (frames per second).
        #[arg(long, default_value_t = 5.0)]
        fps: f64,

        /// Recording duration in seconds.
        #[arg(long, default_value_t = 5)]
        duration: u64,

        /// Output directory (default: `replays/<unix_timestamp>`).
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

        /// Task mode to run against the replayed frames (`cooking` or `pond`).
        #[arg(long, value_enum)]
        task: CliTask,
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
fn unix_timestamp_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Cross-platform writer for `ReplayFrameSource::from_dir()`-compatible replay directories.
/// Every recorded frame unconditionally passes through `save_uid_masked_png` before being indexed.
#[cfg_attr(not(windows), allow(dead_code))]
struct ReplayRecorder {
    out_dir: PathBuf,
    entries: Vec<ReplayFrameEntry>,
}

#[cfg_attr(not(windows), allow(dead_code))]
impl ReplayRecorder {
    fn new(out_dir: PathBuf) -> Result<Self, String> {
        fs::create_dir_all(&out_dir)
            .map_err(|e| format!("create output directory {}: {e}", out_dir.display()))?;
        Ok(Self {
            out_dir,
            entries: Vec::new(),
        })
    }

    fn record_frame(&mut self, frame: &Frame, timestamp_ms: u64) -> Result<PathBuf, String> {
        let idx = self.entries.len() + 1;
        let file = format!("frame_{idx:06}.png");
        let path = self.out_dir.join(&file);
        save_uid_masked_png(&path, frame)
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
        fs::write(&manifest_path, json)
            .map_err(|e| format!("write {}: {e}", manifest_path.display()))?;
        Ok((manifest_path, count))
    }
}

/// Offline `EngineBackend` backed by `ReplayFrameSource`, `MockInputController`, and `MockClock`.
struct ReplayBackend {
    clock: Arc<MockClock>,
    frames: Arc<ReplayFrameSource>,
    input: Arc<MockInputController>,
    client_size: [u32; 2],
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

    fn load_models_for_task(
        &self,
        _task: &TaskConfig,
        _asset_paths: &AssetPaths,
    ) -> Result<Option<PondModelPool>, RuntimeError> {
        // Offline replay exercises frame decoding, CV normalization, and Engine supervision
        // without requiring external ONNX weights or runtime DLLs.
        Ok(None)
    }
}

fn cmd_run(
    task: CliTask,
    poll_ms: u64,
    max_duration: Option<u64>,
    config: AppConfig,
    asset_paths: AssetPaths,
) -> ExitCode {
    let engine = Engine::new(config.clone(), asset_paths);
    init_tracing(engine.log_ring());

    let task_cfg = task.into_task_config(&config);
    let mut last_log_seq = 0u64;

    tracing::info!(
        "starting petit-cli run (task={}, estop_vk=0x{:X}, freeze_threshold_ms={})",
        task.as_str(),
        config.estop_vk,
        config.freeze_threshold_ms
    );

    let run_id = match engine.start(task_cfg) {
        Ok(id) => id,
        Err(err) => {
            eprintln!("failed to start task '{}': {err}", task.as_str());
            print_status_snapshot(&engine);
            let logs = engine.recent_logs(DEFAULT_LOG_RING_CAPACITY);
            print_incremental_logs(&logs, &mut last_log_seq);
            return ExitCode::FAILURE;
        }
    };

    println!("started run_id={run_id} task={}", task.as_str());
    print_status_snapshot(&engine);

    let poll_interval = Duration::from_millis(poll_ms.max(50));
    let started = Instant::now();
    let mut last_poll_print = Instant::now();

    loop {
        if is_ctrl_c_requested() {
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

    let final_status = engine.status_snapshot();
    print_status_snapshot(&engine);
    let final_logs = engine.recent_logs(DEFAULT_LOG_RING_CAPACITY);
    print_incremental_logs(&final_logs, &mut last_log_seq);

    match &final_status.phase {
        EnginePhase::Stopped { run_id, reason } => {
            println!("final_stop_reason (run_id={run_id}): {reason}");
            match reason {
                StopReason::TaskError(_) | StopReason::Panic(_) => ExitCode::FAILURE,
                _ => ExitCode::SUCCESS,
            }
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

    if !fps.is_finite() || fps <= 0.0 {
        eprintln!("invalid --fps {fps}: must be a positive finite number");
        return ExitCode::FAILURE;
    }
    if duration == 0 {
        eprintln!("invalid --duration 0: must be >= 1 second");
        return ExitCode::FAILURE;
    }

    let dir = out_dir.unwrap_or_else(|| PathBuf::from("replays").join(unix_timestamp_secs().to_string()));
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

    let mut capturer = match WgcSdrCapturer::new(target.hwnd, false, !allow_non_16_9) {
        Ok(c) => c,
        Err(err) => {
            eprintln!("failed to initialize WgcSdrCapturer: {err}");
            return ExitCode::FAILURE;
        }
    };

    let mut recorder = match ReplayRecorder::new(dir.clone()) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::FAILURE;
        }
    };

    let total_dur = Duration::from_secs(duration);
    let interval = Duration::from_secs_f64(1.0 / fps);
    let started = Instant::now();
    let mut next_sample_at = started;
    let mut recorded_frames: usize = 0;
    let mut last_ts_ms: Option<u64> = None;

    while started.elapsed() < total_dur && !is_ctrl_c_requested() {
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
                    eprintln!("recording failed: {err}");
                    return ExitCode::FAILURE;
                }
                last_ts_ms = Some(ts_ms);
                recorded_frames += 1;
                next_sample_at = (started + interval.mul_f64(recorded_frames as f64))
                    .max(Instant::now());
            }
            Ok(None) => {}
            Err(err) => {
                eprintln!("capture interrupted after {recorded_frames} frames: {err}");
                break;
            }
        }
    }

    match recorder.finish() {
        Ok((manifest_path, count)) => {
            println!(
                "recorded_frames: {count}\nout_dir: {}\nmanifest: {}",
                dir.display(),
                manifest_path.display()
            );
            if count == 0 {
                eprintln!("warning: 0 frames captured before recording ended");
                ExitCode::FAILURE
            } else {
                ExitCode::SUCCESS
            }
        }
        Err(err) => {
            eprintln!("failed to finalize manifest.json: {err}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(not(windows))]
fn cmd_record(
    _fps: f64,
    _duration: u64,
    _out_dir: Option<PathBuf>,
    _hwnd: Option<isize>,
    _title: Option<String>,
    _allow_non_16_9: bool,
) -> ExitCode {
    let log_ring = LogRing::new(DEFAULT_LOG_RING_CAPACITY);
    init_tracing(log_ring);
    eprintln!(
        "petit-cli record is only supported on Windows 10/11 (WGC SDR capture is unavailable on this OS); use `petit-cli replay` for offline cross-platform playback"
    );
    ExitCode::FAILURE
}

fn run_replay(
    dir: &Path,
    task: CliTask,
    config: AppConfig,
    asset_paths: AssetPaths,
) -> Result<(u64, petit_engine::runtime::EngineStatus, Vec<LogEntry>), String> {
    let clock = Arc::new(MockClock::new());
    let frames = Arc::new(
        ReplayFrameSource::from_dir_with_base(dir, clock.now())
            .map_err(|e| format!("load replay directory {}: {e}", dir.display()))?,
    );

    let (client_size, initial_epoch) = frames
        .latest_frame()
        .map(|f| ([f.width, f.height], f.geometry_epoch))
        .unwrap_or(([1280, 720], 1));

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

    let replayed_count = Arc::new(AtomicU64::new(0));
    let runner_count = Arc::clone(&replayed_count);
    let task_label = match task {
        CliTask::Cooking => "cooking_replay",
        CliTask::Pond => "pond_replay",
    };

    let runner: TaskRunnerFn = Arc::new(move |task_cfg, ctx, models| {
        if matches!(task_cfg, TaskConfig::Cooking(_)) {
            debug_assert!(models.is_none(), "cooking replay must never load ONNX models");
        }
        ctx.set_phase_label(task_label);
        tracing::info!("offline replay started (phase={task_label})");

        let process_frame = |frame: &Frame| -> Result<(), RuntimeError> {
            let view = FrameView::new(frame)
                .map_err(|e| RuntimeError::Internal(format!("invalid replay frame: {e}")))?;
            let f720 = view.frame_720();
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
            Ok(())
        };

        let mut last_seq = if let Some(first) = ctx.latest_frame() {
            process_frame(&first)?;
            first.seq
        } else {
            tracing::warn!("replay directory contained 0 frames");
            return Ok(());
        };

        while !ctx.is_stopped() {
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
    });

    let engine = Engine::with_backend(config.clone(), asset_paths, backend, log_ring, runner);
    let task_cfg = task.into_task_config(&config);
    engine
        .start(task_cfg)
        .map_err(|e| format!("engine start failed: {e}"))?;

    let status = engine
        .wait_until_stopped(Duration::from_secs(30))
        .ok_or_else(|| "timed out waiting for offline replay to complete".to_string())?;
    let logs = engine.recent_logs(DEFAULT_LOG_RING_CAPACITY);
    let total = replayed_count.load(Ordering::SeqCst);

    Ok((total, status, logs))
}

fn cmd_replay(dir: PathBuf, task: CliTask, config: AppConfig, asset_paths: AssetPaths) -> ExitCode {
    match run_replay(&dir, task, config, asset_paths) {
        Ok((count, status, logs)) => {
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
                _ => ExitCode::FAILURE,
            }
        }
        Err(err) => {
            eprintln!("replay failed: {err}");
            ExitCode::FAILURE
        }
    }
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

    let asset_paths = AssetPaths::resolve(
        &AssetPathOverrides {
            templates_dir: cli.templates_dir,
            models_dir: cli.models_dir,
            ort_dylib: cli.ort_dylib,
        },
        Path::new("."),
    );

    match cli.command {
        Commands::Run {
            task,
            poll_ms,
            max_duration,
        } => cmd_run(task, poll_ms, max_duration, config, asset_paths),
        Commands::Record {
            fps,
            duration,
            out_dir,
            hwnd,
            title,
            allow_non_16_9,
        } => cmd_record(fps, duration, out_dir, hwnd, title, allow_non_16_9),
        Commands::Replay { dir, task } => cmd_replay(dir, task, config, asset_paths),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use petit_engine::vision::probe_metrics::verify_uid_mask_zeroed;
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
        // Top-left pixel preserves color, bottom-right UID area is 100% zeroed.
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
}

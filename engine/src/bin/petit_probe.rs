//! Stage 0 physical probe CLI (`petit-probe`) with objective OS/WGC telemetry and JSON reports.
//!
//! Subcommands:
//! - `windows`   : List target windows, 16:9 geometry, DPI scale, and DisplayConfig HDR status.
//! - `nsh-watch` : Probe 1 — Objective WGC + DPI monitor for NSH window (black-screen, heartbeat repaint, recovery).
//! - `wgc`       : Probe 2 — WGC 8-bit SDR FPS, auto OS visibility tagging (foreground/occluded/minimized), frame-diff, UID check.
//! - `input`     : Probe 3 — SendInput abs-grid error, WGC-measured 3D rel-turn linearity & return drift, estop latency + GetAsyncKeyState check.
//! - `onnx`      : Probe 4 — `ort` benchmark + concurrent background WGC game FPS delta measurement.

use clap::{Parser, Subcommand, ValueEnum};
use petit_engine::runtime::config::discover_assets_base_dir;
use petit_engine::runtime::{AssetPathOverrides, AssetPaths};
use petit_engine::vision::onnx_pool::{
    create_ort_environment, summarize_latencies, validate_ort_dylib_file,
    validate_pond_model_files, BenchmarkStats, OrtPoolConfig, PondModelPool,
};
use serde::Serialize;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

#[derive(Parser, Debug)]
#[command(
    name = "petit-probe",
    about = "Stage 0 objective physical probe toolkit for petit-kit (Windows + DesktopTwin)"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Inspect visible 《星布谷地》 windows, 16:9 client geometry, DPI, and DisplayConfig HDR state.
    Windows {
        /// Optional case-insensitive title substring filter.
        #[arg(long)]
        title: Option<String>,
        /// Show all visible titled top-level windows instead of matching game windows only.
        #[arg(long)]
        all: bool,
    },

    /// Probe 1: Objectively monitor the NSH window via WGC + DPI (black-screen, heartbeat repaint, occlusion/minimize recovery).
    NshWatch {
        /// Explicit target HWND (decimal or 0x-prefixed hex).
        #[arg(long, value_parser = parse_hwnd)]
        hwnd: Option<isize>,
        /// Title substring of the NSH window (default: "petit-kit").
        #[arg(long, default_value = "petit-kit")]
        title: String,
        /// Backend label recorded in report and used with `--launch` ("win32" or "gpui").
        #[arg(long, default_value = "win32")]
        backend: String,
        /// Automatically launch `nsh run <app_dir>` (with `--target gpui` if backend == gpui) and stop it on exit.
        #[arg(long)]
        launch: bool,
        /// Path to the NSH app directory when `--launch` is set.
        #[arg(long, default_value = "app")]
        app_dir: PathBuf,
        /// Observation duration in seconds.
        #[arg(long, default_value_t = 20)]
        duration: u64,
        /// JSON report output path.
        #[arg(long, default_value = "probe-out/probe1_nsh.json")]
        out: PathBuf,
    },

    /// Probe 2: WGC 8-bit SDR capture FPS, auto OS visibility tagging, frame-diff, freeze detection, and UID-masked sample capture.
    Wgc {
        /// Explicit target HWND (decimal or 0x-prefixed hex).
        #[arg(long, value_parser = parse_hwnd)]
        hwnd: Option<isize>,
        /// Match window by title substring instead of default 《星布谷地》 matcher.
        #[arg(long)]
        title: Option<String>,
        /// Total capture duration in seconds.
        #[arg(long, default_value_t = 30)]
        duration: u64,
        /// Gap threshold (ms) considered a frozen frame stream.
        #[arg(long, default_value_t = 1500)]
        freeze_threshold_ms: u64,
        /// Path to save 1 UID-masked PNG sample frame.
        #[arg(long, default_value = "probe-out/wgc_sample.png")]
        save_sample: Option<PathBuf>,
        /// Allow probing even if DisplayConfig reports HDR (for inspection only; production fails fast).
        #[arg(long)]
        allow_hdr_probe: bool,
        /// Skip 16:9 client aspect ratio enforcement.
        #[arg(long)]
        allow_non_16_9: bool,
        /// JSON report output path.
        #[arg(long, default_value = "probe-out/probe2_wgc.json")]
        out: PathBuf,
    },

    /// Probe 3: SendInput absolute UI precision, WGC-measured 3D turn linearity, and estop latency + OS key-up verification.
    Input {
        /// Explicit target HWND (decimal or 0x-prefixed hex).
        #[arg(long, value_parser = parse_hwnd)]
        hwnd: Option<isize>,
        /// Match window by title substring instead of default 《星布谷地》 matcher.
        #[arg(long)]
        title: Option<String>,
        /// Which input probe mode to run.
        #[arg(long, value_enum)]
        mode: InputProbeMode,
        /// Dry-run for abs-grid: move cursor and measure landing error without clicking.
        #[arg(long)]
        dry_run: bool,
        /// Actually click each point in abs-grid mode (ignored if --dry-run is set).
        #[arg(long)]
        click: bool,
        /// Number of relative mouse steps for rel-turn mode.
        #[arg(long, default_value_t = 12)]
        steps: usize,
        /// Horizontal relative delta per step in rel-turn mode.
        #[arg(long, default_value_t = 40)]
        dx: i32,
        /// Vertical relative delta per step in rel-turn mode.
        #[arg(long, default_value_t = 0)]
        dy: i32,
        /// Pause between relative steps (ms).
        #[arg(long, default_value_t = 80)]
        interval_ms: u64,
        /// After turning forward `steps * dx`, turn back `-steps * dx` to measure return-to-origin residual drift.
        #[arg(long)]
        return_back: bool,
        /// Disable WGC camera-pan measurement during rel-turn (fallback to send timing only).
        #[arg(long)]
        no_wgc_measure: bool,
        /// Global emergency-stop hotkey virtual key code (default 0x79 = F10).
        #[arg(long, default_value_t = 0x79, value_parser = parse_u32_hex_or_dec)]
        estop_vk: u32,
        /// Optional label for estop report (e.g. "hotkey_f10" or "focus_loss").
        #[arg(long)]
        label: Option<String>,
        /// JSON report output path (defaults to `probe-out/probe3_<mode>.json`).
        #[arg(long)]
        out: Option<PathBuf>,
    },

    /// Probe 4: Benchmark `ort` inference on inland_seg + fish_det + reticle_cls with concurrent game WGC FPS tracking.
    Onnx {
        /// Optional directory containing `inland/inland_seg.onnx`, `fish/fish_det.onnx`, `coastal/reticle_cls.onnx` (auto-discovers bundled `assets/models` by default).
        #[arg(long)]
        model_dir: Option<PathBuf>,
        /// Optional explicit path to `onnxruntime.dll` / `libonnxruntime.dylib` (overrides bundled/env `PETIT_ORT_DYLIB`/`ORT_DYLIB_PATH`).
        #[arg(long)]
        ort_dylib: Option<PathBuf>,
        /// Comma-separated intra-op thread counts to sweep (e.g. `1,2,4`).
        #[arg(long, default_value = "1,2,4")]
        threads: String,
        /// Inter-op thread count.
        #[arg(long, default_value_t = 1)]
        inter_threads: usize,
        /// Warmup iterations per model.
        #[arg(long, default_value_t = 5)]
        warmup: usize,
        /// Timed iterations per model.
        #[arg(long, default_value_t = 40)]
        iters: usize,
        /// Enable DirectML execution provider (requires `--features directml` build).
        #[arg(long)]
        dml: bool,
        /// Optional explicit game HWND for concurrent WGC FPS baseline/load tracking on Windows.
        #[arg(long, value_parser = parse_hwnd)]
        hwnd: Option<isize>,
        /// Disable background game WGC FPS tracking.
        #[arg(long)]
        no_watch_game: bool,
        /// Baseline game FPS sampling duration (seconds) before ONNX load starts.
        #[arg(long, default_value_t = 3)]
        baseline_secs: u64,
        /// JSON report output path.
        #[arg(long, default_value = "probe-out/probe4_onnx.json")]
        out: PathBuf,
    },
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
enum InputProbeMode {
    /// Measure absolute cursor positioning accuracy across a 3x3 client grid.
    AbsGrid,
    /// Measure relative 3D camera turn linearity & return-to-origin residual pixel drift via WGC.
    RelTurn,
    /// Hold a key and measure OS hotkey / focus-loss -> emergency_release_all() latency + OS key-up state.
    Estop,
}

fn parse_hwnd(s: &str) -> Result<isize, String> {
    let trimmed = s.trim();
    if let Some(hex) = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
    {
        isize::from_str_radix(hex, 16).map_err(|e| e.to_string())
    } else {
        trimmed.parse::<isize>().map_err(|e| e.to_string())
    }
}

fn parse_u32_hex_or_dec(s: &str) -> Result<u32, String> {
    let trimmed = s.trim();
    if let Some(hex) = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
    {
        u32::from_str_radix(hex, 16).map_err(|e| e.to_string())
    } else {
        trimmed.parse::<u32>().map_err(|e| e.to_string())
    }
}

fn unix_timestamp_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn write_json_report<T: Serialize>(path: &Path, report: &T) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("create report dir {}: {e}", parent.display()))?;
        }
    }
    let json = serde_json::to_string_pretty(report)
        .map_err(|e| format!("serialize report {}: {e}", path.display()))?;
    fs::write(path, json).map_err(|e| format!("write report {}: {e}", path.display()))?;
    println!("JSON report written -> {}", path.display());
    Ok(())
}

#[cfg(windows)]
fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

#[cfg(windows)]
fn mean_and_std(vals: &[f64]) -> (f64, f64) {
    if vals.is_empty() {
        return (0.0, 0.0);
    }
    let mean = vals.iter().sum::<f64>() / vals.len() as f64;
    let var = vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / vals.len() as f64;
    (mean, var.sqrt())
}

fn main() -> ExitCode {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    #[cfg(windows)]
    petit_engine::platform::win_display::enable_process_pmv2();

    let cli = Cli::parse();
    let res = match cli.command {
        Commands::Windows { title, all } => cmd_windows(title.as_deref(), all),
        Commands::NshWatch {
            hwnd,
            title,
            backend,
            launch,
            app_dir,
            duration,
            out,
        } => cmd_nsh_watch(hwnd, &title, &backend, launch, &app_dir, duration, &out),
        Commands::Wgc {
            hwnd,
            title,
            duration,
            freeze_threshold_ms,
            save_sample,
            allow_hdr_probe,
            allow_non_16_9,
            out,
        } => cmd_wgc(
            hwnd,
            title.as_deref(),
            duration,
            freeze_threshold_ms,
            save_sample,
            allow_hdr_probe,
            allow_non_16_9,
            &out,
        ),
        Commands::Input {
            hwnd,
            title,
            mode,
            dry_run,
            click,
            steps,
            dx,
            dy,
            interval_ms,
            return_back,
            no_wgc_measure,
            estop_vk,
            label,
            out,
        } => cmd_input(
            hwnd,
            title.as_deref(),
            mode,
            dry_run,
            click,
            steps,
            dx,
            dy,
            interval_ms,
            return_back,
            no_wgc_measure,
            estop_vk,
            label.as_deref(),
            out.as_deref(),
        ),
        Commands::Onnx {
            model_dir,
            ort_dylib,
            threads,
            inter_threads,
            warmup,
            iters,
            dml,
            hwnd,
            no_watch_game,
            baseline_secs,
            out,
        } => cmd_onnx(
            model_dir.as_deref(),
            ort_dylib.as_deref(),
            &threads,
            inter_threads,
            warmup,
            iters,
            dml,
            hwnd,
            no_watch_game,
            baseline_secs,
            &out,
        ),
    };

    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("ERROR: {msg}");
            ExitCode::FAILURE
        }
    }
}

// ============================================================================
// Probe 4: ONNX (ort) Benchmark + Concurrent Game WGC FPS Impact
// ============================================================================

#[derive(Debug, Serialize)]
struct GameFpsWindowSample {
    duration_secs: f64,
    frames: u64,
    fps: f64,
    p50_gap_ms: f64,
    p95_gap_ms: f64,
    max_gap_ms: f64,
}

#[derive(Debug, Serialize)]
struct OnnxConfigReport {
    ep: String,
    intra_threads: usize,
    inter_threads: usize,
    models: Vec<BenchmarkStats>,
    process_cpu_secs: Option<f64>,
    wall_secs: f64,
    approx_cpu_cores: Option<f64>,
    game_fps_during: Option<GameFpsWindowSample>,
    game_fps_drop_pct: Option<f64>,
}

#[derive(Debug, Serialize)]
struct OnnxProbeReport {
    probe: &'static str,
    timestamp_ms: u64,
    os: &'static str,
    model_dir: String,
    ort_dylib: Option<String>,
    warmup_iters: usize,
    timed_iters: usize,
    game_fps_baseline: Option<GameFpsWindowSample>,
    configs: Vec<OnnxConfigReport>,
}

#[cfg(windows)]
mod game_fps_tracker {
    use super::{percentile, GameFpsWindowSample};
    use petit_engine::platform::win_display::resolve_target_hwnd;
    use petit_engine::platform::win_wgc::WgcSdrCapturer;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};
    use std::thread::{self, JoinHandle};
    use std::time::{Duration, Instant};

    pub struct BackgroundGameFps {
        stop: Arc<AtomicBool>,
        timestamps: Arc<Mutex<Vec<Instant>>>,
        handle: Option<JoinHandle<()>>,
    }

    impl BackgroundGameFps {
        pub fn try_start(explicit_hwnd: Option<isize>) -> Option<Self> {
            let target = resolve_target_hwnd(explicit_hwnd, None).ok()?;
            let stop = Arc::new(AtomicBool::new(false));
            let timestamps = Arc::new(Mutex::new(Vec::<Instant>::new()));
            let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<(), String>>();

            let t_stop = Arc::clone(&stop);
            let t_ts = Arc::clone(&timestamps);
            let hwnd = target.hwnd;
            let handle = thread::Builder::new()
                .name("petit-onnx-game-fps".into())
                .spawn(move || {
                    let mut cap = match WgcSdrCapturer::new(hwnd, true, false) {
                        Ok(c) => {
                            let _ = ready_tx.send(Ok(()));
                            c
                        }
                        Err(e) => {
                            let _ = ready_tx.send(Err(e.to_string()));
                            return;
                        }
                    };
                    while !t_stop.load(Ordering::Relaxed) {
                        if let Ok(Some(frame)) = cap.try_capture_next(Duration::from_millis(50)) {
                            if let Ok(mut guard) = t_ts.lock() {
                                guard.push(frame.captured_at);
                            }
                        }
                    }
                })
                .ok()?;

            match ready_rx.recv_timeout(Duration::from_secs(3)) {
                Ok(Ok(())) => Some(Self {
                    stop,
                    timestamps,
                    handle: Some(handle),
                }),
                _ => {
                    stop.store(true, Ordering::SeqCst);
                    let _ = handle.join();
                    None
                }
            }
        }

        pub fn reset_window(&self) -> Instant {
            if let Ok(mut guard) = self.timestamps.lock() {
                guard.clear();
            }
            Instant::now()
        }

        pub fn snapshot_window(&self, started_at: Instant) -> GameFpsWindowSample {
            let elapsed = started_at.elapsed().as_secs_f64().max(1e-6);
            let ts: Vec<Instant> = self
                .timestamps
                .lock()
                .map(|g| g.clone())
                .unwrap_or_default();
            let mut gaps_ms: Vec<f64> = ts
                .windows(2)
                .map(|w| w[1].saturating_duration_since(w[0]).as_secs_f64() * 1000.0)
                .collect();
            gaps_ms.sort_by(|a, b| a.total_cmp(b));
            GameFpsWindowSample {
                duration_secs: elapsed,
                frames: ts.len() as u64,
                fps: ts.len() as f64 / elapsed,
                p50_gap_ms: percentile(&gaps_ms, 0.50),
                p95_gap_ms: percentile(&gaps_ms, 0.95),
                max_gap_ms: gaps_ms.last().copied().unwrap_or(0.0),
            }
        }
    }

    impl Drop for BackgroundGameFps {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::SeqCst);
            if let Some(h) = self.handle.take() {
                let _ = h.join();
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn cmd_onnx(
    model_dir: Option<&Path>,
    ort_dylib: Option<&Path>,
    threads_csv: &str,
    inter_threads: usize,
    warmup: usize,
    iters: usize,
    use_directml: bool,
    hwnd: Option<isize>,
    no_watch_game: bool,
    baseline_secs: u64,
    out_path: &Path,
) -> Result<(), String> {
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf));
    let base_dir = discover_assets_base_dir(exe_dir.as_deref(), &cwd);
    let assets = AssetPaths::resolve(
        &AssetPathOverrides {
            templates_dir: None,
            models_dir: model_dir.map(Path::to_path_buf),
            ort_dylib: ort_dylib.map(Path::to_path_buf),
        },
        &base_dir,
    );
    let resolved_model_dir = if assets.models_dir.is_absolute() {
        assets.models_dir.clone()
    } else {
        cwd.join(&assets.models_dir)
    };
    let resolved_ort_dylib = assets.ort_dylib.as_deref().map(|p| {
        if p.is_absolute() {
            p.to_path_buf()
        } else {
            cwd.join(p)
        }
    });

    validate_pond_model_files(&resolved_model_dir).map_err(|e| e.to_string())?;
    validate_ort_dylib_file(resolved_ort_dylib.as_deref()).map_err(|e| e.to_string())?;

    let env = create_ort_environment(resolved_ort_dylib.as_deref()).map_err(|e| e.to_string())?;
    let thread_counts: Vec<usize> = if use_directml {
        vec![1]
    } else {
        threads_csv
            .split(',')
            .filter(|s| !s.trim().is_empty())
            .map(|s| {
                s.trim()
                    .parse::<usize>()
                    .map_err(|e| format!("invalid thread count '{s}': {e}"))
            })
            .collect::<Result<Vec<_>, _>>()?
    };

    if thread_counts.is_empty() {
        return Err("at least one thread count is required".into());
    }

    println!("=== Stage 0 Probe 4: ONNX (ort) Benchmark ===");
    println!("model_dir={}", resolved_model_dir.display());
    if let Some(ref dll) = resolved_ort_dylib {
        println!("ort_dylib={}", dll.display());
    }
    println!(
        "ep={}, inter_threads={}, warmup={}, iters={}",
        if use_directml { "DirectML" } else { "CPU" },
        inter_threads,
        warmup,
        iters
    );

    #[cfg(windows)]
    let tracker = if no_watch_game {
        None
    } else {
        let t = game_fps_tracker::BackgroundGameFps::try_start(hwnd);
        if t.is_some() {
            println!("Background WGC game FPS tracker active.");
        } else {
            println!("Background WGC game FPS tracker inactive (game window not found or unavailable).");
        }
        t
    };
    #[cfg(not(windows))]
    let _ = (hwnd, no_watch_game, baseline_secs);

    #[cfg(windows)]
    let game_fps_baseline = if let Some(ref tr) = tracker {
        println!("Measuring {baseline_secs}s baseline game WGC FPS before ONNX load...");
        let t0 = tr.reset_window();
        std::thread::sleep(Duration::from_secs(baseline_secs.max(1)));
        let base = tr.snapshot_window(t0);
        println!(
            "  Baseline game WGC FPS: {:.1} fps (p95_gap={:.1}ms, max_gap={:.1}ms, frames={})",
            base.fps, base.p95_gap_ms, base.max_gap_ms, base.frames
        );
        Some(base)
    } else {
        None
    };
    #[cfg(not(windows))]
    let game_fps_baseline: Option<GameFpsWindowSample> = None;

    let seg_buf = vec![0.5f32; 3 * 288 * 480];
    let fish_buf = vec![0.5f32; 3 * 384 * 640];
    let ret_buf = vec![0.5f32; 3 * 96 * 96];

    let mut config_reports = Vec::new();

    for intra in thread_counts {
        let cfg = OrtPoolConfig {
            intra_threads: intra,
            inter_threads,
            use_directml,
        };
        println!(
            "\n--- Config: EP={} intra_threads={} inter_threads={} ---",
            if use_directml { "DirectML" } else { "CPU" },
            intra,
            inter_threads
        );

        let mut pool = PondModelPool::load(&env, &resolved_model_dir, cfg, warmup)
            .map_err(|e| format!("load models: {e}"))?;

        let mut seg_samples = Vec::with_capacity(iters);
        let mut fish_samples = Vec::with_capacity(iters);
        let mut ret_samples = Vec::with_capacity(iters);
        let mut patrol_samples = Vec::with_capacity(iters);

        #[cfg(windows)]
        let game_win_t0 = tracker.as_ref().map(|tr| tr.reset_window());
        let cpu_t0 = process_cpu_time();
        let wall_t0 = Instant::now();

        for _ in 0..iters {
            seg_samples.push(
                pool.inland_seg
                    .run_nchw_f32(&seg_buf)
                    .map_err(|e| e.to_string())?,
            );
        }
        for _ in 0..iters {
            fish_samples.push(
                pool.fish_det
                    .run_nchw_f32(&fish_buf)
                    .map_err(|e| e.to_string())?,
            );
        }
        for _ in 0..iters {
            ret_samples.push(
                pool.reticle_cls
                    .run_nchw_f32(&ret_buf)
                    .map_err(|e| e.to_string())?,
            );
        }
        for _ in 0..iters {
            let t0 = Instant::now();
            pool.inland_seg
                .run_nchw_f32(&seg_buf)
                .map_err(|e| e.to_string())?;
            pool.fish_det
                .run_nchw_f32(&fish_buf)
                .map_err(|e| e.to_string())?;
            patrol_samples.push(t0.elapsed());
        }

        let wall_elapsed = wall_t0.elapsed();
        let cpu_elapsed =
            process_cpu_time().and_then(|c1| cpu_t0.map(|c0| c1.saturating_sub(c0)));
        #[cfg(windows)]
        let game_fps_during = tracker
            .as_ref()
            .zip(game_win_t0)
            .map(|(tr, t0)| tr.snapshot_window(t0));
        #[cfg(not(windows))]
        let game_fps_during: Option<GameFpsWindowSample> = None;

        let game_fps_drop_pct = match (&game_fps_baseline, &game_fps_during) {
            (Some(base), Some(cur)) if base.fps > 1.0 => {
                Some(((base.fps - cur.fps) / base.fps) * 100.0)
            }
            _ => None,
        };

        let rows = vec![
            summarize_latencies(
                "inland_seg (480x288)".into(),
                cfg,
                pool.inland_seg.load_time,
                pool.inland_seg.warmup_time,
                &seg_samples,
                pool.inland_seg.output_shapes.clone(),
            ),
            summarize_latencies(
                "fish_det (640x384)".into(),
                cfg,
                pool.fish_det.load_time,
                pool.fish_det.warmup_time,
                &fish_samples,
                pool.fish_det.output_shapes.clone(),
            ),
            summarize_latencies(
                "reticle_cls (96x96)".into(),
                cfg,
                pool.reticle_cls.load_time,
                pool.reticle_cls.warmup_time,
                &ret_samples,
                pool.reticle_cls.output_shapes.clone(),
            ),
            summarize_latencies(
                "patrol_combo (seg+fish)".into(),
                cfg,
                pool.inland_seg.load_time + pool.fish_det.load_time,
                pool.inland_seg.warmup_time + pool.fish_det.warmup_time,
                &patrol_samples,
                vec![],
            ),
        ];

        println!(
            "{:<25} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8}",
            "Model", "load_ms", "warm_ms", "mean_ms", "p50_ms", "p95_ms", "max_ms"
        );
        for r in &rows {
            println!(
                "{:<25} {:>8.1} {:>8.1} {:>8.2} {:>8.2} {:>8.2} {:>8.2}",
                r.label, r.load_ms, r.warmup_ms, r.mean_ms, r.p50_ms, r.p95_ms, r.max_ms
            );
        }
        let approx_cores = cpu_elapsed
            .map(|cpu| cpu.as_secs_f64() / wall_elapsed.as_secs_f64().max(1e-6));
        if let (Some(cpu), Some(cores)) = (cpu_elapsed, approx_cores) {
            println!(
                "  Process CPU usage: cpu={:.2}s / wall={:.2}s (~{:.2} logical cores)",
                cpu.as_secs_f64(),
                wall_elapsed.as_secs_f64(),
                cores
            );
        }
        if let Some(ref g) = game_fps_during {
            println!(
                "  Game WGC FPS during bench: {:.1} fps (p95_gap={:.1}ms, drop={:+.1}%)",
                g.fps,
                g.p95_gap_ms,
                game_fps_drop_pct.unwrap_or(0.0)
            );
        }

        config_reports.push(OnnxConfigReport {
            ep: if use_directml {
                "DirectML".into()
            } else {
                "CPU".into()
            },
            intra_threads: intra,
            inter_threads,
            models: rows,
            process_cpu_secs: cpu_elapsed.map(|d| d.as_secs_f64()),
            wall_secs: wall_elapsed.as_secs_f64(),
            approx_cpu_cores: approx_cores,
            game_fps_during,
            game_fps_drop_pct,
        });
    }

    let report = OnnxProbeReport {
        probe: "stage0_probe4_onnx",
        timestamp_ms: unix_timestamp_ms(),
        os: std::env::consts::OS,
        model_dir: resolved_model_dir.display().to_string(),
        ort_dylib: resolved_ort_dylib.map(|p| p.display().to_string()),
        warmup_iters: warmup,
        timed_iters: iters,
        game_fps_baseline,
        configs: config_reports,
    };
    write_json_report(out_path, &report)
}

fn process_cpu_time() -> Option<Duration> {
    #[cfg(windows)]
    {
        use windows::Win32::Foundation::FILETIME;
        use windows::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes};
        let mut create = FILETIME::default();
        let mut exit = FILETIME::default();
        let mut kernel = FILETIME::default();
        let mut user = FILETIME::default();
        unsafe {
            GetProcessTimes(
                GetCurrentProcess(),
                &mut create,
                &mut exit,
                &mut kernel,
                &mut user,
            )
        }
        .ok()?;
        let to_100ns = |ft: FILETIME| -> u64 {
            ((u64::from(ft.dwHighDateTime)) << 32) | u64::from(ft.dwLowDateTime)
        };
        let total_100ns = to_100ns(kernel).saturating_add(to_100ns(user));
        Some(Duration::from_nanos(total_100ns.saturating_mul(100)))
    }
    #[cfg(not(windows))]
    {
        None
    }
}

// ============================================================================
// Windows-only Probes: windows, nsh-watch (Probe 1), wgc (Probe 2), input (Probe 3)
// ============================================================================

#[cfg(windows)]
fn cmd_windows(title: Option<&str>, include_all: bool) -> Result<(), String> {
    use petit_engine::platform::win_display::{check_uipi_for_window, enumerate_windows};

    let wins = enumerate_windows(title, include_all);
    if wins.is_empty() {
        println!("No matching visible windows found.");
        return Ok(());
    }
    println!(
        "{:<12} {:<5} {:<12} {:<9} {:<5} {:<16} {:<12} {}",
        "HWND", "GAME", "CLIENT_SIZE", "DPI", "16:9", "HDR", "UIPI", "TITLE (CLASS)"
    );
    for w in wins {
        let hdr_str = if w.hdr.is_hdr {
            format!("HDR({:.0}nit)", w.hdr.white_nits)
        } else if w.hdr.is_acm_only {
            format!("SDR/ACM({:.0})", w.hdr.white_nits)
        } else {
            format!("SDR({:.0})", w.hdr.white_nits)
        };
        let scale_pct = ((w.dpi as f64 / 96.0) * 100.0).round() as u32;
        let uipi = check_uipi_for_window(w.hwnd);
        let uipi_str = if uipi.send_input_blocked_by_uipi {
            "BLOCKED!"
        } else {
            "OK"
        };
        println!(
            "0x{:08X}   {:<5} {:>4}x{:<7} {:>3}({:>3}%) {:<5} {:<16} {:<12} {} [{}]{}{}",
            w.hwnd,
            if w.is_game_match { "YES" } else { "-" },
            w.client_size[0],
            w.client_size[1],
            w.dpi,
            scale_pct,
            if w.is_16_9 { "OK" } else { "NO" },
            hdr_str,
            uipi_str,
            w.title,
            w.class_name,
            if w.is_foreground { " [FG]" } else { "" },
            if w.is_minimized { " [MIN]" } else { "" },
        );
    }
    Ok(())
}

#[cfg(not(windows))]
fn cmd_windows(_title: Option<&str>, _include_all: bool) -> Result<(), String> {
    Err("`windows` probe requires Windows 10/11 (run on Windows inside DesktopTwin)".into())
}

#[cfg(windows)]
fn cmd_nsh_watch(
    hwnd: Option<isize>,
    title: &str,
    backend: &str,
    launch: bool,
    app_dir: &Path,
    duration_secs: u64,
    out_path: &Path,
) -> Result<(), String> {
    use petit_engine::platform::win_display::{
        classify_window_visibility, query_window_dpi, resolve_target_hwnd, WindowVisibility,
    };
    use petit_engine::platform::win_wgc::WgcSdrCapturer;
    use petit_engine::vision::probe_metrics::{analyze_frame_luma, mean_abs_diff_bgr, FrameLumaStats};
    use std::process::{Child, Command, Stdio};
    use std::thread;

    struct ChildGuard(Option<Child>);
    impl Drop for ChildGuard {
        fn drop(&mut self) {
            if let Some(mut c) = self.0.take() {
                let _ = c.kill();
                let _ = c.wait();
            }
        }
    }

    #[derive(Debug, Serialize)]
    struct NshSecondSample {
        sec: f64,
        visibility: WindowVisibility,
        frames_arrived: u64,
        dpi: u32,
        dpi_scale_pct: u32,
        luma: Option<FrameLumaStats>,
        diff_from_prev_sec: Option<f64>,
        repaint_detected: bool,
    }

    #[derive(Debug, Serialize)]
    struct NshRecoveryEvent {
        sec: f64,
        from: WindowVisibility,
        to: WindowVisibility,
        post_recovery_black_screen: Option<bool>,
        post_recovery_repaint_detected: Option<bool>,
    }

    #[derive(Debug, Serialize)]
    struct NshProbeReport {
        probe: &'static str,
        timestamp_ms: u64,
        backend: String,
        launched_by_probe: bool,
        nsh_log_path: Option<String>,
        nsh_log_error_lines: Vec<String>,
        hwnd_hex: String,
        title: String,
        class_name: String,
        initial_client_size: [u32; 2],
        initial_dpi: u32,
        initial_dpi_scale_pct: u32,
        any_foreground_black_screen: bool,
        foreground_seconds: usize,
        foreground_repaint_seconds: usize,
        recoveries: Vec<NshRecoveryEvent>,
        timeline: Vec<NshSecondSample>,
    }

    let mut _child_guard = ChildGuard(None);
    let mut nsh_log_path: Option<PathBuf> = None;

    if launch {
        let log_path = out_path
            .parent()
            .unwrap_or_else(|| Path::new("probe-out"))
            .join(format!("nsh_{backend}_auto.log"));
        if let Some(parent) = log_path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let log_file = fs::File::create(&log_path)
            .map_err(|e| format!("create nsh log {}: {e}", log_path.display()))?;
        let log_err = log_file
            .try_clone()
            .map_err(|e| format!("clone nsh log handle: {e}"))?;

        let mut cmd = Command::new("nsh");
        cmd.arg("run").arg(app_dir);
        if backend.eq_ignore_ascii_case("gpui") {
            cmd.arg("--target").arg("gpui");
        }
        cmd.stdout(Stdio::from(log_file))
            .stderr(Stdio::from(log_err));

        println!(
            "Launching NSH ({backend}) from {} (log -> {})...",
            app_dir.display(),
            log_path.display()
        );
        let child = cmd
            .spawn()
            .map_err(|e| format!("failed to spawn `nsh run`: {e}"))?;
        _child_guard = ChildGuard(Some(child));
        nsh_log_path = Some(log_path);

        // Wait up to 20s for the NSH window to appear.
        let wait_deadline = Instant::now() + Duration::from_secs(20);
        let mut found = false;
        while Instant::now() < wait_deadline {
            if resolve_target_hwnd(hwnd, Some(title)).is_ok() {
                found = true;
                break;
            }
            thread::sleep(Duration::from_millis(250));
        }
        if !found {
            return Err(format!(
                "timed out waiting 20s for NSH window matching title '{title}'"
            ));
        }
        // Let initial render settle briefly before WGC attaches.
        thread::sleep(Duration::from_millis(500));
    }

    let target = resolve_target_hwnd(hwnd, Some(title))?;
    let initial_dpi = query_window_dpi(target.hwnd);
    let initial_scale = ((initial_dpi as f64 / 96.0) * 100.0).round() as u32;
    println!("=== Stage 0 Probe 1: NSH Objective Monitor ({backend}) ===");
    println!(
        "Target: HWND=0x{:X} title='{}' class='{}' size={}x{} dpi={} ({}%)",
        target.hwnd,
        target.title,
        target.class_name,
        target.client_size[0],
        target.client_size[1],
        initial_dpi,
        initial_scale
    );
    println!(
        "Monitoring for {duration_secs}s. During this window, occlude NSH behind the game, minimize & restore it, and leave/re-enter DesktopTwin."
    );

    let mut cap = WgcSdrCapturer::new(target.hwnd, true, false).map_err(|e| e.to_string())?;
    let start = Instant::now();
    let deadline = start + Duration::from_secs(duration_secs);

    let mut timeline = Vec::new();
    let mut recoveries: Vec<NshRecoveryEvent> = Vec::new();
    let mut prev_sec_bgr: Option<(u32, u32, Vec<u8>)> = None;
    let mut last_vis = classify_window_visibility(target.hwnd);
    let mut pending_recovery_idx: Option<usize> = None;

    let mut sec_start = Instant::now();
    let mut sec_frames = 0u64;
    let mut sec_latest_frame: Option<(u32, u32, Vec<u8>)> = None;

    while Instant::now() < deadline {
        if let Ok(Some(frame)) = cap.try_capture_next(Duration::from_millis(80)) {
            sec_frames += 1;
            sec_latest_frame = Some((frame.width, frame.height, frame.bgr));
        }

        if sec_start.elapsed() >= Duration::from_secs(1) {
            let sec = start.elapsed().as_secs_f64();
            let vis = classify_window_visibility(target.hwnd);
            let dpi = query_window_dpi(target.hwnd);
            let scale_pct = ((dpi as f64 / 96.0) * 100.0).round() as u32;

            let luma = sec_latest_frame
                .as_ref()
                .map(|(w, h, bgr)| analyze_frame_luma(bgr, *w, *h));
            let diff = match (&prev_sec_bgr, &sec_latest_frame) {
                (Some((pw, ph, pb)), Some((cw, ch, cb))) if pw == cw && ph == ch => {
                    mean_abs_diff_bgr(pb, cb)
                }
                _ => None,
            };
            let repaint_detected = diff.is_some_and(|d| d > 0.05);

            if last_vis != WindowVisibility::Foreground && vis == WindowVisibility::Foreground {
                recoveries.push(NshRecoveryEvent {
                    sec,
                    from: last_vis,
                    to: vis,
                    post_recovery_black_screen: luma.map(|l| l.is_black_screen),
                    post_recovery_repaint_detected: Some(repaint_detected),
                });
                pending_recovery_idx = Some(recoveries.len() - 1);
            } else if let Some(idx) = pending_recovery_idx.take() {
                if vis == WindowVisibility::Foreground {
                    if let Some(ev) = recoveries.get_mut(idx) {
                        ev.post_recovery_black_screen = luma.map(|l| l.is_black_screen);
                        ev.post_recovery_repaint_detected = Some(repaint_detected);
                    }
                }
            }

            println!(
                "t={:>5.1}s | state={:<10} | frames={:>3} | dpi={:>3}% | black={} | luma={:>5.1} | diff={:>5.2} | repaint={}",
                sec,
                format!("{vis:?}"),
                sec_frames,
                scale_pct,
                luma.map(|l| l.is_black_screen).unwrap_or(false),
                luma.map(|l| l.mean_luma).unwrap_or(0.0),
                diff.unwrap_or(0.0),
                repaint_detected
            );

            timeline.push(NshSecondSample {
                sec,
                visibility: vis,
                frames_arrived: sec_frames,
                dpi,
                dpi_scale_pct: scale_pct,
                luma,
                diff_from_prev_sec: diff,
                repaint_detected,
            });

            if sec_latest_frame.is_some() {
                prev_sec_bgr = sec_latest_frame.take();
            }
            last_vis = vis;
            sec_frames = 0;
            sec_start = Instant::now();
        }
    }

    // Stop child before reading its log so buffered output flushes cleanly.
    drop(_child_guard);
    let nsh_log_error_lines = nsh_log_path
        .as_ref()
        .and_then(|p| fs::read_to_string(p).ok())
        .map(|txt| {
            txt.lines()
                .filter(|line| {
                    let lo = line.to_ascii_lowercase();
                    lo.contains("error") || lo.contains("panic") || lo.contains("failed")
                })
                .map(ToString::to_string)
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();

    let fg_rows: Vec<&NshSecondSample> = timeline
        .iter()
        .filter(|r| r.visibility == WindowVisibility::Foreground)
        .collect();
    let any_fg_black = fg_rows
        .iter()
        .any(|r| r.luma.is_some_and(|l| l.is_black_screen));
    let fg_repaint_secs = fg_rows.iter().filter(|r| r.repaint_detected).count();

    let report = NshProbeReport {
        probe: "stage0_probe1_nsh",
        timestamp_ms: unix_timestamp_ms(),
        backend: backend.to_string(),
        launched_by_probe: launch,
        nsh_log_path: nsh_log_path.map(|p| p.display().to_string()),
        nsh_log_error_lines,
        hwnd_hex: format!("0x{:X}", target.hwnd),
        title: target.title,
        class_name: target.class_name,
        initial_client_size: target.client_size,
        initial_dpi,
        initial_dpi_scale_pct: initial_scale,
        any_foreground_black_screen: any_fg_black,
        foreground_seconds: fg_rows.len(),
        foreground_repaint_seconds: fg_repaint_secs,
        recoveries,
        timeline,
    };
    write_json_report(out_path, &report)
}

#[cfg(not(windows))]
fn cmd_nsh_watch(
    _hwnd: Option<isize>,
    _title: &str,
    _backend: &str,
    _launch: bool,
    _app_dir: &Path,
    _duration: u64,
    _out_path: &Path,
) -> Result<(), String> {
    Err("`nsh-watch` probe requires Windows 10/11 (run on Windows inside DesktopTwin)".into())
}

#[cfg(windows)]
#[allow(clippy::too_many_arguments)]
fn cmd_wgc(
    hwnd: Option<isize>,
    title: Option<&str>,
    duration_secs: u64,
    freeze_threshold_ms: u64,
    save_sample: Option<PathBuf>,
    allow_hdr_probe: bool,
    allow_non_16_9: bool,
    out_path: &Path,
) -> Result<(), String> {
    use petit_engine::game::ClientRect;
    use petit_engine::platform::win_display::{
        classify_window_visibility, query_window_dpi, resolve_target_hwnd, WindowVisibility,
    };
    use petit_engine::platform::win_wgc::WgcSdrCapturer;
    use petit_engine::platform::HdrStatus;
    use petit_engine::runtime::save_uid_masked_png;
    use petit_engine::vision::probe_metrics::{
        analyze_frame_luma, mean_abs_diff_bgr, FrameLumaStats,
    };
    use std::collections::BTreeMap;

    #[derive(Debug, Serialize)]
    struct WgcSecondSample {
        sec: f64,
        visibility: WindowVisibility,
        fps: u64,
        p95_gap_ms: f64,
        max_gap_ms: f64,
        mean_frame_diff: f64,
        duplicate_frames: u64,
        width: u32,
        height: u32,
        geometry_epoch: u64,
    }

    #[derive(Debug, Serialize)]
    struct WgcStateSummary {
        seconds: usize,
        total_frames: u64,
        avg_fps: f64,
        avg_frame_diff: f64,
        duplicate_frames: u64,
        zero_fps_seconds: usize,
    }

    #[derive(Debug, Serialize)]
    struct WgcSampleAudit {
        path: String,
        luma: FrameLumaStats,
        uid_mask_rect: ClientRect,
        uid_mask_verified_zero: bool,
    }

    #[derive(Debug, Serialize)]
    struct WgcProbeReport {
        probe: &'static str,
        timestamp_ms: u64,
        hwnd_hex: String,
        title: String,
        class_name: String,
        dpi: u32,
        dpi_scale_pct: u32,
        client_size: [u32; 2],
        is_16_9: bool,
        hdr: HdrStatus,
        duration_secs: u64,
        freeze_threshold_ms: u64,
        total_frames: u64,
        avg_fps: f64,
        p50_gap_ms: f64,
        p95_gap_ms: f64,
        max_gap_ms: f64,
        freeze_events: u64,
        sample_audit: Option<WgcSampleAudit>,
        by_state: BTreeMap<String, WgcStateSummary>,
        timeline: Vec<WgcSecondSample>,
    }

    let target = resolve_target_hwnd(hwnd, title)?;
    let dpi = query_window_dpi(target.hwnd);
    let dpi_scale_pct = ((dpi as f64 / 96.0) * 100.0).round() as u32;
    println!("=== Stage 0 Probe 2: WGC 8-bit SDR Capture ===");
    println!(
        "Target: HWND=0x{:X} title='{}' class='{}' client={}x{} dpi={}({}%) 16:9={} hdr={:?}",
        target.hwnd,
        target.title,
        target.class_name,
        target.client_size[0],
        target.client_size[1],
        dpi,
        dpi_scale_pct,
        target.is_16_9,
        target.hdr
    );

    let mut cap = WgcSdrCapturer::new(target.hwnd, allow_hdr_probe, !allow_non_16_9)
        .map_err(|e| e.to_string())?;
    let hdr_status = cap.hdr_status();
    println!(
        "WGC started (BGRA8 SDR). HDR check: is_hdr={} is_acm_only={} white_nits={:.1}",
        hdr_status.is_hdr, hdr_status.is_acm_only, hdr_status.white_nits
    );
    println!(
        "Sampling for {duration_secs}s (freeze_threshold={freeze_threshold_ms}ms). Auto-tagging Foreground / Occluded / Minimized:"
    );

    let start = Instant::now();
    let deadline = start + Duration::from_secs(duration_secs);
    let freeze_threshold = Duration::from_millis(freeze_threshold_ms);

    let mut total_frames: u64 = 0;
    let mut freeze_events: u64 = 0;
    let mut in_freeze = false;
    let mut sample_audit: Option<WgcSampleAudit> = None;

    let mut last_frame_at = Instant::now();
    let mut prev_bgr: Option<Vec<u8>> = None;
    let mut sec_start = Instant::now();
    let mut sec_frames: u64 = 0;
    let mut sec_gaps_ms: Vec<f64> = Vec::new();
    let mut sec_diffs: Vec<f64> = Vec::new();
    let mut sec_dup_frames: u64 = 0;
    let mut all_gaps_ms: Vec<f64> = Vec::new();
    let mut last_dims = (target.client_size[0], target.client_size[1]);
    let mut last_epoch = 1u64;
    let mut timeline: Vec<WgcSecondSample> = Vec::new();

    while Instant::now() < deadline {
        match cap.try_capture_next(Duration::from_millis(80)) {
            Ok(Some(frame)) => {
                let gap = frame.captured_at.saturating_duration_since(last_frame_at);
                let gap_ms = gap.as_secs_f64() * 1000.0;
                if total_frames > 0 {
                    sec_gaps_ms.push(gap_ms);
                    all_gaps_ms.push(gap_ms);
                }
                if let Some(ref prev) = prev_bgr {
                    if let Some(diff) = mean_abs_diff_bgr(prev, &frame.bgr) {
                        sec_diffs.push(diff);
                        if diff < 0.01 {
                            sec_dup_frames += 1;
                        }
                    }
                }

                if sample_audit.is_none() {
                    if let Some(ref path) = save_sample {
                        let luma = analyze_frame_luma(&frame.bgr, frame.width, frame.height);
                        let uid_mask_rect =
                            save_uid_masked_png(path, &frame).map_err(|e| e.to_string())?;
                        println!(
                            "Saved & verified UID-masked PNG sample -> {} (black={}, mean_luma={:.1})",
                            path.display(),
                            luma.is_black_screen,
                            luma.mean_luma
                        );
                        sample_audit = Some(WgcSampleAudit {
                            path: path.display().to_string(),
                            luma,
                            uid_mask_rect,
                            uid_mask_verified_zero: true,
                        });
                    }
                }

                last_frame_at = frame.captured_at;
                last_dims = (frame.width, frame.height);
                last_epoch = frame.geometry_epoch;
                prev_bgr = Some(frame.bgr);
                total_frames += 1;
                sec_frames += 1;
                in_freeze = false;
            }
            Ok(None) => {
                let gap = last_frame_at.elapsed();
                if gap >= freeze_threshold && !in_freeze {
                    freeze_events += 1;
                    in_freeze = true;
                    let vis = classify_window_visibility(target.hwnd);
                    println!(
                        "  [FREEZE #{freeze_events}] no new WGC frame for {:.0}ms (state={vis:?})",
                        gap.as_secs_f64() * 1000.0
                    );
                }
            }
            Err(e) => return Err(format!("capture error: {e}")),
        }

        if sec_start.elapsed() >= Duration::from_secs(1) {
            let elapsed_s = start.elapsed().as_secs_f64();
            let vis = classify_window_visibility(target.hwnd);
            sec_gaps_ms.sort_by(|a, b| a.total_cmp(b));
            let p95 = percentile(&sec_gaps_ms, 0.95);
            let max_gap = sec_gaps_ms
                .last()
                .copied()
                .unwrap_or(last_frame_at.elapsed().as_secs_f64() * 1000.0);
            let mean_diff = if sec_diffs.is_empty() {
                0.0
            } else {
                sec_diffs.iter().sum::<f64>() / sec_diffs.len() as f64
            };
            println!(
                "t={:>5.1}s | state={:<10} | fps={:>3} | p95={:>5.1}ms | max={:>6.1}ms | diff={:>5.2} dup={:>2} | {}x{} ep={}",
                elapsed_s,
                format!("{vis:?}"),
                sec_frames,
                p95,
                max_gap,
                mean_diff,
                sec_dup_frames,
                last_dims.0,
                last_dims.1,
                last_epoch,
            );
            timeline.push(WgcSecondSample {
                sec: elapsed_s,
                visibility: vis,
                fps: sec_frames,
                p95_gap_ms: p95,
                max_gap_ms: max_gap,
                mean_frame_diff: mean_diff,
                duplicate_frames: sec_dup_frames,
                width: last_dims.0,
                height: last_dims.1,
                geometry_epoch: last_epoch,
            });
            sec_start = Instant::now();
            sec_frames = 0;
            sec_dup_frames = 0;
            sec_gaps_ms.clear();
            sec_diffs.clear();
        }
    }

    let mut by_state: BTreeMap<String, WgcStateSummary> = BTreeMap::new();
    for state in [
        WindowVisibility::Foreground,
        WindowVisibility::Occluded,
        WindowVisibility::Background,
        WindowVisibility::Minimized,
    ] {
        let rows: Vec<&WgcSecondSample> =
            timeline.iter().filter(|r| r.visibility == state).collect();
        if rows.is_empty() {
            continue;
        }
        let frames_sum: u64 = rows.iter().map(|r| r.fps).sum();
        let dup_sum: u64 = rows.iter().map(|r| r.duplicate_frames).sum();
        let diff_avg =
            rows.iter().map(|r| r.mean_frame_diff).sum::<f64>() / rows.len() as f64;
        let zero_secs = rows.iter().filter(|r| r.fps == 0).count();
        let key = format!("{state:?}").to_lowercase();
        by_state.insert(
            key,
            WgcStateSummary {
                seconds: rows.len(),
                total_frames: frames_sum,
                avg_fps: frames_sum as f64 / rows.len() as f64,
                avg_frame_diff: diff_avg,
                duplicate_frames: dup_sum,
                zero_fps_seconds: zero_secs,
            },
        );
    }

    all_gaps_ms.sort_by(|a, b| a.total_cmp(b));
    let avg_fps = total_frames as f64 / start.elapsed().as_secs_f64().max(1e-6);
    println!("\n--- WGC Probe Summary ---");
    println!(
        "total_frames={total_frames} avg_fps={avg_fps:.1} p50_gap={:.1}ms p95_gap={:.1}ms max_gap={:.1}ms freeze_events={freeze_events}",
        percentile(&all_gaps_ms, 0.50),
        percentile(&all_gaps_ms, 0.95),
        all_gaps_ms.last().copied().unwrap_or(0.0),
    );

    let report = WgcProbeReport {
        probe: "stage0_probe2_wgc",
        timestamp_ms: unix_timestamp_ms(),
        hwnd_hex: format!("0x{:X}", target.hwnd),
        title: target.title,
        class_name: target.class_name,
        dpi,
        dpi_scale_pct,
        client_size: target.client_size,
        is_16_9: target.is_16_9,
        hdr: hdr_status,
        duration_secs,
        freeze_threshold_ms,
        total_frames,
        avg_fps,
        p50_gap_ms: percentile(&all_gaps_ms, 0.50),
        p95_gap_ms: percentile(&all_gaps_ms, 0.95),
        max_gap_ms: all_gaps_ms.last().copied().unwrap_or(0.0),
        freeze_events,
        sample_audit,
        by_state,
        timeline,
    };
    write_json_report(out_path, &report)
}

#[cfg(not(windows))]
#[allow(clippy::too_many_arguments)]
fn cmd_wgc(
    _hwnd: Option<isize>,
    _title: Option<&str>,
    _duration: u64,
    _freeze_threshold_ms: u64,
    _save_sample: Option<PathBuf>,
    _allow_hdr_probe: bool,
    _allow_non_16_9: bool,
    _out_path: &Path,
) -> Result<(), String> {
    Err("`wgc` probe requires Windows 10/11 (run on Windows inside DesktopTwin)".into())
}

#[cfg(windows)]
#[allow(clippy::too_many_arguments)]
fn cmd_input(
    hwnd: Option<isize>,
    title: Option<&str>,
    mode: InputProbeMode,
    dry_run: bool,
    click: bool,
    steps: usize,
    dx: i32,
    dy: i32,
    interval_ms: u64,
    return_back: bool,
    no_wgc_measure: bool,
    estop_vk: u32,
    label: Option<&str>,
    out_override: Option<&Path>,
) -> Result<(), String> {
    use petit_engine::game::{ClientPoint, LogicalKey, RefPoint};
    use petit_engine::platform::win_display::{
        check_uipi_for_window, is_window_foreground, query_window_dpi, resolve_target_hwnd,
    };
    use petit_engine::platform::win_focus::SafetyGuard;
    use petit_engine::platform::win_input::{WinInputController, MIN_KEY_PULSE_MS};
    use petit_engine::platform::win_wgc::WgcSdrCapturer;
    use petit_engine::platform::{InputAction, InputController, InputIntent, SharedGeometryState};
    use petit_engine::runtime::StopSignal;
    use petit_engine::vision::probe_metrics::{
        estimate_horizontal_camera_pan, HorizontalShiftEstimate,
    };
    use std::sync::Arc;
    use std::thread;

    let target = resolve_target_hwnd(hwnd, title)?;
    let dpi = query_window_dpi(target.hwnd);
    let uipi = check_uipi_for_window(target.hwnd);
    println!("=== Stage 0 Probe 3: SendInput ({mode:?}) ===");
    println!(
        "Target: HWND=0x{:X} title='{}' client={}x{} origin={:?} dpi={dpi} uipi={:?}",
        target.hwnd, target.title, target.client_size[0], target.client_size[1], target.client_origin, uipi
    );
    if uipi.send_input_blocked_by_uipi {
        return Err(format!(
            "UIPI elevation mismatch: target window '{}' (PID {}) is Elevated (Administrator), \
but petit-probe is running as Standard user — Windows will silently drop all SendInput events. \
Re-run this command in an Administrator PowerShell!",
            target.title, uipi.target_pid
        ));
    }

    println!("Please focus the target window within 3 seconds...");
    thread::sleep(Duration::from_secs(3));
    if !is_window_foreground(target.hwnd) {
        return Err("target window is not in foreground; aborting input probe for safety".into());
    }

    let input = Arc::new(WinInputController::with_geometry_state(
        target.hwnd,
        Arc::new(SharedGeometryState::new()),
        false,
    ));
    petit_engine::platform::emergency::install_panic_emergency_hook();
    petit_engine::platform::emergency::install_console_ctrl_emergency_handler();
    let reg_input = Arc::clone(&input);
    let _emergency_reg = petit_engine::platform::emergency::register_emergency_release(Arc::new(
        move || {
            reg_input.emergency_release_all();
        },
    ));
    let _ = input.live_window_state();
    input
        .arm(1)
        .map_err(|e| format!("failed to arm input controller: {e}"))?;
    let send_action = |action: InputAction| -> Result<(), String> {
        let epoch = input
            .live_window_state()
            .map(|w| w.geometry_epoch)
            .unwrap_or_else(|_| input.geometry_state().current_epoch());
        let intent = InputIntent {
            run_id: 1,
            source_frame: 0,
            geometry_epoch: epoch,
            expires_at: Instant::now() + Duration::from_secs(1),
            action,
        };
        input.execute_intent(&intent).map_err(|e| e.to_string())
    };
    let stop = Arc::new(StopSignal::new());
    let guard = SafetyGuard::start(
        target.hwnd,
        true,
        estop_vk,
        Arc::clone(&input) as Arc<dyn InputController>,
        Arc::clone(&stop),
    )?;

    let default_out = match mode {
        InputProbeMode::AbsGrid => PathBuf::from("probe-out/probe3_abs_grid.json"),
        InputProbeMode::RelTurn => PathBuf::from("probe-out/probe3_rel_turn.json"),
        InputProbeMode::Estop => {
            if let Some(lbl) = label {
                PathBuf::from(format!("probe-out/probe3_estop_{lbl}.json"))
            } else {
                PathBuf::from("probe-out/probe3_estop.json")
            }
        }
    };
    let out_path = out_override.unwrap_or(&default_out);

    match mode {
        InputProbeMode::AbsGrid => {
            #[derive(Debug, Serialize)]
            struct AbsGridPoint {
                ref_xy: [u32; 2],
                client_xy: [i32; 2],
                expected_screen_xy: [i32; 2],
                actual_screen_xy: [i32; 2],
                err_xy: [i32; 2],
            }
            #[derive(Debug, Serialize)]
            struct AbsGridReport {
                probe: &'static str,
                timestamp_ms: u64,
                hwnd_hex: String,
                dpi: u32,
                client_size: [u32; 2],
                clicked: bool,
                aborted: bool,
                max_err_px: i32,
                points: Vec<AbsGridPoint>,
            }

            let do_click = click && !dry_run;
            println!(
                "Testing 3x3 client grid (dry_run={}, click={}). Press estop hotkey (0x{:X}) or switch focus to abort.",
                !do_click, do_click, estop_vk
            );
            let grid_ref = [
                RefPoint::new(256, 180),
                RefPoint::new(640, 180),
                RefPoint::new(1024, 180),
                RefPoint::new(256, 360),
                RefPoint::new(640, 360),
                RefPoint::new(1024, 360),
                RefPoint::new(256, 540),
                RefPoint::new(640, 540),
                RefPoint::new(1024, 540),
            ];
            let mut max_err = 0i32;
            let mut points = Vec::new();
            for rp in grid_ref {
                if stop.is_stopped() {
                    println!("Aborted by stop signal: {:?}", stop.reason());
                    break;
                }
                let cp: ClientPoint = rp.to_client(target.client_size[0], target.client_size[1]);
                let expected = input.client_to_screen(cp).map_err(|e| e.to_string())?;
                if do_click {
                    send_action(InputAction::MouseLeftDown(cp))?;
                    thread::sleep(Duration::from_millis(MIN_KEY_PULSE_MS));
                    send_action(InputAction::MouseLeftUp)?;
                } else {
                    send_action(InputAction::MoveAbs(cp))?;
                }
                thread::sleep(Duration::from_millis(40));
                let actual = WinInputController::get_cursor_pos().map_err(|e| e.to_string())?;
                let ex = actual[0] - expected[0];
                let ey = actual[1] - expected[1];
                max_err = max_err.max(ex.abs()).max(ey.abs());
                println!(
                    "  ref=({:>4},{:>3}) -> client=({:>4},{:>4}) expected={:?} actual={:?} err=({:+},{:+})px",
                    rp.x, rp.y, cp.x, cp.y, expected, actual, ex, ey
                );
                points.push(AbsGridPoint {
                    ref_xy: [rp.x, rp.y],
                    client_xy: [cp.x, cp.y],
                    expected_screen_xy: expected,
                    actual_screen_xy: actual,
                    err_xy: [ex, ey],
                });
                thread::sleep(Duration::from_millis(120));
            }
            println!("Max absolute cursor landing error: {max_err} px");
            write_json_report(
                out_path,
                &AbsGridReport {
                    probe: "stage0_probe3_abs_grid",
                    timestamp_ms: unix_timestamp_ms(),
                    hwnd_hex: format!("0x{:X}", target.hwnd),
                    dpi,
                    client_size: target.client_size,
                    clicked: do_click,
                    aborted: stop.is_stopped(),
                    max_err_px: max_err,
                    points,
                },
            )?;
        }
        InputProbeMode::RelTurn => {
            #[derive(Debug, Serialize)]
            struct RelStepSample {
                phase: &'static str,
                step: usize,
                dx: i32,
                dy: i32,
                send_us: f64,
                shift: Option<HorizontalShiftEstimate>,
            }
            #[derive(Debug, Serialize)]
            struct RelTurnReport {
                probe: &'static str,
                timestamp_ms: u64,
                hwnd_hex: String,
                client_size: [u32; 2],
                steps: usize,
                dx: i32,
                dy: i32,
                interval_ms: u64,
                return_back: bool,
                wgc_measured: bool,
                aborted: bool,
                forward_mean_pan_px: Option<f64>,
                forward_std_pan_px: Option<f64>,
                forward_px_per_dx: Option<f64>,
                reverse_mean_pan_px: Option<f64>,
                reverse_std_pan_px: Option<f64>,
                return_residual_shift: Option<HorizontalShiftEstimate>,
                samples: Vec<RelStepSample>,
            }

            let mut cap = if no_wgc_measure {
                None
            } else {
                match WgcSdrCapturer::new(target.hwnd, true, false) {
                    Ok(c) => Some(c),
                    Err(e) => {
                        println!("Warning: WGC camera-pan measurement unavailable ({e}); proceeding with send timing only.");
                        None
                    }
                }
            };

            let capture_settled = |cap_opt: &mut Option<WgcSdrCapturer>| -> Option<petit_engine::platform::Frame> {
                let c = cap_opt.as_mut()?;
                // Drain up to 400ms to get a fresh post-input frame.
                let deadline = Instant::now() + Duration::from_millis(400);
                while Instant::now() < deadline {
                    if let Ok(Some(f)) = c.try_capture_next(Duration::from_millis(80)) {
                        return Some(f);
                    }
                }
                None
            };

            let frame_origin = capture_settled(&mut cap);
            let mut prev_frame = frame_origin.clone();
            let mut samples = Vec::new();
            let mut fwd_pans = Vec::new();
            let mut rev_pans = Vec::new();

            println!(
                "Sending {steps} relative steps of ({dx:+}, {dy:+}) every {interval_ms}ms (wgc_measured={}, return_back={return_back})...",
                cap.is_some()
            );

            let max_step_shift = (dx.abs() * 6).clamp(160, 400);
            for i in 1..=steps {
                if stop.is_stopped() {
                    println!("Aborted by stop signal: {:?}", stop.reason());
                    break;
                }
                let t0 = Instant::now();
                send_action(InputAction::MoveRel3d { dx, dy })?;
                let send_us = t0.elapsed().as_secs_f64() * 1e6;
                thread::sleep(Duration::from_millis(interval_ms));
                let curr_frame = capture_settled(&mut cap);
                let shift = match (&prev_frame, &curr_frame) {
                    (Some(p), Some(c)) if p.width == c.width && p.height == c.height => {
                        estimate_horizontal_camera_pan(&p.bgr, &c.bgr, c.width, c.height, max_step_shift)
                    }
                    _ => None,
                };
                if let Some(s) = shift {
                    fwd_pans.push(f64::from(s.camera_pan_px));
                }
                println!(
                    "  forward step {i:>2}/{steps}: dx={dx:+} send_us={send_us:>6.1} pan_px={:?} corr={:?}",
                    shift.map(|s| s.camera_pan_px),
                    shift.map(|s| format!("{:.3}", s.correlation))
                );
                samples.push(RelStepSample {
                    phase: "forward",
                    step: i,
                    dx,
                    dy,
                    send_us,
                    shift,
                });
                if curr_frame.is_some() {
                    prev_frame = curr_frame;
                }
            }

            if return_back && !stop.is_stopped() {
                thread::sleep(Duration::from_millis(300));
                println!("Reversing {steps} steps of ({:+}, {:+})...", -dx, -dy);
                for i in 1..=steps {
                    if stop.is_stopped() {
                        println!("Aborted by stop signal: {:?}", stop.reason());
                        break;
                    }
                    let t0 = Instant::now();
                    send_action(InputAction::MoveRel3d { dx: -dx, dy: -dy })?;
                    let send_us = t0.elapsed().as_secs_f64() * 1e6;
                    thread::sleep(Duration::from_millis(interval_ms));
                    let curr_frame = capture_settled(&mut cap);
                    let shift = match (&prev_frame, &curr_frame) {
                        (Some(p), Some(c)) if p.width == c.width && p.height == c.height => {
                            estimate_horizontal_camera_pan(&p.bgr, &c.bgr, c.width, c.height, max_step_shift)
                        }
                        _ => None,
                    };
                    if let Some(s) = shift {
                        rev_pans.push(f64::from(s.camera_pan_px));
                    }
                    println!(
                        "  reverse step {i:>2}/{steps}: dx={:+} send_us={send_us:>6.1} pan_px={:?} corr={:?}",
                        -dx,
                        shift.map(|s| s.camera_pan_px),
                        shift.map(|s| format!("{:.3}", s.correlation))
                    );
                    samples.push(RelStepSample {
                        phase: "reverse",
                        step: i,
                        dx: -dx,
                        dy: -dy,
                        send_us,
                        shift,
                    });
                    if curr_frame.is_some() {
                        prev_frame = curr_frame;
                    }
                }
            }

            let return_residual_shift = if return_back && !stop.is_stopped() {
                match (&frame_origin, &prev_frame) {
                    (Some(orig), Some(fin)) if orig.width == fin.width && orig.height == fin.height => {
                        estimate_horizontal_camera_pan(&orig.bgr, &fin.bgr, fin.width, fin.height, 400)
                    }
                    _ => None,
                }
            } else {
                None
            };

            let (fwd_mean, fwd_std) = if fwd_pans.is_empty() {
                (None, None)
            } else {
                let (m, s) = mean_and_std(&fwd_pans);
                (Some(m), Some(s))
            };
            let (rev_mean, rev_std) = if rev_pans.is_empty() {
                (None, None)
            } else {
                let (m, s) = mean_and_std(&rev_pans);
                (Some(m), Some(s))
            };
            let fwd_px_per_dx = fwd_mean.and_then(|m| {
                if dx != 0 {
                    Some(m / f64::from(dx))
                } else {
                    None
                }
            });

            println!(
                "Rel-turn summary: fwd_mean_pan={:?}px fwd_std={:?}px px_per_dx={:?} return_residual={:?}",
                fwd_mean, fwd_std, fwd_px_per_dx, return_residual_shift
            );

            write_json_report(
                out_path,
                &RelTurnReport {
                    probe: "stage0_probe3_rel_turn",
                    timestamp_ms: unix_timestamp_ms(),
                    hwnd_hex: format!("0x{:X}", target.hwnd),
                    client_size: target.client_size,
                    steps,
                    dx,
                    dy,
                    interval_ms,
                    return_back,
                    wgc_measured: cap.is_some(),
                    aborted: stop.is_stopped(),
                    forward_mean_pan_px: fwd_mean,
                    forward_std_pan_px: fwd_std,
                    forward_px_per_dx: fwd_px_per_dx,
                    reverse_mean_pan_px: rev_mean,
                    reverse_std_pan_px: rev_std,
                    return_residual_shift,
                    samples,
                },
            )?;
        }
        InputProbeMode::Estop => {
            #[derive(Debug, Serialize)]
            struct EstopReport {
                probe: &'static str,
                timestamp_ms: u64,
                label: Option<String>,
                hwnd_hex: String,
                estop_vk_hex: String,
                test_vk_hex: String,
                triggered: bool,
                trigger_reason: Option<String>,
                release_latency_us: Option<f64>,
                vk_down_while_held: bool,
                vk_down_after_release: bool,
            }

            let test_key = LogicalKey::MoveForward;
            let test_vk = test_key.default_vk();
            println!(
                "Holding MoveForward (W) for up to 10s. Trigger estop by pressing hotkey 0x{:X} (default F10) OR clicking another window to lose focus!",
                estop_vk
            );
            send_action(InputAction::KeyDown(test_key))?;
            thread::sleep(Duration::from_millis(30));
            let vk_down_while_held = WinInputController::is_vk_down(test_vk);

            let t_hold = Instant::now();
            while t_hold.elapsed() < Duration::from_secs(10) && !stop.is_stopped() {
                thread::sleep(Duration::from_millis(10));
            }
            let release_latency_us = if !stop.is_stopped() {
                let d = input.emergency_release_all_timed();
                let us = d.as_secs_f64() * 1e6;
                println!("10s elapsed without external trigger; manual release took {us:.1} us.");
                Some(us)
            } else {
                let us = guard.metrics().latency_us();
                println!(
                    "Estop triggered! reason={:?}, direct HAL emergency_release_all latency={:?} us",
                    stop.reason(),
                    us
                );
                us
            };
            thread::sleep(Duration::from_millis(20));
            let vk_down_after_release = WinInputController::is_vk_down(test_vk);
            println!(
                "OS GetAsyncKeyState(W): while_held={vk_down_while_held}, after_release={vk_down_after_release}"
            );

            write_json_report(
                out_path,
                &EstopReport {
                    probe: "stage0_probe3_estop",
                    timestamp_ms: unix_timestamp_ms(),
                    label: label.map(ToString::to_string),
                    hwnd_hex: format!("0x{:X}", target.hwnd),
                    estop_vk_hex: format!("0x{:X}", estop_vk),
                    test_vk_hex: format!("0x{:X}", test_vk),
                    triggered: stop.is_stopped(),
                    trigger_reason: stop.reason().map(|r| r.to_string()),
                    release_latency_us,
                    vk_down_while_held,
                    vk_down_after_release,
                },
            )?;
        }
    }

    input.emergency_release_all();
    drop(guard);
    Ok(())
}

#[cfg(not(windows))]
#[allow(clippy::too_many_arguments)]
fn cmd_input(
    _hwnd: Option<isize>,
    _title: Option<&str>,
    _mode: InputProbeMode,
    _dry_run: bool,
    _click: bool,
    _steps: usize,
    _dx: i32,
    _dy: i32,
    _interval_ms: u64,
    _return_back: bool,
    _no_wgc_measure: bool,
    _estop_vk: u32,
    _label: Option<&str>,
    _out_override: Option<&Path>,
) -> Result<(), String> {
    Err("`input` probe requires Windows 10/11 (run on Windows inside DesktopTwin)".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn onnx_subcommand_parses_with_zero_arguments() {
        let cli = Cli::try_parse_from(["petit-probe", "onnx"])
            .expect("`petit-probe onnx` must work with zero required arguments");
        match cli.command {
            Commands::Onnx {
                model_dir,
                ort_dylib,
                ..
            } => {
                assert!(model_dir.is_none());
                assert!(ort_dylib.is_none());
            }
            other => panic!("expected Commands::Onnx, got {other:?}"),
        }
    }
}

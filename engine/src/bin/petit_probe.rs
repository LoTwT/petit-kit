//! Stage 0 physical probe CLI (`petit-probe`).
//!
//! Subcommands:
//! - `windows` : List target game windows, 16:9 geometry, and DisplayConfig HDR status.
//! - `wgc`     : Probe 2 — WGC 8-bit SDR capture FPS, HDR fail-fast, freeze detection, UID-masked sample PNG.
//! - `input`   : Probe 3 — SendInput absolute click error, relative 3D turn linearity, focus-loss / hotkey estop latency.
//! - `onnx`    : Probe 4 — `ort` benchmark for `inland_seg`, `fish_det`, `reticle_cls` across thread counts or DirectML.

use clap::{Parser, Subcommand, ValueEnum};
use petit_engine::vision::onnx_pool::{
    create_ort_environment, summarize_latencies, OrtPoolConfig, PondModelPool,
};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::{Duration, Instant};

#[derive(Parser, Debug)]
#[command(
    name = "petit-probe",
    about = "Stage 0 physical probe toolkit for petit-kit (Windows + DesktopTwin)"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Inspect visible 《星布谷地》 windows, 16:9 client geometry, and DisplayConfig HDR state.
    Windows {
        /// Optional case-insensitive title substring filter.
        #[arg(long)]
        title: Option<String>,
        /// Show all visible titled top-level windows instead of matching game windows only.
        #[arg(long)]
        all: bool,
    },

    /// Probe 2: WGC 8-bit SDR capture FPS, HDR fail-fast, freeze detection, and UID-masked sample capture.
    Wgc {
        /// Explicit target HWND (decimal or 0x-prefixed hex).
        #[arg(long, value_parser = parse_hwnd)]
        hwnd: Option<isize>,
        /// Match window by title substring instead of default 《星布谷地》 matcher.
        #[arg(long)]
        title: Option<String>,
        /// Total capture duration in seconds.
        #[arg(long, default_value_t = 15)]
        duration: u64,
        /// Gap threshold (ms) considered a frozen frame stream.
        #[arg(long, default_value_t = 1500)]
        freeze_threshold_ms: u64,
        /// Optional path to save 1 UID-masked PNG sample frame.
        #[arg(long)]
        save_sample: Option<PathBuf>,
        /// Allow probing even if DisplayConfig reports HDR (for inspection only; production fails fast).
        #[arg(long)]
        allow_hdr_probe: bool,
        /// Skip 16:9 client aspect ratio enforcement (useful when testing on Notepad).
        #[arg(long)]
        allow_non_16_9: bool,
    },

    /// Probe 3: SendInput absolute UI precision, relative 3D camera turn linearity, and estop latency.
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
        #[arg(long, default_value_t = 60)]
        interval_ms: u64,
        /// After turning forward `steps * dx`, turn back `-steps * dx` to check drift/return-to-origin.
        #[arg(long)]
        return_back: bool,
        /// Global emergency-stop hotkey virtual key code (default 0x79 = F10).
        #[arg(long, default_value_t = 0x79, value_parser = parse_u32_hex_or_dec)]
        estop_vk: u32,
    },

    /// Probe 4: Benchmark `ort` inference on inland_seg + fish_det + reticle_cls.
    Onnx {
        /// Directory containing `inland/inland_seg.onnx`, `fish/fish_det.onnx`, `coastal/reticle_cls.onnx`.
        #[arg(long)]
        model_dir: PathBuf,
        /// Optional explicit path to `onnxruntime.dll` / `libonnxruntime.dylib` (overrides `ORT_DYLIB_PATH`).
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
    },
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
enum InputProbeMode {
    /// Measure absolute cursor positioning accuracy across a 3x3 client grid.
    AbsGrid,
    /// Measure relative 3D camera turn linearity (and optional symmetric return).
    RelTurn,
    /// Hold a key and measure OS hotkey / focus-loss -> emergency_release_all() latency.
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
        Commands::Wgc {
            hwnd,
            title,
            duration,
            freeze_threshold_ms,
            save_sample,
            allow_hdr_probe,
            allow_non_16_9,
        } => cmd_wgc(
            hwnd,
            title.as_deref(),
            duration,
            freeze_threshold_ms,
            save_sample,
            allow_hdr_probe,
            allow_non_16_9,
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
            estop_vk,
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
            estop_vk,
        ),
        Commands::Onnx {
            model_dir,
            ort_dylib,
            threads,
            inter_threads,
            warmup,
            iters,
            dml,
        } => cmd_onnx(
            &model_dir,
            ort_dylib.as_deref(),
            &threads,
            inter_threads,
            warmup,
            iters,
            dml,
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

fn cmd_onnx(
    model_dir: &PathBuf,
    ort_dylib: Option<&std::path::Path>,
    threads_csv: &str,
    inter_threads: usize,
    warmup: usize,
    iters: usize,
    use_directml: bool,
) -> Result<(), String> {
    let env = create_ort_environment(ort_dylib).map_err(|e| e.to_string())?;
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
    println!("model_dir={}", model_dir.display());
    println!(
        "ep={}, inter_threads={}, warmup={}, iters={}",
        if use_directml { "DirectML" } else { "CPU" },
        inter_threads,
        warmup,
        iters
    );

    let seg_buf = vec![0.5f32; 3 * 288 * 480];
    let fish_buf = vec![0.5f32; 3 * 384 * 640];
    let ret_buf = vec![0.5f32; 3 * 96 * 96];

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

        let mut pool = PondModelPool::load(&env, model_dir, cfg, warmup)
            .map_err(|e| format!("load models: {e}"))?;

        let mut seg_samples = Vec::with_capacity(iters);
        let mut fish_samples = Vec::with_capacity(iters);
        let mut ret_samples = Vec::with_capacity(iters);
        let mut patrol_samples = Vec::with_capacity(iters);

        let cpu_t0 = process_cpu_time();
        let wall_t0 = Instant::now();

        for _ in 0..iters {
            let d_seg = pool
                .inland_seg
                .run_nchw_f32(&seg_buf)
                .map_err(|e| e.to_string())?;
            seg_samples.push(d_seg);
        }
        for _ in 0..iters {
            let d_fish = pool
                .fish_det
                .run_nchw_f32(&fish_buf)
                .map_err(|e| e.to_string())?;
            fish_samples.push(d_fish);
        }
        for _ in 0..iters {
            let d_ret = pool
                .reticle_cls
                .run_nchw_f32(&ret_buf)
                .map_err(|e| e.to_string())?;
            ret_samples.push(d_ret);
        }
        // Combined patrol step (1x inland_seg + 1x fish_det sequentially, matching single-frame reuse)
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
        let cpu_elapsed = process_cpu_time().and_then(|c1| cpu_t0.map(|c0| c1.saturating_sub(c0)));

        let rows = [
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
        for r in &rows[..3] {
            println!("  {} outputs: {:?}", r.label, r.output_shapes);
        }
        if let Some(cpu) = cpu_elapsed {
            let cores = cpu.as_secs_f64() / wall_elapsed.as_secs_f64().max(1e-6);
            println!(
                "  Process CPU usage during bench: cpu={:.2}s / wall={:.2}s (~{:.2} logical cores)",
                cpu.as_secs_f64(),
                wall_elapsed.as_secs_f64(),
                cores
            );
        }
    }

    Ok(())
}

/// Read total process CPU time (user + kernel) for approximate core-usage telemetry.
fn process_cpu_time() -> Option<Duration> {
    #[cfg(windows)]
    {
        use windows::Win32::Foundation::FILETIME;
        use windows::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes};
        let mut create = FILETIME::default();
        let mut exit = FILETIME::default();
        let mut kernel = FILETIME::default();
        let mut user = FILETIME::default();
        unsafe { GetProcessTimes(GetCurrentProcess(), &mut create, &mut exit, &mut kernel, &mut user) }.ok()?;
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

#[cfg(windows)]
fn cmd_windows(title: Option<&str>, include_all: bool) -> Result<(), String> {
    use petit_engine::platform::win_display::enumerate_windows;

    let wins = enumerate_windows(title, include_all);
    if wins.is_empty() {
        println!("No matching visible windows found.");
        return Ok(());
    }
    println!(
        "{:<12} {:<6} {:<16} {:<11} {:<6} {:<18} {}",
        "HWND", "GAME", "CLIENT_SIZE", "ORIGIN", "16:9", "HDR", "TITLE (CLASS)"
    );
    for w in wins {
        let hdr_str = if w.hdr.is_hdr {
            format!("HDR({:.0}nit)", w.hdr.white_nits)
        } else if w.hdr.is_acm_only {
            format!("SDR/ACM({:.0})", w.hdr.white_nits)
        } else {
            format!("SDR({:.0})", w.hdr.white_nits)
        };
        println!(
            "0x{:08X}   {:<6} {:>4}x{:<10} {:>4},{:<6} {:<6} {:<18} {} [{}]{}{}",
            w.hwnd,
            if w.is_game_match { "YES" } else { "-" },
            w.client_size[0],
            w.client_size[1],
            w.client_origin[0],
            w.client_origin[1],
            if w.is_16_9 { "OK" } else { "NO" },
            hdr_str,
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
fn cmd_wgc(
    hwnd: Option<isize>,
    title: Option<&str>,
    duration_secs: u64,
    freeze_threshold_ms: u64,
    save_sample: Option<PathBuf>,
    allow_hdr_probe: bool,
    allow_non_16_9: bool,
) -> Result<(), String> {
    use petit_engine::platform::win_display::{
        is_window_foreground, is_window_minimized, resolve_target_hwnd,
    };
    use petit_engine::platform::win_wgc::WgcSdrCapturer;
    use petit_engine::runtime::save_uid_masked_png;

    let target = resolve_target_hwnd(hwnd, title)?;
    println!("=== Stage 0 Probe 2: WGC 8-bit SDR Capture ===");
    println!(
        "Target: HWND=0x{:X} title='{}' class='{}' client={}x{} 16:9={} hdr={:?}",
        target.hwnd,
        target.title,
        target.class_name,
        target.client_size[0],
        target.client_size[1],
        target.is_16_9,
        target.hdr
    );

    let mut cap = WgcSdrCapturer::new(target.hwnd, allow_hdr_probe, !allow_non_16_9)
        .map_err(|e| e.to_string())?;
    println!(
        "WGC started (BGRA8 SDR). HDR check: is_hdr={} is_acm_only={} white_nits={:.1}",
        cap.hdr_status().is_hdr,
        cap.hdr_status().is_acm_only,
        cap.hdr_status().white_nits
    );
    println!(
        "Sampling for {duration_secs}s (freeze_threshold={freeze_threshold_ms}ms). Test Foreground -> Occluded -> Minimized now:"
    );

    let start = Instant::now();
    let deadline = start + Duration::from_secs(duration_secs);
    let freeze_threshold = Duration::from_millis(freeze_threshold_ms);

    let mut total_frames: u64 = 0;
    let mut freeze_events: u64 = 0;
    let mut in_freeze = false;
    let mut sample_saved = false;

    let mut last_frame_at = Instant::now();
    let mut sec_start = Instant::now();
    let mut sec_frames: u64 = 0;
    let mut sec_gaps_ms: Vec<f64> = Vec::new();
    let mut all_gaps_ms: Vec<f64> = Vec::new();
    let mut last_dims = (0u32, 0u32);
    let mut last_epoch = 0u64;

    while Instant::now() < deadline {
        match cap.try_capture_next(Duration::from_millis(100)) {
            Ok(Some(frame)) => {
                let gap = frame.captured_at.saturating_duration_since(last_frame_at);
                let gap_ms = gap.as_secs_f64() * 1000.0;
                if total_frames > 0 {
                    sec_gaps_ms.push(gap_ms);
                    all_gaps_ms.push(gap_ms);
                }
                last_frame_at = frame.captured_at;
                last_dims = (frame.width, frame.height);
                last_epoch = frame.geometry_epoch;
                total_frames += 1;
                sec_frames += 1;
                in_freeze = false;

                if !sample_saved {
                    if let Some(ref path) = save_sample {
                        save_uid_masked_png(path, &frame).map_err(|e| e.to_string())?;
                        println!("Saved UID-masked PNG sample -> {}", path.display());
                        sample_saved = true;
                    }
                }
            }
            Ok(None) => {
                let gap = last_frame_at.elapsed();
                if gap >= freeze_threshold && !in_freeze {
                    freeze_events += 1;
                    in_freeze = true;
                    println!(
                        "  [FREEZE #{freeze_events}] no new WGC frame for {:.0}ms (fg={} iconic={})",
                        gap.as_secs_f64() * 1000.0,
                        is_window_foreground(target.hwnd),
                        is_window_minimized(target.hwnd)
                    );
                }
            }
            Err(e) => return Err(format!("capture error: {e}")),
        }

        if sec_start.elapsed() >= Duration::from_secs(1) {
            let elapsed_s = start.elapsed().as_secs_f64();
            sec_gaps_ms.sort_by(|a, b| a.total_cmp(b));
            let p95 = percentile(&sec_gaps_ms, 0.95);
            let max_gap = sec_gaps_ms
                .last()
                .copied()
                .unwrap_or(last_frame_at.elapsed().as_secs_f64() * 1000.0);
            println!(
                "t={:>5.1}s | fps={:>3} | p95_gap={:>6.1}ms | max_gap={:>7.1}ms | size={}x{} ep={} | fg={} min={}",
                elapsed_s,
                sec_frames,
                p95,
                max_gap,
                last_dims.0,
                last_dims.1,
                last_epoch,
                is_window_foreground(target.hwnd),
                is_window_minimized(target.hwnd),
            );
            sec_start = Instant::now();
            sec_frames = 0;
            sec_gaps_ms.clear();
        }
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
    Ok(())
}

#[cfg(not(windows))]
fn cmd_wgc(
    _hwnd: Option<isize>,
    _title: Option<&str>,
    _duration: u64,
    _freeze_threshold_ms: u64,
    _save_sample: Option<PathBuf>,
    _allow_hdr_probe: bool,
    _allow_non_16_9: bool,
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
    estop_vk: u32,
) -> Result<(), String> {
    use petit_engine::game::{ClientPoint, LogicalKey, RefPoint};
    use petit_engine::platform::win_display::{is_window_foreground, resolve_target_hwnd};
    use petit_engine::platform::win_focus::SafetyGuard;
    use petit_engine::platform::win_input::WinInputController;
    use petit_engine::platform::{InputAction, InputController};
    use petit_engine::runtime::StopSignal;
    use std::sync::Arc;
    use std::thread;

    let target = resolve_target_hwnd(hwnd, title)?;
    println!("=== Stage 0 Probe 3: SendInput ({mode:?}) ===");
    println!(
        "Target: HWND=0x{:X} title='{}' client={}x{} origin={:?}",
        target.hwnd, target.title, target.client_size[0], target.client_size[1], target.client_origin
    );

    println!("Please focus the target window within 3 seconds...");
    thread::sleep(Duration::from_secs(3));
    if !is_window_foreground(target.hwnd) {
        return Err("target window is not in foreground; aborting input probe for safety".into());
    }

    let input = Arc::new(WinInputController::new(target.hwnd));
    let stop = Arc::new(StopSignal::new());
    let guard = SafetyGuard::start(
        target.hwnd,
        true,
        estop_vk,
        Arc::clone(&input),
        Arc::clone(&stop),
    )?;

    match mode {
        InputProbeMode::AbsGrid => {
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
            for rp in grid_ref {
                if stop.is_stopped() {
                    println!("Aborted by stop signal: {:?}", stop.reason());
                    break;
                }
                let cp: ClientPoint = rp.to_client(target.client_size[0], target.client_size[1]);
                let expected = input.client_to_screen(cp).map_err(|e| e.to_string())?;
                let action = if do_click {
                    InputAction::ClickLeft(cp)
                } else {
                    InputAction::MoveAbs(cp)
                };
                input.execute(action).map_err(|e| e.to_string())?;
                thread::sleep(Duration::from_millis(40));
                let actual = WinInputController::get_cursor_pos().map_err(|e| e.to_string())?;
                let ex = actual[0] - expected[0];
                let ey = actual[1] - expected[1];
                max_err = max_err.max(ex.abs()).max(ey.abs());
                println!(
                    "  ref=({:>4},{:>3}) -> client=({:>4},{:>4}) expected={:?} actual={:?} err=({:+},{:+})px",
                    rp.x, rp.y, cp.x, cp.y, expected, actual, ex, ey
                );
                thread::sleep(Duration::from_millis(120));
            }
            println!("Max absolute cursor landing error: {max_err} px");
        }
        InputProbeMode::RelTurn => {
            println!(
                "Sending {steps} relative steps of ({dx:+}, {dy:+}) every {interval_ms}ms (return_back={return_back})..."
            );
            for i in 1..=steps {
                if stop.is_stopped() {
                    println!("Aborted by stop signal: {:?}", stop.reason());
                    break;
                }
                let t0 = Instant::now();
                input
                    .execute(InputAction::MoveRel3d { dx, dy })
                    .map_err(|e| e.to_string())?;
                println!(
                    "  forward step {i:>2}/{steps}: dx={dx:+} dy={dy:+} send_us={:.1}",
                    t0.elapsed().as_secs_f64() * 1e6
                );
                thread::sleep(Duration::from_millis(interval_ms));
            }
            if return_back && !stop.is_stopped() {
                thread::sleep(Duration::from_millis(400));
                println!("Reversing {steps} steps of ({:+}, {:+})...", -dx, -dy);
                for i in 1..=steps {
                    if stop.is_stopped() {
                        println!("Aborted by stop signal: {:?}", stop.reason());
                        break;
                    }
                    let t0 = Instant::now();
                    input
                        .execute(InputAction::MoveRel3d { dx: -dx, dy: -dy })
                        .map_err(|e| e.to_string())?;
                    println!(
                        "  reverse step {i:>2}/{steps}: dx={:+} dy={:+} send_us={:.1}",
                        -dx,
                        -dy,
                        t0.elapsed().as_secs_f64() * 1e6
                    );
                    thread::sleep(Duration::from_millis(interval_ms));
                }
            }
            println!("Visually inspect whether camera returned cleanly to the starting landmark.");
        }
        InputProbeMode::Estop => {
            println!(
                "Holding MoveForward (W) for up to 10s. Trigger estop by pressing hotkey 0x{:X} (default F10) OR clicking another window to lose focus!",
                estop_vk
            );
            input
                .execute(InputAction::KeyDown(LogicalKey::MoveForward))
                .map_err(|e| e.to_string())?;
            let t_hold = Instant::now();
            while t_hold.elapsed() < Duration::from_secs(10) && !stop.is_stopped() {
                thread::sleep(Duration::from_millis(10));
            }
            if !stop.is_stopped() {
                let d = input.emergency_release_all_timed();
                println!(
                    "10s elapsed without external trigger; manual emergency_release_all took {:.1} us.",
                    d.as_secs_f64() * 1e6
                );
            } else {
                println!(
                    "Estop triggered! reason={:?}, direct HAL emergency_release_all latency={:?} us",
                    stop.reason(),
                    guard.metrics().latency_us()
                );
            }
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
    _estop_vk: u32,
) -> Result<(), String> {
    Err("`input` probe requires Windows 10/11 (run on Windows inside DesktopTwin)".into())
}

#[cfg(windows)]
fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

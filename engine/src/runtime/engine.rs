//! Explicit `Engine` lifecycle facade exposing 4 fully `serde`-serializable narrow APIs:
//! - `start(TaskConfig)`
//! - `stop()`
//! - `status_snapshot() -> EngineStatus`
//! - `recent_logs(limit) -> Vec<LogEntry>`

use crate::platform::emergency::{
    install_console_ctrl_emergency_handler, install_panic_emergency_hook,
    register_emergency_release,
};
use crate::platform::{Clock, FrameSource, HdrStatus, InputController, SystemClock};
use crate::runtime::config::{AppConfig, AssetPaths};
use crate::runtime::context::TaskContext;
use crate::runtime::diagnostics::{DiagnosticWriter, DEFAULT_DIAGNOSTIC_QUEUE_CAPACITY};
use crate::runtime::{
    LogEntry, LogRing, OwnedRunGuard, RunLock, RuntimeError, StopReason, StopSignal,
    DEFAULT_LOG_RING_CAPACITY,
};
use crate::tasks::TaskConfig;
use crate::vision::onnx_pool::{create_ort_environment, OrtPoolConfig, PondModelPool};
use serde::{Deserialize, Serialize};
use std::any::Any;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Focus handover timeout when `SetForegroundWindow` needs user confirmation.
pub const FOREGROUND_WAIT_TIMEOUT: Duration = Duration::from_secs(5);

/// Explicit observable lifecycle state of `Engine`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum EnginePhase {
    Idle,
    Preflight,
    Running {
        run_id: u64,
        task_name: String,
        phase_label: String,
        started_ms: u64,
    },
    Stopping,
    Stopped {
        run_id: u64,
        reason: StopReason,
    },
}

/// Serializable status snapshot returned by `Engine::status_snapshot()`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngineStatus {
    pub phase: EnginePhase,
    pub estop_vk: u32,
    pub freeze_threshold_ms: u64,
}

/// Opaque handle holding live capture / hotkey / focus-watcher threads owned by an active run.
/// Always shut down from the Engine's cleanup path (never self-joined by watcher/capture threads).
pub trait ActiveSessionGuards: Send {
    fn shutdown(self: Box<Self>);
}

/// Verified preflight target summary.
#[derive(Debug, Clone, Copy)]
pub struct PreflightResult {
    pub hwnd: isize,
    pub client_size: [u32; 2],
    pub hdr: HdrStatus,
}

/// Resources constructed after focus handover for one run.
pub struct PreparedRun {
    pub frames: Arc<dyn FrameSource>,
    pub input: Arc<dyn InputController>,
    pub guards: Option<Box<dyn ActiveSessionGuards>>,
}

/// Platform dependency-injection boundary allowing `Engine` to run identically on live Windows
/// (`WinEngineBackend`) and in headless deterministic tests (`ReplayFrameSource` + `MockInputController` + `MockClock`).
pub trait EngineBackend: Send + Sync {
    fn clock(&self) -> Arc<dyn Clock>;

    /// Unconditional residual-key release executed at the start of every `Engine::start()`.
    fn release_residual_inputs(&self);

    /// Preflight checks: find game window, verify 16:9, DisplayConfig SDR fail-fast, UIPI fail-fast.
    fn preflight(&self) -> Result<PreflightResult, RuntimeError>;

    /// Focus handover: `SetForegroundWindow`, waiting up to `timeout` (5s) for foreground confirmation.
    /// Must NOT use `AttachThreadInput` or Alt-key hacks.
    fn ensure_foreground(
        &self,
        hwnd: isize,
        stop: &StopSignal,
        timeout: Duration,
    ) -> Result<(), RuntimeError>;

    /// Start safety guard (configured `estop_vk`), WGC capture source, and arm `InputController`.
    fn start_capture_and_safety(
        &self,
        preflight: &PreflightResult,
        run_id: u64,
        config: &AppConfig,
        stop: Arc<StopSignal>,
    ) -> Result<PreparedRun, RuntimeError>;

    /// Load & warm up ONNX models for `PondFishing` (returns `Ok(None)` for `Cooking` or mock backends).
    fn load_models_for_task(
        &self,
        task: &TaskConfig,
        asset_paths: &AssetPaths,
    ) -> Result<Option<PondModelPool>, RuntimeError> {
        match task {
            TaskConfig::Cooking(_) => Ok(None),
            TaskConfig::PondFishing(pond_cfg) => {
                let env = create_ort_environment(asset_paths.ort_dylib.as_deref())
                    .map_err(|e| RuntimeError::ModelLoad(e.to_string()))?;
                let ort_cfg = OrtPoolConfig {
                    intra_threads: pond_cfg.intra_threads,
                    inter_threads: pond_cfg.inter_threads,
                    use_directml: pond_cfg.use_directml,
                };
                let pool = PondModelPool::load(&env, &asset_paths.models_dir, ort_cfg, 2)
                    .map_err(|e| RuntimeError::ModelLoad(e.to_string()))?;
                Ok(Some(pool))
            }
        }
    }
}

/// Task execution callback executed on the Engine's single supervised worker thread.
pub type TaskRunnerFn = Arc<
    dyn Fn(&TaskConfig, &TaskContext, Option<&mut PondModelPool>) -> Result<(), RuntimeError>
        + Send
        + Sync,
>;

fn default_task_runner() -> TaskRunnerFn {
    Arc::new(|task, ctx, _models| {
        match task {
            TaskConfig::Cooking(_) => {
                ctx.set_phase_label("cooking_ready");
                tracing::info!("Cooking task chassis ready (Stage 1 state machine pending PR-2+)");
            }
            TaskConfig::PondFishing(_) => {
                ctx.set_phase_label("pond_ready");
                tracing::info!(
                    "PondFishing task chassis ready (Stage 2 state machine pending PR-2+)"
                );
            }
        }
        Ok(())
    })
}

struct ActiveRunHandles {
    stop: Arc<StopSignal>,
    input: Option<Arc<dyn InputController>>,
}

struct EngineSharedState {
    phase: Mutex<EnginePhase>,
    phase_cv: Condvar,
    active: Mutex<Option<ActiveRunHandles>>,
}

impl EngineSharedState {
    fn new() -> Self {
        Self {
            phase: Mutex::new(EnginePhase::Idle),
            phase_cv: Condvar::new(),
            active: Mutex::new(None),
        }
    }

    fn set_phase(&self, new_phase: EnginePhase) {
        let mut guard = self
            .phase
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *guard = new_phase;
        self.phase_cv.notify_all();
    }

    fn update_running_label(&self, run_id: u64, label: &str) {
        let mut guard = self
            .phase
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let EnginePhase::Running {
            run_id: active_id,
            phase_label,
            ..
        } = &mut *guard
        {
            if *active_id == run_id {
                *phase_label = label.to_string();
            }
        }
    }

    fn phase_snapshot(&self) -> EnginePhase {
        self.phase
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }
}

/// Single-process automation Engine facade.
pub struct Engine {
    config: AppConfig,
    asset_paths: AssetPaths,
    backend: Arc<dyn EngineBackend>,
    run_lock: Arc<RunLock>,
    log_ring: Arc<LogRing>,
    runner: TaskRunnerFn,
    state: Arc<EngineSharedState>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl Engine {
    /// Create a production `Engine` backed by the native Windows platform backend (or an
    /// unsupported-OS stub on non-Windows hosts).
    pub fn new(config: AppConfig, asset_paths: AssetPaths) -> Self {
        #[cfg(windows)]
        let backend: Arc<dyn EngineBackend> = Arc::new(WinEngineBackend::default());
        #[cfg(not(windows))]
        let backend: Arc<dyn EngineBackend> = Arc::new(UnsupportedOsBackend);

        Self::with_backend(
            config,
            asset_paths,
            backend,
            LogRing::new(DEFAULT_LOG_RING_CAPACITY),
            default_task_runner(),
        )
    }

    /// Create an `Engine` with injected backend, log ring, and task runner (for offline tests & CLI).
    pub fn with_backend(
        config: AppConfig,
        asset_paths: AssetPaths,
        backend: Arc<dyn EngineBackend>,
        log_ring: Arc<LogRing>,
        runner: TaskRunnerFn,
    ) -> Self {
        Self {
            config,
            asset_paths,
            backend,
            run_lock: Arc::new(RunLock::new()),
            log_ring,
            runner,
            state: Arc::new(EngineSharedState::new()),
            worker: Mutex::new(None),
        }
    }

    pub fn log_ring(&self) -> Arc<LogRing> {
        Arc::clone(&self.log_ring)
    }

    pub fn config(&self) -> &AppConfig {
        &self.config
    }

    pub fn asset_paths(&self) -> &AssetPaths {
        &self.asset_paths
    }

    /// Narrow serde API #1: start a task through preflight -> residual-key release -> focus handover
    /// -> SafetyGuard + WgcFrameSource -> conditional model load -> `catch_unwind` worker thread.
    pub fn start(&self, task: TaskConfig) -> Result<u64, RuntimeError> {
        // Join any already-finished worker thread from a previous run before acquiring RunLock.
        let run_guard: OwnedRunGuard = self.run_lock.try_acquire_owned()?;
        self.join_worker_if_present();

        let run_id = run_guard.run_id();
        let task_name = task_name_for(&task).to_string();
        self.state.set_phase(EnginePhase::Preflight);

        // Install process-level lock-free panic & Ctrl+C emergency release hooks (idempotent).
        install_panic_emergency_hook();
        install_console_ctrl_emergency_handler();

        // Always release any residual stuck keys before preflight.
        self.backend.release_residual_inputs();

        let stop = Arc::new(StopSignal::new());
        *self
            .state
            .active
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(ActiveRunHandles {
            stop: Arc::clone(&stop),
            input: None,
        });

        let fail_start = |err: RuntimeError| -> RuntimeError {
            let reason = StopReason::TaskError(err.to_string());
            stop.trigger(reason.clone());
            self.state
                .active
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .take();
            self.state.set_phase(EnginePhase::Stopped { run_id, reason });
            err
        };

        // 1. Preflight (window discovery, 16:9, DisplayConfig SDR fail-fast, UIPI fail-fast).
        let preflight = match self.backend.preflight() {
            Ok(p) => p,
            Err(e) => return Err(fail_start(e)),
        };

        // 2. Focus handover (SetForegroundWindow, wait up to 5s without AttachThreadInput/Alt hack).
        if let Err(e) = self
            .backend
            .ensure_foreground(preflight.hwnd, &stop, FOREGROUND_WAIT_TIMEOUT)
        {
            return Err(fail_start(e));
        }

        // 3. After foreground confirmed: start SafetyGuard + WgcFrameSource and arm InputController.
        let prepared = match self.backend.start_capture_and_safety(
            &preflight,
            run_id,
            &self.config,
            Arc::clone(&stop),
        ) {
            Ok(p) => p,
            Err(e) => return Err(fail_start(e)),
        };

        // Record active input so `stop()` can immediately trigger lock-free release.
        if let Some(ref mut active) = *self
            .state
            .active
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
        {
            active.input = Some(Arc::clone(&prepared.input));
        }

        // Register process-level panic/Ctrl+C callback for this controller.
        let reg_input = Arc::clone(&prepared.input);
        let emergency_reg = register_emergency_release(Arc::new(move || {
            reg_input.emergency_release_all();
        }));

        // 4. Task-scoped model load (Cooking = zero load; PondFishing = intra=4, inter=1 warmup).
        let mut model_pool = match self.backend.load_models_for_task(&task, &self.asset_paths) {
            Ok(pool) => pool,
            Err(e) => {
                prepared.input.emergency_release_all();
                drop(emergency_reg);
                if let Some(guards) = prepared.guards {
                    guards.shutdown();
                }
                return Err(fail_start(e));
            }
        };

        let started_ms = unix_timestamp_ms();
        self.state.set_phase(EnginePhase::Running {
            run_id,
            task_name: task_name.clone(),
            phase_label: "running".into(),
            started_ms,
        });
        tracing::info!("engine started run_id={run_id} task={task_name}");

        // 5. Spawn single supervised worker thread with `catch_unwind`.
        let diagnostics = Arc::new(DiagnosticWriter::new(
            DEFAULT_DIAGNOSTIC_QUEUE_CAPACITY,
            self.config.diagnostic_max_files,
        ));
        let diagnostics_dir = self.config.diagnostics_dir.clone();
        let clock = self.backend.clock();
        let runner = Arc::clone(&self.runner);
        let state = Arc::clone(&self.state);
        let phase_state = Arc::clone(&self.state);
        let phase_updater = Arc::new(move |label: &str| {
            phase_state.update_running_label(run_id, label);
        });

        let worker_stop = Arc::clone(&stop);
        let spawn_res = thread::Builder::new()
            .name(format!("petit-task-{run_id}"))
            .spawn(move || {
                let _run_guard = run_guard;
                let _emergency_reg = emergency_reg;
                let PreparedRun {
                    frames,
                    input,
                    guards,
                } = prepared;

                let ctx = TaskContext::new(
                    run_id,
                    frames,
                    Arc::clone(&input),
                    Arc::clone(&worker_stop),
                    clock,
                    diagnostics,
                    diagnostics_dir,
                    Some(phase_updater),
                );

                let outcome = catch_unwind(AssertUnwindSafe(|| {
                    runner(&task, &ctx, model_pool.as_mut())
                }));

                match outcome {
                    Ok(Ok(())) => {
                        worker_stop.trigger(StopReason::Completed);
                    }
                    Ok(Err(RuntimeError::Stopped(_))) => {
                        // Preserve first stop reason (e.g., Hotkey/FocusLost/UserRequested).
                        worker_stop.trigger(StopReason::UserRequested);
                    }
                    Ok(Err(err)) => {
                        input.emergency_release_all();
                        tracing::error!("task error in run_id={run_id}: {err}");
                        worker_stop.trigger(StopReason::TaskError(err.to_string()));
                    }
                    Err(panic_payload) => {
                        input.emergency_release_all();
                        let msg = extract_panic_message(&panic_payload);
                        tracing::error!("task panicked in run_id={run_id}: {msg}");
                        worker_stop.trigger(StopReason::Panic(msg));
                    }
                }

                // Unified teardown path (SafetyGuard & WgcFrameSource are always joined from here,
                // never from inside their own threads).
                state.set_phase(EnginePhase::Stopping);
                input.emergency_release_all();
                drop(ctx);
                if let Some(g) = guards {
                    g.shutdown();
                }

                state
                    .active
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .take();

                let final_reason = worker_stop.reason().unwrap_or(StopReason::Completed);
                tracing::info!("engine stopped run_id={run_id} reason={final_reason}");
                state.set_phase(EnginePhase::Stopped {
                    run_id,
                    reason: final_reason,
                });
                // `_emergency_reg` and `_run_guard` drop last after all resources are torn down.
            });

        match spawn_res {
            Ok(handle) => {
                *self
                    .worker
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(handle);
                Ok(run_id)
            }
            Err(e) => {
                let err = RuntimeError::Internal(format!("spawn task worker: {e}"));
                let reason = StopReason::TaskError(err.to_string());
                stop.trigger(reason.clone());
                self.state
                    .active
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .take();
                self.state.set_phase(EnginePhase::Stopped { run_id, reason });
                Err(err)
            }
        }
    }

    /// Narrow serde API #2: request immediate stop, release inputs, and wait for clean teardown.
    pub fn stop(&self) {
        let handles = self
            .state
            .active
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .as_ref()
            .map(|a| (Arc::clone(&a.stop), a.input.clone()));

        if let Some((stop, input)) = handles {
            if let Some(inp) = input {
                inp.emergency_release_all();
            }
            stop.trigger(StopReason::UserRequested);
            let cur = self.state.phase_snapshot();
            if matches!(cur, EnginePhase::Preflight | EnginePhase::Running { .. }) {
                self.state.set_phase(EnginePhase::Stopping);
            }
        }
        self.join_worker_if_present();
    }

    /// Narrow serde API #3: serializable engine status snapshot.
    pub fn status_snapshot(&self) -> EngineStatus {
        EngineStatus {
            phase: self.state.phase_snapshot(),
            estop_vk: self.config.estop_vk,
            freeze_threshold_ms: self.config.freeze_threshold_ms,
        }
    }

    /// Narrow serde API #4: read up to `limit` most recent structured log entries from `LogRing`.
    pub fn recent_logs(&self, limit: usize) -> Vec<LogEntry> {
        self.log_ring.recent(limit)
    }

    /// Wait until the current run enters `EnginePhase::Stopped` (or `Idle`), returning the status.
    pub fn wait_until_stopped(&self, timeout: Duration) -> Option<EngineStatus> {
        let deadline = Instant::now() + timeout;
        let mut guard = self
            .state
            .phase
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        loop {
            if matches!(*guard, EnginePhase::Idle | EnginePhase::Stopped { .. }) {
                let phase = guard.clone();
                drop(guard);
                self.join_worker_if_present();
                return Some(EngineStatus {
                    phase,
                    estop_vk: self.config.estop_vk,
                    freeze_threshold_ms: self.config.freeze_threshold_ms,
                });
            }
            let now = Instant::now();
            if now >= deadline {
                return None;
            }
            let remain = deadline.saturating_duration_since(now);
            let (new_guard, _) = self
                .state
                .phase_cv
                .wait_timeout(guard, remain)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard = new_guard;
        }
    }

    fn join_worker_if_present(&self) {
        let handle = self
            .worker
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take();
        if let Some(h) = handle {
            if h.thread().id() != thread::current().id() {
                let _ = h.join();
            }
        }
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.stop();
    }
}

fn task_name_for(task: &TaskConfig) -> &'static str {
    match task {
        TaskConfig::Cooking(_) => "cooking",
        TaskConfig::PondFishing(_) => "pond_fishing",
    }
}

fn unix_timestamp_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn extract_panic_message(payload: &Box<dyn Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "unknown panic payload".to_string()
    }
}

#[cfg(not(windows))]
struct UnsupportedOsBackend;

#[cfg(not(windows))]
impl EngineBackend for UnsupportedOsBackend {
    fn clock(&self) -> Arc<dyn Clock> {
        Arc::new(SystemClock)
    }

    fn release_residual_inputs(&self) {}

    fn preflight(&self) -> Result<PreflightResult, RuntimeError> {
        Err(RuntimeError::Platform(
            crate::platform::PlatformError::UnsupportedOs,
        ))
    }

    fn ensure_foreground(
        &self,
        _hwnd: isize,
        _stop: &StopSignal,
        _timeout: Duration,
    ) -> Result<(), RuntimeError> {
        Err(RuntimeError::Platform(
            crate::platform::PlatformError::UnsupportedOs,
        ))
    }

    fn start_capture_and_safety(
        &self,
        _preflight: &PreflightResult,
        _run_id: u64,
        _config: &AppConfig,
        _stop: Arc<StopSignal>,
    ) -> Result<PreparedRun, RuntimeError> {
        Err(RuntimeError::Platform(
            crate::platform::PlatformError::UnsupportedOs,
        ))
    }
}

/// Live Windows backend implementing real preflight, clean focus handover, `SafetyGuard`,
/// `WgcFrameSource`, and `WinInputController`.
#[cfg(windows)]
#[derive(Debug, Default)]
pub struct WinEngineBackend {
    pub explicit_hwnd: Option<isize>,
    pub title_filter: Option<String>,
}

#[cfg(windows)]
struct WinSessionGuards {
    safety: Option<crate::platform::win_focus::SafetyGuard>,
    wgc: Option<Arc<crate::platform::win_wgc::WgcFrameSource>>,
}

#[cfg(windows)]
impl ActiveSessionGuards for WinSessionGuards {
    fn shutdown(mut self: Box<Self>) {
        if let Some(wgc) = self.wgc.take() {
            wgc.shutdown();
        }
        drop(self.safety.take());
    }
}

#[cfg(windows)]
impl EngineBackend for WinEngineBackend {
    fn clock(&self) -> Arc<dyn Clock> {
        Arc::new(SystemClock)
    }

    fn release_residual_inputs(&self) {
        crate::platform::win_input::send_raw_whitelist_release();
    }

    fn preflight(&self) -> Result<PreflightResult, RuntimeError> {
        use crate::platform::win_display::{
            check_uipi_for_window, enable_process_pmv2, resolve_target_hwnd,
        };
        use crate::platform::PlatformError;

        enable_process_pmv2();
        let target = resolve_target_hwnd(self.explicit_hwnd, self.title_filter.as_deref())
            .map_err(|msg| RuntimeError::Platform(PlatformError::WindowUnavailable(msg)))?;

        if target.is_minimized {
            return Err(RuntimeError::Platform(PlatformError::WindowUnavailable(
                "target game window is minimized".into(),
            )));
        }
        if !target.is_16_9 {
            return Err(RuntimeError::Platform(PlatformError::InvalidAspectRatio {
                width: target.client_size[0],
                height: target.client_size[1],
            }));
        }
        if target.hdr.is_hdr {
            return Err(RuntimeError::Platform(PlatformError::HdrUnsupported {
                white_nits: target.hdr.white_nits,
            }));
        }

        let uipi = check_uipi_for_window(target.hwnd);
        if uipi.send_input_blocked_by_uipi {
            return Err(RuntimeError::PreflightFailed(format!(
                "UIPI elevation mismatch: target '{}' (PID {}) is Elevated while petit-kit is Standard; run as Administrator",
                target.title, uipi.target_pid
            )));
        }

        Ok(PreflightResult {
            hwnd: target.hwnd,
            client_size: target.client_size,
            hdr: target.hdr,
        })
    }

    fn ensure_foreground(
        &self,
        hwnd: isize,
        stop: &StopSignal,
        timeout: Duration,
    ) -> Result<(), RuntimeError> {
        use crate::platform::win_display::{
            is_window_foreground, is_window_minimized, is_window_valid, request_window_foreground,
        };
        use crate::platform::PlatformError;

        if !is_window_valid(hwnd) {
            return Err(RuntimeError::Platform(PlatformError::WindowClosed));
        }
        let _ = request_window_foreground(hwnd);
        if is_window_foreground(hwnd) && !is_window_minimized(hwnd) {
            return Ok(());
        }

        tracing::warn!(
            "SetForegroundWindow did not immediately focus HWND 0x{:X}; please click the game window within {}s",
            hwnd,
            timeout.as_secs()
        );
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            if stop.is_stopped() {
                return Err(RuntimeError::Stopped(stop.reason()));
            }
            if !is_window_valid(hwnd) {
                return Err(RuntimeError::Platform(PlatformError::WindowClosed));
            }
            if is_window_foreground(hwnd) && !is_window_minimized(hwnd) {
                return Ok(());
            }
            if stop.wait_timeout(Duration::from_millis(50)) {
                return Err(RuntimeError::Stopped(stop.reason()));
            }
        }

        Err(RuntimeError::PreflightFailed(format!(
            "timed out waiting {}s for target window HWND 0x{:X} to become foreground",
            timeout.as_secs(),
            hwnd
        )))
    }

    fn start_capture_and_safety(
        &self,
        preflight: &PreflightResult,
        run_id: u64,
        config: &AppConfig,
        stop: Arc<StopSignal>,
    ) -> Result<PreparedRun, RuntimeError> {
        use crate::platform::win_focus::SafetyGuard;
        use crate::platform::win_input::WinInputController;
        use crate::platform::win_wgc::WgcFrameSource;
        use crate::platform::SharedGeometryState;

        let geometry_state = Arc::new(SharedGeometryState::new());
        let input_concrete = Arc::new(WinInputController::with_geometry_state(
            preflight.hwnd,
            Arc::clone(&geometry_state),
            true,
        ));
        let input: Arc<dyn InputController> = input_concrete;

        let safety = SafetyGuard::start(
            preflight.hwnd,
            true,
            config.estop_vk,
            Arc::clone(&input),
            Arc::clone(&stop),
        )
        .map_err(RuntimeError::PreflightFailed)?;

        let wgc = match WgcFrameSource::start(
            preflight.hwnd,
            false,
            true,
            Duration::from_millis(config.freeze_threshold_ms),
            geometry_state,
            Arc::clone(&input),
            stop,
        ) {
            Ok(src) => Arc::new(src),
            Err(e) => {
                drop(safety);
                return Err(RuntimeError::Platform(e));
            }
        };

        input.arm(run_id);

        Ok(PreparedRun {
            frames: Arc::clone(&wgc) as Arc<dyn FrameSource>,
            input,
            guards: Some(Box::new(WinSessionGuards {
                safety: Some(safety),
                wgc: Some(wgc),
            })),
        })
    }
}

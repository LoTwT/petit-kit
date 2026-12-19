//! Explicit `Engine` lifecycle facade exposing 4 fully `serde`-serializable narrow APIs:
//! - `start(TaskConfig) -> Result<u64, EngineError>`
//! - `stop()`
//! - `status_snapshot() -> EngineStatus`
//! - `recent_logs(limit) -> Vec<LogEntry>`

use crate::platform::emergency::{
    install_console_ctrl_emergency_handler, install_panic_emergency_hook,
    register_emergency_release,
};
use crate::platform::{Clock, FrameSource, HdrStatus, InputController, PlatformError, SystemClock};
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
use thiserror::Error;

/// Focus handover timeout when `SetForegroundWindow` needs user confirmation.
pub const FOREGROUND_WAIT_TIMEOUT: Duration = Duration::from_secs(5);

/// Fully `serde`-serializable boundary error returned by `Engine::start`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Error)]
#[serde(tag = "code", content = "detail", rename_all = "snake_case")]
pub enum EngineError {
    #[error("another task is already running")]
    TaskAlreadyRunning,
    #[error("preflight failed: {0}")]
    PreflightFailed(String),
    #[error("window unavailable: {0}")]
    WindowUnavailable(String),
    #[error("target window was closed")]
    WindowClosed,
    #[error("display is in HDR mode (white_nits={white_nits:.1}); v1 requires SDR")]
    HdrUnsupported { white_nits: f32 },
    #[error("client area {width}x{height} is not 16:9")]
    InvalidAspectRatio { width: u32, height: u32 },
    #[error("model load failed: {0}")]
    ModelLoad(String),
    #[error("startup cancelled ({0:?})")]
    Stopped(Option<StopReason>),
    #[error("platform error: {0}")]
    Platform(String),
    #[error("unsupported on this OS (requires Windows 10/11)")]
    UnsupportedOs,
    #[error("internal engine error: {0}")]
    Internal(String),
}

impl From<PlatformError> for EngineError {
    fn from(err: PlatformError) -> Self {
        match err {
            PlatformError::WindowUnavailable(msg) => Self::WindowUnavailable(msg),
            PlatformError::WindowClosed => Self::WindowClosed,
            PlatformError::HdrUnsupported { white_nits } => Self::HdrUnsupported { white_nits },
            PlatformError::InvalidAspectRatio { width, height } => {
                Self::InvalidAspectRatio { width, height }
            }
            PlatformError::UnsupportedOs => Self::UnsupportedOs,
            other => Self::Platform(other.to_string()),
        }
    }
}

impl From<RuntimeError> for EngineError {
    fn from(err: RuntimeError) -> Self {
        match err {
            RuntimeError::TaskAlreadyRunning => Self::TaskAlreadyRunning,
            RuntimeError::PreflightFailed(msg) => Self::PreflightFailed(msg),
            RuntimeError::ModelLoad(msg) => Self::ModelLoad(msg),
            RuntimeError::Stopped(reason) => Self::Stopped(reason),
            RuntimeError::Platform(p) => Self::from(p),
            RuntimeError::Internal(msg) => Self::Internal(msg),
            other => Self::Internal(other.to_string()),
        }
    }
}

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
    /// Must NOT arm `InputController` if `stop` has already triggered.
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

struct ActiveRunEntry {
    run_id: u64,
    stop: Arc<StopSignal>,
    input: Option<Arc<dyn InputController>>,
    worker: Option<JoinHandle<()>>,
}

struct EngineLifecycle {
    phase: EnginePhase,
    current: Option<ActiveRunEntry>,
}

/// Generation-bound engine lifecycle container: `phase`, `run_id`, `stop`, `input`, and `worker`
/// are always mutated together under one mutex so stale `stop()` / `wait_until_stopped()` calls
/// can never corrupt or join a subsequent run generation.
struct EngineSharedState {
    lifecycle: Mutex<EngineLifecycle>,
    phase_cv: Condvar,
}

impl EngineSharedState {
    fn new() -> Self {
        Self {
            lifecycle: Mutex::new(EngineLifecycle {
                phase: EnginePhase::Idle,
                current: None,
            }),
            phase_cv: Condvar::new(),
        }
    }

    fn update_running_label(&self, run_id: u64, label: &str) {
        let mut guard = self
            .lifecycle
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let EnginePhase::Running {
            run_id: active_id,
            phase_label,
            ..
        } = &mut guard.phase
        {
            if *active_id == run_id {
                *phase_label = label.to_string();
            }
        }
    }

    fn set_phase_for_run(&self, run_id: u64, new_phase: EnginePhase) {
        let mut guard = self
            .lifecycle
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if guard.current.as_ref().is_some_and(|c| c.run_id == run_id) {
            guard.phase = new_phase;
            self.phase_cv.notify_all();
        }
    }

    fn phase_snapshot(&self) -> EnginePhase {
        self.lifecycle
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .phase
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

    /// Narrow serde API #1: start a task through atomic registration -> residual-key release ->
    /// preflight -> focus handover -> SafetyGuard + WgcFrameSource -> conditional model load ->
    /// `catch_unwind` worker thread.
    pub fn start(&self, task: TaskConfig) -> Result<u64, EngineError> {
        let run_guard: OwnedRunGuard = self.run_lock.try_acquire_owned().map_err(EngineError::from)?;
        let run_id = run_guard.run_id();
        let task_name = task_name_for(&task).to_string();
        let stop = Arc::new(StopSignal::new());

        // Take any finished worker handle from the previous generation and atomically register
        // `(run_id, stop, Preflight)` so a concurrent `stop()` can never miss this run.
        let prev_worker = {
            let mut lc = self
                .state
                .lifecycle
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let prev = lc.current.as_mut().and_then(|c| c.worker.take());
            lc.current = Some(ActiveRunEntry {
                run_id,
                stop: Arc::clone(&stop),
                input: None,
                worker: None,
            });
            lc.phase = EnginePhase::Preflight;
            self.state.phase_cv.notify_all();
            prev
        };
        if let Some(h) = prev_worker {
            if h.thread().id() != thread::current().id() {
                let _ = h.join();
            }
        }

        // Helper that preserves any already-triggered StopReason (e.g. UserRequested / FocusLost /
        // Hotkey) while transitioning ONLY this `run_id` cleanly to `Stopped`.
        let finalize_start_abort = |err: RuntimeError| -> EngineError {
            let fallback_reason = match &err {
                RuntimeError::Stopped(Some(r)) => r.clone(),
                RuntimeError::Stopped(None) => StopReason::UserRequested,
                other => StopReason::TaskError(other.to_string()),
            };
            stop.trigger(fallback_reason.clone());
            let final_reason = stop.reason().unwrap_or(fallback_reason);
            {
                let mut lc = self
                    .state
                    .lifecycle
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                if lc.current.as_ref().is_some_and(|c| c.run_id == run_id) {
                    if let Some(ref mut cur) = lc.current {
                        cur.input = None;
                    }
                    lc.phase = EnginePhase::Stopped {
                        run_id,
                        reason: final_reason,
                    };
                    self.state.phase_cv.notify_all();
                }
            }
            EngineError::from(err)
        };

        // Install process-level lock-free panic & Ctrl+C emergency release hooks (idempotent).
        install_panic_emergency_hook();
        install_console_ctrl_emergency_handler();

        // Always release any residual stuck keys before preflight.
        self.backend.release_residual_inputs();
        if stop.is_stopped() {
            return Err(finalize_start_abort(RuntimeError::Stopped(stop.reason())));
        }

        // 1. Preflight (window discovery, 16:9, DisplayConfig SDR fail-fast, UIPI fail-fast).
        let preflight = match self.backend.preflight() {
            Ok(p) => p,
            Err(e) => return Err(finalize_start_abort(e)),
        };
        if stop.is_stopped() {
            return Err(finalize_start_abort(RuntimeError::Stopped(stop.reason())));
        }

        // 2. Focus handover (SetForegroundWindow, wait up to 5s without AttachThreadInput/Alt hack).
        if let Err(e) = self
            .backend
            .ensure_foreground(preflight.hwnd, &stop, FOREGROUND_WAIT_TIMEOUT)
        {
            return Err(finalize_start_abort(e));
        }
        if stop.is_stopped() {
            return Err(finalize_start_abort(RuntimeError::Stopped(stop.reason())));
        }

        // 3. After foreground confirmed: start SafetyGuard + WgcFrameSource and arm InputController.
        let prepared = match self.backend.start_capture_and_safety(
            &preflight,
            run_id,
            &self.config,
            Arc::clone(&stop),
        ) {
            Ok(p) => p,
            Err(e) => return Err(finalize_start_abort(e)),
        };

        // Register active input into this run's lifecycle entry so `stop()` can release immediately.
        {
            let mut lc = self
                .state
                .lifecycle
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if let Some(ref mut cur) = lc.current {
                if cur.run_id == run_id {
                    cur.input = Some(Arc::clone(&prepared.input));
                }
            }
        }

        // Register process-level panic/Ctrl+C callback for this controller.
        let reg_input = Arc::clone(&prepared.input);
        let emergency_reg = register_emergency_release(Arc::new(move || {
            reg_input.emergency_release_all();
        }));

        // Check cancellation right after capture/safety startup before loading models.
        if stop.is_stopped() {
            prepared.input.emergency_release_all();
            drop(emergency_reg);
            if let Some(guards) = prepared.guards {
                guards.shutdown();
            }
            return Err(finalize_start_abort(RuntimeError::Stopped(stop.reason())));
        }

        // 4. Task-scoped model load (Cooking = zero load; PondFishing = intra=4, inter=1 warmup).
        let mut model_pool = match self.backend.load_models_for_task(&task, &self.asset_paths) {
            Ok(pool) => pool,
            Err(e) => {
                prepared.input.emergency_release_all();
                drop(emergency_reg);
                if let Some(guards) = prepared.guards {
                    guards.shutdown();
                }
                return Err(finalize_start_abort(e));
            }
        };

        // 5. Atomically check `!stop.is_stopped()`, transition to `Running`, spawn supervised
        // worker thread, and record its `JoinHandle` under `lifecycle` lock.
        let mut lc = self
            .state
            .lifecycle
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if stop.is_stopped() {
            drop(lc);
            prepared.input.emergency_release_all();
            drop(emergency_reg);
            if let Some(guards) = prepared.guards {
                guards.shutdown();
            }
            return Err(finalize_start_abort(RuntimeError::Stopped(stop.reason())));
        }

        let started_ms = unix_timestamp_ms();
        let diagnostics = Arc::new(DiagnosticWriter::new(
            self.config.diagnostics_dir.clone(),
            DEFAULT_DIAGNOSTIC_QUEUE_CAPACITY,
            self.config.diagnostic_max_files,
        ));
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
                state.set_phase_for_run(run_id, EnginePhase::Stopping);
                input.emergency_release_all();
                drop(ctx);
                if let Some(g) = guards {
                    g.shutdown();
                }

                let final_reason = worker_stop.reason().unwrap_or(StopReason::Completed);
                tracing::info!("engine stopped run_id={run_id} reason={final_reason}");
                {
                    let mut lc = state
                        .lifecycle
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    if lc.current.as_ref().is_some_and(|c| c.run_id == run_id) {
                        if let Some(ref mut cur) = lc.current {
                            cur.input = None;
                        }
                        lc.phase = EnginePhase::Stopped {
                            run_id,
                            reason: final_reason,
                        };
                        state.phase_cv.notify_all();
                    }
                }
                // `_emergency_reg` and `_run_guard` drop last after all resources are torn down.
            });

        match spawn_res {
            Ok(handle) => {
                if let Some(ref mut cur) = lc.current {
                    if cur.run_id == run_id {
                        cur.worker = Some(handle);
                    }
                }
                lc.phase = EnginePhase::Running {
                    run_id,
                    task_name: task_name.clone(),
                    phase_label: "running".into(),
                    started_ms,
                };
                self.state.phase_cv.notify_all();
                drop(lc);
                tracing::info!("engine started run_id={run_id} task={task_name}");
                Ok(run_id)
            }
            Err(e) => {
                drop(lc);
                Err(finalize_start_abort(RuntimeError::Internal(format!(
                    "spawn task worker: {e}"
                ))))
            }
        }
    }

    /// Narrow serde API #2: request immediate stop for the current run generation, release inputs,
    /// and wait cleanly for ONLY that run generation to settle (never mutating or joining a newer run).
    pub fn stop(&self) {
        let target = {
            let mut lc = self
                .state
                .lifecycle
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let EngineLifecycle { phase, current } = &mut *lc;
            let Some(cur) = current.as_mut() else {
                return;
            };
            let run_id = cur.run_id;
            let stop = Arc::clone(&cur.stop);
            let input = cur.input.clone();
            match phase {
                EnginePhase::Preflight => {
                    *phase = EnginePhase::Stopping;
                    self.state.phase_cv.notify_all();
                    Some((run_id, stop, input, None))
                }
                EnginePhase::Running {
                    run_id: active_id, ..
                } if *active_id == run_id => {
                    *phase = EnginePhase::Stopping;
                    self.state.phase_cv.notify_all();
                    Some((run_id, stop, input, None))
                }
                EnginePhase::Stopping => Some((run_id, stop, input, None)),
                EnginePhase::Stopped {
                    run_id: stopped_id, ..
                } if *stopped_id == run_id => {
                    let worker = cur.worker.take();
                    Some((run_id, stop, input, worker))
                }
                EnginePhase::Idle | EnginePhase::Running { .. } | EnginePhase::Stopped { .. } => {
                    None
                }
            }
        };

        let Some((target_run_id, stop, input, already_stopped_worker)) = target else {
            return;
        };

        if let Some(inp) = input {
            inp.emergency_release_all();
        }
        stop.trigger(StopReason::UserRequested);

        if let Some(h) = already_stopped_worker {
            if h.thread().id() != thread::current().id() {
                let _ = h.join();
            }
            return;
        }

        // Wait until `target_run_id` reaches `Stopped` (or is superseded by a newer run),
        // then take and join ONLY `target_run_id`'s worker handle.
        let worker_to_join = {
            let mut lc = self
                .state
                .lifecycle
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            loop {
                let same_gen = lc
                    .current
                    .as_ref()
                    .is_some_and(|c| c.run_id == target_run_id);
                if !same_gen {
                    break None;
                }
                if matches!(lc.phase, EnginePhase::Stopped { run_id, .. } if run_id == target_run_id)
                {
                    break lc.current.as_mut().and_then(|c| c.worker.take());
                }
                // Release any newly attached input handle if `start()` attached one during preflight.
                if let Some(ref inp) = lc.current.as_ref().and_then(|c| c.input.clone()) {
                    inp.emergency_release_all();
                }
                lc = self
                    .state
                    .phase_cv
                    .wait(lc)
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
            }
        };

        if let Some(h) = worker_to_join {
            if h.thread().id() != thread::current().id() {
                let _ = h.join();
            }
        }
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

    /// Wait until the observed run generation enters `EnginePhase::Stopped` (or `Idle`),
    /// joining ONLY that stopped generation's worker thread.
    pub fn wait_until_stopped(&self, timeout: Duration) -> Option<EngineStatus> {
        let deadline = Instant::now() + timeout;
        let mut lc = self
            .state
            .lifecycle
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let observed_run_id = lc.current.as_ref().map(|c| c.run_id);

        loop {
            match &lc.phase {
                EnginePhase::Idle => {
                    return Some(EngineStatus {
                        phase: EnginePhase::Idle,
                        estop_vk: self.config.estop_vk,
                        freeze_threshold_ms: self.config.freeze_threshold_ms,
                    });
                }
                EnginePhase::Stopped { run_id, .. } => {
                    let stopped_id = *run_id;
                    let phase = lc.phase.clone();
                    let worker = if lc.current.as_ref().is_some_and(|c| c.run_id == stopped_id) {
                        lc.current.as_mut().and_then(|c| c.worker.take())
                    } else {
                        None
                    };
                    drop(lc);
                    if let Some(h) = worker {
                        if h.thread().id() != thread::current().id() {
                            let _ = h.join();
                        }
                    }
                    return Some(EngineStatus {
                        phase,
                        estop_vk: self.config.estop_vk,
                        freeze_threshold_ms: self.config.freeze_threshold_ms,
                    });
                }
                _ => {
                    // If the run we started waiting on has already finished and a newer run began,
                    // do not block on or join the newer generation.
                    if let Some(orig) = observed_run_id {
                        if lc.current.as_ref().map(|c| c.run_id) != Some(orig) {
                            return Some(EngineStatus {
                                phase: lc.phase.clone(),
                                estop_vk: self.config.estop_vk,
                                freeze_threshold_ms: self.config.freeze_threshold_ms,
                            });
                        }
                    }
                }
            }

            let now = Instant::now();
            if now >= deadline {
                return None;
            }
            let remain = deadline.saturating_duration_since(now);
            let (new_lc, _) = self
                .state
                .phase_cv
                .wait_timeout(lc, remain)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            lc = new_lc;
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
        Err(RuntimeError::Platform(PlatformError::UnsupportedOs))
    }

    fn ensure_foreground(
        &self,
        _hwnd: isize,
        _stop: &StopSignal,
        _timeout: Duration,
    ) -> Result<(), RuntimeError> {
        Err(RuntimeError::Platform(PlatformError::UnsupportedOs))
    }

    fn start_capture_and_safety(
        &self,
        _preflight: &PreflightResult,
        _run_id: u64,
        _config: &AppConfig,
        _stop: Arc<StopSignal>,
    ) -> Result<PreparedRun, RuntimeError> {
        Err(RuntimeError::Platform(PlatformError::UnsupportedOs))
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

        if stop.is_stopped() {
            return Err(RuntimeError::Stopped(stop.reason()));
        }

        let geometry_state = Arc::new(SharedGeometryState::new());
        let input_concrete = Arc::new(WinInputController::with_geometry_state(
            preflight.hwnd,
            Arc::clone(&geometry_state),
            true,
        ));
        let input: Arc<dyn InputController> = input_concrete;

        // Arm BEFORE spawning SafetyGuard & WgcFrameSource so any immediate focus-loss, hotkey,
        // or capture-error emergency release disarms `input` permanently and is NEVER overwritten
        // by a subsequent `arm()`.
        input.arm(run_id);
        if stop.is_stopped() {
            input.emergency_release_all();
            return Err(RuntimeError::Stopped(stop.reason()));
        }

        let safety = match SafetyGuard::start(
            preflight.hwnd,
            true,
            config.estop_vk,
            Arc::clone(&input),
            Arc::clone(&stop),
        ) {
            Ok(s) => s,
            Err(msg) => {
                input.emergency_release_all();
                return Err(RuntimeError::PreflightFailed(msg));
            }
        };

        let wgc = match WgcFrameSource::start(
            preflight.hwnd,
            false,
            true,
            Duration::from_millis(config.freeze_threshold_ms),
            geometry_state,
            Arc::clone(&input),
            Arc::clone(&stop),
        ) {
            Ok(src) => Arc::new(src),
            Err(e) => {
                input.emergency_release_all();
                drop(safety);
                return Err(RuntimeError::Platform(e));
            }
        };

        if stop.is_stopped() {
            input.emergency_release_all();
            wgc.shutdown();
            drop(safety);
            return Err(RuntimeError::Stopped(stop.reason()));
        }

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

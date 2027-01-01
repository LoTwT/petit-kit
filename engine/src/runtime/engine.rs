//! Explicit `Engine` lifecycle facade exposing 4 fully `serde`-serializable narrow APIs:
//! - `start(TaskConfig) -> Result<u64, EngineError>`
//! - `stop()`
//! - `status_snapshot() -> EngineStatus`
//! - `recent_logs(limit) -> Vec<LogEntry>`
//!
//! Each run is isolated behind an independent `Arc<RunHandle>` owning its `StopSignal`,
//! completion `Condvar` + `StopReason`, `worker_tid`, and `JoinHandle` so cancellation,
//! waiting, and teardown are physically isolated per generation and never self-deadlock.

use crate::platform::emergency::{
    install_console_ctrl_emergency_handler, install_panic_emergency_hook,
    register_emergency_release,
};
use crate::platform::{Clock, FrameSource, HdrStatus, InputController, PlatformError, SystemClock};
use crate::runtime::config::{AppConfig, AssetPaths};
use crate::runtime::context::TaskContext;
use crate::runtime::diagnostics::{DiagnosticWriter, DEFAULT_DIAGNOSTIC_QUEUE_CAPACITY};
use crate::runtime::telemetry::TaskTelemetry;
use crate::runtime::{
    LogEntry, LogRing, OwnedRunGuard, RunLock, RuntimeError, StopReason, StopSignal,
    DEFAULT_LOG_RING_CAPACITY,
};
use crate::tasks::fishing::FishingLedgerStore;
use crate::tasks::TaskConfig;
use crate::vision::onnx_pool::{
    create_ort_environment, CoastalModelPool, OrtPoolConfig, PondModelPool, TaskModelKind,
    TaskModels,
};
use serde::{Deserialize, Serialize};
use std::any::Any;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::{self, JoinHandle, ThreadId};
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
            RuntimeError::SafetyStop { code, message } => {
                Self::Stopped(Some(StopReason::SafetyStop { code, message }))
            }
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

/// Structured result of a bounded stop call (`Engine::stop_with_outcome` /
/// `Engine::stop_with_outcome_until`), unambiguously distinguishing absence of a run,
/// clean completion (including OS worker thread & TLS destructor exit), self-stop, and timeout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EngineStopOutcome {
    /// No run has ever been registered on this `Engine`.
    NoRun,
    /// Invoked from inside the active run's own worker thread (stop triggered, no self-wait).
    SelfStop { run_id: u64 },
    /// The run reached `Stopped` and its OS worker thread (including TLS destructors) and
    /// input drain finished before the deadline.
    Completed { run_id: u64, reason: StopReason },
    /// The deadline elapsed while the worker thread (or its TLS destructors / in-flight input
    /// syscall drain) had not yet finished; waiting has been detached while inputs remain
    /// disarmed and any pending trailing whitelist release continues in the background.
    TimedOut { run_id: u64 },
}

/// Result of attempting a bounded reclamation of an `Engine`'s latest worker OS thread before
/// dropping or replacing an idle `Engine`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReclaimWorkerOutcome {
    /// No run exists or the latest run's OS worker thread (including TLS destructors) has exited.
    Exited,
    /// A run is still actively executing (`done_reason` has not been published yet).
    Active,
    /// The run published `Stopped` (or was already detached), yet its OS worker thread did not
    /// exit within the timeout (e.g. blocked in a TLS destructor); marked detached so drop never
    /// hangs, and caller should treat the engine as wedged.
    TimedOutDetached { run_id: u64 },
}

/// Serializable status snapshot returned by `Engine::status_snapshot()`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EngineStatus {
    pub phase: EnginePhase,
    pub estop_vk: u32,
    pub freeze_threshold_ms: u64,
    /// Optional zero-OCR live telemetry for the active or most recently stopped run.
    /// Cleared atomically when the next run enters `Preflight`.
    #[serde(default)]
    pub telemetry: Option<TaskTelemetry>,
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
    /// Must return `Err` if the OS whitelist release fails so startup aborts before arming.
    fn release_residual_inputs(&self) -> Result<(), PlatformError>;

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

    /// Pure pre-start model-file validation executed BEFORE residual-input release, preflight,
    /// focus handover, capture startup, or input arming. Production backends verify required
    /// `.onnx` files exist and are non-empty; offline/mock backends default to `Ok(())`.
    fn validate_models_prestart(
        &self,
        _task: &TaskConfig,
        _assets: &AssetPaths,
    ) -> Result<(), RuntimeError> {
        Ok(())
    }

    /// Whether `Engine::start_with_stop_signal` should install process-wide panic/Ctrl+C hooks
    /// and register this run's `InputController` in the global emergency-release registry.
    /// Production backends return `true`; isolated offline mock backends return `false` so
    /// process-wide emergency hooks never touch mock controllers (R4.1).
    fn register_process_emergency_hook(&self) -> bool {
        true
    }

    /// Load & warm up ONNX models for the given task (`TaskModels::None` for `Cooking` or mock
    /// backends; `TaskModels::Pond` for `PondFishing`; `TaskModels::Coastal` for `CoastalFishing`).
    fn load_models_for_task(
        &self,
        task: &TaskConfig,
        asset_paths: &AssetPaths,
    ) -> Result<TaskModels, RuntimeError> {
        load_task_models(task, asset_paths)
    }
}

/// Shared production loader constructing task-scoped [`TaskModels`] via `AssetPaths`.
///
/// - `TaskConfig::Cooking(_)` loads ZERO ONNX runtime or weights (`TaskModels::None`).
/// - `TaskConfig::PondFishing(_)` loads and warms up [`PondModelPool`].
/// - `TaskConfig::CoastalFishing(_)` loads and warms up [`CoastalModelPool`].
pub fn load_task_models(
    task: &TaskConfig,
    asset_paths: &AssetPaths,
) -> Result<TaskModels, RuntimeError> {
    match task {
        TaskConfig::Cooking(_) => Ok(TaskModels::None),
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
            Ok(TaskModels::Pond(Box::new(pool)))
        }
        TaskConfig::CoastalFishing(coastal_cfg) => {
            let env = create_ort_environment(asset_paths.ort_dylib.as_deref())
                .map_err(|e| RuntimeError::ModelLoad(e.to_string()))?;
            let ort_cfg = OrtPoolConfig {
                intra_threads: coastal_cfg.intra_threads,
                inter_threads: coastal_cfg.inter_threads,
                use_directml: coastal_cfg.use_directml,
            };
            let pool = CoastalModelPool::load(&env, &asset_paths.models_dir, ort_cfg, 2)
                .map_err(|e| RuntimeError::ModelLoad(e.to_string()))?;
            Ok(TaskModels::Coastal(Box::new(pool)))
        }
    }
}

/// Task execution callback executed on the Engine's single supervised worker thread.
pub type TaskRunnerFn = Arc<
    dyn Fn(&TaskConfig, &TaskContext, &mut TaskModels) -> Result<(), RuntimeError> + Send + Sync,
>;

/// Release-active runtime hard check enforcing that cooking never runs with loaded ONNX models.
pub fn ensure_cooking_has_no_models(has_models: bool) -> Result<(), RuntimeError> {
    if has_models {
        return Err(RuntimeError::Other(
            "cooking task forbids loaded ONNX models".into(),
        ));
    }
    Ok(())
}

/// Release-active runtime hard check enforcing exact 1:1 pairing between [`TaskConfig`] and
/// [`TaskModelKind`]:
/// - `TaskConfig::Cooking(_)` requires `TaskModelKind::None`
/// - `TaskConfig::PondFishing(_)` requires `TaskModelKind::Pond`
/// - `TaskConfig::CoastalFishing(_)` requires `TaskModelKind::Coastal`
pub fn validate_task_model_kind(
    task: &TaskConfig,
    kind: TaskModelKind,
) -> Result<(), RuntimeError> {
    match (task, kind) {
        (TaskConfig::Cooking(_), TaskModelKind::None) => Ok(()),
        (TaskConfig::Cooking(_), other) => Err(RuntimeError::Other(format!(
            "cooking task forbids loaded ONNX models (got {})",
            other.as_str()
        ))),
        (TaskConfig::PondFishing(_), TaskModelKind::Pond) => Ok(()),
        (TaskConfig::PondFishing(_), other) => Err(RuntimeError::Other(format!(
            "pond_fishing task requires TaskModels::Pond (got {})",
            other.as_str()
        ))),
        (TaskConfig::CoastalFishing(_), TaskModelKind::Coastal) => Ok(()),
        (TaskConfig::CoastalFishing(_), other) => Err(RuntimeError::Other(format!(
            "coastal_fishing task requires TaskModels::Coastal (got {})",
            other.as_str()
        ))),
    }
}

/// Release-active runtime hard check enforcing exact 1:1 pairing between [`TaskConfig`] and
/// [`TaskModels`].
pub fn validate_task_models_match(
    task: &TaskConfig,
    models: &TaskModels,
) -> Result<(), RuntimeError> {
    validate_task_model_kind(task, models.kind())
}

/// Default production/shared task runner dispatching `TaskConfig` variants to their vertical-slice
/// state machines using the `AssetPaths` resolved by `Engine`.
pub fn default_task_runner() -> TaskRunnerFn {
    Arc::new(|task, ctx, models| {
        validate_task_models_match(task, models)?;
        match (task, models) {
            (TaskConfig::Cooking(cfg), TaskModels::None) => {
                if let Some(vision) = ctx.preloaded_cooking_vision() {
                    crate::tasks::cooking::run_with_vision(cfg, ctx, vision)
                } else {
                    crate::tasks::cooking::run(cfg, ctx, ctx.asset_paths())
                }
            }
            (TaskConfig::PondFishing(cfg), TaskModels::Pond(pool)) => {
                crate::tasks::pond::run_pond_fishing(cfg, ctx, pool)
            }
            (TaskConfig::CoastalFishing(cfg), TaskModels::Coastal(pool)) => {
                crate::tasks::coastal::run_coastal_fishing(cfg, ctx, pool)
            }
            _ => unreachable!("validate_task_models_match enforces exact task-model pairing"),
        }
    })
}

/// Per-run generation handle physically isolating stop tokens, completion notification,
/// worker thread identity, and worker joining across consecutive runs.
struct RunHandle {
    run_id: u64,
    stop: Arc<StopSignal>,
    input: Mutex<Option<Arc<dyn InputController>>>,
    frames: Mutex<Option<Arc<dyn FrameSource>>>,
    done_reason: Mutex<Option<StopReason>>,
    done_cv: Condvar,
    worker_tid: Mutex<Option<ThreadId>>,
    worker: Mutex<Option<JoinHandle<()>>>,
    /// Signals when the worker OS thread has truly exited (`JoinHandle::join()` completed,
    /// AFTER all closure and OS `thread_local!` destructors have finished).
    worker_joined: Arc<(Mutex<bool>, Condvar)>,
    /// Set by `Engine::stop_with_timeout` when a wedged worker fails to exit within the bounded
    /// stop grace window after `StopSignal` + `emergency_release_all()` + `frames.close()`, so
    /// `Engine::drop()` will not block indefinitely waiting on an uninterruptible worker thread.
    detached_on_timeout: AtomicBool,
}

impl RunHandle {
    fn with_stop_signal(run_id: u64, stop: Arc<StopSignal>) -> Self {
        Self {
            run_id,
            stop,
            input: Mutex::new(None),
            frames: Mutex::new(None),
            done_reason: Mutex::new(None),
            done_cv: Condvar::new(),
            worker_tid: Mutex::new(None),
            worker: Mutex::new(None),
            worker_joined: Arc::new((Mutex::new(false), Condvar::new())),
            detached_on_timeout: AtomicBool::new(false),
        }
    }

    fn set_io(&self, input: Arc<dyn InputController>, frames: Arc<dyn FrameSource>) {
        *self
            .input
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(input);
        *self
            .frames
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(frames);
    }

    fn take_io_clones(&self) -> (Option<Arc<dyn InputController>>, Option<Arc<dyn FrameSource>>) {
        let input = self
            .input
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        let frames = self
            .frames
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        (input, frames)
    }

    fn register_worker(&self, handle: JoinHandle<()>) {
        let tid = handle.thread().id();
        *self
            .worker_tid
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(tid);
        *self
            .worker
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(handle);
    }

    fn is_current_thread_worker(&self) -> bool {
        *self
            .worker_tid
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            == Some(thread::current().id())
    }

    fn mark_done(&self, reason: StopReason) {
        // R2.1: Only `take()` inside the `input` and `frames` mutexes and drop outside the locks
        // so a slow `FrameSource` / `InputController` destructor can never block `take_io_clones()`.
        let old_input = self
            .input
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take();
        let old_frames = self
            .frames
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take();
        drop(old_input);
        drop(old_frames);
        let mut guard = self
            .done_reason
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if guard.is_none() {
            *guard = Some(reason);
        }
        self.done_cv.notify_all();
    }

    fn join_worker_blocking(&self) {
        let handle = self
            .worker
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take();
        if let Some(h) = handle {
            if h.thread().id() != thread::current().id() {
                let _ = h.join();
            }
            let (lock, cv) = &*self.worker_joined;
            let mut joined = lock
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            *joined = true;
            cv.notify_all();
            return;
        }
        // If a bounded waiter already moved the `JoinHandle` into its OS-join helper thread,
        // wait synchronously on `worker_joined` so `Engine::stop()` still guarantees full OS
        // thread exit (including TLS destructors).
        let has_worker = self
            .worker_tid
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .is_some();
        if !has_worker || self.is_current_thread_worker() {
            return;
        }
        let (lock, cv) = &*self.worker_joined;
        let mut joined = lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        while !*joined {
            joined = cv
                .wait(joined)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
    }

    /// Wait until the worker OS thread has actually exited (`JoinHandle::join()` completed,
    /// strictly AFTER all closure and OS `thread_local!` destructors finish), bounded by
    /// `deadline`.
    ///
    /// Note: `JoinHandle::is_finished()` can flip `true` BEFORE OS-level TLS destructors run, so
    /// bounded waits delegate the blocking OS `join()` to a single per-handle helper thread and
    /// wait on `worker_joined` with `Condvar::wait_timeout`. Returns `false` if the worker is
    /// still blocked past `deadline`.
    fn join_worker_until(&self, deadline: Instant) -> bool {
        if self.is_current_thread_worker() {
            return true;
        }
        let handle = self
            .worker
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take();
        if let Some(h) = handle {
            let joined_state = Arc::clone(&self.worker_joined);
            let spawn_res = thread::Builder::new()
                .name(format!("petit-worker-join-{}", self.run_id))
                .spawn(move || {
                    let _ = h.join();
                    let (lock, cv) = &*joined_state;
                    let mut joined = lock
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    *joined = true;
                    cv.notify_all();
                });
            if spawn_res.is_err() {
                return false;
            }
        } else {
            let has_worker = self
                .worker_tid
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .is_some();
            if !has_worker {
                return true;
            }
        }

        let (lock, cv) = &*self.worker_joined;
        let mut joined = lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        loop {
            if *joined {
                return true;
            }
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            let remain = deadline.saturating_duration_since(now);
            let (next_guard, _) = cv
                .wait_timeout(joined, remain)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            joined = next_guard;
        }
    }

    /// Wait strictly for THIS `RunHandle`'s completion, joining ONLY THIS `RunHandle`'s worker.
    ///
    /// - When `timeout` is `None` (`Engine::stop()` / normal `Engine::drop()`), waits and joins
    ///   strictly synchronously.
    /// - When `timeout` is `Some(dur)` (`Engine::stop_with_timeout` / `Engine::wait_until_stopped`),
    ///   the single deadline covers BOTH `done_reason` publication AND actual OS thread exit
    ///   (including thread-local / closure destructors after `mark_done()`), returning `None` if
    ///   the thread is still blocked when `deadline` elapses.
    fn wait_done(&self, timeout: Option<Duration>) -> Option<StopReason> {
        self.wait_done_deadline(timeout.map(|t| Instant::now() + t))
    }

    fn wait_done_deadline(&self, deadline: Option<Instant>) -> Option<StopReason> {
        if self.is_current_thread_worker() {
            return None;
        }
        let reason = {
            let mut guard = self
                .done_reason
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            loop {
                if let Some(ref r) = *guard {
                    break r.clone();
                }
                if self.is_current_thread_worker() {
                    return None;
                }
                match deadline {
                    None => {
                        guard = self
                            .done_cv
                            .wait(guard)
                            .unwrap_or_else(|poisoned| poisoned.into_inner());
                    }
                    Some(dl) => {
                        let now = Instant::now();
                        if now >= dl {
                            return None;
                        }
                        let remain = dl.saturating_duration_since(now);
                        let (new_guard, _) = self
                            .done_cv
                            .wait_timeout(guard, remain)
                            .unwrap_or_else(|poisoned| poisoned.into_inner());
                        guard = new_guard;
                    }
                }
            }
        };
        match deadline {
            None => self.join_worker_blocking(),
            Some(dl) => {
                if !self.join_worker_until(dl) {
                    return None;
                }
            }
        }
        Some(reason)
    }
}

struct EngineLifecycle {
    phase: EnginePhase,
    current: Option<Arc<RunHandle>>,
    telemetry: Option<TaskTelemetry>,
}

struct EngineSharedState {
    lifecycle: Mutex<EngineLifecycle>,
}

impl EngineSharedState {
    fn new() -> Self {
        Self {
            lifecycle: Mutex::new(EngineLifecycle {
                phase: EnginePhase::Idle,
                current: None,
                telemetry: None,
            }),
        }
    }

    fn update_running_label(&self, handle: &Arc<RunHandle>, label: &str) {
        let mut guard = self
            .lifecycle
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if guard
            .current
            .as_ref()
            .is_some_and(|c| Arc::ptr_eq(c, handle))
        {
            if let EnginePhase::Running {
                run_id: active_id,
                phase_label,
                ..
            } = &mut guard.phase
            {
                if *active_id == handle.run_id {
                    *phase_label = label.to_string();
                }
            }
        }
    }

    fn update_telemetry(&self, handle: &Arc<RunHandle>, telemetry: TaskTelemetry) {
        let mut guard = self
            .lifecycle
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if guard
            .current
            .as_ref()
            .is_some_and(|c| Arc::ptr_eq(c, handle))
        {
            guard.telemetry = Some(telemetry);
        }
    }

    fn set_phase_if_current(&self, handle: &Arc<RunHandle>, new_phase: EnginePhase) {
        let mut guard = self
            .lifecycle
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if guard
            .current
            .as_ref()
            .is_some_and(|c| Arc::ptr_eq(c, handle))
        {
            guard.phase = new_phase;
        }
    }

    fn status_fields_snapshot(&self) -> (EnginePhase, Option<TaskTelemetry>) {
        let guard = self
            .lifecycle
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        (guard.phase.clone(), guard.telemetry.clone())
    }

    fn telemetry_if_current(&self, handle: &Arc<RunHandle>) -> Option<TaskTelemetry> {
        let guard = self
            .lifecycle
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if guard
            .current
            .as_ref()
            .is_some_and(|c| Arc::ptr_eq(c, handle))
        {
            guard.telemetry.clone()
        } else {
            None
        }
    }
}

/// Single-process automation Engine facade.
pub struct Engine {
    config: AppConfig,
    asset_paths: AssetPaths,
    backend: Arc<dyn EngineBackend>,
    run_lock: Arc<RunLock>,
    log_ring: Arc<LogRing>,
    fishing_ledger: Option<Arc<FishingLedgerStore>>,
    runner: TaskRunnerFn,
    state: Arc<EngineSharedState>,
    #[cfg(test)]
    prestart_test_hook: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
    #[cfg(test)]
    fail_emergency_drain_spawn: AtomicBool,
}

pub(crate) fn process_run_lock() -> Arc<RunLock> {
    static PROCESS_RUN_LOCK: OnceLock<Arc<RunLock>> = OnceLock::new();
    Arc::clone(PROCESS_RUN_LOCK.get_or_init(|| Arc::new(RunLock::new())))
}

impl Engine {
    /// Create a production `Engine` backed by the native Windows platform backend (or an
    /// unsupported-OS stub on non-Windows hosts), sharing an existing `Arc<LogRing>` so
    /// log sequence numbers stay continuous across idle `Engine` rebuilds. All production
    /// instances share the process-wide `RunLock` so a second `start()` is rejected with
    /// `EngineError::TaskAlreadyRunning` before preflight or `InputOwnership`.
    pub fn new_with_log_ring(
        config: AppConfig,
        asset_paths: AssetPaths,
        log_ring: Arc<LogRing>,
    ) -> Self {
        #[cfg(windows)]
        let backend: Arc<dyn EngineBackend> = Arc::new(WinEngineBackend::default());
        #[cfg(not(windows))]
        let backend: Arc<dyn EngineBackend> = Arc::new(UnsupportedOsBackend);

        Self::with_backend_and_run_lock(
            config,
            asset_paths,
            backend,
            log_ring,
            default_task_runner(),
            process_run_lock(),
        )
    }

    /// Create a production `Engine` backed by the native Windows platform backend (or an
    /// unsupported-OS stub on non-Windows hosts). All production `Engine::new()` instances
    /// in the same process share a single process-wide `RunLock` so a second `start()` is
    /// rejected with `EngineError::TaskAlreadyRunning` before preflight or `InputOwnership`.
    pub fn new(config: AppConfig, asset_paths: AssetPaths) -> Self {
        Self::new_with_log_ring(
            config,
            asset_paths,
            LogRing::new(DEFAULT_LOG_RING_CAPACITY),
        )
    }

    /// Create an `Engine` with injected backend, log ring, and task runner (for offline tests & CLI).
    /// Keeps an isolated `RunLock` per instance for deterministic test isolation.
    pub fn with_backend(
        config: AppConfig,
        asset_paths: AssetPaths,
        backend: Arc<dyn EngineBackend>,
        log_ring: Arc<LogRing>,
        runner: TaskRunnerFn,
    ) -> Self {
        Self::with_backend_and_run_lock(
            config,
            asset_paths,
            backend,
            log_ring,
            runner,
            Arc::new(RunLock::new()),
        )
    }

    pub(crate) fn with_backend_and_run_lock(
        config: AppConfig,
        asset_paths: AssetPaths,
        backend: Arc<dyn EngineBackend>,
        log_ring: Arc<LogRing>,
        runner: TaskRunnerFn,
        run_lock: Arc<RunLock>,
    ) -> Self {
        Self {
            config,
            asset_paths,
            backend,
            run_lock,
            log_ring,
            fishing_ledger: None,
            runner,
            state: Arc::new(EngineSharedState::new()),
            #[cfg(test)]
            prestart_test_hook: Mutex::new(None),
            #[cfg(test)]
            fail_emergency_drain_spawn: AtomicBool::new(false),
        }
    }

    /// Attach a long-lived shared [`FishingLedgerStore`] so live fishing runs commit incremental
    /// deltas directly into the host's in-memory daily ledger (e.g. `PetitBridgeCore` or CLI).
    pub fn with_fishing_ledger(mut self, ledger: Option<Arc<FishingLedgerStore>>) -> Self {
        self.fishing_ledger = ledger;
        self
    }

    pub fn fishing_ledger(&self) -> Option<Arc<FishingLedgerStore>> {
        self.fishing_ledger.clone()
    }

    #[cfg(test)]
    pub(crate) fn set_prestart_test_hook(&self, hook: Option<Arc<dyn Fn() + Send + Sync>>) {
        *self
            .prestart_test_hook
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = hook;
    }

    #[cfg(test)]
    pub(crate) fn set_fail_emergency_drain_spawn(&self, fail: bool) {
        self.fail_emergency_drain_spawn
            .store(fail, Ordering::SeqCst);
    }

    #[cfg(test)]
    pub(crate) fn run_lock_ref(&self) -> &Arc<RunLock> {
        &self.run_lock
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

    /// Narrow serde API #1: start a task through atomic `RunHandle` registration -> residual-key
    /// release -> preflight -> focus handover -> SafetyGuard + WgcFrameSource -> conditional model
    /// load -> atomic `Preflight -> Running` transition and `catch_unwind` worker thread.
    pub fn start(&self, task: TaskConfig) -> Result<u64, EngineError> {
        self.start_with_stop_signal(task, Arc::new(StopSignal::new()))
    }

    /// Start a task bound to a caller-created `Arc<StopSignal>` so cancellation requests arriving
    /// BEFORE `RunHandle` publication (e.g. while a bridge is handing off to a blocking thread)
    /// share the exact same stop token with zero cancellation gap.
    pub fn start_with_stop_signal(
        &self,
        task: TaskConfig,
        stop_signal: Arc<StopSignal>,
    ) -> Result<u64, EngineError> {
        if stop_signal.is_stopped() {
            return Err(EngineError::Stopped(stop_signal.reason()));
        }
        let run_guard: OwnedRunGuard = self
            .run_lock
            .try_acquire_owned()
            .map_err(EngineError::from)?;
        let run_id = run_guard.run_id();
        let task_name = task_name_for(&task).to_string();
        let handle = Arc::new(RunHandle::with_stop_signal(run_id, stop_signal));

        // Atomically install the new `Arc<RunHandle>`, publish `Preflight`, and clear any
        // previous run's telemetry (R2) so a new task's preflight never exposes stale telemetry.
        let prev_handle = {
            let mut lc = self
                .state
                .lifecycle
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let prev = lc.current.replace(Arc::clone(&handle));
            lc.phase = EnginePhase::Preflight;
            lc.telemetry = None;
            prev
        };
        if let Some(prev) = prev_handle {
            if !prev.detached_on_timeout.load(Ordering::Acquire) {
                prev.join_worker_blocking();
            }
        }

        let finalize_start_abort = |err: RuntimeError| -> EngineError {
            let fallback_reason = match &err {
                RuntimeError::SafetyStop { code, message } => StopReason::SafetyStop {
                    code: code.clone(),
                    message: message.clone(),
                },
                RuntimeError::Stopped(Some(r)) => r.clone(),
                RuntimeError::Stopped(None) => StopReason::UserRequested,
                other => StopReason::TaskError(other.to_string()),
            };
            // First-writer-wins: if an external stop (e.g. UserRequested / Hotkey / FocusLost)
            // already triggered `handle.stop`, preserve it as the authoritative reason for BOTH
            // `EnginePhase::Stopped` AND the returned `EngineError::Stopped(Some(final_reason))`.
            let won_race = handle.stop.trigger_and_report(fallback_reason.clone());
            let final_reason = handle.stop.reason().unwrap_or(fallback_reason);
            self.state.set_phase_if_current(
                &handle,
                EnginePhase::Stopped {
                    run_id,
                    reason: final_reason.clone(),
                },
            );
            handle.mark_done(final_reason.clone());
            if !won_race {
                EngineError::Stopped(Some(final_reason))
            } else {
                EngineError::from(err)
            }
        };

        let finalize_start_panic = |msg: String| -> EngineError {
            tracing::error!("engine preflight panicked in run_id={run_id}: {msg}");
            let panic_reason = StopReason::Panic(msg.clone());
            let won_race = handle.stop.trigger_and_report(panic_reason.clone());
            let final_reason = handle.stop.reason().unwrap_or(panic_reason);
            self.state.set_phase_if_current(
                &handle,
                EnginePhase::Stopped {
                    run_id,
                    reason: final_reason.clone(),
                },
            );
            handle.mark_done(final_reason.clone());
            if !won_race {
                EngineError::Stopped(Some(final_reason))
            } else {
                EngineError::Internal(format!("preflight panicked: {msg}"))
            }
        };

        // 0. Capture-independent task configuration pre-start validation BEFORE any OS/backend
        //    side effects (no residual input release, preflight, focus handover, capture, or arming).
        //    Checks `handle.stop` both before and immediately after validation so a concurrent
        //    `stop()` never leaks into `release_residual_inputs()` or diverges from `status_snapshot()`.
        if handle.stop.is_stopped() {
            return Err(finalize_start_abort(RuntimeError::Stopped(
                handle.stop.reason(),
            )));
        }
        #[cfg(test)]
        {
            let hook = self
                .prestart_test_hook
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .clone();
            if let Some(h) = hook {
                h();
            }
        }
        let preloaded_cooking_vision = match catch_unwind(AssertUnwindSafe(|| match &task {
            TaskConfig::Cooking(cooking_cfg) => {
                match crate::tasks::cooking::validate_prestart(cooking_cfg, &self.asset_paths) {
                    Ok(vision) => Ok(Some(vision)),
                    Err(err) => {
                        if let RuntimeError::SafetyStop {
                            ref code,
                            ref message,
                        } = err
                        {
                            tracing::warn!(
                                "prestart safety stop in run_id={run_id}: safety_stop({code}): {message}"
                            );
                        }
                        Err(err)
                    }
                }
            }
            TaskConfig::PondFishing(pond_cfg) => {
                crate::tasks::pond::validate_prestart(pond_cfg).map(|()| None)
            }
            TaskConfig::CoastalFishing(coastal_cfg) => {
                crate::tasks::coastal::validate_prestart(coastal_cfg).map(|()| None)
            }
        })) {
            Ok(Ok(vision)) => vision,
            Ok(Err(err)) => return Err(finalize_start_abort(err)),
            Err(payload) => return Err(finalize_start_panic(extract_panic_message(&payload))),
        };
        match catch_unwind(AssertUnwindSafe(|| {
            self.backend.validate_models_prestart(&task, &self.asset_paths)
        })) {
            Ok(Ok(())) => {}
            Ok(Err(err)) => return Err(finalize_start_abort(err)),
            Err(payload) => return Err(finalize_start_panic(extract_panic_message(&payload))),
        }
        if handle.stop.is_stopped() {
            return Err(finalize_start_abort(RuntimeError::Stopped(
                handle.stop.reason(),
            )));
        }

        // Install process-level lock-free panic & Ctrl+C emergency release hooks (idempotent)
        // for live/production backends only (R4.1).
        if self.backend.register_process_emergency_hook() {
            install_panic_emergency_hook();
            install_console_ctrl_emergency_handler();
        }

        // Always release any residual stuck keys before preflight; fail fast if release fails.
        match catch_unwind(AssertUnwindSafe(|| self.backend.release_residual_inputs())) {
            Ok(Ok(())) => {}
            Ok(Err(err)) => return Err(finalize_start_abort(RuntimeError::Platform(err))),
            Err(payload) => return Err(finalize_start_panic(extract_panic_message(&payload))),
        }
        if handle.stop.is_stopped() {
            return Err(finalize_start_abort(RuntimeError::Stopped(
                handle.stop.reason(),
            )));
        }

        // 1. Preflight (window discovery, 16:9, DisplayConfig SDR fail-fast, UIPI fail-fast).
        let preflight = match catch_unwind(AssertUnwindSafe(|| self.backend.preflight())) {
            Ok(Ok(p)) => p,
            Ok(Err(e)) => return Err(finalize_start_abort(e)),
            Err(payload) => return Err(finalize_start_panic(extract_panic_message(&payload))),
        };
        if handle.stop.is_stopped() {
            return Err(finalize_start_abort(RuntimeError::Stopped(
                handle.stop.reason(),
            )));
        }

        // 2. Focus handover (SetForegroundWindow, wait up to 5s without AttachThreadInput/Alt hack).
        match catch_unwind(AssertUnwindSafe(|| {
            self.backend
                .ensure_foreground(preflight.hwnd, &handle.stop, FOREGROUND_WAIT_TIMEOUT)
        })) {
            Ok(Ok(())) => {}
            Ok(Err(e)) => return Err(finalize_start_abort(e)),
            Err(payload) => return Err(finalize_start_panic(extract_panic_message(&payload))),
        }
        if handle.stop.is_stopped() {
            return Err(finalize_start_abort(RuntimeError::Stopped(
                handle.stop.reason(),
            )));
        }

        // 3. After foreground confirmed: start SafetyGuard + WgcFrameSource and arm InputController.
        let prepared = match catch_unwind(AssertUnwindSafe(|| {
            self.backend.start_capture_and_safety(
                &preflight,
                run_id,
                &self.config,
                Arc::clone(&handle.stop),
            )
        })) {
            Ok(Ok(p)) => p,
            Ok(Err(e)) => return Err(finalize_start_abort(e)),
            Err(payload) => return Err(finalize_start_panic(extract_panic_message(&payload))),
        };

        // Attach active input & frame source to this `RunHandle` and optionally register the
        // process-level panic/Ctrl+C callback (skipped for isolated mock backends, R4.1).
        handle.set_io(Arc::clone(&prepared.input), Arc::clone(&prepared.frames));
        let emergency_reg = if self.backend.register_process_emergency_hook() {
            let reg_input = Arc::downgrade(&prepared.input);
            Some(register_emergency_release(Arc::new(move || {
                if let Some(inp) = reg_input.upgrade() {
                    inp.emergency_release_all();
                }
            })))
        } else {
            None
        };

        if handle.stop.is_stopped() {
            prepared.input.emergency_release_all();
            drop(emergency_reg);
            if let Some(guards) = prepared.guards {
                guards.shutdown();
            }
            return Err(finalize_start_abort(RuntimeError::Stopped(
                handle.stop.reason(),
            )));
        }

        // 4. Task-scoped model load (Cooking = zero load; Pond/Coastal = intra=4, inter=1 warmup).
        //    Guarded with `catch_unwind` so a panic (e.g. incompatible ORT runtime) always releases
        //    inputs, shuts down WGC/SafetyGuard, marks `RunHandle` done with `StopReason::Panic`,
        //    and returns a structured `EngineError::Internal` instead of wedging the engine.
        let mut model_pool = match catch_unwind(AssertUnwindSafe(|| {
            self.backend.load_models_for_task(&task, &self.asset_paths)
        })) {
            Ok(Ok(pool)) => pool,
            Ok(Err(e)) => {
                prepared.input.emergency_release_all();
                drop(emergency_reg);
                if let Some(guards) = prepared.guards {
                    guards.shutdown();
                }
                return Err(finalize_start_abort(e));
            }
            Err(payload) => {
                let msg = extract_panic_message(&payload);
                let _ = catch_unwind(AssertUnwindSafe(|| {
                    prepared.input.emergency_release_all();
                }));
                drop(emergency_reg);
                if let Some(guards) = prepared.guards {
                    let _ = catch_unwind(AssertUnwindSafe(|| {
                        guards.shutdown();
                    }));
                }
                return Err(finalize_start_panic(msg));
            }
        };

        // Resolve or open the fishing daily ledger BEFORE acquiring `self.state.lifecycle` so
        // `status_snapshot()` and `initiate_stop_bounded()` (`stopSync <= 100 ms`) never wait
        // behind filesystem I/O or corrupt-ledger backup `sync_all()`.
        let fishing_ledger = match &task {
            TaskConfig::PondFishing(_) | TaskConfig::CoastalFishing(_) => {
                self.fishing_ledger.clone().or_else(|| {
                    self.asset_paths
                        .ledger_path
                        .clone()
                        .map(FishingLedgerStore::open_read_write)
                })
            }
            TaskConfig::Cooking(_) => None,
        };

        // 5. Atomic `Preflight -> Running` transition under `lifecycle` lock:
        //    verifies `current == handle && phase == Preflight && !handle.stop.is_stopped()`
        //    in the exact same critical section that `stop()` uses to trigger `StopSignal`.
        let mut lc = self
            .state
            .lifecycle
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let can_start = lc
            .current
            .as_ref()
            .is_some_and(|c| Arc::ptr_eq(c, &handle))
            && lc.phase == EnginePhase::Preflight
            && !handle.stop.is_stopped();
        if !can_start {
            drop(lc);
            prepared.input.emergency_release_all();
            drop(emergency_reg);
            if let Some(guards) = prepared.guards {
                guards.shutdown();
            }
            return Err(finalize_start_abort(RuntimeError::Stopped(
                handle.stop.reason(),
            )));
        }

        let started_ms = unix_timestamp_ms();
        let diagnostics = Arc::new(DiagnosticWriter::new(
            self.config.diagnostics_dir.clone(),
            DEFAULT_DIAGNOSTIC_QUEUE_CAPACITY,
            self.config.diagnostic_max_files,
        ));
        let clock = self.backend.clock();
        let asset_paths = self.asset_paths.clone();
        let runner = Arc::clone(&self.runner);
        let state = Arc::clone(&self.state);
        let worker_handle = Arc::clone(&handle);
        let label_state = Arc::clone(&self.state);
        let label_handle = Arc::clone(&handle);
        let telemetry_state = Arc::clone(&self.state);
        let telemetry_handle = Arc::clone(&handle);
        let keep_display_awake = self.backend.register_process_emergency_hook();
        let phase_updater = Arc::new(move |label: &str| {
            label_state.update_running_label(&label_handle, label);
        });
        let telemetry_updater = Arc::new(move |telemetry: TaskTelemetry| {
            telemetry_state.update_telemetry(&telemetry_handle, telemetry);
        });

        let spawn_res = thread::Builder::new()
            .name(format!("petit-task-{run_id}"))
            .spawn(move || {
                let _run_guard = run_guard;
                let _emergency_reg = emergency_reg;
                let _display_awake = if keep_display_awake {
                    Some(crate::platform::DisplayAwakeGuard::acquire())
                } else {
                    None
                };
                let PreparedRun {
                    frames,
                    input,
                    guards,
                } = prepared;

                let ctx = TaskContext::new(
                    run_id,
                    frames,
                    Arc::clone(&input),
                    Arc::clone(&worker_handle.stop),
                    clock,
                    diagnostics,
                    Some(phase_updater),
                )
                .with_asset_paths(asset_paths)
                .with_preloaded_cooking_vision(preloaded_cooking_vision)
                .with_telemetry_updater(Some(telemetry_updater))
                .with_fishing_ledger(fishing_ledger);

                // Re-check cancellation right before invoking the user runner in case an OS
                // safety guard fired between `spawn` and the worker's first instruction.
                if !worker_handle.stop.is_stopped() {
                    let outcome = catch_unwind(AssertUnwindSafe(|| {
                        runner(&task, &ctx, &mut model_pool)
                    }));

                    match outcome {
                        Ok(Ok(())) => {
                            worker_handle.stop.trigger(StopReason::Completed);
                        }
                        Ok(Err(RuntimeError::SafetyStop { code, message })) => {
                            input.emergency_release_all();
                            tracing::warn!(
                                "task safety stop in run_id={run_id}: safety_stop({code}): {message}"
                            );
                            worker_handle
                                .stop
                                .trigger(StopReason::SafetyStop { code, message });
                        }
                        Ok(Err(RuntimeError::Stopped(_))) => {
                            // Only an already-active `StopSignal` is authoritative for external
                            // stop reasons (Hotkey / FocusLost / Frozen / UserRequested / etc.).
                            // A task returning `RuntimeError::Stopped` when `StopSignal` was NEVER
                            // triggered cannot forge an external stop reason; treat it as TaskError
                            // and perform emergency input release.
                            if !worker_handle.stop.is_stopped() {
                                input.emergency_release_all();
                                tracing::error!(
                                    "task returned RuntimeError::Stopped without active StopSignal in run_id={run_id}"
                                );
                                worker_handle.stop.trigger(StopReason::TaskError(
                                    "task returned Stopped without active StopSignal".into(),
                                ));
                            }
                        }
                        Ok(Err(err)) => {
                            input.emergency_release_all();
                            tracing::error!("task error in run_id={run_id}: {err}");
                            worker_handle.stop.trigger(StopReason::TaskError(err.to_string()));
                        }
                        Err(panic_payload) => {
                            input.emergency_release_all();
                            let msg = extract_panic_message(&panic_payload);
                            tracing::error!("task panicked in run_id={run_id}: {msg}");
                            worker_handle.stop.trigger(StopReason::Panic(msg));
                        }
                    }
                }

                // Unified teardown path (SafetyGuard & WgcFrameSource are always shut down here,
                // never self-joined by watcher/capture threads).
                state.set_phase_if_current(&worker_handle, EnginePhase::Stopping);
                input.emergency_release_all();
                drop(ctx);
                if let Some(g) = guards {
                    g.shutdown();
                }

                let final_reason = worker_handle
                    .stop
                    .reason()
                    .unwrap_or(StopReason::Completed);
                tracing::info!("engine stopped run_id={run_id} reason={final_reason}");
                state.set_phase_if_current(
                    &worker_handle,
                    EnginePhase::Stopped {
                        run_id,
                        reason: final_reason.clone(),
                    },
                );
                // Publish completion strictly on this `RunHandle` before dropping `_run_guard`.
                worker_handle.mark_done(final_reason);
            });

        match spawn_res {
            Ok(join_handle) => {
                // Record `worker_tid` and `JoinHandle` BEFORE releasing `lifecycle` lock so any
                // subsequent `stop()` (including self-stop from inside the runner!) immediately
                // observes the exact worker thread ID.
                handle.register_worker(join_handle);
                lc.phase = EnginePhase::Running {
                    run_id,
                    task_name: task_name.clone(),
                    phase_label: "running".into(),
                    started_ms,
                };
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

    fn initiate_stop_bounded(
        &self,
        expected_run_id: Option<u64>,
        deadline: Option<Instant>,
    ) -> Option<(Arc<RunHandle>, bool)> {
        let (handle, input, frames) = {
            let mut lc = self
                .state
                .lifecycle
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let cur = lc.current.as_ref()?;
            if let Some(expected) = expected_run_id {
                if cur.run_id != expected {
                    return None;
                }
            }
            let handle = Arc::clone(cur);
            // Trigger `StopSignal` INSIDE the lifecycle lock BEFORE updating `phase` so
            // `start()`'s `Preflight -> Running` transition can never observe an untriggered signal.
            handle.stop.trigger(StopReason::UserRequested);
            if matches!(lc.phase, EnginePhase::Preflight | EnginePhase::Running { .. }) {
                lc.phase = EnginePhase::Stopping;
            }
            let (input, frames) = handle.take_io_clones();
            (handle, input, frames)
        };

        // Immediately close the active FrameSource BEFORE any input drain wait so workers blocked
        // in frame capture wake right away even if another thread is stuck in an OS input syscall.
        if let Some(src) = frames {
            src.close();
        }

        let input_drained = if let Some(inp) = input {
            match deadline {
                None => {
                    inp.emergency_release_all();
                    true
                }
                Some(dl) => {
                    #[cfg(test)]
                    let inject_spawn_err =
                        self.fail_emergency_drain_spawn.load(Ordering::Acquire);
                    #[cfg(not(test))]
                    let inject_spawn_err = false;

                    drain_input_until_or_handoff(inp, handle.run_id, dl, |name, task| {
                        if inject_spawn_err {
                            return Err(std::io::Error::new(
                                std::io::ErrorKind::WouldBlock,
                                "simulated emergency drain thread spawn failure",
                            ));
                        }
                        thread::Builder::new().name(name).spawn(task).map(|_| ())
                    })
                }
            }
        } else {
            true
        };

        Some((handle, input_drained))
    }

    fn initiate_stop(&self) -> Option<Arc<RunHandle>> {
        self.initiate_stop_bounded(None, None).map(|(h, _)| h)
    }

    /// Return the latest registered `run_id` on this `Engine` (`None` while still `Idle`).
    pub fn current_run_id(&self) -> Option<u64> {
        self.state
            .lifecycle
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .current
            .as_ref()
            .map(|h| h.run_id)
    }

    /// Atomically read both the current [`EnginePhase`] and the latest registered `run_id`
    /// under a single `lifecycle` lock acquisition (R1.1b).
    pub fn current_phase_and_run_id(&self) -> (EnginePhase, Option<u64>) {
        let lc = self
            .state
            .lifecycle
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        (lc.phase.clone(), lc.current.as_ref().map(|h| h.run_id))
    }

    /// Narrow serde API #2: trigger immediate stop on the current `RunHandle` inside the lifecycle
    /// lock, release inputs, and wait strictly for THAT `RunHandle` to complete.
    ///
    /// If invoked from inside the active run's own worker thread (e.g., task runner calling
    /// `engine.stop()`), triggers stop + emergency release and returns immediately without
    /// self-waiting or self-joining.
    pub fn stop(&self) {
        let Some(handle) = self.initiate_stop() else {
            return;
        };
        // Self-stop guard BEFORE waiting on `done_cv`: never block the worker thread on itself.
        if handle.is_current_thread_worker() {
            return;
        }
        let _ = handle.wait_done(None);
    }

    /// Bounded stop returning an explicit [`EngineStopOutcome`] bounded by a single `deadline`
    /// covering input drain, worker completion, and OS thread (TLS destructor) exit.
    pub fn stop_with_outcome_until(&self, deadline: Instant) -> EngineStopOutcome {
        self.stop_matching_with_outcome_until(None, deadline)
    }

    /// Generation-bound stop (R1.1): stops ONLY if `lc.current.run_id == expected_run_id`; if the
    /// target run already finished and was replaced by a newer run, returns `NoRun` without
    /// touching the newer generation.
    pub fn stop_run_with_outcome_until(
        &self,
        expected_run_id: u64,
        deadline: Instant,
    ) -> EngineStopOutcome {
        self.stop_matching_with_outcome_until(Some(expected_run_id), deadline)
    }

    fn stop_matching_with_outcome_until(
        &self,
        expected_run_id: Option<u64>,
        deadline: Instant,
    ) -> EngineStopOutcome {
        let Some((handle, input_drained)) = self.initiate_stop_bounded(expected_run_id, Some(deadline))
        else {
            return EngineStopOutcome::NoRun;
        };
        if handle.is_current_thread_worker() {
            return EngineStopOutcome::SelfStop {
                run_id: handle.run_id,
            };
        }
        match (input_drained, handle.wait_done_deadline(Some(deadline))) {
            (true, Some(reason)) => EngineStopOutcome::Completed {
                run_id: handle.run_id,
                reason,
            },
            _ => {
                handle.detached_on_timeout.store(true, Ordering::Release);
                tracing::warn!(
                    run_id = handle.run_id,
                    input_drained,
                    "engine worker or input drain did not finish before stop deadline; detaching wait while keeping inputs disarmed"
                );
                EngineStopOutcome::TimedOut {
                    run_id: handle.run_id,
                }
            }
        }
    }

    /// Bounded stop returning an explicit [`EngineStopOutcome`] within `timeout`.
    pub fn stop_with_outcome(&self, timeout: Duration) -> EngineStopOutcome {
        self.stop_with_outcome_until(Instant::now() + timeout)
    }

    /// Trigger immediate stop + emergency input release + frame-source closure, then wait at most
    /// `timeout` for the active worker thread to exit.
    ///
    /// Returns `Some(StopReason)` if the worker completed within `timeout`, or `None` if no run is
    /// active, if invoked from the worker thread, or if the worker remained wedged past `timeout`.
    /// When `timeout` elapses on a wedged worker, marks the `RunHandle` as `detached_on_timeout` so
    /// subsequent `Engine::drop()` will not block indefinitely while keeping physical inputs
    /// disarmed and `OwnedRunGuard` held on the worker thread.
    pub fn stop_with_timeout(&self, timeout: Duration) -> Option<StopReason> {
        match self.stop_with_outcome(timeout) {
            EngineStopOutcome::Completed { reason, .. } => Some(reason),
            EngineStopOutcome::NoRun
            | EngineStopOutcome::SelfStop { .. }
            | EngineStopOutcome::TimedOut { .. } => None,
        }
    }

    /// Attempt to confirm and reclaim the latest run's OS worker thread (including TLS destructors)
    /// within `timeout`, without triggering stop on an actively running task.
    ///
    /// Used before dropping or replacing an idle/stopped `Engine` so a worker thread wedged inside
    /// a TLS destructor after publishing `Stopped` never deadlocks `Engine::drop()`.
    pub fn try_reclaim_exited_worker(&self, timeout: Duration) -> ReclaimWorkerOutcome {
        let handle = {
            let lc = self
                .state
                .lifecycle
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            match lc.current.as_ref() {
                Some(h) => Arc::clone(h),
                None => return ReclaimWorkerOutcome::Exited,
            }
        };
        if handle.detached_on_timeout.load(Ordering::Acquire) {
            return ReclaimWorkerOutcome::TimedOutDetached {
                run_id: handle.run_id,
            };
        }
        let has_done = handle
            .done_reason
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .is_some();
        if !has_done {
            return ReclaimWorkerOutcome::Active;
        }
        if handle.join_worker_until(Instant::now() + timeout) {
            ReclaimWorkerOutcome::Exited
        } else {
            handle.detached_on_timeout.store(true, Ordering::Release);
            ReclaimWorkerOutcome::TimedOutDetached {
                run_id: handle.run_id,
            }
        }
    }

    /// Narrow serde API #3: serializable engine status snapshot.
    pub fn status_snapshot(&self) -> EngineStatus {
        let (phase, telemetry) = self.state.status_fields_snapshot();
        EngineStatus {
            phase,
            estop_vk: self.config.estop_vk,
            freeze_threshold_ms: self.config.freeze_threshold_ms,
            telemetry,
        }
    }

    /// Narrow serde API #4: read up to `limit` most recent structured log entries from `LogRing`.
    pub fn recent_logs(&self, limit: usize) -> Vec<LogEntry> {
        self.log_ring.recent(limit)
    }

    /// Wait strictly for the currently registered `RunHandle` to finish, joining ONLY that
    /// generation's worker and returning that generation's `Stopped { run_id, reason }`.
    /// Never observes or joins a subsequent run generation.
    pub fn wait_until_stopped(&self, timeout: Duration) -> Option<EngineStatus> {
        let handle = {
            let lc = self
                .state
                .lifecycle
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if lc.phase == EnginePhase::Idle && lc.current.is_none() {
                return Some(EngineStatus {
                    phase: EnginePhase::Idle,
                    estop_vk: self.config.estop_vk,
                    freeze_threshold_ms: self.config.freeze_threshold_ms,
                    telemetry: lc.telemetry.clone(),
                });
            }
            lc.current.clone()?
        };

        let reason = handle.wait_done(Some(timeout))?;
        Some(EngineStatus {
            phase: EnginePhase::Stopped {
                run_id: handle.run_id,
                reason,
            },
            estop_vk: self.config.estop_vk,
            freeze_threshold_ms: self.config.freeze_threshold_ms,
            telemetry: self.state.telemetry_if_current(&handle),
        })
    }

    #[cfg(test)]
    pub(crate) fn current_run_handle_waiter(&self) -> Option<impl FnOnce(Duration) -> Option<EngineStatus>> {
        let handle = {
            let lc = self
                .state
                .lifecycle
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            lc.current.clone()?
        };
        let state = Arc::clone(&self.state);
        let estop_vk = self.config.estop_vk;
        let freeze_threshold_ms = self.config.freeze_threshold_ms;
        Some(move |timeout: Duration| {
            let reason = handle.wait_done(Some(timeout))?;
            Some(EngineStatus {
                phase: EnginePhase::Stopped {
                    run_id: handle.run_id,
                    reason,
                },
                estop_vk,
                freeze_threshold_ms,
                telemetry: state.telemetry_if_current(&handle),
            })
        })
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        // R2.2: Check `detached_on_timeout` BEFORE calling `initiate_stop()` so a timed-out
        // engine whose background drain/cleanup is already in flight never re-enters unbounded
        // `emergency_release_all()` during `Drop`.
        let cur = {
            let lc = self
                .state
                .lifecycle
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            lc.current.clone()
        };
        let Some(cur_handle) = cur else {
            return;
        };
        if cur_handle.detached_on_timeout.load(Ordering::Acquire)
            || cur_handle.is_current_thread_worker()
        {
            return;
        }
        let Some(handle) = self.initiate_stop() else {
            return;
        };
        if handle.is_current_thread_worker()
            || handle.detached_on_timeout.load(Ordering::Acquire)
        {
            return;
        }
        let _ = handle.wait_done(None);
    }
}

/// Bounded emergency input drain with background `petit-emergency-drain-*` handoff.
///
/// If the bounded drain times out and spawning the background drain thread fails, performs an
/// immediate non-blocking bounded fallback (`emergency_release_until(Instant::now())`) without
/// exceeding the timeout budget while preserving the input controller's dirty cleanup flag so
/// the sender cleans up once its syscall exits.
pub(crate) fn drain_input_until_or_handoff<F>(
    inp: Arc<dyn InputController>,
    run_id: u64,
    deadline: Instant,
    spawn_drain: F,
) -> bool
where
    F: FnOnce(String, Box<dyn FnOnce() + Send>) -> std::io::Result<()>,
{
    if inp.emergency_release_until(deadline) {
        return true;
    }
    // Preserve Invariant 1: never abandon the trailing whitelist release.
    // Hand off blocking drain + trailing release to a background thread so
    // once the stuck syscall exits, the trailing release still runs.
    let bg_inp = Arc::clone(&inp);
    let thread_name = format!("petit-emergency-drain-{run_id}");
    if let Err(err) = spawn_drain(
        thread_name,
        Box::new(move || {
            bg_inp.emergency_release_all();
        }),
    ) {
        tracing::error!(
            run_id,
            error = %err,
            "failed to spawn background emergency input drain thread; attempting immediate bounded fallback while keeping dirty cleanup flag"
        );
        let _ = inp.emergency_release_until(Instant::now());
    }
    false
}

fn task_name_for(task: &TaskConfig) -> &'static str {
    match task {
        TaskConfig::Cooking(_) => "cooking",
        TaskConfig::PondFishing(_) => "pond_fishing",
        TaskConfig::CoastalFishing(_) => "coastal_fishing",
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

    fn release_residual_inputs(&self) -> Result<(), PlatformError> {
        Ok(())
    }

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

    fn release_residual_inputs(&self) -> Result<(), PlatformError> {
        crate::platform::InputOwnership::global()
            .claim_and_release(crate::platform::win_input::send_raw_whitelist_release)
    }

    fn validate_models_prestart(
        &self,
        task: &TaskConfig,
        assets: &AssetPaths,
    ) -> Result<(), RuntimeError> {
        match task {
            TaskConfig::Cooking(_) => Ok(()),
            TaskConfig::PondFishing(_) => {
                crate::vision::onnx_pool::validate_pond_model_files(&assets.models_dir)
                    .map_err(|e| RuntimeError::ModelLoad(e.to_string()))?;
                crate::vision::onnx_pool::validate_ort_dylib_file(assets.ort_dylib.as_deref())
                    .map_err(|e| RuntimeError::ModelLoad(e.to_string()))
            }
            TaskConfig::CoastalFishing(_) => {
                crate::vision::onnx_pool::validate_coastal_model_files(&assets.models_dir)
                    .map_err(|e| RuntimeError::ModelLoad(e.to_string()))?;
                crate::vision::onnx_pool::validate_ort_dylib_file(assets.ort_dylib.as_deref())
                    .map_err(|e| RuntimeError::ModelLoad(e.to_string()))
            }
        }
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
        input.arm(run_id).map_err(RuntimeError::Platform)?;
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
            Arc::downgrade(&input),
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

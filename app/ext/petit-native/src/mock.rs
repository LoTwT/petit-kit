//! Compile-isolated offline mock backend and deterministic scripted task runner for
//! `petit-native` unit tests and headless NSH development/testing (`PETIT_BRIDGE_MOCK=1`).
//!
//! Strictly gated behind `#[cfg(any(test, debug_assertions, feature = "mock"))]` so release
//! builds without the `mock` feature never even compile this module.
//!
//! R4 isolation invariant: Mock mode NEVER invokes `trigger_process_emergency_release()`,
//! `trigger_raw_whitelist_release_nonblocking()`, or any physical Win32 `SendInput`, nor does
//! it register callbacks into the process-wide emergency registry.

#[cfg(test)]
use petit_engine::platform::{InputAction, InputIntent};
use petit_engine::platform::{
    Clock, Frame, FrameSource, HdrStatus, InputController, MockInputController, PlatformError,
    ReplayFrameSource, SystemClock,
};
use petit_engine::runtime::{
    ActiveSessionGuards, AppConfig, AssetPaths, CookingLiveTelemetry, EngineBackend,
    FishingLiveTelemetry, PreflightResult, PreparedRun, RuntimeError, StopReason, StopSignal,
    TaskRunnerFn, TaskTelemetry,
};
use petit_engine::tasks::TaskConfig;
use petit_engine::tasks::fishing::FishingSessionStats;
use petit_engine::vision::onnx_pool::TaskModels;
#[cfg(test)]
use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// Deterministic offline scenario driven by `PETIT_BRIDGE_MOCK_SCENARIO` or unit tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MockScenario {
    /// Preflight succeeds; worker stays in `Running` until `StopSignal` fires.
    RunningHold,
    /// `ensure_foreground` holds in `Preflight` until `StopSignal` fires or timeout elapses.
    PreflightHold,
    /// Worker enters `Running` and immediately returns a structured `RuntimeError::SafetyStop`.
    SafetyStop,
    /// Worker enters `Running` and ignores `StopSignal` until manually unblocked (simulates wedged worker).
    Wedged,
    /// Preflight succeeds; worker logs and completes immediately (`StopReason::Completed`).
    QuickComplete,
    /// Preflight fails with `PlatformError::HdrUnsupported { white_nits: 400.0 }`.
    PreflightError,
    /// Worker blocks inside `MockInputController`'s OS syscall window (`during_syscall_hook`)
    /// until manually unblocked (R2 regression scenario).
    #[cfg(test)]
    SyscallDrainHold,
    /// Worker installs a blocking `thread_local!` guard and returns `Ok(())` so `Engine`
    /// publishes `Stopped` + `mark_done()` before the OS thread hangs in TLS `Drop` (R3/R6).
    #[cfg(test)]
    TlsDropHold,
}

impl MockScenario {
    pub fn from_env() -> Self {
        let raw = std::env::var("PETIT_BRIDGE_MOCK_SCENARIO").unwrap_or_default();
        Self::parse(&raw)
    }

    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "preflight_hold" => Self::PreflightHold,
            "safety_stop" => Self::SafetyStop,
            "wedged" => Self::Wedged,
            "quick_complete" => Self::QuickComplete,
            "preflight_error" => Self::PreflightError,
            _ => Self::RunningHold,
        }
    }
}

/// Observable wrapper around `ReplayFrameSource` recording whether `FrameSource::close()` ran.
struct ObservableFrameSource {
    inner: ReplayFrameSource,
    closed: Arc<AtomicBool>,
}

impl ObservableFrameSource {
    fn new(closed: Arc<AtomicBool>) -> Self {
        Self {
            inner: ReplayFrameSource::from_frames(Vec::new()),
            closed,
        }
    }
}

impl FrameSource for ObservableFrameSource {
    fn latest_frame(&self) -> Option<Arc<Frame>> {
        self.inner.latest_frame()
    }

    fn wait_frame_after_seq(
        &self,
        after_seq: u64,
        timeout: Duration,
    ) -> Result<Arc<Frame>, PlatformError> {
        self.inner.wait_frame_after_seq(after_seq, timeout)
    }

    fn capture_fresh_after(
        &self,
        after: Instant,
        timeout: Duration,
    ) -> Result<Arc<Frame>, PlatformError> {
        self.inner.capture_fresh_after(after, timeout)
    }

    fn close(&self) {
        self.closed.store(true, Ordering::SeqCst);
        self.inner.close();
    }
}

#[cfg(test)]
struct BlockingTlsGuard {
    entered: Arc<(Mutex<bool>, Condvar)>,
    unblock: Arc<(Mutex<bool>, Condvar)>,
    max_hold: Duration,
}

#[cfg(test)]
impl Drop for BlockingTlsGuard {
    fn drop(&mut self) {
        signal_flag(&self.entered);
        let _ = wait_flag(&self.unblock, self.max_hold);
    }
}

#[cfg(test)]
thread_local! {
    static MOCK_BLOCKING_TLS: RefCell<Option<BlockingTlsGuard>> = const { RefCell::new(None) };
}

/// Shared synchronization & observability handle for deterministic mock tests.
pub struct MockControl {
    pub scenario: Mutex<MockScenario>,
    pub input: Arc<MockInputController>,
    pub shared_release_counter: Arc<AtomicU64>,
    pub frame_source_closed: Arc<AtomicBool>,
    preflight_entered: Arc<(Mutex<bool>, Condvar)>,
    running_entered: Arc<(Mutex<bool>, Condvar)>,
    wedged_unblock: Arc<(Mutex<bool>, Condvar)>,
    #[cfg(test)]
    syscall_entered: Arc<(Mutex<bool>, Condvar)>,
    #[cfg(test)]
    syscall_unblock: Arc<(Mutex<bool>, Condvar)>,
    #[cfg(test)]
    hold_after_syscall: AtomicBool,
    #[cfg(test)]
    post_syscall_unblock: Arc<(Mutex<bool>, Condvar)>,
    #[cfg(test)]
    tls_drop_entered: Arc<(Mutex<bool>, Condvar)>,
    #[cfg(test)]
    tls_drop_unblock: Arc<(Mutex<bool>, Condvar)>,
    preflight_hold_timeout: Duration,
    wedged_max_hold: Duration,
}

impl MockControl {
    pub fn new(scenario: MockScenario) -> Arc<Self> {
        let shared_release_counter = Arc::new(AtomicU64::new(0));
        let input = Arc::new(
            MockInputController::new()
                .with_shared_release_counter(Arc::clone(&shared_release_counter)),
        );
        Arc::new(Self {
            scenario: Mutex::new(scenario),
            input,
            shared_release_counter,
            frame_source_closed: Arc::new(AtomicBool::new(false)),
            preflight_entered: Arc::new((Mutex::new(false), Condvar::new())),
            running_entered: Arc::new((Mutex::new(false), Condvar::new())),
            wedged_unblock: Arc::new((Mutex::new(false), Condvar::new())),
            #[cfg(test)]
            syscall_entered: Arc::new((Mutex::new(false), Condvar::new())),
            #[cfg(test)]
            syscall_unblock: Arc::new((Mutex::new(false), Condvar::new())),
            #[cfg(test)]
            hold_after_syscall: AtomicBool::new(false),
            #[cfg(test)]
            post_syscall_unblock: Arc::new((Mutex::new(false), Condvar::new())),
            #[cfg(test)]
            tls_drop_entered: Arc::new((Mutex::new(false), Condvar::new())),
            #[cfg(test)]
            tls_drop_unblock: Arc::new((Mutex::new(false), Condvar::new())),
            preflight_hold_timeout: Duration::from_secs(30),
            wedged_max_hold: Duration::from_secs(10),
        })
    }

    pub fn scenario(&self) -> MockScenario {
        *self
            .scenario
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Pure mock-only non-blocking emergency release accounting (never calls Win32 `SendInput`
    /// or `trigger_process_emergency_release`).
    pub fn record_mock_preflight_release(&self) {
        self.shared_release_counter.fetch_add(1, Ordering::SeqCst);
    }

    #[cfg(test)]
    pub fn set_scenario(&self, scenario: MockScenario) {
        *self
            .scenario
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = scenario;
        self.frame_source_closed.store(false, Ordering::SeqCst);
        reset_flag(&self.preflight_entered);
        reset_flag(&self.running_entered);
        reset_flag(&self.wedged_unblock);
        reset_flag(&self.syscall_entered);
        reset_flag(&self.syscall_unblock);
        self.hold_after_syscall.store(false, Ordering::SeqCst);
        reset_flag(&self.post_syscall_unblock);
        reset_flag(&self.tls_drop_entered);
        reset_flag(&self.tls_drop_unblock);
        self.input.set_during_syscall_hook(None);
    }

    #[cfg(test)]
    pub fn release_count(&self) -> u64 {
        self.shared_release_counter.load(Ordering::SeqCst)
    }

    #[cfg(test)]
    pub fn is_frame_source_closed(&self) -> bool {
        self.frame_source_closed.load(Ordering::SeqCst)
    }

    fn mark_preflight_entered(&self) {
        signal_flag(&self.preflight_entered);
    }

    fn mark_running_entered(&self) {
        signal_flag(&self.running_entered);
    }

    #[cfg(test)]
    pub fn wait_preflight_entered(&self, timeout: Duration) -> bool {
        wait_flag(&self.preflight_entered, timeout)
    }

    #[cfg(test)]
    pub fn wait_running_entered(&self, timeout: Duration) -> bool {
        wait_flag(&self.running_entered, timeout)
    }

    #[cfg(test)]
    pub fn wait_syscall_entered(&self, timeout: Duration) -> bool {
        wait_flag(&self.syscall_entered, timeout)
    }

    #[cfg(test)]
    pub fn unblock_syscall(&self) {
        signal_flag(&self.syscall_unblock);
    }

    #[cfg(test)]
    pub fn set_hold_after_syscall(&self, hold: bool) {
        self.hold_after_syscall.store(hold, Ordering::SeqCst);
    }

    #[cfg(test)]
    pub fn unblock_post_syscall(&self) {
        signal_flag(&self.post_syscall_unblock);
    }

    #[cfg(test)]
    pub fn wait_tls_drop_entered(&self, timeout: Duration) -> bool {
        wait_flag(&self.tls_drop_entered, timeout)
    }

    #[cfg(test)]
    pub fn unblock_tls_drop(&self) {
        signal_flag(&self.tls_drop_unblock);
    }

    #[cfg(test)]
    pub fn unblock_wedged(&self) {
        signal_flag(&self.wedged_unblock);
    }

    fn wait_wedged_unblock(&self) {
        let _ = wait_flag(&self.wedged_unblock, self.wedged_max_hold);
    }
}

fn signal_flag(pair: &(Mutex<bool>, Condvar)) {
    let (mu, cv) = pair;
    let mut flag = mu.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    *flag = true;
    cv.notify_all();
}

#[cfg(test)]
fn reset_flag(pair: &(Mutex<bool>, Condvar)) {
    let (mu, _) = pair;
    let mut flag = mu.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    *flag = false;
}

fn wait_flag(pair: &(Mutex<bool>, Condvar), timeout: Duration) -> bool {
    let deadline = Instant::now() + timeout;
    let (mu, cv) = pair;
    let mut flag = mu.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    loop {
        if *flag {
            return true;
        }
        let now = Instant::now();
        if now >= deadline {
            return false;
        }
        let remain = deadline.saturating_duration_since(now);
        let (next, _) = cv
            .wait_timeout(flag, remain)
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        flag = next;
    }
}

struct NoopGuards;
impl ActiveSessionGuards for NoopGuards {
    fn shutdown(self: Box<Self>) {}
}

pub struct MockEngineBackend {
    control: Arc<MockControl>,
}

impl MockEngineBackend {
    pub fn new(control: Arc<MockControl>) -> Self {
        Self { control }
    }
}

impl EngineBackend for MockEngineBackend {
    fn clock(&self) -> Arc<dyn Clock> {
        Arc::new(SystemClock)
    }

    fn release_residual_inputs(&self) -> Result<(), PlatformError> {
        self.control.input.emergency_release_all();
        self.control
            .shared_release_counter
            .fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    fn preflight(&self) -> Result<PreflightResult, RuntimeError> {
        if self.control.scenario() == MockScenario::PreflightError {
            return Err(RuntimeError::Platform(PlatformError::HdrUnsupported {
                white_nits: 400.0,
            }));
        }
        Ok(PreflightResult {
            hwnd: 0x1001,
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
        _timeout: Duration,
    ) -> Result<(), RuntimeError> {
        if self.control.scenario() == MockScenario::PreflightHold {
            self.control.mark_preflight_entered();
            if stop.wait_timeout(self.control.preflight_hold_timeout) {
                return Err(RuntimeError::Stopped(stop.reason()));
            }
            return Err(RuntimeError::PreflightFailed(
                "mock preflight hold timed out".into(),
            ));
        }
        Ok(())
    }

    fn start_capture_and_safety(
        &self,
        _preflight: &PreflightResult,
        run_id: u64,
        _config: &AppConfig,
        stop: Arc<StopSignal>,
    ) -> Result<PreparedRun, RuntimeError> {
        if stop.is_stopped() {
            return Err(RuntimeError::Stopped(stop.reason()));
        }
        self.control.frame_source_closed.store(false, Ordering::SeqCst);
        self.control
            .input
            .arm(run_id)
            .map_err(RuntimeError::Platform)?;
        let frames: Arc<dyn FrameSource> = Arc::new(ObservableFrameSource::new(Arc::clone(
            &self.control.frame_source_closed,
        )));
        Ok(PreparedRun {
            frames,
            input: Arc::clone(&self.control.input) as Arc<dyn InputController>,
            guards: Some(Box::new(NoopGuards)),
        })
    }

    fn validate_models_prestart(
        &self,
        _task: &TaskConfig,
        _assets: &AssetPaths,
    ) -> Result<(), RuntimeError> {
        Ok(())
    }

    /// R4.1: Mock backend NEVER registers in the global process-wide emergency registry or
    /// installs OS panic/Ctrl+C physical release hooks.
    fn register_process_emergency_hook(&self) -> bool {
        false
    }

    fn load_models_for_task(
        &self,
        _task: &TaskConfig,
        _asset_paths: &AssetPaths,
    ) -> Result<TaskModels, RuntimeError> {
        Ok(TaskModels::None)
    }
}

pub fn build_mock_runner(control: Arc<MockControl>) -> TaskRunnerFn {
    Arc::new(move |task, ctx, _models| {
        let task_label = match task {
            TaskConfig::Cooking(_) => "cooking",
            TaskConfig::PondFishing(_) => "pond_fishing",
            TaskConfig::CoastalFishing(_) => "coastal_fishing",
        };
        ctx.set_phase_label(&format!("mock_{task_label}"));
        match task {
            TaskConfig::Cooking(cfg) => {
                ctx.update_telemetry(TaskTelemetry::Cooking(CookingLiveTelemetry {
                    phase: "menu".into(),
                    detail: "模拟烹饪中".into(),
                    rounds_completed: 1,
                    max_rounds: cfg.max_rounds,
                    hq_confirmed: 0,
                    elapsed_secs: 10,
                    rounds_per_hour: 360.0,
                }));
            }
            TaskConfig::PondFishing(_) | TaskConfig::CoastalFishing(_) => {
                let mode = if matches!(task, TaskConfig::PondFishing(_)) {
                    "pond"
                } else {
                    "coastal"
                };
                let stats = FishingSessionStats {
                    casts: 2,
                    catches: 1,
                    gold_shadow_catches: 1,
                    ..Default::default()
                };
                if let Some(ledger) = ctx.fishing_ledger() {
                    let _ = ledger.record_delta(ctx.system_time_ms(), mode, &stats, 60, true, false);
                }
                ctx.update_telemetry(TaskTelemetry::Fishing(FishingLiveTelemetry {
                    mode: mode.into(),
                    phase: "patrol".into(),
                    danger: false,
                    progress: None,
                    detail: "模拟钓鱼中".into(),
                    stats,
                    elapsed_secs: 60,
                    catches_per_hour: 60.0,
                    catch_rate_pct: 50.0,
                    last_catch_ms: Some(ctx.system_time_ms()),
                }));
            }
        }
        tracing::info!(
            task = task_label,
            scenario = ?control.scenario(),
            "mock task runner entered"
        );
        control.mark_running_entered();

        match control.scenario() {
            MockScenario::QuickComplete => {
                tracing::info!(task = task_label, "mock task completed");
                Ok(())
            }
            MockScenario::SafetyStop => Err(RuntimeError::SafetyStop {
                code: "mock_safety_stop".into(),
                message: "mock safety stop triggered".into(),
            }),
            MockScenario::Wedged => {
                tracing::warn!(task = task_label, "mock worker entering wedged wait");
                control.wait_wedged_unblock();
                Err(RuntimeError::Stopped(
                    ctx.stop_reason().or(Some(StopReason::UserRequested)),
                ))
            }
            #[cfg(test)]
            MockScenario::SyscallDrainHold => {
                let entered = Arc::clone(&control.syscall_entered);
                let unblock = Arc::clone(&control.syscall_unblock);
                let max_hold = control.wedged_max_hold;
                control.input.set_during_syscall_hook(Some(Arc::new(move || {
                    signal_flag(&entered);
                    let _ = wait_flag(&unblock, max_hold);
                })));
                // R2.2a: When `hold_after_syscall` is set, block the worker inside
                // `after_syscall_hook` (immediately after `drop(syscall_guard)` wakes `drain_cv`,
                // and BEFORE `execute_intent` runs its own disarm cleanup) so tests prove the
                // background `petit-emergency-drain` thread independently emits trailing release.
                if control.hold_after_syscall.load(Ordering::Acquire) {
                    let post_unblock = Arc::clone(&control.post_syscall_unblock);
                    control.input.set_after_syscall_hook(Some(Arc::new(move || {
                        let _ = wait_flag(&post_unblock, max_hold);
                    })));
                } else {
                    control.input.set_after_syscall_hook(None);
                }
                let intent = InputIntent {
                    run_id: ctx.run_id(),
                    source_frame: 1,
                    geometry_epoch: 1,
                    expires_at: Instant::now() + Duration::from_secs(5),
                    action: InputAction::KeyDown(petit_engine::game::LogicalKey::Interact),
                };
                let _ = control.input.execute_intent(&intent);
                control.input.set_during_syscall_hook(None);
                control.input.set_after_syscall_hook(None);
                Err(RuntimeError::Stopped(
                    ctx.stop_reason().or(Some(StopReason::UserRequested)),
                ))
            }
            #[cfg(test)]
            MockScenario::TlsDropHold => {
                let entered = Arc::clone(&control.tls_drop_entered);
                let unblock = Arc::clone(&control.tls_drop_unblock);
                let max_hold = control.wedged_max_hold;
                MOCK_BLOCKING_TLS.with(|cell| {
                    *cell.borrow_mut() = Some(BlockingTlsGuard {
                        entered,
                        unblock,
                        max_hold,
                    });
                });
                Ok(())
            }
            MockScenario::RunningHold
            | MockScenario::PreflightHold
            | MockScenario::PreflightError => loop {
                ctx.sleep_interruptible(Duration::from_millis(50))?;
            },
        }
    })
}

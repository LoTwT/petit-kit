//! Runtime supervision, lifecycle facade, & safety invariants.
//!
//! - Strongly-typed `StopReason` + `Condvar`-backed `StopSignal`
//! - Single-task mutual exclusion (`RunLock` + `'static` `OwnedRunGuard`)
//! - `InputIntent` authorization validator (`validate_intent`)
//! - Bounded log ring buffer (`LogRing`) + unified `tracing_subscriber::Layer` (`LogRingLayer`)
//! - Persistent `AppConfig` (`petit-kit.json`) & `AssetPaths` (`CLI > env > default`)
//! - Bounded asynchronous UID-masked diagnostic PNG writer (`DiagnosticWriter`)
//! - `TaskContext` orchestration & `Engine` lifecycle facade

pub mod config;
pub mod context;
pub mod diagnostics;
pub mod engine;
pub mod localtime;
pub mod log_file;
pub mod overlay;
pub mod telemetry;

use crate::game::mask_uid_bgr24;
use crate::platform::{Frame, InputIntent, PlatformError, WindowState};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::BufWriter;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use thiserror::Error;
use tracing::field::{Field, Visit};
use tracing::Subscriber;
use tracing_subscriber::layer::Context as LayerContext;
use tracing_subscriber::Layer;

pub use config::{
    discover_assets_base_dir, find_repo_root_ancestor, is_repo_root_fingerprint,
    is_windows_drive_or_root_relative, is_windows_drive_or_root_relative_for_platform,
    paths_conflict_for_calibration, paths_conflict_for_ledger, validate_diagnostics_dir_syntax,
    validate_log_max_files, validate_logs_dir_syntax, validate_output_dir_syntax, AppConfig,
    AssetPathOverrides, AssetPaths, OrtDylibSource, BUNDLED_WIN_X64_ORT_REL_PATH,
    DEFAULT_LOGS_DIR, DEFAULT_LOG_MAX_FILES, MAX_LOG_MAX_FILES, MIN_LOG_MAX_FILES,
};
pub use context::{
    is_press_action, EmitBlockReason, EmitGuardDecision, PreEmitHook, TaskContext,
    DEFAULT_ACTION_SKIP_FRAMES, DEFAULT_INTENT_TTL, MAX_MOVE_REL_DX, MAX_MOVE_REL_DY,
};
pub use diagnostics::{
    sanitize_diagnostic_filename, DiagBox, DiagDrawFn, DiagnosticRequest, DiagnosticWriter,
    DEFAULT_DIAGNOSTIC_QUEUE_CAPACITY, DIAGNOSTIC_FILE_PREFIX,
};
pub use engine::{
    default_task_runner, load_task_models, validate_task_model_kind, validate_task_models_match,
    ActiveSessionGuards, Engine, EngineBackend, EngineError, EnginePhase, EngineStatus,
    EngineStopOutcome, PreflightResult, PreparedRun, ReclaimWorkerOutcome, TaskRunnerFn,
};
pub use localtime::LocalDateTime;
pub use log_file::{
    prune_owned_log_files, FileLogConfig, FileLogWriter, DEFAULT_LOG_FLUSH_INTERVAL,
    DEFAULT_LOG_MAX_FILE_BYTES, DEFAULT_LOG_QUEUE_CAPACITY, LOG_FILE_PREFIX,
};
pub use overlay::{
    build_overlay_view_model, compute_overlay_rect, fixup_gdi_premultiplied_bgra, px_offset_to_dp,
    scale_dp_offset_to_px, scale_dp_to_px, validate_overlay_opacity_pct,
    validate_overlay_toggle_vk, OverlayAnchorMode, OverlayConfig, OverlayDetailRow,
    OverlayDisplayMode, OverlayPosition, OverlayScope, OverlayViewModel, RectI32, COMPACT_DP_SIZE,
    DEFAULT_OVERLAY_MARGIN_DP, DEFAULT_OVERLAY_OPACITY_PCT, EXPANDED_COOKING_DP_SIZE,
    EXPANDED_FISHING_DP_SIZE, MAX_OVERLAY_OPACITY_PCT, MIN_OVERLAY_OPACITY_PCT,
};
pub use telemetry::{
    compute_catch_rate_pct, compute_fishing_progress, compute_rate_per_hour, CookingLiveTelemetry,
    FishingLiveTelemetry, TaskTelemetry,
};

/// Maximum number of log entries retained in the bounded in-memory ring.
pub const DEFAULT_LOG_RING_CAPACITY: usize = 512;

#[derive(Debug, Error)]
pub enum RuntimeError {
    #[error("another task is already running")]
    TaskAlreadyRunning,
    #[error("intent rejected: {0}")]
    IntentRejected(&'static str),
    #[error("emit blocked by guard hook: {0}")]
    EmitBlocked(EmitBlockReason),
    #[error("safety stop ({code}): {message}")]
    SafetyStop { code: String, message: String },
    #[error("task stopped ({0:?})")]
    Stopped(Option<StopReason>),
    #[error("preflight failed: {0}")]
    PreflightFailed(String),
    #[error("model load failed: {0}")]
    ModelLoad(String),
    #[error("platform error: {0}")]
    Platform(#[from] PlatformError),
    #[error("config I/O error: {0}")]
    ConfigIo(String),
    #[error("diagnostic save failed: {0}")]
    DiagnosticIo(String),
    #[error("internal runtime error: {0}")]
    Internal(String),
    #[error("{0}")]
    Other(String),
}

/// Strongly-typed stop reason shared across safety guards, capture threads, tasks, and UI/CLI.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "detail", rename_all = "snake_case")]
pub enum StopReason {
    Hotkey,
    FocusLost,
    Frozen,
    GeometryChanged,
    WindowClosed,
    DeviceLost,
    UserRequested,
    Completed,
    SafetyStop { code: String, message: String },
    TaskError(String),
    Panic(String),
}

impl fmt::Display for StopReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Hotkey => write!(f, "hotkey"),
            Self::FocusLost => write!(f, "focus_lost"),
            Self::Frozen => write!(f, "frozen"),
            Self::GeometryChanged => write!(f, "geometry_changed"),
            Self::WindowClosed => write!(f, "window_closed"),
            Self::DeviceLost => write!(f, "device_lost"),
            Self::UserRequested => write!(f, "user_requested"),
            Self::Completed => write!(f, "completed"),
            Self::SafetyStop { code, message } => write!(f, "safety_stop({code}): {message}"),
            Self::TaskError(msg) => write!(f, "task_error: {msg}"),
            Self::Panic(msg) => write!(f, "panic: {msg}"),
        }
    }
}

/// Per-run stop token triggered by OS hotkey, focus loss, freeze/device-lost, task exit, or user stop.
///
/// Built-in `Condvar` supports `wait_timeout(dur)` so `sleep_interruptible` wakes immediately on stop.
#[derive(Debug, Default)]
pub struct StopSignal {
    stopped: AtomicBool,
    reason: Mutex<Option<StopReason>>,
    cv: Condvar,
}

impl StopSignal {
    pub fn new() -> Self {
        Self::default()
    }

    /// Trigger stop with `reason`. First trigger wins; writes reason BEFORE publishing
    /// `stopped = true` (`Release`) so any thread observing `is_stopped() == true` (`Acquire`)
    /// is guaranteed to observe `reason().is_some()`.
    pub fn trigger(&self, reason: StopReason) {
        let _ = self.trigger_and_report(reason);
    }

    /// Same as `trigger`, returning `true` if `reason` won the first-writer race and `false`
    /// if an earlier stop reason was already recorded.
    pub fn trigger_and_report(&self, reason: StopReason) -> bool {
        let mut guard = self
            .reason
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if guard.is_none() {
            *guard = Some(reason);
            self.stopped.store(true, Ordering::Release);
            self.cv.notify_all();
            true
        } else {
            false
        }
    }

    pub fn is_stopped(&self) -> bool {
        self.stopped.load(Ordering::Acquire)
    }

    pub fn reason(&self) -> Option<StopReason> {
        self.reason
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    /// Wait up to `dur` for this signal to trigger.
    /// Returns `true` if stopped (either already stopped or woken early), `false` if `dur` elapsed.
    pub fn wait_timeout(&self, dur: Duration) -> bool {
        if self.is_stopped() {
            return true;
        }
        if dur.is_zero() {
            return self.is_stopped();
        }
        let deadline = Instant::now() + dur;
        let mut guard = self
            .reason
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        loop {
            if self.is_stopped() || guard.is_some() {
                return true;
            }
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            let remain = deadline.saturating_duration_since(now);
            let (new_guard, wait_res) = self
                .cv
                .wait_timeout(guard, remain)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard = new_guard;
            if self.is_stopped() || guard.is_some() {
                return true;
            }
            if wait_res.timed_out() {
                return false;
            }
        }
    }
}

/// Single-task mutual exclusion guard issuing monotonic `run_id`s.
pub struct RunLock {
    busy: AtomicBool,
    next_run_id: AtomicU64,
}

impl Default for RunLock {
    fn default() -> Self {
        Self {
            busy: AtomicBool::new(false),
            next_run_id: AtomicU64::new(1),
        }
    }
}

impl RunLock {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn try_acquire(&self) -> Result<RunGuard<'_>, RuntimeError> {
        if self
            .busy
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .is_err()
        {
            return Err(RuntimeError::TaskAlreadyRunning);
        }
        let run_id = self.next_run_id.fetch_add(1, Ordering::Relaxed);
        Ok(RunGuard { lock: self, run_id })
    }

    /// Acquire a `'static` `OwnedRunGuard` backed by `Arc<RunLock>`, safe to move into a worker thread.
    pub fn try_acquire_owned(self: &Arc<Self>) -> Result<OwnedRunGuard, RuntimeError> {
        if self
            .busy
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .is_err()
        {
            return Err(RuntimeError::TaskAlreadyRunning);
        }
        let run_id = self.next_run_id.fetch_add(1, Ordering::Relaxed);
        Ok(OwnedRunGuard {
            lock: Arc::clone(self),
            run_id,
        })
    }
}

pub struct RunGuard<'a> {
    lock: &'a RunLock,
    run_id: u64,
}

impl RunGuard<'_> {
    pub fn run_id(&self) -> u64 {
        self.run_id
    }
}

impl Drop for RunGuard<'_> {
    fn drop(&mut self) {
        self.lock.busy.store(false, Ordering::SeqCst);
    }
}

/// `'static` owned single-task mutex guard suitable for moving into a spawned worker thread.
pub struct OwnedRunGuard {
    lock: Arc<RunLock>,
    run_id: u64,
}

impl OwnedRunGuard {
    pub fn run_id(&self) -> u64 {
        self.run_id
    }
}

impl Drop for OwnedRunGuard {
    fn drop(&mut self) {
        self.lock.busy.store(false, Ordering::SeqCst);
    }
}

/// Validate an `InputIntent` against active run state, window focus, geometry epoch, and deadline.
pub fn validate_intent(
    intent: &InputIntent,
    active_run_id: u64,
    stop: &StopSignal,
    window: &WindowState,
    now: Instant,
) -> Result<(), RuntimeError> {
    if stop.is_stopped() {
        return Err(RuntimeError::IntentRejected("stop signal active"));
    }
    if intent.run_id != active_run_id {
        return Err(RuntimeError::IntentRejected("run_id mismatch"));
    }
    if window.is_minimized {
        return Err(RuntimeError::IntentRejected("window is minimized"));
    }
    if !window.is_foreground {
        return Err(RuntimeError::IntentRejected("window lost foreground focus"));
    }
    if intent.geometry_epoch != window.geometry_epoch {
        return Err(RuntimeError::IntentRejected("geometry_epoch changed"));
    }
    if now > intent.expires_at {
        return Err(RuntimeError::IntentRejected("intent expired"));
    }
    Ok(())
}

/// Structured log entry exposed to CLI / NSH `recent_logs`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LogEntry {
    pub seq: u64,
    pub timestamp_ms: u64,
    pub level: String,
    pub message: String,
}

/// Thread-safe bounded ring buffer for runtime logs with an optional hot-swappable async file sink.
pub struct LogRing {
    cap: usize,
    next_seq: AtomicU64,
    entries: Mutex<VecDeque<LogEntry>>,
    file_sink: Mutex<Option<Arc<FileLogWriter>>>,
}

impl LogRing {
    pub fn new(capacity: usize) -> Arc<Self> {
        let cap = capacity.max(1);
        Arc::new(Self {
            cap,
            next_seq: AtomicU64::new(1),
            entries: Mutex::new(VecDeque::with_capacity(cap)),
            file_sink: Mutex::new(None),
        })
    }

    /// Hot-swap the optional rolling file log sink, returning any previous sink so callers can
    /// drop or shut it down outside hot locks.
    pub fn set_file_sink(&self, sink: Option<Arc<FileLogWriter>>) -> Option<Arc<FileLogWriter>> {
        let mut guard = self
            .file_sink
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        std::mem::replace(&mut *guard, sink)
    }

    /// Atomically snapshot existing ring entries, install `sink`, and enqueue the snapshot into
    /// `sink` under lock order `entries -> file_sink` so concurrent `push()` calls cannot drop
    /// or duplicate startup entries across the replay-to-attach boundary.
    pub fn attach_file_sink_with_replay(
        &self,
        sink: Arc<FileLogWriter>,
    ) -> Option<Arc<FileLogWriter>> {
        let entries_guard = self
            .entries
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut sink_guard = self
            .file_sink
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for entry in entries_guard.iter() {
            sink.enqueue(entry.clone());
        }
        std::mem::replace(&mut *sink_guard, Some(sink))
    }

    /// Return the currently attached file log sink (if any).
    pub fn file_sink(&self) -> Option<Arc<FileLogWriter>> {
        self.file_sink
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    /// Signal the currently attached file log sink to flush buffered entries without blocking.
    pub fn request_file_flush(&self) {
        if let Some(sink) = self.file_sink() {
            sink.request_flush();
        }
    }

    pub fn push(&self, level: &str, message: impl Into<String>) {
        let timestamp_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        let (entry, sink) = {
            let mut guard = self
                .entries
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let seq = self.next_seq.fetch_add(1, Ordering::Relaxed);
            if guard.len() >= self.cap {
                guard.pop_front();
            }
            let entry = LogEntry {
                seq,
                timestamp_ms,
                level: level.to_string(),
                message: message.into(),
            };
            guard.push_back(entry.clone());
            // Acquire `file_sink` under `entries` (strict DAG `entries -> file_sink`) so
            // `attach_file_sink_with_replay` is atomic relative to concurrent `push` calls.
            let sink = self
                .file_sink
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .clone();
            (entry, sink)
        };
        if let Some(sink) = sink {
            sink.enqueue(entry);
        }
    }

    pub fn recent(&self, limit: usize) -> Vec<LogEntry> {
        let guard = self
            .entries
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let n = limit.min(guard.len());
        guard.iter().skip(guard.len() - n).cloned().collect()
    }

    /// Return entries with `seq > after_seq` in ascending chronological (`seq`) order, capped at
    /// `limit`. When more than `limit` entries match, returns the **latest** `limit` matching
    /// entries (preserving ascending `seq` order) so tailing consumers stay caught up without
    /// unbounded lag. Returns an empty `Vec` when `limit == 0` or no newer entries exist.
    pub fn since(&self, after_seq: u64, limit: usize) -> Vec<LogEntry> {
        self.since_with_latest(after_seq, limit).0
    }

    /// Atomically return `(entries_since(after_seq, limit), latest_seq)` under a single lock
    /// acquisition so incremental pollers never miss entries published between reading entries
    /// and reading `latest_seq`.
    pub fn since_with_latest(&self, after_seq: u64, limit: usize) -> (Vec<LogEntry>, u64) {
        let guard = self
            .entries
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let latest = guard.back().map(|e| e.seq).unwrap_or(0);
        if limit == 0 {
            return (Vec::new(), latest);
        }
        let matching_count = guard.iter().filter(|e| e.seq > after_seq).count();
        let skip = matching_count.saturating_sub(limit);
        let entries = guard
            .iter()
            .filter(|e| e.seq > after_seq)
            .skip(skip)
            .cloned()
            .collect();
        (entries, latest)
    }

    /// Return the highest `seq` currently committed to this ring (`0` if no entry has been pushed).
    pub fn latest_seq(&self) -> u64 {
        self.entries
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .back()
            .map(|e| e.seq)
            .unwrap_or(0)
    }
}

/// `tracing_subscriber::Layer` forwarding all `tracing` events into a shared `Arc<LogRing>`.
pub struct LogRingLayer {
    ring: Arc<LogRing>,
}

impl LogRingLayer {
    pub fn new(ring: Arc<LogRing>) -> Self {
        Self { ring }
    }
}

struct MessageVisitor {
    message: Option<String>,
    fields: Vec<String>,
}

impl Visit for MessageVisitor {
    fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
        if field.name() == "message" {
            self.message = Some(format!("{value:?}"));
        } else {
            self.fields.push(format!("{}={value:?}", field.name()));
        }
    }

    fn record_str(&mut self, field: &Field, value: &str) {
        if field.name() == "message" {
            self.message = Some(value.to_string());
        } else {
            self.fields.push(format!("{}={value}", field.name()));
        }
    }
}

impl<S: Subscriber> Layer<S> for LogRingLayer {
    fn on_event(&self, event: &tracing::Event<'_>, _ctx: LayerContext<'_, S>) {
        let mut visitor = MessageVisitor {
            message: None,
            fields: Vec::new(),
        };
        event.record(&mut visitor);
        let msg = match (visitor.message, visitor.fields.is_empty()) {
            (Some(m), true) => m,
            (Some(m), false) => format!("{m} ({})", visitor.fields.join(", ")),
            (None, false) => visitor.fields.join(", "),
            (None, true) => event.metadata().name().to_string(),
        };
        self.ring.push(event.metadata().level().as_str(), msg);
    }
}

/// Persist a BGR24 `Frame` as an RGB PNG with the bottom-right player UID unconditionally blacked out.
/// Returns the masked rectangle and verifies zero non-zero bytes remain inside the UID region.
pub fn save_uid_masked_png(
    path: &Path,
    frame: &Frame,
) -> Result<crate::game::ClientRect, RuntimeError> {
    save_uid_masked_png_with_mode(path, frame, false)
}

/// Atomically create and persist a UID-masked RGB PNG using `OpenOptions::create_new(true)`
/// (`O_CREAT | O_EXCL`), refusing to follow pre-existing symlinks or truncate existing files.
/// Returns the masked rectangle and verifies zero non-zero bytes remain inside the UID region.
pub fn save_uid_masked_png_exclusive(
    path: &Path,
    frame: &Frame,
) -> Result<crate::game::ClientRect, RuntimeError> {
    save_uid_masked_png_with_mode(path, frame, true)
}

fn save_uid_masked_png_with_mode(
    path: &Path,
    frame: &Frame,
    exclusive: bool,
) -> Result<crate::game::ClientRect, RuntimeError> {
    let expected = (frame.width as usize)
        .checked_mul(frame.height as usize)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| RuntimeError::DiagnosticIo("frame dimensions overflow".into()))?;
    if frame.bgr.len() < expected || frame.width == 0 || frame.height == 0 {
        return Err(RuntimeError::DiagnosticIo(
            "invalid frame buffer dimensions".into(),
        ));
    }

    let mut bgr_copy = frame.bgr[..expected].to_vec();
    let masked_rect = mask_uid_bgr24(&mut bgr_copy, frame.width, frame.height);
    let (_, residual) =
        crate::vision::probe_metrics::verify_uid_mask_zeroed(&bgr_copy, frame.width, frame.height);
    if residual != 0 {
        return Err(RuntimeError::DiagnosticIo(format!(
            "UID mask invariant violation: {residual} non-zero bytes remained"
        )));
    }

    // Convert BGR -> RGB for PNG encoder.
    for px in bgr_copy.chunks_exact_mut(3) {
        px.swap(0, 2);
    }

    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| RuntimeError::DiagnosticIo(format!("create_dir_all: {e}")))?;
        }
    }
    let file = if exclusive {
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .map_err(|e| RuntimeError::DiagnosticIo(format!("create_new {}: {e}", path.display())))?
    } else {
        File::create(path).map_err(|e| RuntimeError::DiagnosticIo(format!("create file: {e}")))?
    };
    let w = BufWriter::new(file);
    let mut encoder = png::Encoder::new(w, frame.width, frame.height);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder
        .write_header()
        .map_err(|e| RuntimeError::DiagnosticIo(format!("png header: {e}")))?;
    writer
        .write_image_data(&bgr_copy)
        .map_err(|e| RuntimeError::DiagnosticIo(format!("png write: {e}")))?;
    writer
        .finish()
        .map_err(|e| RuntimeError::DiagnosticIo(format!("png finish: {e}")))?;
    Ok(masked_rect)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::{ClientRect, LogicalKey, RefPoint};
    use crate::platform::{
        decode_png_to_bgr24, Clock, Frame, FrameSource, HdrStatus, HeldInputs, InputAction,
        InputController, MockClock, MockInputController, ReplayFrameSource, SystemClock,
        MIN_KEY_PULSE_MS,
    };
    use crate::tasks::cooking::CookingConfig;
    use crate::tasks::pond::PondFishingConfig;
    use crate::tasks::TaskConfig;
    use crate::vision::onnx_pool::OrtPoolConfig;
    use crate::vision::probe_metrics::verify_uid_mask_zeroed;
    use std::path::PathBuf;
    use std::sync::atomic::AtomicUsize;
    use std::sync::Barrier;
    use std::thread;
    use tracing_subscriber::layer::SubscriberExt;

    fn dummy_cooking_task() -> TaskConfig {
        TaskConfig::Cooking(CookingConfig {
            max_rounds: 1,
            ..CookingConfig::default()
        })
    }

    fn make_frame(seq: u64, captured_at: Instant, w: u32, h: u32, fill: u8) -> Frame {
        Frame {
            seq,
            captured_at,
            captured_at_reliable: true,
            system_relative_time_100ns: None,
            geometry_epoch: 1,
            width: w,
            height: h,
            bgr: vec![fill; (w * h * 3) as usize],
        }
    }

    struct TestBackend {
        clock: Arc<MockClock>,
        frames: Arc<ReplayFrameSource>,
        input: Arc<MockInputController>,
        residual_releases: Arc<AtomicUsize>,
        guards_shutdown_count: Arc<AtomicUsize>,
    }

    struct CountingGuard(Arc<AtomicUsize>);
    impl ActiveSessionGuards for CountingGuard {
        fn shutdown(self: Box<Self>) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    impl EngineBackend for TestBackend {
        fn clock(&self) -> Arc<dyn Clock> {
            Arc::clone(&self.clock) as Arc<dyn Clock>
        }

        fn release_residual_inputs(&self) -> Result<(), PlatformError> {
            self.residual_releases.fetch_add(1, Ordering::SeqCst);
            self.input.emergency_release_all();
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
                guards: Some(Box::new(CountingGuard(Arc::clone(
                    &self.guards_shutdown_count,
                )))),
            })
        }

        fn load_models_for_task(
            &self,
            _task: &TaskConfig,
            _asset_paths: &AssetPaths,
        ) -> Result<crate::vision::onnx_pool::TaskModels, RuntimeError> {
            Ok(crate::vision::onnx_pool::TaskModels::None)
        }
    }

    #[test]
    fn owned_run_guard_enforces_single_task_mutex() {
        let lock = Arc::new(RunLock::new());
        let g1 = lock.try_acquire_owned().expect("first acquire succeeds");
        assert_eq!(g1.run_id(), 1);
        assert!(matches!(
            lock.try_acquire_owned(),
            Err(RuntimeError::TaskAlreadyRunning)
        ));
        let handle = thread::spawn(move || {
            assert_eq!(g1.run_id(), 1);
            drop(g1);
        });
        handle.join().unwrap();
        let g2 = lock.try_acquire_owned().expect("re-acquire after drop");
        assert_eq!(g2.run_id(), 2);
    }

    #[test]
    fn validate_intent_rejects_unfocused_stale_or_expired() {
        let stop = StopSignal::new();
        let now = Instant::now();
        let win = WindowState {
            hwnd: 1,
            client_origin: [0, 0],
            client_size: [1280, 720],
            is_foreground: true,
            is_minimized: false,
            geometry_epoch: 5,
        };
        let valid = InputIntent {
            run_id: 7,
            source_frame: 10,
            geometry_epoch: 5,
            expires_at: now + Duration::from_millis(100),
            action: InputAction::ReleaseAll,
        };
        assert!(validate_intent(&valid, 7, &stop, &win, now).is_ok());

        let mut lost_focus = win;
        lost_focus.is_foreground = false;
        assert!(validate_intent(&valid, 7, &stop, &lost_focus, now).is_err());

        let mut stale_epoch = valid;
        stale_epoch.geometry_epoch = 4;
        assert!(validate_intent(&stale_epoch, 7, &stop, &win, now).is_err());

        assert!(validate_intent(&valid, 7, &stop, &win, now + Duration::from_secs(1)).is_err());

        stop.trigger(StopReason::Hotkey);
        assert!(validate_intent(&valid, 7, &stop, &win, now).is_err());
    }

    #[test]
    fn stop_signal_publishes_reason_before_stopped_flag() {
        for _ in 0..64 {
            let stop = Arc::new(StopSignal::new());
            let s_trig = Arc::clone(&stop);
            let t = thread::spawn(move || {
                s_trig.trigger(StopReason::Hotkey);
            });
            while !stop.is_stopped() {
                thread::yield_now();
            }
            assert_eq!(
                stop.reason(),
                Some(StopReason::Hotkey),
                "once is_stopped() is true, reason() must never be None"
            );
            t.join().unwrap();
        }
    }

    #[test]
    fn sleep_interruptible_wakes_immediately_on_stop_signal() {
        let stop = Arc::new(StopSignal::new());
        let frames = Arc::new(ReplayFrameSource::from_frames(vec![]));
        let input = Arc::new(MockInputController::new());
        let diag = Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir()));
        let ctx = TaskContext::new(
            1,
            frames,
            input,
            Arc::clone(&stop),
            Arc::new(SystemClock),
            diag,
            None,
        );

        let stop_bg = Arc::clone(&stop);
        let trigger_thread = thread::spawn(move || {
            thread::sleep(Duration::from_millis(20));
            stop_bg.trigger(StopReason::Hotkey);
        });

        let t0 = Instant::now();
        let res = ctx.sleep_interruptible(Duration::from_secs(5));
        let elapsed = t0.elapsed();
        trigger_thread.join().unwrap();

        assert!(matches!(res, Err(RuntimeError::Stopped(Some(StopReason::Hotkey)))));
        assert!(
            elapsed < Duration::from_millis(300),
            "sleep_interruptible should wake promptly on stop, took {elapsed:?}"
        );
    }

    #[test]
    fn after_action_frame_skips_three_frames() {
        let clock = Arc::new(MockClock::new());
        let base = clock.now();
        let frames = Arc::new(ReplayFrameSource::from_frames(vec![
            make_frame(1, base, 4, 4, 1),
            make_frame(2, base + Duration::from_millis(31), 4, 4, 2),
            make_frame(3, base + Duration::from_millis(62), 4, 4, 3),
            make_frame(4, base + Duration::from_millis(93), 4, 4, 4),
            make_frame(5, base + Duration::from_millis(124), 4, 4, 5),
        ]));
        let input = Arc::new(MockInputController::new());
        let stop = Arc::new(StopSignal::new());
        let diag = Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir()));
        let ctx = TaskContext::new(1, frames, input, stop, clock, diag, None);

        assert_eq!(ctx.latest_frame().unwrap().seq, 1);
        let settled = ctx
            .after_action_frame(DEFAULT_ACTION_SKIP_FRAMES, Duration::from_millis(200))
            .expect("should advance past 3 skipped frames");
        assert_eq!(settled.seq, 5);
    }

    #[test]
    fn task_context_pre_emit_guard_blocks_emit_and_orchestrates_actions() {
        let clock = Arc::new(MockClock::new());
        let base = clock.now();
        let frame = make_frame(1, base, 1280, 720, 42);
        let frames = Arc::new(ReplayFrameSource::from_frames(vec![frame.clone()]));
        let input = Arc::new(MockInputController::new());
        input.arm(3).unwrap();
        let stop = Arc::new(StopSignal::new());
        let diag = Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir()));
        let ctx = TaskContext::new(
            3,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            stop,
            Arc::clone(&clock) as Arc<dyn Clock>,
            diag,
            None,
        );

        // Orchestrated click_left and key_tap advance MockClock by >= MIN_KEY_PULSE_MS
        let t_before = clock.now();
        ctx.click_left(RefPoint::new(640, 360), &frame).unwrap();
        assert!(clock.now().saturating_duration_since(t_before) >= Duration::from_millis(MIN_KEY_PULSE_MS));

        let held = HeldInputs::empty()
            .with_key(LogicalKey::MoveForward)
            .with_left_mouse(true);
        ctx.set_held_inputs(&held, &frame).unwrap();
        assert_eq!(input.held_inputs(), held);

        // Register a pre-emit guard hook simulating Stage 1 high-quality popup interception.
        ctx.register_pre_emit_hook(Arc::new(|_frame, _action| {
            EmitGuardDecision::Abort(EmitBlockReason::HighQualityModal {
                detail: "high-quality ingredient confirmation popup detected".into(),
            })
        }));

        let count_before = input.recorded().len();
        let blocked = ctx.emit(
            InputAction::KeyDown(LogicalKey::Interact),
            &frame,
            DEFAULT_INTENT_TTL,
        );
        assert!(matches!(
            blocked,
            Err(RuntimeError::EmitBlocked(
                EmitBlockReason::HighQualityModal { .. }
            ))
        ));
        assert_eq!(
            input.recorded().len(),
            count_before,
            "blocked emit must never reach InputController"
        );

        // Non-press actions (releases, cursor moves, empty set_held_inputs) MUST bypass hooks.
        ctx.move_ref(RefPoint::new(590, 660), &frame)
            .expect("move_ref must bypass press-only pre-emit hooks");
        ctx.emit(InputAction::KeyUp(LogicalKey::Interact), &frame, DEFAULT_INTENT_TTL)
            .expect("KeyUp must bypass press-only pre-emit hooks");
        ctx.emit(InputAction::MouseLeftUp, &frame, DEFAULT_INTENT_TTL)
            .expect("MouseLeftUp must bypass press-only pre-emit hooks");
        ctx.emit(InputAction::MouseRightUp, &frame, DEFAULT_INTENT_TTL)
            .expect("MouseRightUp must bypass press-only pre-emit hooks");
        ctx.emit(
            InputAction::MoveRel3d { dx: 10, dy: -5 },
            &frame,
            DEFAULT_INTENT_TTL,
        )
        .expect("MoveRel3d must bypass press-only pre-emit hooks");
        ctx.set_held_inputs(&HeldInputs::empty(), &frame)
            .expect("releasing all held inputs must bypass press-only pre-emit hooks");
        assert!(input.held_inputs().is_empty());
    }

    #[test]
    fn orchestrated_gesture_emergency_releases_when_final_up_fails_in_hal() {
        let clock = Arc::new(MockClock::new());
        let base = clock.now();
        let frame = make_frame(1, base, 1280, 720, 42);
        let frames = Arc::new(ReplayFrameSource::from_frames(vec![frame.clone()]));
        let input = Arc::new(MockInputController::new());
        input.arm(4).unwrap();
        let stop = Arc::new(StopSignal::new());
        let diag = Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir()));
        let ctx = TaskContext::new(
            4,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            stop,
            Arc::clone(&clock) as Arc<dyn Clock>,
            diag,
            None,
        );

        // Simulate HAL failing ONLY on the final release (`MouseLeftUp` / `KeyUp`).
        input.set_fail_action_predicate(Some(Arc::new(|action| {
            matches!(action, InputAction::MouseLeftUp | InputAction::KeyUp(_))
        })));

        let err = ctx.click_left(RefPoint::new(640, 360), &frame).unwrap_err();
        assert!(matches!(err, RuntimeError::Platform(_)));
        assert!(
            input.held_inputs().is_empty(),
            "PressReleaseGuard must clear left mouse button when MouseLeftUp fails"
        );
        assert!(!input.is_armed());
        assert!(input.emergency_release_count() >= 1);

        // Re-arm and verify key_tap also emergency-releases when only KeyUp fails in HAL.
        input.arm(4).unwrap();
        let err2 = ctx.key_tap(LogicalKey::Interact, 70, &frame).unwrap_err();
        assert!(matches!(err2, RuntimeError::Platform(_)));
        assert!(input.held_inputs().is_empty());
        assert!(!input.is_armed());
    }

    const TEST_SYNC_TIMEOUT: Duration = Duration::from_secs(5);

    fn recv_bounded<T>(rx: &std::sync::mpsc::Receiver<T>, label: &str) -> T {
        rx.recv_timeout(TEST_SYNC_TIMEOUT).unwrap_or_else(|e| {
            panic!("timed out waiting for '{label}' after {TEST_SYNC_TIMEOUT:?}: {e}")
        })
    }

    /// Sends a wake-up token on Drop so a blocked helper thread never hangs even if a test fails.
    struct UnblockOnDrop(Option<std::sync::mpsc::Sender<()>>);

    impl UnblockOnDrop {
        fn new(tx: std::sync::mpsc::Sender<()>) -> Self {
            Self(Some(tx))
        }

        fn signal(&mut self) {
            if let Some(tx) = self.0.take() {
                let _ = tx.send(());
            }
        }
    }

    impl Drop for UnblockOnDrop {
        fn drop(&mut self) {
            self.signal();
        }
    }

    #[test]
    fn engine_lifecycle_enforces_mutex_and_catches_worker_panic_with_emergency_release() {
        let _hook_lock = crate::platform::emergency::lock_global_hook_tests();
        let clock = Arc::new(MockClock::new());
        let base = clock.now();
        let frame = make_frame(1, base, 1280, 720, 10);
        let frames = Arc::new(ReplayFrameSource::from_frames(vec![frame.clone()]));
        let input = Arc::new(MockInputController::new());
        let residual_releases = Arc::new(AtomicUsize::new(0));
        let guards_shutdown_count = Arc::new(AtomicUsize::new(0));

        let backend = Arc::new(TestBackend {
            clock: Arc::clone(&clock),
            frames,
            input: Arc::clone(&input),
            residual_releases: Arc::clone(&residual_releases),
            guards_shutdown_count: Arc::clone(&guards_shutdown_count),
        });

        let (entered_tx, entered_rx) = std::sync::mpsc::channel::<()>();
        let (proceed_tx, proceed_rx) = std::sync::mpsc::channel::<()>();
        let mut proceed_guard = UnblockOnDrop::new(proceed_tx);
        let proceed_rx = Arc::new(Mutex::new(proceed_rx));
        let p_rx = Arc::clone(&proceed_rx);

        let runner: TaskRunnerFn = Arc::new(move |_task, ctx, _models| {
            let f = ctx.latest_frame().expect("replay frame available");
            ctx.emit(
                InputAction::KeyDown(LogicalKey::MoveForward),
                &f,
                DEFAULT_INTENT_TTL,
            )?;
            let _ = entered_tx.send(());
            let _ = p_rx.lock().unwrap().recv_timeout(TEST_SYNC_TIMEOUT);
            panic!("simulated task panic");
        });

        let engine = Engine::with_backend(
            AppConfig::default(),
            AssetPaths::default(),
            backend,
            LogRing::new(DEFAULT_LOG_RING_CAPACITY),
            runner,
        );
        assert_eq!(engine.status_snapshot().phase, EnginePhase::Idle);

        let run_id = engine
            .start(dummy_cooking_task())
            .expect("first start must succeed");
        assert_eq!(run_id, 1);

        // Wait until worker is running and holding MoveForward.
        recv_bounded(&entered_rx, "worker entered");
        assert!(matches!(
            engine.status_snapshot().phase,
            EnginePhase::Running { run_id: 1, .. }
        ));
        // Second concurrent start must be rejected by OwnedRunGuard with serde EngineError.
        let dup_err = engine
            .start(dummy_cooking_task())
            .unwrap_err();
        assert_eq!(dup_err, EngineError::TaskAlreadyRunning);
        let err_json = serde_json::to_string(&dup_err).unwrap();
        let err_rt: EngineError = serde_json::from_str(&err_json).unwrap();
        assert_eq!(err_rt, EngineError::TaskAlreadyRunning);

        // Let worker panic and verify catch_unwind + emergency_release_all + guard teardown.
        proceed_guard.signal();
        let status = engine
            .wait_until_stopped(Duration::from_secs(2))
            .expect("engine must settle to Stopped after panic");
        assert_eq!(
            status.phase,
            EnginePhase::Stopped {
                run_id: 1,
                reason: StopReason::Panic("simulated task panic".into()),
            }
        );
        assert!(!input.is_armed(), "input must be disarmed after worker panic");
        assert!(
            input.held_inputs().is_empty(),
            "held keys must be released after worker panic"
        );
        assert_eq!(residual_releases.load(Ordering::SeqCst), 1);
        assert_eq!(guards_shutdown_count.load(Ordering::SeqCst), 1);

        // Engine status is serde-serializable end-to-end.
        let json = serde_json::to_string(&status).unwrap();
        let roundtrip: EngineStatus = serde_json::from_str(&json).unwrap();
        assert_eq!(roundtrip, status);
    }

    #[test]
    fn engine_start_cancellation_and_serde_errors_are_preserved_without_rearming() {
        let _hook_lock = crate::platform::emergency::lock_global_hook_tests();
        // 1. Deterministic synchronization right before `Preflight -> Running` transition:
        //    `stop()` triggers StopSignal inside the lifecycle lock before releasing it, so
        //    `start()` never publishes Running, cleans up guards, and preserves UserRequested.
        struct ModelLoadBarrierBackend {
            clock: Arc<MockClock>,
            entered_tx: Mutex<Option<std::sync::mpsc::Sender<()>>>,
            allow_rx: Mutex<Option<std::sync::mpsc::Receiver<()>>>,
            input: Arc<MockInputController>,
            guards_shutdown: Arc<AtomicUsize>,
        }
        impl EngineBackend for ModelLoadBarrierBackend {
            fn clock(&self) -> Arc<dyn Clock> {
                Arc::clone(&self.clock) as Arc<dyn Clock>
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
                stop: Arc<StopSignal>,
            ) -> Result<PreparedRun, RuntimeError> {
                if stop.is_stopped() {
                    return Err(RuntimeError::Stopped(stop.reason()));
                }
                self.input.arm(run_id).map_err(RuntimeError::Platform)?;
                Ok(PreparedRun {
                    frames: Arc::new(ReplayFrameSource::from_frames(vec![])),
                    input: Arc::clone(&self.input) as Arc<dyn InputController>,
                    guards: Some(Box::new(CountingGuard(Arc::clone(&self.guards_shutdown)))),
                })
            }
            fn load_models_for_task(
                &self,
                _task: &TaskConfig,
                _asset_paths: &AssetPaths,
            ) -> Result<crate::vision::onnx_pool::TaskModels, RuntimeError> {
                if let Some(tx) = self.entered_tx.lock().unwrap().take() {
                    let _ = tx.send(());
                }
                if let Some(rx) = self.allow_rx.lock().unwrap().take() {
                    let _ = rx.recv_timeout(TEST_SYNC_TIMEOUT);
                }
                Ok(crate::vision::onnx_pool::TaskModels::None)
            }
        }

        let (entered_tx, entered_rx) = std::sync::mpsc::channel::<()>();
        let (allow_tx, allow_rx) = std::sync::mpsc::channel::<()>();
        let mut allow_guard = UnblockOnDrop::new(allow_tx);
        let input = Arc::new(MockInputController::new());
        let guards_shutdown_1 = Arc::new(AtomicUsize::new(0));
        let runner_invoked = Arc::new(AtomicUsize::new(0));
        let runner_invoked_cb = Arc::clone(&runner_invoked);
        let engine = Arc::new(Engine::with_backend(
            AppConfig::default(),
            AssetPaths::default(),
            Arc::new(ModelLoadBarrierBackend {
                clock: Arc::new(MockClock::new()),
                entered_tx: Mutex::new(Some(entered_tx)),
                allow_rx: Mutex::new(Some(allow_rx)),
                input: Arc::clone(&input),
                guards_shutdown: Arc::clone(&guards_shutdown_1),
            }),
            LogRing::new(DEFAULT_LOG_RING_CAPACITY),
            Arc::new(move |_, _, _| {
                runner_invoked_cb.fetch_add(1, Ordering::SeqCst);
                Ok(())
            }),
        ));

        let eng_start = Arc::clone(&engine);
        let starter =
            thread::spawn(move || eng_start.start(dummy_cooking_task()));

        recv_bounded(&entered_rx, "load_models_for_task entered");
        let eng_stop = Arc::clone(&engine);
        let stopper = thread::spawn(move || eng_stop.stop());
        let wait_stopping = Instant::now();
        while engine.status_snapshot().phase != EnginePhase::Stopping {
            assert!(
                wait_stopping.elapsed() < TEST_SYNC_TIMEOUT,
                "timed out waiting for EnginePhase::Stopping"
            );
            thread::yield_now();
        }
        allow_guard.signal();

        let start_err = starter.join().unwrap().unwrap_err();
        stopper.join().unwrap();
        assert_eq!(
            start_err,
            EngineError::Stopped(Some(StopReason::UserRequested))
        );
        assert!(!input.is_armed(), "cancelled start must disarm input");
        assert_eq!(guards_shutdown_1.load(Ordering::SeqCst), 1);
        assert_eq!(
            runner_invoked.load(Ordering::SeqCst),
            0,
            "runner must never execute after start cancellation"
        );
        assert_eq!(
            engine.status_snapshot().phase,
            EnginePhase::Stopped {
                run_id: 1,
                reason: StopReason::UserRequested,
            }
        );

        // 2. FocusLost triggered during start_capture_and_safety skips model load/Running and cleans up.
        struct FocusLostOnCaptureBackend {
            input: Arc<MockInputController>,
            guards_shutdown: Arc<AtomicUsize>,
            model_load_called: Arc<AtomicUsize>,
        }
        impl EngineBackend for FocusLostOnCaptureBackend {
            fn clock(&self) -> Arc<dyn Clock> {
                Arc::new(MockClock::new())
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
                stop: Arc<StopSignal>,
            ) -> Result<PreparedRun, RuntimeError> {
                self.input.arm(run_id).map_err(RuntimeError::Platform)?;
                self.input.emergency_release_all();
                stop.trigger(StopReason::FocusLost);
                Ok(PreparedRun {
                    frames: Arc::new(ReplayFrameSource::from_frames(vec![])),
                    input: Arc::clone(&self.input) as Arc<dyn InputController>,
                    guards: Some(Box::new(CountingGuard(Arc::clone(&self.guards_shutdown)))),
                })
            }
            fn load_models_for_task(
                &self,
                _task: &TaskConfig,
                _asset_paths: &AssetPaths,
            ) -> Result<crate::vision::onnx_pool::TaskModels, RuntimeError> {
                self.model_load_called.fetch_add(1, Ordering::SeqCst);
                Ok(crate::vision::onnx_pool::TaskModels::None)
            }
        }

        let input2 = Arc::new(MockInputController::new());
        let guards_shutdown = Arc::new(AtomicUsize::new(0));
        let model_load_called = Arc::new(AtomicUsize::new(0));
        let engine2 = Engine::with_backend(
            AppConfig::default(),
            AssetPaths::default(),
            Arc::new(FocusLostOnCaptureBackend {
                input: Arc::clone(&input2),
                guards_shutdown: Arc::clone(&guards_shutdown),
                model_load_called: Arc::clone(&model_load_called),
            }),
            LogRing::new(DEFAULT_LOG_RING_CAPACITY),
            Arc::new(|_, _, _| Ok(())),
        );
        let err2 = engine2
            .start(dummy_cooking_task())
            .unwrap_err();
        assert_eq!(err2, EngineError::Stopped(Some(StopReason::FocusLost)));
        assert!(!input2.is_armed());
        assert_eq!(guards_shutdown.load(Ordering::SeqCst), 1);
        assert_eq!(model_load_called.load(Ordering::SeqCst), 0);
        assert_eq!(
            engine2.status_snapshot().phase,
            EnginePhase::Stopped {
                run_id: 1,
                reason: StopReason::FocusLost,
            }
        );

        // 3. Cross-generation isolation: Run 1 waiter suspended while Run 1 finishes and Run 2
        //    starts & panics STILL returns Run 1's own Stopped { run_id: 1, reason: Completed }
        //    and never touches Run 2.
        let (r1_entered_tx, r1_entered_rx) = std::sync::mpsc::channel::<()>();
        let (r1_rel_tx, r1_rel_rx) = std::sync::mpsc::channel::<()>();
        let (r2_entered_tx, r2_entered_rx) = std::sync::mpsc::channel::<()>();
        let (r2_rel_tx, r2_rel_rx) = std::sync::mpsc::channel::<()>();
        let mut r1_rel_guard = UnblockOnDrop::new(r1_rel_tx);
        let mut r2_rel_guard = UnblockOnDrop::new(r2_rel_tx);
        let r1_rel_rx = Arc::new(Mutex::new(r1_rel_rx));
        let r2_rel_rx = Arc::new(Mutex::new(r2_rel_rx));
        let run_counter = Arc::new(AtomicUsize::new(0));
        let rc = Arc::clone(&run_counter);

        let engine3 = Arc::new(Engine::with_backend(
            AppConfig::default(),
            AssetPaths::default(),
            Arc::new(TestBackend {
                clock: Arc::new(MockClock::new()),
                frames: Arc::new(ReplayFrameSource::from_frames(vec![])),
                input: Arc::new(MockInputController::new()),
                residual_releases: Arc::new(AtomicUsize::new(0)),
                guards_shutdown_count: Arc::new(AtomicUsize::new(0)),
            }),
            LogRing::new(DEFAULT_LOG_RING_CAPACITY),
            Arc::new(move |_task, _ctx, _models| {
                let n = rc.fetch_add(1, Ordering::SeqCst) + 1;
                if n == 1 {
                    let _ = r1_entered_tx.send(());
                    let _ = r1_rel_rx.lock().unwrap().recv_timeout(TEST_SYNC_TIMEOUT);
                    Ok(())
                } else {
                    let _ = r2_entered_tx.send(());
                    let _ = r2_rel_rx.lock().unwrap().recv_timeout(TEST_SYNC_TIMEOUT);
                    panic!("run 2 isolated failure");
                }
            }),
        ));

        let id1 = engine3
            .start(dummy_cooking_task())
            .unwrap();
        assert_eq!(id1, 1);
        recv_bounded(&r1_entered_rx, "run 1 entered");
        let run1_waiter = engine3
            .current_run_handle_waiter()
            .expect("run 1 handle must exist");

        r1_rel_guard.signal();
        let wait_r2 = Instant::now();
        let id2 = loop {
            match engine3.start(dummy_cooking_task()) {
                Ok(id) => break id,
                Err(EngineError::TaskAlreadyRunning) => {
                    assert!(
                        wait_r2.elapsed() < TEST_SYNC_TIMEOUT,
                        "timed out waiting to start run 2"
                    );
                    thread::yield_now();
                }
                Err(other) => panic!("unexpected start error for run 2: {other}"),
            }
        };
        assert_eq!(id2, 2);
        recv_bounded(&r2_entered_rx, "run 2 entered");
        r2_rel_guard.signal();
        let st2 = engine3
            .wait_until_stopped(Duration::from_secs(2))
            .expect("run 2 should settle");
        assert_eq!(
            st2.phase,
            EnginePhase::Stopped {
                run_id: 2,
                reason: StopReason::Panic("run 2 isolated failure".into()),
            }
        );

        let st1_delayed = run1_waiter(Duration::from_secs(2))
            .expect("run 1 waiter must return run 1's completion");
        assert_eq!(
            st1_delayed.phase,
            EnginePhase::Stopped {
                run_id: 1,
                reason: StopReason::Completed,
            }
        );

        // 4. Verify serde round-trip for preflight / platform EngineError variants.
        for err in [
            EngineError::PreflightFailed("UIPI mismatch".into()),
            EngineError::HdrUnsupported { white_nits: 240.0 },
            EngineError::InvalidAspectRatio {
                width: 1920,
                height: 1200,
            },
            EngineError::UnsupportedOs,
            EngineError::TaskAlreadyRunning,
        ] {
            let s = serde_json::to_string(&err).unwrap();
            let decoded: EngineError = serde_json::from_str(&s).unwrap();
            assert_eq!(decoded, err);
        }
    }

    #[test]
    fn engine_self_stop_from_worker_runner_does_not_deadlock() {
        let _hook_lock = crate::platform::emergency::lock_global_hook_tests();
        let engine_slot: Arc<Mutex<Option<std::sync::Weak<Engine>>>> = Arc::new(Mutex::new(None));
        let slot_cb = Arc::clone(&engine_slot);
        let (ready_tx, ready_rx) = std::sync::mpsc::channel::<()>();
        let mut ready_guard = UnblockOnDrop::new(ready_tx);
        let ready_rx = Arc::new(Mutex::new(ready_rx));

        let engine = Arc::new(Engine::with_backend(
            AppConfig::default(),
            AssetPaths::default(),
            Arc::new(TestBackend {
                clock: Arc::new(MockClock::new()),
                frames: Arc::new(ReplayFrameSource::from_frames(vec![])),
                input: Arc::new(MockInputController::new()),
                residual_releases: Arc::new(AtomicUsize::new(0)),
                guards_shutdown_count: Arc::new(AtomicUsize::new(0)),
            }),
            LogRing::new(DEFAULT_LOG_RING_CAPACITY),
            Arc::new(move |_task, ctx, _models| {
                let _ = ready_rx.lock().unwrap().recv_timeout(TEST_SYNC_TIMEOUT);
                let eng = slot_cb
                    .lock()
                    .unwrap()
                    .as_ref()
                    .and_then(|w| w.upgrade())
                    .expect("engine alive");
                // Calling `engine.stop()` from inside the worker thread MUST NOT deadlock.
                eng.stop();
                assert!(ctx.is_stopped());
                Ok(())
            }),
        ));
        *engine_slot.lock().unwrap() = Some(Arc::downgrade(&engine));

        let run_id = engine
            .start(dummy_cooking_task())
            .unwrap();
        assert_eq!(run_id, 1);
        ready_guard.signal();

        let status = engine
            .wait_until_stopped(Duration::from_secs(2))
            .expect("worker self-stop must complete cleanly without deadlocking");
        assert_eq!(
            status.phase,
            EnginePhase::Stopped {
                run_id: 1,
                reason: StopReason::UserRequested,
            }
        );
    }

    #[test]
    fn blocked_capture_thread_still_triggers_frozen_and_engine_stop_returns_bounded() {
        let _hook_lock = crate::platform::emergency::lock_global_hook_tests();
        use crate::platform::{BoundedThreadHandle, FrameSlot, FreezeWatchdog};

        struct BlockedCaptureGuard {
            watchdog: FreezeWatchdog,
            slot: Arc<FrameSlot>,
            blocked_thread: BoundedThreadHandle,
            _hold_tx: UnblockOnDrop,
        }
        impl ActiveSessionGuards for BlockedCaptureGuard {
            fn shutdown(self: Box<Self>) {
                self.watchdog.shutdown();
                self.slot.close();
                let exited = self
                    .blocked_thread
                    .join_bounded(Duration::from_millis(80));
                assert!(
                    !exited,
                    "simulated blocked capture thread should be detached after bounded timeout"
                );
            }
        }

        struct BlockedCaptureBackend {
            input: Arc<MockInputController>,
        }
        impl EngineBackend for BlockedCaptureBackend {
            fn clock(&self) -> Arc<dyn Clock> {
                Arc::new(SystemClock)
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
                stop: Arc<StopSignal>,
            ) -> Result<PreparedRun, RuntimeError> {
                self.input.arm(run_id).map_err(RuntimeError::Platform)?;
                let slot = Arc::new(FrameSlot::new());
                let input_dyn: Arc<dyn InputController> =
                    Arc::clone(&self.input) as Arc<dyn InputController>;
                let watchdog = FreezeWatchdog::start(
                    Duration::from_millis(40),
                    Arc::clone(&slot),
                    Arc::downgrade(&input_dyn),
                    stop,
                );
                let (tx, rx) = std::sync::mpsc::channel::<()>();
                let blocked_thread = BoundedThreadHandle::spawn("sim-blocked-wgc", move || {
                    let _ = rx.recv_timeout(TEST_SYNC_TIMEOUT);
                })
                .unwrap();
                Ok(PreparedRun {
                    frames: Arc::clone(&slot) as Arc<dyn FrameSource>,
                    input: Arc::clone(&self.input) as Arc<dyn InputController>,
                    guards: Some(Box::new(BlockedCaptureGuard {
                        watchdog,
                        slot,
                        blocked_thread,
                        _hold_tx: UnblockOnDrop::new(tx),
                    })),
                })
            }
        }

        let input = Arc::new(MockInputController::new());
        let engine = Engine::with_backend(
            AppConfig::default(),
            AssetPaths::default(),
            Arc::new(BlockedCaptureBackend {
                input: Arc::clone(&input),
            }),
            LogRing::new(DEFAULT_LOG_RING_CAPACITY),
            Arc::new(|_task, ctx, _models| {
                let _ = ctx.wait_frame_after_seq(0, Duration::from_secs(5));
                Ok(())
            }),
        );

        let t0 = Instant::now();
        engine
            .start(dummy_cooking_task())
            .unwrap();
        let status = engine
            .wait_until_stopped(Duration::from_secs(2))
            .expect("engine must stop within bounded time even with blocked capture thread");
        assert_eq!(
            status.phase,
            EnginePhase::Stopped {
                run_id: 1,
                reason: StopReason::Frozen,
            }
        );
        assert!(!input.is_armed());
        engine.stop();
        drop(engine);
        assert!(
            t0.elapsed() < Duration::from_secs(1),
            "stop() and Drop must complete within bounded time, took {:?}",
            t0.elapsed()
        );
    }

    #[test]
    fn user_stop_wakes_blocked_frame_waiter_promptly_and_preserves_user_requested() {
        let _hook_lock = crate::platform::emergency::lock_global_hook_tests();
        use crate::platform::{BoundedThreadHandle, FrameSlot, FreezeWatchdog};

        struct LongBlockedGuard {
            shutdown: Arc<AtomicBool>,
            watchdog: FreezeWatchdog,
            slot: Arc<FrameSlot>,
            blocked_thread: BoundedThreadHandle,
            _hold_tx: UnblockOnDrop,
        }
        impl ActiveSessionGuards for LongBlockedGuard {
            fn shutdown(self: Box<Self>) {
                self.shutdown.store(true, Ordering::SeqCst);
                self.watchdog.shutdown();
                self.slot.close();
                let _ = self.blocked_thread.join_bounded(Duration::from_millis(60));
            }
        }

        struct LongBlockedBackend {
            input: Arc<MockInputController>,
        }
        impl EngineBackend for LongBlockedBackend {
            fn clock(&self) -> Arc<dyn Clock> {
                Arc::new(SystemClock)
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
                stop: Arc<StopSignal>,
            ) -> Result<PreparedRun, RuntimeError> {
                self.input.arm(run_id).map_err(RuntimeError::Platform)?;
                let slot = Arc::new(FrameSlot::new());
                let shutdown = Arc::new(AtomicBool::new(false));
                let input_dyn: Arc<dyn InputController> =
                    Arc::clone(&self.input) as Arc<dyn InputController>;
                // Freeze threshold 5s >> expected user stop latency (<500ms).
                let watchdog = FreezeWatchdog::start(
                    Duration::from_secs(5),
                    Arc::clone(&slot),
                    Arc::downgrade(&input_dyn),
                    stop,
                );
                let (tx, rx) = std::sync::mpsc::channel::<()>();
                let blocked_thread = BoundedThreadHandle::spawn("sim-long-blocked-wgc", move || {
                    let _ = rx.recv_timeout(TEST_SYNC_TIMEOUT);
                })
                .unwrap();
                Ok(PreparedRun {
                    frames: Arc::clone(&slot) as Arc<dyn FrameSource>,
                    input: input_dyn,
                    guards: Some(Box::new(LongBlockedGuard {
                        shutdown,
                        watchdog,
                        slot,
                        blocked_thread,
                        _hold_tx: UnblockOnDrop::new(tx),
                    })),
                })
            }
        }

        let input = Arc::new(MockInputController::new());
        let (entered_tx, entered_rx) = std::sync::mpsc::channel::<()>();
        let engine = Engine::with_backend(
            AppConfig::default(),
            AssetPaths::default(),
            Arc::new(LongBlockedBackend {
                input: Arc::clone(&input),
            }),
            LogRing::new(DEFAULT_LOG_RING_CAPACITY),
            Arc::new(move |_task, ctx, _models| {
                let _ = entered_tx.send(());
                // 10s frame wait: user `engine.stop()` MUST wake this immediately!
                let _ = ctx.wait_frame_after_seq(0, Duration::from_secs(10))?;
                Ok(())
            }),
        );

        engine
            .start(dummy_cooking_task())
            .unwrap();
        recv_bounded(&entered_rx, "worker entering 10s wait");

        let t_stop = Instant::now();
        engine.stop();
        let stop_elapsed = t_stop.elapsed();

        assert!(
            stop_elapsed < Duration::from_millis(500),
            "Engine::stop() must wake blocked FrameSlot consumer promptly (<500ms), took {stop_elapsed:?}"
        );
        assert_eq!(
            engine.status_snapshot().phase,
            EnginePhase::Stopped {
                run_id: 1,
                reason: StopReason::UserRequested,
            }
        );
        assert!(!input.is_armed());
    }

    #[test]
    fn detached_old_capture_thread_unblocking_during_next_run_never_releases_new_run_inputs() {
        let _hook_lock = crate::platform::emergency::lock_global_hook_tests();
        use crate::platform::{BoundedThreadHandle, FrameSlot, FreezeWatchdog, InputOwnership};
        use std::sync::Weak;

        let shared_ownership = Arc::new(InputOwnership::new());
        let shared_os_releases = Arc::new(AtomicU64::new(0));
        let (unblock_old_tx, unblock_old_rx) = std::sync::mpsc::channel::<()>();
        let mut unblock_old_guard = UnblockOnDrop::new(unblock_old_tx);
        let (old_exited_tx, old_exited_rx) = std::sync::mpsc::channel::<()>();

        struct Run1Guard {
            shutdown: Arc<AtomicBool>,
            watchdog: FreezeWatchdog,
            slot: Arc<FrameSlot>,
            capture_thread: BoundedThreadHandle,
        }
        impl ActiveSessionGuards for Run1Guard {
            fn shutdown(self: Box<Self>) {
                self.shutdown.store(true, Ordering::SeqCst);
                self.watchdog.shutdown();
                self.slot.close();
                let exited = self.capture_thread.join_bounded(Duration::from_millis(60));
                assert!(!exited, "run 1 capture thread must be detached while blocked");
            }
        }

        struct TwoGenBackend {
            gen_counter: AtomicUsize,
            shared_ownership: Arc<InputOwnership>,
            shared_os_releases: Arc<AtomicU64>,
            unblock_old_rx: Mutex<Option<std::sync::mpsc::Receiver<()>>>,
            old_exited_tx: Mutex<Option<std::sync::mpsc::Sender<()>>>,
            run1_input_weak: Mutex<Option<Weak<dyn InputController>>>,
            run2_input: Mutex<Option<Arc<MockInputController>>>,
        }

        impl EngineBackend for TwoGenBackend {
            fn clock(&self) -> Arc<dyn Clock> {
                Arc::new(SystemClock)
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
                stop: Arc<StopSignal>,
            ) -> Result<PreparedRun, RuntimeError> {
                let generation = self.gen_counter.fetch_add(1, Ordering::SeqCst) + 1;
                let mock = Arc::new(
                    MockInputController::new()
                        .with_ownership(Arc::clone(&self.shared_ownership))
                        .with_shared_release_counter(Arc::clone(&self.shared_os_releases)),
                );
                mock.arm(run_id).map_err(RuntimeError::Platform)?;
                let input_dyn: Arc<dyn InputController> =
                    Arc::clone(&mock) as Arc<dyn InputController>;

                if generation == 1 {
                    *self.run1_input_weak.lock().unwrap() = Some(Arc::downgrade(&input_dyn));
                    let slot = Arc::new(FrameSlot::new());
                    let shutdown = Arc::new(AtomicBool::new(false));
                    let watchdog = FreezeWatchdog::start(
                        Duration::from_secs(5),
                        Arc::clone(&slot),
                        Arc::downgrade(&input_dyn),
                        Arc::clone(&stop),
                    );
                    let rx = self.unblock_old_rx.lock().unwrap().take().unwrap();
                    let exited_tx = self.old_exited_tx.lock().unwrap().take().unwrap();
                    let t_shutdown = Arc::clone(&shutdown);
                    let t_input = Arc::downgrade(&input_dyn);
                    let t_slot = Arc::clone(&slot);
                    let capture_thread =
                        BoundedThreadHandle::spawn("sim-detached-wgc-gen1", move || {
                            // Mirrors WgcFrameSource capture loop: unblock later, check shutdown FIRST.
                            let _ = rx.recv_timeout(TEST_SYNC_TIMEOUT);
                            if !t_shutdown.load(Ordering::Acquire) {
                                if let Some(inp) = t_input.upgrade() {
                                    inp.emergency_release_all();
                                }
                                t_slot.publish(make_frame(99, Instant::now(), 4, 4, 9));
                            }
                            let _ = exited_tx.send(());
                        })
                        .unwrap();

                    Ok(PreparedRun {
                        frames: Arc::clone(&slot) as Arc<dyn FrameSource>,
                        input: input_dyn,
                        guards: Some(Box::new(Run1Guard {
                            shutdown,
                            watchdog,
                            slot,
                            capture_thread,
                        })),
                    })
                } else {
                    *self.run2_input.lock().unwrap() = Some(Arc::clone(&mock));
                    let frame = make_frame(1, Instant::now(), 1280, 720, 7);
                    Ok(PreparedRun {
                        frames: Arc::new(ReplayFrameSource::from_frames(vec![frame])),
                        input: input_dyn,
                        guards: None,
                    })
                }
            }
        }

        let backend = Arc::new(TwoGenBackend {
            gen_counter: AtomicUsize::new(0),
            shared_ownership: Arc::clone(&shared_ownership),
            shared_os_releases: Arc::clone(&shared_os_releases),
            unblock_old_rx: Mutex::new(Some(unblock_old_rx)),
            old_exited_tx: Mutex::new(Some(old_exited_tx)),
            run1_input_weak: Mutex::new(None),
            run2_input: Mutex::new(None),
        });

        let (r1_entered_tx, r1_entered_rx) = std::sync::mpsc::channel::<()>();
        let (r2_holding_tx, r2_holding_rx) = std::sync::mpsc::channel::<()>();
        let (r2_finish_tx, r2_finish_rx) = std::sync::mpsc::channel::<()>();
        let mut r2_finish_guard = UnblockOnDrop::new(r2_finish_tx);
        let r2_finish_rx = Arc::new(Mutex::new(r2_finish_rx));

        let engine = Engine::with_backend(
            AppConfig::default(),
            AssetPaths::default(),
            Arc::clone(&backend) as Arc<dyn EngineBackend>,
            LogRing::new(DEFAULT_LOG_RING_CAPACITY),
            Arc::new(move |_task, ctx, _models| {
                if ctx.run_id() == 1 {
                    let _ = r1_entered_tx.send(());
                    let _ = ctx.wait_frame_after_seq(0, Duration::from_secs(10))?;
                } else {
                    let f = ctx.latest_frame().expect("run 2 frame");
                    ctx.emit(
                        InputAction::KeyDown(LogicalKey::MoveForward),
                        &f,
                        DEFAULT_INTENT_TTL,
                    )?;
                    let _ = r2_holding_tx.send(());
                    let _ = r2_finish_rx.lock().unwrap().recv_timeout(TEST_SYNC_TIMEOUT);
                }
                Ok(())
            }),
        );

        // Start Run 1, stop it promptly, detaching its blocked capture thread.
        assert_eq!(
            engine
                .start(dummy_cooking_task())
                .unwrap(),
            1
        );
        recv_bounded(&r1_entered_rx, "run 1 entered");
        engine.stop();

        // Detached Run 1 capture thread must NOT keep Run 1's InputController alive.
        let weak1 = backend.run1_input_weak.lock().unwrap().clone().unwrap();
        assert!(
            weak1.upgrade().is_none(),
            "old InputController must be dropped once Run 1 stops (capture thread holds Weak only)"
        );
        let releases_before_run2 = shared_os_releases.load(Ordering::SeqCst);

        // Start Run 2 and hold LogicalKey::MoveForward.
        assert_eq!(
            engine
                .start(dummy_cooking_task())
                .unwrap(),
            2
        );
        recv_bounded(&r2_holding_rx, "run 2 holding MoveForward");
        let run2_inp = backend.run2_input.lock().unwrap().clone().unwrap();
        assert!(run2_inp.is_armed());
        assert!(run2_inp.held_inputs().keys.contains(&LogicalKey::MoveForward));

        // Now wake Run 1's detached capture thread and let it exit while Run 2 is actively holding W!
        unblock_old_guard.signal();
        recv_bounded(&old_exited_rx, "detached run 1 thread exited");

        assert_eq!(
            shared_os_releases.load(Ordering::SeqCst),
            releases_before_run2,
            "detached Run 1 capture thread waking/exiting must emit ZERO OS releases during Run 2"
        );
        assert!(
            run2_inp.is_armed() && run2_inp.held_inputs().keys.contains(&LogicalKey::MoveForward),
            "Run 2 armed state and held keys must remain completely undisturbed"
        );

        r2_finish_guard.signal();
        let st2 = engine
            .wait_until_stopped(Duration::from_secs(2))
            .expect("run 2 finishes cleanly");
        assert_eq!(
            st2.phase,
            EnginePhase::Stopped {
                run_id: 2,
                reason: StopReason::Completed,
            }
        );
    }

    #[test]
    fn engine_new_shares_process_run_lock_and_rejects_second_start_before_preflight() {
        let _hook_lock = crate::platform::emergency::lock_global_hook_tests();
        use crate::platform::InputOwnership;

        // 1. Two production `Engine::new()` instances must share the exact same process-wide `RunLock`.
        let prod_a = Engine::new(AppConfig::default(), AssetPaths::default());
        let prod_b = Engine::new(AppConfig::default(), AssetPaths::default());
        assert!(
            Arc::ptr_eq(prod_a.run_lock_ref(), prod_b.run_lock_ref()),
            "production Engine::new() instances must share one process-wide RunLock"
        );

        // 2. When two engines share a `RunLock`, a second `start()` is rejected with
        //    `EngineError::TaskAlreadyRunning` BEFORE calling `release_residual_inputs`, `preflight`,
        //    or touching `InputOwnership`.
        let shared_run_lock = Arc::new(RunLock::new());
        let shared_ownership = Arc::new(InputOwnership::new());
        let clock = Arc::new(MockClock::new());
        let frame = make_frame(1, clock.now(), 1280, 720, 1);

        let inp1 = Arc::new(MockInputController::new().with_ownership(Arc::clone(&shared_ownership)));
        let backend1 = Arc::new(TestBackend {
            clock: Arc::clone(&clock),
            frames: Arc::new(ReplayFrameSource::from_frames(vec![frame.clone()])),
            input: Arc::clone(&inp1),
            residual_releases: Arc::new(AtomicUsize::new(0)),
            guards_shutdown_count: Arc::new(AtomicUsize::new(0)),
        });

        let (started_tx, started_rx) = std::sync::mpsc::channel::<()>();
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let mut release_guard = UnblockOnDrop::new(release_tx);
        let release_rx = Arc::new(Mutex::new(release_rx));
        let rx_worker = Arc::clone(&release_rx);

        let engine1 = Engine::with_backend_and_run_lock(
            AppConfig::default(),
            AssetPaths::default(),
            backend1,
            LogRing::new(DEFAULT_LOG_RING_CAPACITY),
            Arc::new(move |_task, _ctx, _models| {
                let _ = started_tx.send(());
                let _ = rx_worker.lock().unwrap().recv_timeout(TEST_SYNC_TIMEOUT);
                Ok(())
            }),
            Arc::clone(&shared_run_lock),
        );

        struct SpyBackend {
            residual_calls: Arc<AtomicUsize>,
            preflight_calls: Arc<AtomicUsize>,
        }
        impl EngineBackend for SpyBackend {
            fn clock(&self) -> Arc<dyn Clock> {
                Arc::new(MockClock::new())
            }
            fn release_residual_inputs(&self) -> Result<(), PlatformError> {
                self.residual_calls.fetch_add(1, Ordering::SeqCst);
                Ok(())
            }
            fn preflight(&self) -> Result<PreflightResult, RuntimeError> {
                self.preflight_calls.fetch_add(1, Ordering::SeqCst);
                Err(RuntimeError::PreflightFailed("should not reach preflight".into()))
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
                _run_id: u64,
                _config: &AppConfig,
                _stop: Arc<StopSignal>,
            ) -> Result<PreparedRun, RuntimeError> {
                unreachable!("must reject before start_capture_and_safety")
            }
        }

        let spy_residual = Arc::new(AtomicUsize::new(0));
        let spy_preflight = Arc::new(AtomicUsize::new(0));
        let engine2 = Engine::with_backend_and_run_lock(
            AppConfig::default(),
            AssetPaths::default(),
            Arc::new(SpyBackend {
                residual_calls: Arc::clone(&spy_residual),
                preflight_calls: Arc::clone(&spy_preflight),
            }),
            LogRing::new(DEFAULT_LOG_RING_CAPACITY),
            Arc::new(|_, _, _| Ok(())),
            Arc::clone(&shared_run_lock),
        );

        engine1
            .start(dummy_cooking_task())
            .unwrap();
        recv_bounded(&started_rx, "engine1 worker started");
        let gen_during_run1 = shared_ownership.current_gen();

        let err2 = engine2
            .start(dummy_cooking_task())
            .unwrap_err();
        assert_eq!(err2, EngineError::TaskAlreadyRunning);
        assert_eq!(
            spy_residual.load(Ordering::SeqCst),
            0,
            "second engine must not run release_residual_inputs when process RunLock is held"
        );
        assert_eq!(
            spy_preflight.load(Ordering::SeqCst),
            0,
            "second engine must not run preflight when process RunLock is held"
        );
        assert_eq!(
            shared_ownership.current_gen(),
            gen_during_run1,
            "rejected second engine must not advance InputOwnership"
        );
        assert!(inp1.is_armed());

        release_guard.signal();
        let st = engine1
            .wait_until_stopped(Duration::from_secs(2))
            .expect("engine1 finishes cleanly");
        assert_eq!(
            st.phase,
            EnginePhase::Stopped {
                run_id: 1,
                reason: StopReason::Completed,
            }
        );
    }

    #[test]
    fn engine_start_aborts_without_arming_when_residual_release_fails() {
        let _hook_lock = crate::platform::emergency::lock_global_hook_tests();

        struct FailingResidualBackend {
            input: Arc<MockInputController>,
            preflight_calls: Arc<AtomicUsize>,
            capture_calls: Arc<AtomicUsize>,
        }
        impl EngineBackend for FailingResidualBackend {
            fn clock(&self) -> Arc<dyn Clock> {
                Arc::new(MockClock::new())
            }
            fn release_residual_inputs(&self) -> Result<(), PlatformError> {
                Err(PlatformError::Input(
                    "SendInput sent 0/12 events (UIPI mismatch)".into(),
                ))
            }
            fn preflight(&self) -> Result<PreflightResult, RuntimeError> {
                self.preflight_calls.fetch_add(1, Ordering::SeqCst);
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
                self.capture_calls.fetch_add(1, Ordering::SeqCst);
                self.input.arm(run_id).map_err(RuntimeError::Platform)?;
                Ok(PreparedRun {
                    frames: Arc::new(ReplayFrameSource::from_frames(vec![])),
                    input: Arc::clone(&self.input) as Arc<dyn InputController>,
                    guards: None,
                })
            }
        }

        let input = Arc::new(MockInputController::new());
        let preflight_calls = Arc::new(AtomicUsize::new(0));
        let capture_calls = Arc::new(AtomicUsize::new(0));
        let engine = Engine::with_backend(
            AppConfig::default(),
            AssetPaths::default(),
            Arc::new(FailingResidualBackend {
                input: Arc::clone(&input),
                preflight_calls: Arc::clone(&preflight_calls),
                capture_calls: Arc::clone(&capture_calls),
            }),
            LogRing::new(DEFAULT_LOG_RING_CAPACITY),
            Arc::new(|_, _, _| Ok(())),
        );

        let err = engine
            .start(dummy_cooking_task())
            .unwrap_err();
        assert!(
            matches!(err, EngineError::Platform(ref m) if m.contains("UIPI mismatch")),
            "failed residual release must surface as EngineError::Platform, got {err:?}"
        );
        assert_eq!(preflight_calls.load(Ordering::SeqCst), 0);
        assert_eq!(capture_calls.load(Ordering::SeqCst), 0);
        assert!(
            !input.is_armed(),
            "controller must never be armed when release_residual_inputs fails"
        );
        assert!(matches!(
            engine.status_snapshot().phase,
            EnginePhase::Stopped {
                run_id: 1,
                reason: StopReason::TaskError(_)
            }
        ));
    }

    #[test]
    fn diagnostic_writer_masks_uid_after_overlay_drops_when_full_and_prunes_old_files() {
        let tmp = std::env::temp_dir().join(format!(
            "petit_kit_diag_test_{}_{}",
            std::process::id(),
            Instant::now().elapsed().as_nanos()
        ));
        fs::create_dir_all(&tmp).unwrap();

        // Place an unrelated user PNG in the same directory; pruning MUST never delete or count it.
        let unrelated_png = tmp.join("user_keep_me.png");
        fs::write(&unrelated_png, b"not-a-diag-file").unwrap();

        let (w, h) = (1280u32, 720u32);
        let frame = Arc::new(make_frame(1, Instant::now(), w, h, 200));

        // 1. Verify traversal / absolute filenames are rejected, overlay over UID corner is
        // unconditionally zeroed by final UID mask, and rolling retention keeps at most 3 owned files.
        let writer = DiagnosticWriter::new(tmp.clone(), 8, 3);
        assert!(
            !writer.enqueue(DiagnosticRequest {
                filename: "../escape.png".into(),
                frame: Arc::clone(&frame),
                boxes: vec![],
                draw: None,
                metadata_json: None,
            }),
            "parent-dir traversal filename must be rejected"
        );
        assert!(
            !writer.enqueue(DiagnosticRequest {
                filename: "/tmp/abs_escape.png".into(),
                frame: Arc::clone(&frame),
                boxes: vec![],
                draw: None,
                metadata_json: None,
            }),
            "absolute path filename must be rejected"
        );
        assert_eq!(writer.error_count(), 2);

        for i in 1..=5 {
            let queued = writer.enqueue(DiagnosticRequest {
                filename: format!("diag_{i:02}.png"),
                frame: Arc::clone(&frame),
                boxes: vec![DiagBox::new(
                    ClientRect {
                        x: 1100,
                        y: 680,
                        w: 180,
                        h: 40,
                    },
                    [0, 255, 0],
                    4,
                )],
                draw: Some(Box::new(|buf, _w, _h| {
                    // Attempt to paint bright white everywhere including the bottom-right UID area.
                    buf.fill(255);
                })),
                metadata_json: None,
            });
            assert!(queued);
        }
        writer.flush_and_shutdown();
        assert_eq!(writer.written_count(), 5);
        assert_eq!(writer.error_count(), 2);

        assert!(
            unrelated_png.is_file(),
            "unrelated PNG in the same directory must never be deleted by rolling cleanup"
        );

        let mut remaining_owned: Vec<PathBuf> = fs::read_dir(&tmp)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|n| n.starts_with(DIAGNOSTIC_FILE_PREFIX) && n.ends_with(".png"))
            })
            .collect();
        remaining_owned.sort();
        assert_eq!(
            remaining_owned.len(),
            3,
            "rolling retention must prune oldest owned petit_diag_*.png files to max_files=3"
        );

        // Decode one surviving PNG back to BGR24 and verify UID region is strictly all zeroes.
        let (dw, dh, bgr) = decode_png_to_bgr24(&remaining_owned[0]).unwrap();
        assert_eq!((dw, dh), (w, h));
        let (_, residual) = verify_uid_mask_zeroed(&bgr, dw, dh);
        assert_eq!(
            residual, 0,
            "bottom-right UID mask must remain strictly zero even when overlays paint over it"
        );
        // Top-left pixel was painted 255 by draw callback -> proves draw ran BEFORE UID mask.
        assert_eq!(&bgr[0..3], &[255, 255, 255]);

        // 2. Verify bounded queue drops without blocking when full.
        let small_writer = DiagnosticWriter::new(tmp.clone(), 1, 50);
        let gate_started = Arc::new(Barrier::new(2));
        let gate_release = Arc::new(Barrier::new(2));
        let gs = Arc::clone(&gate_started);
        let gr = Arc::clone(&gate_release);
        assert!(small_writer.enqueue(DiagnosticRequest {
            filename: "slow.png".into(),
            frame: Arc::clone(&frame),
            boxes: vec![],
            draw: Some(Box::new(move |_buf, _w, _h| {
                gs.wait();
                gr.wait();
            })),
            metadata_json: None,
        }));
        gate_started.wait();
        // Queue capacity=1: 1 item fits in buffer, next must immediately return false (drop, never block).
        let _ = small_writer.enqueue(DiagnosticRequest {
            filename: "buf1.png".into(),
            frame: Arc::clone(&frame),
            boxes: vec![],
            draw: None,
            metadata_json: None,
        });
        let dropped = !small_writer.enqueue(DiagnosticRequest {
            filename: "buf2.png".into(),
            frame: Arc::clone(&frame),
            boxes: vec![],
            draw: None,
            metadata_json: None,
        });
        assert!(dropped, "full diagnostic queue must drop without blocking");
        assert!(small_writer.dropped_count() >= 1);
        gate_release.wait();
        small_writer.flush_and_shutdown();

        let _ = fs::remove_dir_all(&tmp);
    }

    #[cfg(unix)]
    #[test]
    fn diagnostic_writer_refuses_to_follow_preexisting_symlink_outside_dir() {
        use std::os::unix::fs::symlink;

        let base = std::env::temp_dir().join(format!(
            "petit_kit_symlink_test_{}_{}",
            std::process::id(),
            Instant::now().elapsed().as_nanos()
        ));
        let diag_dir = base.join("diags");
        fs::create_dir_all(&diag_dir).unwrap();

        let outside_victim = base.join("outside_secret.txt");
        fs::write(&outside_victim, b"untouched-external-content").unwrap();

        // Pre-plant a symlink matching the sanitized diagnostic filename inside `diag_dir`.
        let planted_link = diag_dir.join(format!("{DIAGNOSTIC_FILE_PREFIX}clash.png"));
        symlink(&outside_victim, &planted_link).unwrap();

        let frame = Arc::new(make_frame(1, Instant::now(), 1280, 720, 128));
        let writer = DiagnosticWriter::new(diag_dir.clone(), 4, 10);
        assert!(writer.enqueue(DiagnosticRequest {
            filename: "clash.png".into(),
            frame,
            boxes: vec![],
            draw: None,
            metadata_json: None,
        }));
        writer.flush_and_shutdown();

        assert_eq!(writer.written_count(), 0);
        assert!(writer.error_count() >= 1);
        assert_eq!(
            fs::read(&outside_victim).unwrap(),
            b"untouched-external-content",
            "DiagnosticWriter must never follow or truncate symlink target outside diagnostics_dir"
        );

        let _ = fs::remove_dir_all(&base);
    }

    #[cfg(unix)]
    #[test]
    fn diagnostic_writer_refuses_write_when_diagnostics_dir_replaced_by_symlink_at_runtime() {
        use std::os::unix::fs::symlink;

        let base = std::env::temp_dir().join(format!(
            "petit_kit_runtime_dir_symlink_test_{}_{}",
            std::process::id(),
            Instant::now().elapsed().as_nanos()
        ));
        let diag_dir = base.join("diags");
        let outside_dir = base.join("outside_target");
        fs::create_dir_all(&diag_dir).unwrap();
        fs::create_dir_all(&outside_dir).unwrap();

        let frame = Arc::new(make_frame(1, Instant::now(), 1280, 720, 128));
        let writer = DiagnosticWriter::new(diag_dir.clone(), 4, 10);

        // First write succeeds while `diag_dir` is a genuine directory.
        assert!(writer.enqueue(DiagnosticRequest {
            filename: "before_swap.png".into(),
            frame: Arc::clone(&frame),
            boxes: vec![],
            draw: None,
            metadata_json: None,
        }));
        let deadline = Instant::now() + Duration::from_secs(2);
        while writer.written_count() < 1 && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(writer.written_count(), 1);

        // Replace `diag_dir` at runtime with a symlink pointing to `outside_dir`.
        fs::remove_dir_all(&diag_dir).unwrap();
        symlink(&outside_dir, &diag_dir).unwrap();

        let ring = LogRing::new(32);
        let subscriber = tracing_subscriber::registry().with(LogRingLayer::new(Arc::clone(&ring)));
        tracing::subscriber::with_default(subscriber, || {
            assert!(writer.enqueue(DiagnosticRequest {
                filename: "after_swap.png".into(),
                frame: Arc::clone(&frame),
                boxes: vec![],
                draw: None,
                metadata_json: None,
            }));
            // Wait for the worker to process the rejected write before exiting subscriber scope.
            let wait_dl = Instant::now() + Duration::from_secs(2);
            while writer.error_count() < 1 && Instant::now() < wait_dl {
                thread::sleep(Duration::from_millis(10));
            }
        });
        writer.flush_and_shutdown();

        assert_eq!(writer.written_count(), 1);
        assert!(
            writer.error_count() >= 1,
            "runtime symlink swap of diagnostics_dir must be rejected"
        );
        let outside_entries: Vec<_> = fs::read_dir(&outside_dir).unwrap().flatten().collect();
        assert!(
            outside_entries.is_empty(),
            "no diagnostic PNG may be written into symlink target outside_dir: {outside_entries:?}"
        );

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn diagnostic_writer_writes_and_prunes_json_sidecars_and_rejects_sidecar_symlinks() {
        let base = std::env::temp_dir().join(format!(
            "petit_kit_json_sidecar_test_{}_{}",
            std::process::id(),
            Instant::now().elapsed().as_nanos()
        ));
        let diag_dir = base.join("diags");
        fs::create_dir_all(&diag_dir).unwrap();

        let frame = Arc::new(make_frame(1, Instant::now(), 1280, 720, 128));
        let writer = DiagnosticWriter::new(diag_dir.clone(), 8, 2);

        for i in 1..=4 {
            assert!(writer.enqueue(DiagnosticRequest {
                filename: format!("meta_{i:02}.png"),
                frame: Arc::clone(&frame),
                boxes: vec![],
                draw: None,
                metadata_json: Some(format!("{{\"seq\":{i}}}")),
            }));
            // Space out writes slightly so mtime/lexicographic prune order is deterministic.
            thread::sleep(Duration::from_millis(15));
        }
        writer.flush_and_shutdown();
        assert_eq!(writer.written_count(), 4);

        let mut pngs: Vec<String> = Vec::new();
        let mut jsons: Vec<String> = Vec::new();
        for entry in fs::read_dir(&diag_dir).unwrap().flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.ends_with(".png") {
                pngs.push(name);
            } else if name.ends_with(".json") {
                jsons.push(name);
            }
        }
        pngs.sort();
        jsons.sort();
        assert_eq!(pngs.len(), 2, "must retain at most 2 PNGs, got {pngs:?}");
        assert_eq!(
            jsons.len(),
            2,
            "sibling JSON sidecars must be pruned alongside oldest PNGs, got {jsons:?}"
        );
        for png in &pngs {
            let expected_json = png.replace(".png", ".json");
            assert!(
                jsons.contains(&expected_json),
                "surviving PNG {png} must keep matching JSON sidecar {expected_json}"
            );
        }

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let outside_secret = base.join("outside_sidecar_victim.json");
            fs::write(&outside_secret, b"untouched-sidecar").unwrap();
            let planted_json = diag_dir.join(format!("{DIAGNOSTIC_FILE_PREFIX}sym_sidecar.json"));
            symlink(&outside_secret, &planted_json).unwrap();

            let writer2 = DiagnosticWriter::new(diag_dir.clone(), 4, 2);
            assert!(writer2.enqueue(DiagnosticRequest {
                filename: "sym_sidecar.png".into(),
                frame: Arc::clone(&frame),
                boxes: vec![],
                draw: None,
                metadata_json: Some("{\"overwrite\":true}".into()),
            }));
            writer2.flush_and_shutdown();
            assert_eq!(
                fs::read(&outside_secret).unwrap(),
                b"untouched-sidecar",
                "create_new(true) must never follow or overwrite a pre-planted .json symlink"
            );
            assert!(
                fs::symlink_metadata(&planted_json).is_ok(),
                "symlink .json must remain un-followed and never unlinked through target"
            );
        }

        let _ = fs::remove_dir_all(&base);
    }

    #[cfg(unix)]
    #[test]
    fn diagnostic_prune_skips_when_dir_is_symlink_and_never_deletes_symlink_files() {
        use std::os::unix::fs::symlink;

        let base = std::env::temp_dir().join(format!(
            "petit_kit_prune_symlink_test_{}_{}",
            std::process::id(),
            Instant::now().elapsed().as_nanos()
        ));
        let real_dir = base.join("real_diags");
        let outside_dir = base.join("outside_diags");
        fs::create_dir_all(&real_dir).unwrap();
        fs::create_dir_all(&outside_dir).unwrap();

        // 1. Symlinked directory passed to `prune_owned_diagnostic_pngs` must NOT delete any
        //    `petit_diag_*.png` inside `outside_dir`.
        for i in 1..=3 {
            fs::write(
                outside_dir.join(format!("{DIAGNOSTIC_FILE_PREFIX}ext_{i}.png")),
                b"external",
            )
            .unwrap();
        }
        let sym_dir = base.join("linked_diags");
        symlink(&outside_dir, &sym_dir).unwrap();
        crate::runtime::diagnostics::prune_owned_diagnostic_pngs(&sym_dir, 1);
        let outside_count = fs::read_dir(&outside_dir).unwrap().flatten().count();
        assert_eq!(
            outside_count, 3,
            "prune_owned_diagnostic_pngs must refuse to prune through a symlinked directory"
        );

        // 2. Inside a real directory, symlinked `petit_diag_*.png` entries are never counted or
        //    deleted while regular owned files beyond `max_files` are pruned normally.
        let outside_file = base.join("outside_secret.png");
        fs::write(&outside_file, b"keep").unwrap();
        let sym_file = real_dir.join(format!("{DIAGNOSTIC_FILE_PREFIX}00_link.png"));
        symlink(&outside_file, &sym_file).unwrap();
        fs::write(real_dir.join(format!("{DIAGNOSTIC_FILE_PREFIX}01.png")), b"a").unwrap();
        fs::write(real_dir.join(format!("{DIAGNOSTIC_FILE_PREFIX}02.png")), b"b").unwrap();

        crate::runtime::diagnostics::prune_owned_diagnostic_pngs(&real_dir, 1);
        assert!(
            fs::symlink_metadata(&sym_file).is_ok(),
            "symlinked diagnostic entry must never be removed by pruning"
        );
        assert_eq!(fs::read(&outside_file).unwrap(), b"keep");

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn log_ring_layer_captures_tracing_events_bounded() {
        let ring = LogRing::new(3);
        let subscriber = tracing_subscriber::registry().with(LogRingLayer::new(Arc::clone(&ring)));
        tracing::subscriber::with_default(subscriber, || {
            for i in 1..=5 {
                tracing::info!("event-{i}");
            }
        });
        let entries = ring.recent(10);
        assert_eq!(entries.len(), 3);
        assert_eq!(entries[0].level, "INFO");
        assert_eq!(entries[0].message, "event-3");
        assert_eq!(entries[2].message, "event-5");
    }

    #[test]
    fn app_config_defaults_and_asset_paths_precedence_align() {
        let cfg = AppConfig::default();
        assert_eq!(cfg.estop_vk, 0x79);
        assert_eq!(cfg.freeze_threshold_ms, 1500);
        assert_eq!(cfg.diagnostic_max_files, 50);
        assert_eq!(cfg.pond.intra_threads, 4);
        assert_eq!(cfg.pond.inter_threads, 1);
        assert!(!cfg.pond.use_directml);

        let pond = PondFishingConfig::default();
        let ort = OrtPoolConfig::default();
        assert_eq!(pond.intra_threads, 4);
        assert_eq!(pond.inter_threads, 1);
        assert!(!pond.use_directml);
        assert_eq!(ort.intra_threads, 4);
        assert_eq!(ort.inter_threads, 1);
        assert!(!ort.use_directml);

        // Config JSON round-trip.
        let tmp = std::env::temp_dir().join(format!(
            "petit_kit_cfg_test_{}.json",
            std::process::id()
        ));
        cfg.save(&tmp).unwrap();
        let loaded = AppConfig::load_or_default(&tmp).unwrap();
        assert_eq!(loaded, cfg);
        let _ = fs::remove_file(&tmp);

        // AssetPaths precedence: CLI > env > default.
        let resolved = AssetPaths::resolve_with_env(
            &AssetPathOverrides {
                templates_dir: Some(PathBuf::from("/cli/templates")),
                models_dir: None,
                ort_dylib: None,
            },
            Path::new("/base"),
            |k| match k {
                "PETIT_TEMPLATES_DIR" => Some("/env/templates".into()),
                "PETIT_MODELS_DIR" => Some("/env/models".into()),
                "ORT_DYLIB_PATH" => Some("/env/onnxruntime.dll".into()),
                _ => None,
            },
        );
        assert_eq!(resolved.templates_dir, PathBuf::from("/cli/templates"));
        assert_eq!(resolved.models_dir, PathBuf::from("/env/models"));
        assert_eq!(resolved.ort_dylib, Some(PathBuf::from("/env/onnxruntime.dll")));

        let defaults =
            AssetPaths::resolve_with_env(&AssetPathOverrides::default(), Path::new("/base"), |_| {
                None
            });
        assert_eq!(defaults.templates_dir, PathBuf::from("/base/assets/templates"));
        assert_eq!(defaults.models_dir, PathBuf::from("/base/assets/models"));
        #[cfg(all(
            target_os = "windows",
            target_arch = "x86_64",
            not(feature = "ort-download")
        ))]
        assert_eq!(
            defaults.ort_dylib,
            Some(PathBuf::from("/base").join("assets/runtime/win-x64/onnxruntime.dll"))
        );
        #[cfg(not(all(
            target_os = "windows",
            target_arch = "x86_64",
            not(feature = "ort-download")
        )))]
        assert_eq!(defaults.ort_dylib, None);
    }

    #[test]
    fn engine_safety_stop_releases_inputs_and_preserves_structured_reason() {
        let _hook_lock = crate::platform::emergency::lock_global_hook_tests();
        let clock = Arc::new(MockClock::new());
        let base = clock.now();
        let frame = make_frame(1, base, 1280, 720, 10);
        let frames = Arc::new(ReplayFrameSource::from_frames(vec![frame]));
        let input = Arc::new(MockInputController::new());
        let backend = Arc::new(TestBackend {
            clock,
            frames,
            input: Arc::clone(&input),
            residual_releases: Arc::new(AtomicUsize::new(0)),
            guards_shutdown_count: Arc::new(AtomicUsize::new(0)),
        });
        let ring = LogRing::new(32);
        let engine = Engine::with_backend(
            AppConfig::default(),
            AssetPaths::default(),
            backend,
            ring,
            Arc::new(|_, _, _| {
                Err(RuntimeError::SafetyStop {
                    code: "hq_warning_modal".into(),
                    message: "high quality modal blocked".into(),
                })
            }),
        );

        let run_id = engine
            .start(dummy_cooking_task())
            .unwrap();
        let status = engine
            .wait_until_stopped(TEST_SYNC_TIMEOUT)
            .expect("safety stop should complete");
        let expected_reason = StopReason::SafetyStop {
            code: "hq_warning_modal".into(),
            message: "high quality modal blocked".into(),
        };
        assert_eq!(
            expected_reason.to_string(),
            "safety_stop(hq_warning_modal): high quality modal blocked"
        );
        assert_eq!(
            status.phase,
            EnginePhase::Stopped {
                run_id,
                reason: expected_reason.clone(),
            }
        );
        assert!(!input.is_armed());
        assert!(input.emergency_release_count() >= 1);

        // Serde round-trip check for StopReason::SafetyStop.
        let json = serde_json::to_string(&expected_reason).unwrap();
        let parsed: StopReason = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed, expected_reason);
    }

    #[test]
    fn set_held_inputs_hooks_only_added_presses_and_still_releases_on_mixed_block() {
        let clock = Arc::new(MockClock::new());
        let base = clock.now();
        let frame = make_frame(1, base, 1280, 720, 42);
        let frames = Arc::new(ReplayFrameSource::from_frames(vec![frame.clone()]));
        let input = Arc::new(MockInputController::new());
        input.arm(5).unwrap();
        let stop = Arc::new(StopSignal::new());
        let diag = Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir()));
        let ctx = TaskContext::new(
            5,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            stop,
            Arc::clone(&clock) as Arc<dyn Clock>,
            diag,
            None,
        );

        let initial = HeldInputs::empty()
            .with_key(LogicalKey::MoveForward)
            .with_key(LogicalKey::MoveRight)
            .with_left_mouse(true)
            .with_right_mouse(true);
        ctx.set_held_inputs(&initial, &frame).unwrap();
        assert_eq!(input.held_inputs(), initial);

        let hook_calls = Arc::new(AtomicUsize::new(0));
        let hook_calls_ref = Arc::clone(&hook_calls);
        ctx.register_pre_emit_hook(Arc::new(move |_frame, _action| {
            hook_calls_ref.fetch_add(1, Ordering::SeqCst);
            EmitGuardDecision::Abort(EmitBlockReason::HighQualityModal {
                detail: "modal active".into(),
            })
        }));

        // 1. Unchanged set must NOT invoke hook and succeeds.
        ctx.set_held_inputs(&initial, &frame)
            .expect("unchanged held set must bypass pre-emit hooks");
        assert_eq!(hook_calls.load(Ordering::SeqCst), 0);
        assert_eq!(input.held_inputs(), initial);

        // 2. Non-empty key + mouse subset release (`{W, D, L, R} -> {W, L}`) must NOT invoke hook.
        let subset = HeldInputs::empty()
            .with_key(LogicalKey::MoveForward)
            .with_left_mouse(true);
        ctx.set_held_inputs(&subset, &frame)
            .expect("pure subset release must bypass pre-emit hooks");
        assert_eq!(hook_calls.load(Ordering::SeqCst), 0);
        assert_eq!(input.held_inputs(), subset);

        // 3. Mouse-only release (`{W, L} -> {W}`) must NOT invoke hook.
        let key_only = HeldInputs::empty().with_key(LogicalKey::MoveForward);
        ctx.set_held_inputs(&key_only, &frame)
            .expect("mouse release while keeping key held must bypass pre-emit hooks");
        assert_eq!(hook_calls.load(Ordering::SeqCst), 0);
        assert_eq!(input.held_inputs(), key_only);

        // 4. Mixed release + press (`{W, D, L} -> {W, F, R}`): new press blocked, dropped inputs still released!
        let ctx2_input = Arc::new(MockInputController::new());
        ctx2_input.arm(6).unwrap();
        let ctx2 = TaskContext::new(
            6,
            Arc::new(ReplayFrameSource::from_frames(vec![frame.clone()])),
            Arc::clone(&ctx2_input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );
        let start_held = HeldInputs::empty()
            .with_key(LogicalKey::MoveForward)
            .with_key(LogicalKey::MoveRight)
            .with_left_mouse(true);
        ctx2.set_held_inputs(&start_held, &frame).unwrap();

        let hook_actions = Arc::new(Mutex::new(Vec::<InputAction>::new()));
        let ha_ref = Arc::clone(&hook_actions);
        ctx2.register_pre_emit_hook(Arc::new(move |_f, act| {
            ha_ref.lock().unwrap().push(*act);
            EmitGuardDecision::Abort(EmitBlockReason::HighQualityModal {
                detail: "blocked new press".into(),
            })
        }));

        let mixed = HeldInputs::empty()
            .with_key(LogicalKey::MoveForward)
            .with_key(LogicalKey::Interact)
            .with_right_mouse(true);
        let err = ctx2.set_held_inputs(&mixed, &frame).unwrap_err();
        assert!(matches!(
            err,
            RuntimeError::EmitBlocked(EmitBlockReason::HighQualityModal { .. })
        ));
        let seen = hook_actions.lock().unwrap().clone();
        assert!(!seen.is_empty());
        assert!(seen
            .iter()
            .all(|a| !matches!(a, InputAction::KeyDown(LogicalKey::MoveForward))));
        assert_eq!(
            ctx2_input.held_inputs(),
            HeldInputs::empty().with_key(LogicalKey::MoveForward),
            "mixed release+press must still release dropped keys/buttons even when new press is blocked"
        );
    }

    #[test]
    fn engine_stopped_error_preserves_external_stop_reason() {
        let _hook_lock = crate::platform::emergency::lock_global_hook_tests();

        struct ExternalStopBackend {
            clock: Arc<MockClock>,
            frames: Arc<ReplayFrameSource>,
            input: Arc<MockInputController>,
            captured_stop: Mutex<Option<Arc<StopSignal>>>,
        }
        impl EngineBackend for ExternalStopBackend {
            fn clock(&self) -> Arc<dyn Clock> {
                Arc::clone(&self.clock) as Arc<dyn Clock>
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
                stop: Arc<StopSignal>,
            ) -> Result<PreparedRun, RuntimeError> {
                self.input.arm(run_id).map_err(RuntimeError::Platform)?;
                *self.captured_stop.lock().unwrap() = Some(stop);
                Ok(PreparedRun {
                    frames: Arc::clone(&self.frames) as Arc<dyn FrameSource>,
                    input: Arc::clone(&self.input) as Arc<dyn InputController>,
                    guards: None,
                })
            }
        }

        let clock = Arc::new(MockClock::new());
        let base = clock.now();
        let frame = make_frame(1, base, 1280, 720, 10);
        let frames = Arc::new(ReplayFrameSource::from_frames(vec![frame]));
        let input = Arc::new(MockInputController::new());
        let backend = Arc::new(ExternalStopBackend {
            clock,
            frames,
            input: Arc::clone(&input),
            captured_stop: Mutex::new(None),
        });
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (resume_tx, resume_rx) = std::sync::mpsc::channel();
        let resume_rx = Mutex::new(resume_rx);
        let ring = LogRing::new(32);
        let engine = Engine::with_backend(
            AppConfig::default(),
            AssetPaths::default(),
            Arc::clone(&backend) as Arc<dyn EngineBackend>,
            ring,
            Arc::new(move |_, _, _| {
                let _ = entered_tx.send(());
                let _ = resume_rx
                    .lock()
                    .unwrap()
                    .recv_timeout(TEST_SYNC_TIMEOUT);
                // Runner returns a conflicting Stopped reason; Engine MUST preserve the real
                // external FocusLost reason already triggered on StopSignal.
                Err(RuntimeError::Stopped(Some(StopReason::UserRequested)))
            }),
        );

        let run_id = engine.start(dummy_cooking_task()).unwrap();
        recv_bounded(&entered_rx, "worker entered");
        backend
            .captured_stop
            .lock()
            .unwrap()
            .as_ref()
            .expect("stop signal captured")
            .trigger(StopReason::FocusLost);
        let _ = resume_tx.send(());

        let status = engine
            .wait_until_stopped(TEST_SYNC_TIMEOUT)
            .expect("stopped task should complete");
        assert_eq!(
            status.phase,
            EnginePhase::Stopped {
                run_id,
                reason: StopReason::FocusLost,
            }
        );
    }

    #[test]
    fn engine_rejects_forged_stopped_without_active_stop_signal() {
        let _hook_lock = crate::platform::emergency::lock_global_hook_tests();
        for forged in [StopReason::FocusLost, StopReason::Completed] {
            let clock = Arc::new(MockClock::new());
            let base = clock.now();
            let frame = make_frame(1, base, 1280, 720, 10);
            let frames = Arc::new(ReplayFrameSource::from_frames(vec![frame]));
            let input = Arc::new(MockInputController::new());
            let backend = Arc::new(TestBackend {
                clock,
                frames,
                input: Arc::clone(&input),
                residual_releases: Arc::new(AtomicUsize::new(0)),
                guards_shutdown_count: Arc::new(AtomicUsize::new(0)),
            });
            let ring = LogRing::new(32);
            let forged_clone = forged.clone();
            let engine = Engine::with_backend(
                AppConfig::default(),
                AssetPaths::default(),
                backend,
                ring,
                Arc::new(move |_, _, _| Err(RuntimeError::Stopped(Some(forged_clone.clone())))),
            );

            let run_id = engine.start(dummy_cooking_task()).unwrap();
            let status = engine
                .wait_until_stopped(TEST_SYNC_TIMEOUT)
                .expect("forged stop should terminate as TaskError");
            assert!(
                matches!(
                    status.phase,
                    EnginePhase::Stopped {
                        run_id: r_id,
                        reason: StopReason::TaskError(ref msg),
                    } if r_id == run_id && msg.contains("without active StopSignal")
                ),
                "forged Stopped({forged:?}) without active StopSignal must become TaskError, got {:?}",
                status.phase
            );
            assert!(!input.is_armed());
            assert!(input.emergency_release_count() >= 1);
        }
    }

    #[test]
    fn engine_start_cancel_during_prestart_skips_backend_and_keeps_reason_consistent_r2_2() {
        let _hook_lock = crate::platform::emergency::lock_global_hook_tests();

        // Case 1: `stop()` fires during prestart + prestart SUCCEEDS -> backend zero side effects,
        //         both `start()` and `status_snapshot()` report `UserRequested`.
        // Case 2: `stop()` fires during prestart + prestart FAILS (unbounded fishing stop guards)
        //         -> backend zero side effects, `start()` returns `Stopped(Some(UserRequested))`
        //         matching `status_snapshot()`.
        for (case_label, task) in [
            ("prestart_succeeds", dummy_cooking_task()),
            (
                "prestart_fails",
                TaskConfig::PondFishing(PondFishingConfig {
                    max_catches: 0,
                    max_duration_min: 0,
                    no_catch_timeout_min: 0,
                    ..PondFishingConfig::default()
                }),
            ),
        ] {
            let clock = Arc::new(MockClock::new());
            let base = clock.now();
            let frame = make_frame(1, base, 1280, 720, 10);
            let frames = Arc::new(ReplayFrameSource::from_frames(vec![frame]));
            let input = Arc::new(MockInputController::new());
            let residual_releases = Arc::new(AtomicUsize::new(0));
            let guards_shutdown = Arc::new(AtomicUsize::new(0));
            let backend = Arc::new(TestBackend {
                clock,
                frames,
                input: Arc::clone(&input),
                residual_releases: Arc::clone(&residual_releases),
                guards_shutdown_count: Arc::clone(&guards_shutdown),
            });
            let engine = Arc::new(Engine::with_backend(
                AppConfig::default(),
                AssetPaths::default(),
                backend,
                LogRing::new(32),
                Arc::new(|_, _, _| Ok(())),
            ));

            let (entered_tx, entered_rx) = std::sync::mpsc::channel();
            let (release_tx, release_rx) = std::sync::mpsc::channel();
            let release_rx = Mutex::new(release_rx);
            engine.set_prestart_test_hook(Some(Arc::new(move || {
                let _ = entered_tx.send(());
                let _ = release_rx.lock().unwrap().recv_timeout(TEST_SYNC_TIMEOUT);
            })));

            let eng_start = Arc::clone(&engine);
            let start_thread = thread::spawn(move || eng_start.start(task));

            // Wait until `Engine::start` has published `Preflight` and entered the prestart window.
            recv_bounded(&entered_rx, case_label);
            // Trigger concurrent `engine.stop()` on a background thread (since `stop()` waits for `mark_done`).
            let eng_stop = Arc::clone(&engine);
            let stop_thread = thread::spawn(move || eng_stop.stop());

            // Wait briefly until `StopSignal` is observed via `Stopping` phase, then release prestart.
            let wait_deadline = Instant::now() + TEST_SYNC_TIMEOUT;
            while Instant::now() < wait_deadline {
                if engine.status_snapshot().phase == EnginePhase::Stopping {
                    break;
                }
                thread::sleep(Duration::from_millis(2));
            }
            assert_eq!(
                engine.status_snapshot().phase,
                EnginePhase::Stopping,
                "{case_label}: stop() should transition Preflight -> Stopping before prestart finishes"
            );
            let _ = release_tx.send(());

            let start_res = start_thread.join().unwrap();
            stop_thread.join().unwrap();

            assert_eq!(
                start_res,
                Err(EngineError::Stopped(Some(StopReason::UserRequested))),
                "{case_label}: start() return value MUST match external UserRequested stop"
            );
            assert!(
                matches!(
                    engine.status_snapshot().phase,
                    EnginePhase::Stopped {
                        reason: StopReason::UserRequested,
                        ..
                    }
                ),
                "{case_label}: status_snapshot() MUST be Stopped(UserRequested), got {:?}",
                engine.status_snapshot().phase
            );
            assert_eq!(
                residual_releases.load(Ordering::SeqCst),
                0,
                "{case_label}: cancelled prestart MUST NOT call backend release_residual_inputs"
            );
            assert!(!input.is_armed());
        }
    }

    #[test]
    fn task_models_hard_matching_enforced_in_debug_and_release() {
        use crate::tasks::coastal::CoastalFishingConfig;
        use crate::vision::onnx_pool::{TaskModelKind, TaskModels};

        let cook = TaskConfig::Cooking(CookingConfig::default());
        let pond = TaskConfig::PondFishing(PondFishingConfig::default());
        let coastal = TaskConfig::CoastalFishing(CoastalFishingConfig::default());

        // Exact 1:1 matrix across all 9 (task, model_kind) combinations.
        assert!(validate_task_model_kind(&cook, TaskModelKind::None).is_ok());
        assert!(validate_task_model_kind(&cook, TaskModelKind::Pond).is_err());
        assert!(validate_task_model_kind(&cook, TaskModelKind::Coastal).is_err());

        assert!(validate_task_model_kind(&pond, TaskModelKind::Pond).is_ok());
        assert!(validate_task_model_kind(&pond, TaskModelKind::None).is_err());
        assert!(validate_task_model_kind(&pond, TaskModelKind::Coastal).is_err());

        assert!(validate_task_model_kind(&coastal, TaskModelKind::Coastal).is_ok());
        assert!(validate_task_model_kind(&coastal, TaskModelKind::None).is_err());
        assert!(validate_task_model_kind(&coastal, TaskModelKind::Pond).is_err());

        // Verify `default_task_runner()` itself rejects Pond/Coastal paired with `TaskModels::None`
        // (active in both debug and release builds).
        let clock = Arc::new(MockClock::new());
        let frame = make_frame(1, clock.now(), 1280, 720, 10);
        let ctx = TaskContext::new(
            1,
            Arc::new(ReplayFrameSource::from_frames(vec![frame])),
            Arc::new(MockInputController::new()),
            Arc::new(StopSignal::new()),
            clock,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );
        let runner = default_task_runner();
        let mut none_models = TaskModels::None;
        let pond_err = runner(&pond, &ctx, &mut none_models).unwrap_err();
        assert!(matches!(
            pond_err,
            RuntimeError::Other(ref msg) if msg.contains("TaskModels::Pond")
        ));
        let coastal_err = runner(&coastal, &ctx, &mut none_models).unwrap_err();
        assert!(matches!(
            coastal_err,
            RuntimeError::Other(ref msg) if msg.contains("TaskModels::Coastal")
        ));
    }

    #[test]
    fn fishing_configs_enforce_unknown_fields_unbounded_rejection_and_defaults() {
        use crate::tasks::coastal::CoastalFishingConfig;

        // 1. Default compatibility (empty JSON object + legacy AppConfig without `coastal`).
        let pond_def: PondFishingConfig = serde_json::from_str("{}").unwrap();
        assert_eq!(pond_def, PondFishingConfig::default());
        assert_eq!(pond_def.no_catch_timeout_min, 5);
        assert!(pond_def.validate_prestart().is_ok());

        let coastal_def: CoastalFishingConfig = serde_json::from_str("{}").unwrap();
        assert_eq!(coastal_def, CoastalFishingConfig::default());
        assert_eq!(coastal_def.no_catch_timeout_min, 5);
        assert!(coastal_def.validate_prestart().is_ok());

        let legacy_app: AppConfig = serde_json::from_str(
            r#"{"estop_vk": 121, "pond": {"intra_threads": 2}}"#,
        )
        .unwrap();
        assert_eq!(legacy_app.pond.intra_threads, 2);
        assert_eq!(legacy_app.pond.no_catch_timeout_min, 5);
        assert_eq!(legacy_app.coastal, CoastalFishingConfig::default());

        // 2. Unknown fields strictly rejected.
        assert!(serde_json::from_str::<PondFishingConfig>(r#"{"bogus": 1}"#).is_err());
        assert!(serde_json::from_str::<CoastalFishingConfig>(r#"{"bogus": 1}"#).is_err());

        // 3. All-zero stop conditions rejected, while any single non-zero guardrail passes.
        let unbounded_pond = PondFishingConfig {
            max_catches: 0,
            max_duration_min: 0,
            no_catch_timeout_min: 0,
            ..Default::default()
        };
        assert!(unbounded_pond.validate_prestart().is_err());

        let unbounded_coastal = CoastalFishingConfig {
            max_catches: 0,
            max_duration_min: 0,
            no_catch_timeout_min: 0,
            ..Default::default()
        };
        assert!(unbounded_coastal.validate_prestart().is_err());

        assert!(PondFishingConfig {
            max_catches: 10,
            max_duration_min: 0,
            no_catch_timeout_min: 0,
            ..Default::default()
        }
        .validate_prestart()
        .is_ok());
        assert!(CoastalFishingConfig {
            max_catches: 0,
            max_duration_min: 30,
            no_catch_timeout_min: 0,
            ..Default::default()
        }
        .validate_prestart()
        .is_ok());
    }

    #[test]
    fn engine_start_prestart_model_and_config_fail_fast_with_zero_arm_side_effects() {
        use crate::tasks::coastal::CoastalFishingConfig;
        use crate::vision::onnx_pool::{
            validate_coastal_model_files, validate_pond_model_files, TaskModels,
        };

        struct PrestartValidatingBackend {
            clock: Arc<MockClock>,
            input: Arc<MockInputController>,
            residual_calls: Arc<AtomicUsize>,
            preflight_calls: Arc<AtomicUsize>,
            capture_calls: Arc<AtomicUsize>,
        }

        impl EngineBackend for PrestartValidatingBackend {
            fn clock(&self) -> Arc<dyn Clock> {
                Arc::clone(&self.clock) as Arc<dyn Clock>
            }
            fn release_residual_inputs(&self) -> Result<(), PlatformError> {
                self.residual_calls.fetch_add(1, Ordering::SeqCst);
                Ok(())
            }
            fn preflight(&self) -> Result<PreflightResult, RuntimeError> {
                self.preflight_calls.fetch_add(1, Ordering::SeqCst);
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
                self.capture_calls.fetch_add(1, Ordering::SeqCst);
                self.input.arm(run_id).map_err(RuntimeError::Platform)?;
                Ok(PreparedRun {
                    frames: Arc::new(ReplayFrameSource::from_frames(vec![])),
                    input: Arc::clone(&self.input) as Arc<dyn InputController>,
                    guards: None,
                })
            }
            fn validate_models_prestart(
                &self,
                task: &TaskConfig,
                assets: &AssetPaths,
            ) -> Result<(), RuntimeError> {
                match task {
                    TaskConfig::Cooking(_) => Ok(()),
                    TaskConfig::PondFishing(_) => validate_pond_model_files(&assets.models_dir)
                        .map_err(|e| RuntimeError::ModelLoad(e.to_string())),
                    TaskConfig::CoastalFishing(_) => {
                        validate_coastal_model_files(&assets.models_dir)
                            .map_err(|e| RuntimeError::ModelLoad(e.to_string()))
                    }
                }
            }
            fn load_models_for_task(
                &self,
                _task: &TaskConfig,
                _asset_paths: &AssetPaths,
            ) -> Result<TaskModels, RuntimeError> {
                Ok(TaskModels::None)
            }
        }

        let input = Arc::new(MockInputController::new());
        let residual_calls = Arc::new(AtomicUsize::new(0));
        let preflight_calls = Arc::new(AtomicUsize::new(0));
        let capture_calls = Arc::new(AtomicUsize::new(0));
        let backend = Arc::new(PrestartValidatingBackend {
            clock: Arc::new(MockClock::new()),
            input: Arc::clone(&input),
            residual_calls: Arc::clone(&residual_calls),
            preflight_calls: Arc::clone(&preflight_calls),
            capture_calls: Arc::clone(&capture_calls),
        });
        let assets = AssetPaths {
            models_dir: PathBuf::from("/nonexistent/petit/models_dir_prestart"),
            ..AssetPaths::default()
        };
        let engine = Engine::with_backend(
            AppConfig::default(),
            assets,
            backend,
            LogRing::new(32),
            Arc::new(|_, _, _| Ok(())),
        );

        // 1. Missing pond model files -> ModelLoad error before ANY backend side effects or arming.
        let err_pond = engine
            .start(TaskConfig::PondFishing(PondFishingConfig::default()))
            .unwrap_err();
        assert!(matches!(err_pond, EngineError::ModelLoad(ref m) if m.contains("inland_seg.onnx")));

        // 2. Missing coastal model files -> ModelLoad error before ANY backend side effects or arming.
        let err_coastal = engine
            .start(TaskConfig::CoastalFishing(CoastalFishingConfig::default()))
            .unwrap_err();
        assert!(
            matches!(err_coastal, EngineError::ModelLoad(ref m) if m.contains("coastal_seg.onnx"))
        );

        // 3. Unbounded coastal config -> PreflightFailed before ANY backend side effects or arming.
        let err_unbounded = engine
            .start(TaskConfig::CoastalFishing(CoastalFishingConfig {
                max_catches: 0,
                max_duration_min: 0,
                no_catch_timeout_min: 0,
                ..Default::default()
            }))
            .unwrap_err();
        assert!(matches!(err_unbounded, EngineError::PreflightFailed(_)));

        assert_eq!(residual_calls.load(Ordering::SeqCst), 0);
        assert_eq!(preflight_calls.load(Ordering::SeqCst), 0);
        assert_eq!(capture_calls.load(Ordering::SeqCst), 0);
        assert!(!input.is_armed());
    }

    #[test]
    fn set_held_inputs_pure_and_downgraded_releases_succeed_when_frame_expired_but_press_rejected() {
        let clock = Arc::new(MockClock::new());
        let base = clock.now();
        let frame = make_frame(1, base, 1280, 720, 42);
        let frames = Arc::new(ReplayFrameSource::from_frames(vec![frame.clone()]));
        let input = Arc::new(MockInputController::new());
        input.arm(9).unwrap();
        let stop = Arc::new(StopSignal::new());
        let ctx = TaskContext::new(
            9,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::clone(&stop),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );

        // Hold W, D, and left mouse button while frame is fresh.
        let initial = HeldInputs::empty()
            .with_key(LogicalKey::MoveForward)
            .with_key(LogicalKey::MoveRight)
            .with_left_mouse(true);
        ctx.set_held_inputs(&initial, &frame).unwrap();
        assert_eq!(input.held_inputs(), initial);

        // Advance clock by 600 ms (> 500 ms, well past DEFAULT_INTENT_TTL = 250 ms).
        clock.advance(Duration::from_millis(600));

        // 1. Adding a new press on the expired frame MUST still be rejected with "intent expired".
        let with_new_press = initial.clone().with_key(LogicalKey::Interact);
        let err = ctx.set_held_inputs(&with_new_press, &frame).unwrap_err();
        assert!(
            matches!(err, RuntimeError::IntentRejected("intent expired")),
            "new press on expired frame must fail with intent expired, got {err:?}"
        );
        assert_eq!(input.held_inputs(), initial);

        // 2. Pure release (dropping left_mouse on the same 600 ms expired frame) MUST succeed.
        let released_mouse = HeldInputs::empty()
            .with_key(LogicalKey::MoveForward)
            .with_key(LogicalKey::MoveRight);
        ctx.set_held_inputs(&released_mouse, &frame)
            .expect("pure release must succeed even when source_frame is >500ms expired");
        assert_eq!(input.held_inputs(), released_mouse);

        // 3. Mixed release+press with hook blocking the press MUST still execute the downgraded
        //    pure-release subset on the same 600 ms expired frame.
        ctx.register_pre_emit_hook(Arc::new(|_f, _a| {
            EmitGuardDecision::Abort(EmitBlockReason::Other("block new press".into()))
        }));
        let mixed = HeldInputs::empty()
            .with_key(LogicalKey::MoveRight)
            .with_key(LogicalKey::Interact);
        let mixed_err = ctx.set_held_inputs(&mixed, &frame).unwrap_err();
        assert!(matches!(mixed_err, RuntimeError::EmitBlocked(_)));
        assert_eq!(
            input.held_inputs(),
            HeldInputs::empty().with_key(LogicalKey::MoveRight),
            "downgraded release subset must succeed on expired frame"
        );

        // 4. Pure release STILL enforces geometry_epoch and StopSignal hard checks.
        let mut stale_epoch_frame = frame.clone();
        stale_epoch_frame.geometry_epoch = 99;
        assert!(matches!(
            ctx.set_held_inputs(&HeldInputs::empty(), &stale_epoch_frame),
            Err(RuntimeError::IntentRejected("geometry_epoch changed"))
        ));
        stop.trigger(StopReason::Hotkey);
        assert!(matches!(
            ctx.set_held_inputs(&HeldInputs::empty(), &frame),
            Err(RuntimeError::Stopped(Some(StopReason::Hotkey)))
        ));
    }

    #[test]
    fn move_rel_clamps_deltas_and_supports_multi_step_continuation_past_250ms() {
        use crate::platform::RecordedInput;

        let clock = Arc::new(MockClock::new());
        let base = clock.now();
        let frame0 = make_frame(1, base, 1280, 720, 42);
        let frames = Arc::new(ReplayFrameSource::from_frames(vec![frame0.clone()]));
        let input = Arc::new(MockInputController::new());
        input.arm(11).unwrap();
        let stop = Arc::new(StopSignal::new());
        let ctx = TaskContext::new(
            11,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::clone(&stop),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );

        // 1. Verify ±MAX_MOVE_REL_DX (±600) and ±MAX_MOVE_REL_DY (±300) clamping.
        ctx.move_rel(1500, 999, &frame0).unwrap();
        ctx.move_rel(-2000, -750, &frame0).unwrap();

        let recorded = input.recorded();
        assert_eq!(
            recorded[0],
            RecordedInput::Action(InputAction::MoveRel3d {
                dx: MAX_MOVE_REL_DX,
                dy: MAX_MOVE_REL_DY,
            })
        );
        assert_eq!(
            recorded[1],
            RecordedInput::Action(InputAction::MoveRel3d {
                dx: -MAX_MOVE_REL_DX,
                dy: -MAX_MOVE_REL_DY,
            })
        );

        // 2. Multi-step pitch reset (10 steps x 40 ms = 400 ms > 250 ms DEFAULT_INTENT_TTL).
        for _ in 0..10 {
            clock.advance(Duration::from_millis(40));
            ctx.move_rel(0, 200, &frame0)
                .expect("multi-step move_rel past 250ms must succeed via continuation");
        }
        assert_eq!(input.recorded().len(), 12);

        // 3. Stale geometry_epoch and StopSignal remain strictly enforced.
        let mut bad_epoch = frame0.clone();
        bad_epoch.geometry_epoch = 42;
        assert!(matches!(
            ctx.move_rel(10, 10, &bad_epoch),
            Err(RuntimeError::IntentRejected("geometry_epoch changed"))
        ));
        stop.trigger(StopReason::UserRequested);
        assert!(matches!(
            ctx.move_rel(10, 10, &frame0),
            Err(RuntimeError::Stopped(Some(StopReason::UserRequested)))
        ));
    }

    #[test]
    fn raii_hold_guards_release_on_ok_err_and_panic_without_move_abs() {
        use crate::platform::RecordedInput;
        let _hook_lock = crate::platform::emergency::lock_global_hook_tests();

        let clock = Arc::new(MockClock::new());
        let base = clock.now();
        let frame = make_frame(1, base, 1280, 720, 42);
        let frames = Arc::new(ReplayFrameSource::from_frames(vec![frame.clone()]));
        let input = Arc::new(MockInputController::new());
        input.arm(15).unwrap();
        let stop = Arc::new(StopSignal::new());
        let ctx = TaskContext::new(
            15,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::clone(&stop),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );

        // 1a. `with_key_held` normal Ok return (including hold > 250 ms TTL!).
        let val = ctx
            .with_key_held(LogicalKey::ToolWheel, &frame, || {
                assert!(input.held_inputs().keys.contains(&LogicalKey::ToolWheel));
                clock.advance(Duration::from_millis(400));
                Ok(42usize)
            })
            .expect("with_key_held Ok path must release cleanly past 250ms");
        assert_eq!(val, 42);
        assert!(!input.held_inputs().keys.contains(&LogicalKey::ToolWheel));

        // Reset clock base with a fresh frame for subsequent press checks.
        let frame2 = make_frame(2, clock.now(), 1280, 720, 42);

        // 1b. `with_key_held` Err return -> still releases ToolWheel.
        let err = ctx
            .with_key_held(LogicalKey::ToolWheel, &frame2, || -> Result<(), RuntimeError> {
                assert!(input.held_inputs().keys.contains(&LogicalKey::ToolWheel));
                Err(RuntimeError::Other("tool wheel not visible".into()))
            })
            .unwrap_err();
        assert!(matches!(err, RuntimeError::Other(ref m) if m.contains("tool wheel")));
        assert!(!input.held_inputs().keys.contains(&LogicalKey::ToolWheel));

        // 1c. `with_key_held` panic unwind -> RAII Drop releases ToolWheel.
        let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = ctx.with_key_held(LogicalKey::ToolWheel, &frame2, || -> Result<(), RuntimeError> {
                assert!(input.held_inputs().keys.contains(&LogicalKey::ToolWheel));
                panic!("simulated tool wheel panic");
            });
        }));
        assert!(panic_res.is_err());
        assert!(!input.held_inputs().keys.contains(&LogicalKey::ToolWheel));

        // 2a. `with_mouse_left_held` normal Ok return (past 250 ms) with ZERO `MoveAbs`.
        let before_len = input.recorded().len();
        let res_mouse = ctx
            .with_mouse_left_held(&frame2, || {
                assert!(input.held_inputs().left_mouse);
                clock.advance(Duration::from_millis(400));
                Ok("caught")
            })
            .expect("with_mouse_left_held Ok path must release cleanly past 250ms");
        assert_eq!(res_mouse, "caught");
        assert!(!input.held_inputs().left_mouse);
        let mouse_events = &input.recorded()[before_len..];
        assert!(
            mouse_events.iter().all(|ev| !matches!(
                ev,
                RecordedInput::Action(
                    InputAction::MoveAbs(_)
                        | InputAction::MouseLeftDown(_)
                        | InputAction::MouseRightDown(_)
                )
            )),
            "with_mouse_left_held must NEVER emit MoveAbs (events={mouse_events:?})"
        );

        let frame3 = make_frame(3, clock.now(), 1280, 720, 42);

        // 2b. `with_mouse_left_held` Err return -> still releases left mouse button.
        let mouse_err = ctx
            .with_mouse_left_held(&frame3, || -> Result<(), RuntimeError> {
                assert!(input.held_inputs().left_mouse);
                Err(RuntimeError::Other("line snapped".into()))
            })
            .unwrap_err();
        assert!(matches!(mouse_err, RuntimeError::Other(ref m) if m.contains("line snapped")));
        assert!(!input.held_inputs().left_mouse);

        // 2c. `with_mouse_left_held` panic unwind -> RAII Drop releases left mouse button.
        let mouse_panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = ctx.with_mouse_left_held(&frame3, || -> Result<(), RuntimeError> {
                assert!(input.held_inputs().left_mouse);
                panic!("simulated reel panic");
            });
        }));
        assert!(mouse_panic.is_err());
        assert!(!input.held_inputs().left_mouse);

        // 3. If normal release fails (e.g. StopSignal triggered mid-hold), RAII guard immediately
        //    triggers `emergency_release_all()`.
        let er_before = input.emergency_release_count();
        let _ = ctx.with_mouse_left_held(&frame3, || {
            assert!(input.held_inputs().left_mouse);
            stop.trigger(StopReason::FocusLost);
            Ok(())
        });
        assert!(input.emergency_release_count() > er_before);
        assert!(!input.held_inputs().left_mouse);
        assert!(!input.is_armed());
    }

    #[test]
    fn raii_hold_guards_nested_and_preheld_preserve_outer_ownership_r1() {
        let _hook_lock = crate::platform::emergency::lock_global_hook_tests();
        let clock = Arc::new(MockClock::new());
        let base = clock.now();
        let frame = make_frame(1, base, 1280, 720, 42);
        let frames = Arc::new(ReplayFrameSource::from_frames(vec![frame.clone()]));
        let input = Arc::new(MockInputController::new());
        input.arm(21).unwrap();
        let stop = Arc::new(StopSignal::new());
        let ctx = TaskContext::new(
            21,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::clone(&stop),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );

        // 1. Nested `with_key_held(ToolWheel)`: inner Ok, inner Err, inner panic (caught in outer)
        //    must NEVER prematurely release `ToolWheel`; outer exit releases it, preserving other keys.
        ctx.with_key_held(LogicalKey::ToolWheel, &frame, || {
            assert!(input.held_inputs().keys.contains(&LogicalKey::ToolWheel));

            // Inner Ok
            let inner_ok = ctx.with_key_held(LogicalKey::ToolWheel, &frame, || {
                assert!(input.held_inputs().keys.contains(&LogicalKey::ToolWheel));
                Ok(7usize)
            })?;
            assert_eq!(inner_ok, 7);
            assert!(
                input.held_inputs().keys.contains(&LogicalKey::ToolWheel),
                "inner Ok must not release outer ToolWheel"
            );

            // Inner Err
            let inner_err = ctx
                .with_key_held(LogicalKey::ToolWheel, &frame, || -> Result<(), RuntimeError> {
                    Err(RuntimeError::Other("inner failure".into()))
                })
                .unwrap_err();
            assert!(matches!(inner_err, RuntimeError::Other(_)));
            assert!(
                input.held_inputs().keys.contains(&LogicalKey::ToolWheel),
                "inner Err must not release outer ToolWheel"
            );

            // Inner panic caught inside outer
            let inner_panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = ctx.with_key_held(
                    LogicalKey::ToolWheel,
                    &frame,
                    || -> Result<(), RuntimeError> {
                        panic!("inner panic");
                    },
                );
            }));
            assert!(inner_panic.is_err());
            assert!(
                input.held_inputs().keys.contains(&LogicalKey::ToolWheel),
                "inner panic must not release outer ToolWheel"
            );

            // Also hold another key (`MoveForward`) before exiting outer; outer must preserve it!
            ctx.set_held_inputs(
                &HeldInputs::empty()
                    .with_key(LogicalKey::ToolWheel)
                    .with_key(LogicalKey::MoveForward),
                &frame,
            )?;
            Ok(())
        })
        .unwrap();
        assert!(!input.held_inputs().keys.contains(&LogicalKey::ToolWheel));
        assert!(
            input.held_inputs().keys.contains(&LogicalKey::MoveForward),
            "outer release must preserve other concurrently held keys"
        );
        ctx.set_held_inputs(&HeldInputs::empty(), &frame).unwrap();

        // 2. Uncaught panic propagating from nested `with_key_held` through outer releases `ToolWheel`.
        let outer_panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = ctx.with_key_held(LogicalKey::ToolWheel, &frame, || -> Result<(), RuntimeError> {
                ctx.with_key_held(LogicalKey::ToolWheel, &frame, || -> Result<(), RuntimeError> {
                    panic!("nested panic unwinding through outer");
                })
            });
        }));
        assert!(outer_panic.is_err());
        assert!(
            !input.held_inputs().keys.contains(&LogicalKey::ToolWheel),
            "outer guard must still release ToolWheel when nested panic unwinds through outer"
        );

        // 3. Pre-held key stays held across `with_key_held` Ok, Err, and panic.
        ctx.set_held_inputs(&HeldInputs::empty().with_key(LogicalKey::ToolWheel), &frame)
            .unwrap();
        ctx.with_key_held(LogicalKey::ToolWheel, &frame, || Ok(()))
            .unwrap();
        assert!(input.held_inputs().keys.contains(&LogicalKey::ToolWheel));
        let _ = ctx.with_key_held(LogicalKey::ToolWheel, &frame, || -> Result<(), RuntimeError> {
            Err(RuntimeError::Other("preheld err".into()))
        });
        assert!(input.held_inputs().keys.contains(&LogicalKey::ToolWheel));
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = ctx.with_key_held(LogicalKey::ToolWheel, &frame, || -> Result<(), RuntimeError> {
                panic!("preheld panic");
            });
        }));
        assert!(input.held_inputs().keys.contains(&LogicalKey::ToolWheel));
        ctx.set_held_inputs(&HeldInputs::empty(), &frame).unwrap();

        // 4. Nested & pre-held `with_mouse_left_held` preserve outer/pre-held ownership across Ok/Err/panic.
        ctx.with_mouse_left_held(&frame, || {
            assert!(input.held_inputs().left_mouse);
            ctx.with_mouse_left_held(&frame, || Ok(()))?;
            assert!(input.held_inputs().left_mouse);
            let _ = ctx.with_mouse_left_held(&frame, || -> Result<(), RuntimeError> {
                Err(RuntimeError::Other("inner mouse err".into()))
            });
            assert!(input.held_inputs().left_mouse);
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = ctx.with_mouse_left_held(&frame, || -> Result<(), RuntimeError> {
                    panic!("inner mouse panic");
                });
            }));
            assert!(input.held_inputs().left_mouse);
            Ok(())
        })
        .unwrap();
        assert!(!input.held_inputs().left_mouse);

        ctx.set_held_inputs(&HeldInputs::empty().with_left_mouse(true), &frame)
            .unwrap();
        ctx.with_mouse_left_held(&frame, || Ok(())).unwrap();
        assert!(input.held_inputs().left_mouse);
        let _ = ctx.with_mouse_left_held(&frame, || -> Result<(), RuntimeError> {
            Err(RuntimeError::Other("preheld mouse err".into()))
        });
        assert!(input.held_inputs().left_mouse);
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = ctx.with_mouse_left_held(&frame, || -> Result<(), RuntimeError> {
                panic!("preheld mouse panic");
            });
        }));
        assert!(input.held_inputs().left_mouse);
        ctx.set_held_inputs(&HeldInputs::empty(), &frame).unwrap();
    }

    #[test]
    fn release_only_ttl_exempt_path_never_represses_under_reentrant_hook_or_concurrency_r2() {
        use crate::platform::RecordedInput;

        let clock = Arc::new(MockClock::new());
        let base = clock.now();
        let frame = make_frame(1, base, 1280, 720, 42);
        let frames = Arc::new(ReplayFrameSource::from_frames(vec![frame.clone()]));
        let input = Arc::new(MockInputController::new());
        input.arm(22).unwrap();
        let stop = Arc::new(StopSignal::new());
        let ctx = Arc::new(TaskContext::new(
            22,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::clone(&stop),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        ));

        // Scenario A (Astra exact reentrant PreEmitHook scenario):
        // 1. Hold W + D on fresh frame.
        let wd = HeldInputs::empty()
            .with_key(LogicalKey::MoveForward)
            .with_key(LogicalKey::MoveRight);
        ctx.set_held_inputs(&wd, &frame).unwrap();

        // 2. Expire frame past DEFAULT_INTENT_TTL (600 ms).
        clock.advance(Duration::from_millis(600));

        // 3. Hook releases W directly on shared InputController while blocking F.
        let hook_input = Arc::clone(&input);
        ctx.register_pre_emit_hook(Arc::new(move |_f, _a| {
            let d_only = HeldInputs::empty().with_key(LogicalKey::MoveRight);
            hook_input
                .release_held_inputs_not_in(22, 1, &d_only)
                .expect("reentrant release of W succeeds");
            EmitGuardDecision::Abort(EmitBlockReason::HighQualityModal {
                detail: "blocked F after releasing W".into(),
            })
        }));

        let before_idx = input.recorded().len();
        let wf = HeldInputs::empty()
            .with_key(LogicalKey::MoveForward)
            .with_key(LogicalKey::Interact);
        let err = ctx.set_held_inputs(&wf, &frame).unwrap_err();
        assert!(matches!(
            err,
            RuntimeError::EmitBlocked(EmitBlockReason::HighQualityModal { .. })
        ));
        assert_eq!(
            input.held_inputs(),
            HeldInputs::empty(),
            "D must be released and W MUST NOT be re-pressed"
        );
        let after_events = &input.recorded()[before_idx..];
        assert_eq!(
            after_events,
            &[
                RecordedInput::SetHeldDiff {
                    keys_up: vec![LogicalKey::MoveForward],
                    keys_down: vec![],
                    left_change: None,
                    right_change: None,
                },
                RecordedInput::SetHeldDiff {
                    keys_up: vec![LogicalKey::MoveRight],
                    keys_down: vec![],
                    left_change: None,
                    right_change: None,
                },
            ],
            "reentrant hook + downgraded release must emit ZERO Down events"
        );

        // Scenario B1 (deterministic HAL atomic intersection test):
        // Simulate a stale caller intending to keep `{W, left_mouse}` after another caller already
        // released them leaving `{D}`; `release_held_inputs_not_in` computes `{D} ∩ {W, left_mouse} = {}`
        // under `io_lock`, releasing `D` with ZERO Down events.
        let keep_d = HeldInputs::empty().with_key(LogicalKey::MoveRight);
        let keep_wl = HeldInputs::empty()
            .with_key(LogicalKey::MoveForward)
            .with_left_mouse(true);
        input.set_held_inputs(22, 1, &keep_d).unwrap();
        let det_start = input.recorded().len();
        input.release_held_inputs_not_in(22, 1, &keep_wl).unwrap();
        assert_eq!(input.held_inputs(), HeldInputs::empty());
        assert_eq!(
            &input.recorded()[det_start..],
            &[RecordedInput::SetHeldDiff {
                keys_up: vec![LogicalKey::MoveRight],
                keys_down: vec![],
                left_change: None,
                right_change: None,
            }]
        );

        // Scenario B2 (concurrent pure-release race on expired frame):
        // Use a fresh TaskContext without Scenario A's blocking hook, hold W + D + left_mouse on a
        // fresh frame, expire it, then race two threads releasing disjoint subsets across 32 rounds.
        // Regardless of thread interleaving (before or after snapshot), ZERO Down events are ever
        // synthesized: if Thread 2 releases W+left_mouse before Thread 1's snapshot, Thread 1 sees
        // them as new presses and rejects with `IntentRejected("intent expired")`; if after snapshot,
        // Thread 1 takes `release_held_inputs_not_in` and releases D without re-pressing W/left_mouse.
        let ctx_b = Arc::new(TaskContext::new(
            22,
            Arc::new(ReplayFrameSource::from_frames(vec![frame.clone()])),
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::clone(&stop),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        ));
        for round in 0..32u64 {
            let fresh = make_frame(10 + round, clock.now(), 1280, 720, 42);
            let all_three = HeldInputs::empty()
                .with_key(LogicalKey::MoveForward)
                .with_key(LogicalKey::MoveRight)
                .with_left_mouse(true);
            ctx_b.set_held_inputs(&all_three, &fresh).unwrap();
            clock.advance(Duration::from_millis(600));

            let log_start = input.recorded().len();
            let barrier = Arc::new(Barrier::new(2));

            let b1 = Arc::clone(&barrier);
            let ctx1 = Arc::clone(&ctx_b);
            let f1 = fresh.clone();
            let keep_wl_t1 = keep_wl.clone();
            let t1 = thread::spawn(move || {
                b1.wait();
                ctx1.set_held_inputs(&keep_wl_t1, &f1)
            });

            let b2 = Arc::clone(&barrier);
            let inp2 = Arc::clone(&input);
            let keep_d_t2 = keep_d.clone();
            let t2 = thread::spawn(move || {
                b2.wait();
                inp2.release_held_inputs_not_in(22, 1, &keep_d_t2)
                    .expect("concurrent pure release 2 must succeed");
            });

            let res1 = t1.join().unwrap();
            t2.join().unwrap();

            match res1 {
                Ok(()) => assert_eq!(
                    input.held_inputs(),
                    HeldInputs::empty(),
                    "atomic intersection of both concurrent releases must leave nothing held (round={round})"
                ),
                Err(RuntimeError::IntentRejected("intent expired")) => {
                    // Thread 2 released W+left_mouse before Thread 1 took its snapshot, so Thread 1
                    // saw W+left_mouse as new presses and properly rejected them on the expired frame.
                    assert_eq!(input.held_inputs(), keep_d);
                    input
                        .release_held_inputs_not_in(22, 1, &HeldInputs::empty())
                        .unwrap();
                }
                other => panic!("unexpected concurrent release outcome in round {round}: {other:?}"),
            }
            for ev in &input.recorded()[log_start..] {
                if let RecordedInput::SetHeldDiff {
                    keys_down,
                    left_change,
                    right_change,
                    ..
                } = ev
                {
                    assert!(
                        keys_down.is_empty(),
                        "release-only path synthesized KeyDown {keys_down:?} in round {round}"
                    );
                    assert_ne!(
                        *left_change,
                        Some(true),
                        "release-only path synthesized MouseLeftDown in round {round}"
                    );
                    assert_ne!(
                        *right_change,
                        Some(true),
                        "release-only path synthesized MouseRightDown in round {round}"
                    );
                }
            }
        }
    }

    #[test]
    fn raii_hold_guards_concurrent_dual_thread_refcount_and_interleaved_exit_r4() {
        use crate::platform::RecordedInput;

        let clock = Arc::new(MockClock::new());
        let base = clock.now();
        let frame = make_frame(1, base, 1280, 720, 42);
        let frames = Arc::new(ReplayFrameSource::from_frames(vec![frame.clone()]));
        let input = Arc::new(MockInputController::new());
        input.arm(24).unwrap();
        let stop = Arc::new(StopSignal::new());
        let ctx = Arc::new(TaskContext::new(
            24,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::clone(&stop),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        ));

        let count_key_press_release = |events: &[RecordedInput], key: LogicalKey| -> (usize, usize) {
            let mut downs = 0usize;
            let mut ups = 0usize;
            for ev in events {
                if let RecordedInput::SetHeldDiff {
                    keys_up, keys_down, ..
                } = ev
                {
                    downs += keys_down.iter().filter(|&&k| k == key).count();
                    ups += keys_up.iter().filter(|&&k| k == key).count();
                }
            }
            (downs, ups)
        };

        let count_left_press_release = |events: &[RecordedInput]| -> (usize, usize) {
            let mut downs = 0usize;
            let mut ups = 0usize;
            for ev in events {
                if let RecordedInput::SetHeldDiff { left_change, .. } = ev {
                    match left_change {
                        Some(true) => downs += 1,
                        Some(false) => ups += 1,
                        None => {}
                    }
                }
            }
            (downs, ups)
        };

        // --- Part 1: Simultaneous barrier-synchronized entry (both `with_key_held` & `with_mouse_left_held`) ---
        for round in 0..8 {
            // 1a. `with_key_held(ToolWheel)`
            let log_start = input.recorded().len();
            let enter_barrier = Arc::new(Barrier::new(2));
            let in_body_barrier = Arc::new(Barrier::new(2));
            let (a_exited_tx, a_exited_rx) = std::sync::mpsc::channel::<()>();

            let ctx_a = Arc::clone(&ctx);
            let f_a = frame.clone();
            let eb_a = Arc::clone(&enter_barrier);
            let ib_a = Arc::clone(&in_body_barrier);
            let ta = thread::spawn(move || {
                eb_a.wait();
                ctx_a
                    .with_key_held(LogicalKey::ToolWheel, &f_a, || {
                        ib_a.wait();
                        Ok(())
                    })
                    .unwrap();
                let _ = a_exited_tx.send(());
            });

            let ctx_b = Arc::clone(&ctx);
            let inp_b = Arc::clone(&input);
            let f_b = frame.clone();
            let eb_b = Arc::clone(&enter_barrier);
            let ib_b = Arc::clone(&in_body_barrier);
            let tb = thread::spawn(move || {
                eb_b.wait();
                ctx_b
                    .with_key_held(LogicalKey::ToolWheel, &f_b, || {
                        ib_b.wait();
                        recv_bounded(&a_exited_rx, "thread A exited simultaneous key scope");
                        assert!(
                            inp_b.held_inputs().keys.contains(&LogicalKey::ToolWheel),
                            "ToolWheel must stay held until last active scope exits (round={round})"
                        );
                        Ok(())
                    })
                    .unwrap();
            });

            ta.join().unwrap();
            tb.join().unwrap();

            assert!(!input.held_inputs().keys.contains(&LogicalKey::ToolWheel));
            assert_eq!(
                count_key_press_release(&input.recorded()[log_start..], LogicalKey::ToolWheel),
                (1, 1),
                "simultaneous dual-thread with_key_held must press once and release once (round={round})"
            );

            // 1b. `with_mouse_left_held`
            let log_start_m = input.recorded().len();
            let enter_m = Arc::new(Barrier::new(2));
            let in_body_m = Arc::new(Barrier::new(2));
            let (ma_exited_tx, ma_exited_rx) = std::sync::mpsc::channel::<()>();

            let ctx_ma = Arc::clone(&ctx);
            let f_ma = frame.clone();
            let eb_ma = Arc::clone(&enter_m);
            let ib_ma = Arc::clone(&in_body_m);
            let tma = thread::spawn(move || {
                eb_ma.wait();
                ctx_ma
                    .with_mouse_left_held(&f_ma, || {
                        ib_ma.wait();
                        Ok(())
                    })
                    .unwrap();
                let _ = ma_exited_tx.send(());
            });

            let ctx_mb = Arc::clone(&ctx);
            let inp_mb = Arc::clone(&input);
            let f_mb = frame.clone();
            let eb_mb = Arc::clone(&enter_m);
            let ib_mb = Arc::clone(&in_body_m);
            let tmb = thread::spawn(move || {
                eb_mb.wait();
                ctx_mb
                    .with_mouse_left_held(&f_mb, || {
                        ib_mb.wait();
                        recv_bounded(&ma_exited_rx, "thread A exited simultaneous mouse scope");
                        assert!(
                            inp_mb.held_inputs().left_mouse,
                            "left_mouse must stay held until last active scope exits (round={round})"
                        );
                        Ok(())
                    })
                    .unwrap();
            });

            tma.join().unwrap();
            tmb.join().unwrap();

            assert!(!input.held_inputs().left_mouse);
            assert_eq!(
                count_left_press_release(&input.recorded()[log_start_m..]),
                (1, 1),
                "simultaneous dual-thread with_mouse_left_held must press once and release once (round={round})"
            );
        }

        // --- Part 2: Interleaved overlap — first entrant (A) exits BEFORE second entrant (B) ---
        // 2a. `with_key_held(ToolWheel)`
        {
            let log_start = input.recorded().len();
            let (a_entered_tx, a_entered_rx) = std::sync::mpsc::channel::<()>();
            let (b_entered_tx, b_entered_rx) = std::sync::mpsc::channel::<()>();
            let (a_exited_tx, a_exited_rx) = std::sync::mpsc::channel::<()>();

            let ctx_a = Arc::clone(&ctx);
            let inp_a = Arc::clone(&input);
            let f_a = frame.clone();
            let ta = thread::spawn(move || {
                ctx_a
                    .with_key_held(LogicalKey::ToolWheel, &f_a, || {
                        assert!(inp_a.held_inputs().keys.contains(&LogicalKey::ToolWheel));
                        let _ = a_entered_tx.send(());
                        recv_bounded(&b_entered_rx, "B entered key scope");
                        Ok(())
                    })
                    .unwrap();
                // A (the initial presser!) has now exited; B is still inside body -> MUST stay held!
                assert!(
                    inp_a.held_inputs().keys.contains(&LogicalKey::ToolWheel),
                    "first entrant exiting early must not release ToolWheel while B is still active"
                );
                let _ = a_exited_tx.send(());
            });

            let ctx_b = Arc::clone(&ctx);
            let inp_b = Arc::clone(&input);
            let f_b = frame.clone();
            let tb = thread::spawn(move || {
                recv_bounded(&a_entered_rx, "A entered key scope");
                ctx_b
                    .with_key_held(LogicalKey::ToolWheel, &f_b, || {
                        let _ = b_entered_tx.send(());
                        recv_bounded(&a_exited_rx, "A exited key scope");
                        assert!(
                            inp_b.held_inputs().keys.contains(&LogicalKey::ToolWheel),
                            "ToolWheel must remain held throughout B's body after A exited"
                        );
                        Ok(())
                    })
                    .unwrap();
            });

            ta.join().unwrap();
            tb.join().unwrap();

            assert!(!input.held_inputs().keys.contains(&LogicalKey::ToolWheel));
            assert_eq!(
                count_key_press_release(&input.recorded()[log_start..], LogicalKey::ToolWheel),
                (1, 1)
            );
        }

        // 2b. `with_mouse_left_held`
        {
            let log_start = input.recorded().len();
            let (a_entered_tx, a_entered_rx) = std::sync::mpsc::channel::<()>();
            let (b_entered_tx, b_entered_rx) = std::sync::mpsc::channel::<()>();
            let (a_exited_tx, a_exited_rx) = std::sync::mpsc::channel::<()>();

            let ctx_a = Arc::clone(&ctx);
            let inp_a = Arc::clone(&input);
            let f_a = frame.clone();
            let ta = thread::spawn(move || {
                ctx_a
                    .with_mouse_left_held(&f_a, || {
                        assert!(inp_a.held_inputs().left_mouse);
                        let _ = a_entered_tx.send(());
                        recv_bounded(&b_entered_rx, "B entered mouse scope");
                        Ok(())
                    })
                    .unwrap();
                assert!(
                    inp_a.held_inputs().left_mouse,
                    "first entrant exiting early must not release left_mouse while B is still active"
                );
                let _ = a_exited_tx.send(());
            });

            let ctx_b = Arc::clone(&ctx);
            let inp_b = Arc::clone(&input);
            let f_b = frame.clone();
            let tb = thread::spawn(move || {
                recv_bounded(&a_entered_rx, "A entered mouse scope");
                ctx_b
                    .with_mouse_left_held(&f_b, || {
                        let _ = b_entered_tx.send(());
                        recv_bounded(&a_exited_rx, "A exited mouse scope");
                        assert!(
                            inp_b.held_inputs().left_mouse,
                            "left_mouse must remain held throughout B's body after A exited"
                        );
                        Ok(())
                    })
                    .unwrap();
            });

            ta.join().unwrap();
            tb.join().unwrap();

            assert!(!input.held_inputs().left_mouse);
            assert_eq!(
                count_left_press_release(&input.recorded()[log_start..]),
                (1, 1)
            );
        }
    }

    #[test]
    fn raii_hold_guards_reentrant_pre_emit_hook_never_deadlocks_r5() {
        let clock = Arc::new(MockClock::new());
        let base = clock.now();
        let frame = make_frame(1, base, 1280, 720, 42);
        let frames = Arc::new(ReplayFrameSource::from_frames(vec![frame.clone()]));
        let input = Arc::new(MockInputController::new());
        input.arm(25).unwrap();
        let stop = Arc::new(StopSignal::new());
        let ctx = Arc::new(TaskContext::new(
            25,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::clone(&stop),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        ));

        // Case 1: Reentrant PreEmitHook on Allow path calls `with_key_held(MoveForward)` and
        // `with_mouse_left_held` via `Weak<TaskContext>` while `with_key_held(ToolWheel)` is
        // acquiring — must NEVER deadlock and must leave all inputs cleanly released.
        let block_tool_wheel = Arc::new(AtomicBool::new(false));
        let reentrant_runs = Arc::new(AtomicUsize::new(0));
        let weak_ctx = Arc::downgrade(&ctx);
        let hook_input = Arc::clone(&input);
        let hook_block = Arc::clone(&block_tool_wheel);
        let hook_runs = Arc::clone(&reentrant_runs);
        let hook_frame = frame.clone();

        ctx.register_pre_emit_hook(Arc::new(move |_f, action| {
            if matches!(action, InputAction::KeyDown(LogicalKey::ToolWheel)) {
                let c = weak_ctx.upgrade().expect("TaskContext still alive");
                c.with_key_held(LogicalKey::MoveForward, &hook_frame, || {
                    assert!(hook_input.held_inputs().keys.contains(&LogicalKey::MoveForward));
                    Ok(())
                })
                .expect("reentrant with_key_held(MoveForward) must not deadlock");
                assert!(!hook_input.held_inputs().keys.contains(&LogicalKey::MoveForward));

                c.with_mouse_left_held(&hook_frame, || {
                    assert!(hook_input.held_inputs().left_mouse);
                    Ok(())
                })
                .expect("reentrant with_mouse_left_held must not deadlock");
                assert!(!hook_input.held_inputs().left_mouse);

                hook_runs.fetch_add(1, Ordering::SeqCst);
                if hook_block.load(Ordering::SeqCst) {
                    return EmitGuardDecision::Abort(EmitBlockReason::HighQualityModal {
                        detail: "blocked ToolWheel after reentrant holds".into(),
                    });
                }
            }
            EmitGuardDecision::Allow
        }));

        ctx.with_key_held(LogicalKey::ToolWheel, &frame, || {
            assert!(input.held_inputs().keys.contains(&LogicalKey::ToolWheel));
            assert!(!input.held_inputs().keys.contains(&LogicalKey::MoveForward));
            assert!(!input.held_inputs().left_mouse);
            Ok(())
        })
        .expect("outer with_key_held(ToolWheel) succeeds without deadlock");
        assert_eq!(reentrant_runs.load(Ordering::SeqCst), 1);
        assert_eq!(input.held_inputs(), HeldInputs::empty());

        // Case 2: Reentrant PreEmitHook on Abort path runs reentrant hold then blocks ToolWheel.
        block_tool_wheel.store(true, Ordering::SeqCst);
        let blocked = ctx.with_key_held(LogicalKey::ToolWheel, &frame, || Ok(()));
        assert!(matches!(
            blocked,
            Err(RuntimeError::EmitBlocked(EmitBlockReason::HighQualityModal { .. }))
        ));
        assert_eq!(reentrant_runs.load(Ordering::SeqCst), 2);
        assert_eq!(input.held_inputs(), HeldInputs::empty());
    }

    #[test]
    fn raii_hold_guards_repress_after_manual_early_release_with_hooks_and_ttl_r6() {
        let clock = Arc::new(MockClock::new());
        let base = clock.now();
        let frame = make_frame(1, base, 1280, 720, 42);
        let frames = Arc::new(ReplayFrameSource::from_frames(vec![frame.clone()]));
        let input = Arc::new(MockInputController::new());
        input.arm(26).unwrap();
        let stop = Arc::new(StopSignal::new());
        let ctx = TaskContext::new(
            26,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::clone(&stop),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );

        let block_next_press = Arc::new(AtomicBool::new(false));
        let hook_block = Arc::clone(&block_next_press);
        ctx.register_pre_emit_hook(Arc::new(move |_f, _a| {
            if hook_block.load(Ordering::SeqCst) {
                EmitGuardDecision::Abort(EmitBlockReason::HighQualityModal {
                    detail: "repress blocked by hook".into(),
                })
            } else {
                EmitGuardDecision::Allow
            }
        }));

        // 1. Keyboard (`ToolWheel`): manual early release inside outer body -> inner re-presses,
        //    and re-press still enforces both PreEmitHook and DEFAULT_INTENT_TTL.
        ctx.with_key_held(LogicalKey::ToolWheel, &frame, || {
            assert!(input.held_inputs().keys.contains(&LogicalKey::ToolWheel));
            ctx.set_held_inputs(&HeldInputs::empty(), &frame)?;
            assert!(!input.held_inputs().keys.contains(&LogicalKey::ToolWheel));

            // 1a. Blocked by PreEmitHook when re-pressing after manual release.
            block_next_press.store(true, Ordering::SeqCst);
            let hook_err = ctx
                .with_key_held(LogicalKey::ToolWheel, &frame, || Ok(()))
                .unwrap_err();
            assert!(matches!(
                hook_err,
                RuntimeError::EmitBlocked(EmitBlockReason::HighQualityModal { .. })
            ));
            assert!(!input.held_inputs().keys.contains(&LogicalKey::ToolWheel));
            block_next_press.store(false, Ordering::SeqCst);

            // 1b. Blocked by TTL when re-pressing on an expired frame after manual release.
            let stale_frame = make_frame(2, clock.now(), 1280, 720, 42);
            clock.advance(Duration::from_millis(600));
            let ttl_err = ctx
                .with_key_held(LogicalKey::ToolWheel, &stale_frame, || Ok(()))
                .unwrap_err();
            assert!(matches!(
                ttl_err,
                RuntimeError::IntentRejected("intent expired")
            ));
            assert!(!input.held_inputs().keys.contains(&LogicalKey::ToolWheel));

            // 1c. Fresh frame re-presses ToolWheel inside inner scope and keeps it held until outer exits.
            let fresh_repress = make_frame(3, clock.now(), 1280, 720, 42);
            ctx.with_key_held(LogicalKey::ToolWheel, &fresh_repress, || {
                assert!(
                    input.held_inputs().keys.contains(&LogicalKey::ToolWheel),
                    "inner with_key_held must re-press ToolWheel after outer manually released it"
                );
                Ok(())
            })?;
            assert!(
                input.held_inputs().keys.contains(&LogicalKey::ToolWheel),
                "re-pressed ToolWheel must stay held until outer scope exits"
            );
            Ok(())
        })
        .unwrap();
        assert_eq!(input.held_inputs(), HeldInputs::empty());

        // 2. Left mouse (`MouseLeft`): manual early release inside outer body -> inner re-presses,
        //    enforcing PreEmitHook and TTL, and releases cleanly on final exit.
        let frame_m = make_frame(4, clock.now(), 1280, 720, 42);
        ctx.with_mouse_left_held(&frame_m, || {
            assert!(input.held_inputs().left_mouse);
            ctx.set_held_inputs(&HeldInputs::empty(), &frame_m)?;
            assert!(!input.held_inputs().left_mouse);

            // 2a. Blocked by PreEmitHook on re-press.
            block_next_press.store(true, Ordering::SeqCst);
            let hook_err = ctx
                .with_mouse_left_held(&frame_m, || Ok(()))
                .unwrap_err();
            assert!(matches!(
                hook_err,
                RuntimeError::EmitBlocked(EmitBlockReason::HighQualityModal { .. })
            ));
            assert!(!input.held_inputs().left_mouse);
            block_next_press.store(false, Ordering::SeqCst);

            // 2b. Blocked by TTL on re-press.
            let stale_m = make_frame(5, clock.now(), 1280, 720, 42);
            clock.advance(Duration::from_millis(600));
            let ttl_err = ctx
                .with_mouse_left_held(&stale_m, || Ok(()))
                .unwrap_err();
            assert!(matches!(
                ttl_err,
                RuntimeError::IntentRejected("intent expired")
            ));
            assert!(!input.held_inputs().left_mouse);

            // 2c. Fresh frame re-presses left_mouse inside inner scope.
            let fresh_m = make_frame(6, clock.now(), 1280, 720, 42);
            ctx.with_mouse_left_held(&fresh_m, || {
                assert!(
                    input.held_inputs().left_mouse,
                    "inner with_mouse_left_held must re-press left_mouse after outer manually released it"
                );
                Ok(())
            })?;
            assert!(
                input.held_inputs().left_mouse,
                "re-pressed left_mouse must stay held until outer scope exits"
            );
            Ok(())
        })
        .unwrap();
        assert_eq!(input.held_inputs(), HeldInputs::empty());
    }

    /// PR-9 (Astra R2-3): If the worker thread publishes `mark_done()` and then blocks inside a
    /// `thread_local!` destructor, bounded waits (`wait_until_stopped(timeout)` and
    /// `stop_with_timeout(timeout)`) MUST stay strictly bounded (never entering an unbounded
    /// `join()`), mark `detached_on_timeout` so `Engine::drop()` returns immediately, and keep
    /// physical inputs disarmed.
    #[test]
    fn pr9_r2_3_bounded_waits_cover_worker_tls_destructor_exit_without_hanging() {
        use std::cell::RefCell;

        struct BlockingTlsGuard {
            entered_drop_tx: std::sync::mpsc::Sender<()>,
            unblock_rx: std::sync::mpsc::Receiver<()>,
        }
        impl Drop for BlockingTlsGuard {
            fn drop(&mut self) {
                let _ = self.entered_drop_tx.send(());
                let _ = self.unblock_rx.recv();
            }
        }

        thread_local! {
            static BLOCKING_TLS: RefCell<Option<BlockingTlsGuard>> = const { RefCell::new(None) };
        }

        let (entered_drop_tx, entered_drop_rx) = std::sync::mpsc::channel::<()>();
        let (unblock_tx, unblock_rx) = std::sync::mpsc::channel::<()>();
        let _unblock_guard = UnblockOnDrop::new(unblock_tx);

        let rx_slot = Arc::new(Mutex::new(Some(unblock_rx)));
        let tx_slot = Arc::new(Mutex::new(Some(entered_drop_tx)));
        let input = Arc::new(MockInputController::new());
        let backend = Arc::new(TestBackend {
            clock: Arc::new(MockClock::new()),
            frames: Arc::new(ReplayFrameSource::from_frames(Vec::new())),
            input: Arc::clone(&input),
            residual_releases: Arc::new(AtomicUsize::new(0)),
            guards_shutdown_count: Arc::new(AtomicUsize::new(0)),
        });

        let engine = Engine::with_backend(
            AppConfig::default(),
            AssetPaths::default(),
            backend,
            LogRing::new(DEFAULT_LOG_RING_CAPACITY),
            Arc::new(move |_, _, _| {
                let tx = tx_slot.lock().unwrap().take().unwrap();
                let rx = rx_slot.lock().unwrap().take().unwrap();
                BLOCKING_TLS.with(|cell| {
                    *cell.borrow_mut() = Some(BlockingTlsGuard {
                        entered_drop_tx: tx,
                        unblock_rx: rx,
                    });
                });
                // Runner returns normally -> worker calls `mark_done()` -> enters blocked TLS drop!
                Ok(())
            }),
        );

        engine.start(dummy_cooking_task()).expect("start engine");
        // Confirm worker already ran `mark_done()` and is now stuck inside TLS `Drop`.
        recv_bounded(&entered_drop_rx, "worker entering blocked TLS Drop after mark_done");

        // 1. `wait_until_stopped(timeout)` must NOT hang in `join()` even though `done_reason` is set.
        let t_wait = Instant::now();
        let wait_res = engine.wait_until_stopped(Duration::from_millis(80));
        let wait_elapsed = t_wait.elapsed();
        assert!(
            wait_res.is_none(),
            "wait_until_stopped must return None when worker thread is still stuck in TLS Drop"
        );
        assert!(
            wait_elapsed < Duration::from_secs(1),
            "wait_until_stopped must stay bounded on blocked TLS Drop, took {wait_elapsed:?}"
        );

        // 2. `stop_with_timeout(timeout)` must return None, set `detached_on_timeout`, disarm
        //    inputs, and allow `Engine::drop()` to complete immediately without deadlocking.
        let t_stop = Instant::now();
        let stop_res = engine.stop_with_timeout(Duration::from_millis(80));
        drop(engine);
        let stop_elapsed = t_stop.elapsed();
        assert!(
            stop_res.is_none(),
            "stop_with_timeout must return None when worker thread is still stuck in TLS Drop"
        );
        assert!(
            stop_elapsed < Duration::from_secs(1),
            "stop_with_timeout + Engine::drop must stay bounded on blocked TLS Drop, took {stop_elapsed:?}"
        );
        assert!(
            !input.is_armed(),
            "inputs must be disarmed even when worker is stuck in TLS Drop"
        );
    }

    #[test]
    fn engine_new_with_log_ring_shares_process_run_lock_and_continuous_log_seq() {
        let _global_guard = crate::platform::emergency::lock_global_hook_tests();

        let shared_ring = LogRing::new(32);
        let prod_a = Engine::new_with_log_ring(
            AppConfig::default(),
            AssetPaths::default(),
            Arc::clone(&shared_ring),
        );
        let prod_b = Engine::new_with_log_ring(
            AppConfig::default(),
            AssetPaths::default(),
            Arc::clone(&shared_ring),
        );
        assert!(
            Arc::ptr_eq(prod_a.run_lock_ref(), prod_b.run_lock_ref()),
            "Engine::new_with_log_ring instances must share process_run_lock()"
        );
        assert!(
            Arc::ptr_eq(&prod_a.log_ring(), &shared_ring)
                && Arc::ptr_eq(&prod_b.log_ring(), &shared_ring),
            "Engine::new_with_log_ring must retain the caller-supplied Arc<LogRing>"
        );

        // Hold process_run_lock() via a running generation-A engine and verify generation-B
        // constructed via Engine::new_with_log_ring rejects start() with TaskAlreadyRunning.
        let (entered_tx, entered_rx) = std::sync::mpsc::channel::<()>();
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let _unblock = UnblockOnDrop::new(release_tx);
        let rx_slot = Arc::new(Mutex::new(Some(release_rx)));
        let tx_slot = Arc::new(Mutex::new(Some(entered_tx)));
        let ring_a = Arc::clone(&shared_ring);
        let backend_a = Arc::new(TestBackend {
            clock: Arc::new(MockClock::new()),
            frames: Arc::new(ReplayFrameSource::from_frames(Vec::new())),
            input: Arc::new(MockInputController::new()),
            residual_releases: Arc::new(AtomicUsize::new(0)),
            guards_shutdown_count: Arc::new(AtomicUsize::new(0)),
        });

        let gen_a = Engine::with_backend_and_run_lock(
            AppConfig::default(),
            AssetPaths::default(),
            backend_a,
            Arc::clone(&shared_ring),
            Arc::new(move |_, _, _| {
                ring_a.push("INFO", "gen_a_running");
                let tx = tx_slot.lock().unwrap().take().unwrap();
                let rx = rx_slot.lock().unwrap().take().unwrap();
                let _ = tx.send(());
                let _ = rx.recv();
                Ok(())
            }),
            crate::runtime::engine::process_run_lock(),
        );

        let run_a = gen_a.start(dummy_cooking_task()).expect("gen_a starts");
        recv_bounded(&entered_rx, "gen_a worker running");

        let err = prod_b.start(dummy_cooking_task()).unwrap_err();
        assert_eq!(
            err,
            EngineError::TaskAlreadyRunning,
            "generation B built via Engine::new_with_log_ring must observe generation A's active process_run_lock"
        );

        drop(_unblock);
        let stopped_a = gen_a
            .wait_until_stopped(Duration::from_secs(2))
            .expect("gen_a stops cleanly");
        assert!(matches!(
            stopped_a.phase,
            EnginePhase::Stopped {
                run_id,
                reason: StopReason::Completed
            } if run_id == run_a
        ));
        drop(gen_a);

        // Generation B shares the exact same Arc<LogRing> and continues seq without resetting.
        let seq_after_a = prod_b.log_ring().latest_seq();
        assert!(seq_after_a >= 1);
        prod_b.log_ring().push("INFO", "gen_b_followup");
        let seq_after_b = prod_b.log_ring().latest_seq();
        assert_eq!(seq_after_b, seq_after_a + 1);
        let delta = prod_b.log_ring().since(seq_after_a, 10);
        assert_eq!(delta.len(), 1);
        assert_eq!(delta[0].seq, seq_after_b);
        assert_eq!(delta[0].message, "gen_b_followup");
    }

    #[test]
    fn log_ring_since_and_latest_seq_handle_boundaries() {
        let ring = LogRing::new(4);
        assert_eq!(ring.latest_seq(), 0);
        assert!(ring.since(0, 10).is_empty());
        assert_eq!(ring.since_with_latest(0, 10), (Vec::new(), 0));

        for i in 1..=6 {
            ring.push("INFO", format!("msg-{i}"));
        }
        // Capacity 4 retains seq 3, 4, 5, 6.
        assert_eq!(ring.latest_seq(), 6);

        // after_seq = 0 returns all retained entries in ascending seq order when limit >= len.
        let all = ring.since(0, 10);
        let seqs: Vec<u64> = all.iter().map(|e| e.seq).collect();
        assert_eq!(seqs, vec![3, 4, 5, 6]);

        // limit truncation takes the latest `limit` matching entries in ascending seq order.
        let tail2 = ring.since(0, 2);
        let tail2_seqs: Vec<u64> = tail2.iter().map(|e| e.seq).collect();
        assert_eq!(tail2_seqs, vec![5, 6]);

        // Incremental cursor returns strictly greater seq entries.
        let inc = ring.since(4, 10);
        let inc_seqs: Vec<u64> = inc.iter().map(|e| e.seq).collect();
        assert_eq!(inc_seqs, vec![5, 6]);

        // Cursor at or beyond latest_seq returns empty without lowering latest_seq.
        let (none_at, latest_at) = ring.since_with_latest(6, 10);
        assert!(none_at.is_empty());
        assert_eq!(latest_at, 6);
        assert!(ring.since(99, 10).is_empty());

        // limit == 0 returns empty while preserving latest_seq.
        let (zero_entries, latest_zero) = ring.since_with_latest(0, 0);
        assert!(zero_entries.is_empty());
        assert_eq!(latest_zero, 6);
    }

    #[test]
    fn start_with_pretriggered_stop_signal_aborts_before_backend_or_run_lock() {
        let input = Arc::new(MockInputController::new());
        let residual = Arc::new(AtomicUsize::new(0));
        let backend = Arc::new(TestBackend {
            clock: Arc::new(MockClock::new()),
            frames: Arc::new(ReplayFrameSource::from_frames(Vec::new())),
            input: Arc::clone(&input),
            residual_releases: Arc::clone(&residual),
            guards_shutdown_count: Arc::new(AtomicUsize::new(0)),
        });
        let engine = Engine::with_backend(
            AppConfig::default(),
            AssetPaths::default(),
            backend,
            LogRing::new(16),
            Arc::new(|_, _, _| Ok(())),
        );

        let stop = Arc::new(StopSignal::new());
        stop.trigger(StopReason::UserRequested);
        let err = engine
            .start_with_stop_signal(dummy_cooking_task(), stop)
            .unwrap_err();
        assert_eq!(err, EngineError::Stopped(Some(StopReason::UserRequested)));
        assert_eq!(residual.load(Ordering::SeqCst), 0);
        assert!(!input.is_armed());
        assert_eq!(engine.status_snapshot().phase, EnginePhase::Idle);
    }

    #[test]
    fn stop_with_outcome_and_reclaim_detect_tls_destructor_hang_after_stopped() {
        use std::cell::RefCell;

        struct BlockingTls {
            entered: std::sync::mpsc::Sender<()>,
            unblock: std::sync::mpsc::Receiver<()>,
        }
        impl Drop for BlockingTls {
            fn drop(&mut self) {
                let _ = self.entered.send(());
                let _ = self.unblock.recv();
            }
        }
        thread_local! {
            static R3_TLS: RefCell<Option<BlockingTls>> = const { RefCell::new(None) };
        }

        let (entered_tx, entered_rx) = std::sync::mpsc::channel::<()>();
        let (unblock_tx, unblock_rx) = std::sync::mpsc::channel::<()>();
        let _unblock = UnblockOnDrop::new(unblock_tx);
        let tx_slot = Arc::new(Mutex::new(Some(entered_tx)));
        let rx_slot = Arc::new(Mutex::new(Some(unblock_rx)));

        let backend = Arc::new(TestBackend {
            clock: Arc::new(MockClock::new()),
            frames: Arc::new(ReplayFrameSource::from_frames(Vec::new())),
            input: Arc::new(MockInputController::new()),
            residual_releases: Arc::new(AtomicUsize::new(0)),
            guards_shutdown_count: Arc::new(AtomicUsize::new(0)),
        });
        let engine = Engine::with_backend(
            AppConfig::default(),
            AssetPaths::default(),
            backend,
            LogRing::new(16),
            Arc::new(move |_, _, _| {
                let tx = tx_slot.lock().unwrap().take().unwrap();
                let rx = rx_slot.lock().unwrap().take().unwrap();
                R3_TLS.with(|cell| {
                    *cell.borrow_mut() = Some(BlockingTls {
                        entered: tx,
                        unblock: rx,
                    });
                });
                Ok(())
            }),
        );

        let run_id = engine.start(dummy_cooking_task()).expect("start");
        recv_bounded(&entered_rx, "worker entering R3/R6 blocked TLS Drop");
        assert!(matches!(
            engine.status_snapshot().phase,
            EnginePhase::Stopped { run_id: id, .. } if id == run_id
        ));

        // Both stop_with_outcome and try_reclaim_exited_worker MUST detect timeout!
        assert_eq!(
            engine.stop_with_outcome(Duration::from_millis(60)),
            EngineStopOutcome::TimedOut { run_id }
        );
        assert_eq!(
            engine.try_reclaim_exited_worker(Duration::from_millis(20)),
            ReclaimWorkerOutcome::TimedOutDetached { run_id }
        );
    }

    #[test]
    fn r2_1_bounded_thread_handle_detached_second_join_returns_immediately() {
        let (tx, rx) = std::sync::mpsc::channel::<()>();
        let _unblock = UnblockOnDrop::new(tx);
        let handle = crate::platform::BoundedThreadHandle::spawn("petit-r2-1-test", move || {
            let _ = rx.recv();
        })
        .expect("spawn bounded thread");

        assert!(!handle.join_bounded(Duration::from_millis(40)));
        let t0 = Instant::now();
        assert!(!handle.join_bounded(Duration::from_millis(500)));
        let elapsed = t0.elapsed();
        assert!(
            elapsed < Duration::from_millis(50),
            "second join_bounded on already-detached handle must return immediately, took {elapsed:?}"
        );
    }

    #[test]
    fn r2_1_mark_done_drops_slow_frame_source_outside_frames_mutex_without_blocking_stop() {
        struct SlowDropFrameSource {
            inner: ReplayFrameSource,
            drop_entered: Mutex<Option<std::sync::mpsc::Sender<()>>>,
            drop_unblock: Mutex<Option<std::sync::mpsc::Receiver<()>>>,
        }
        impl FrameSource for SlowDropFrameSource {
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
                self.inner.close();
            }
        }
        impl Drop for SlowDropFrameSource {
            fn drop(&mut self) {
                if let Some(tx) = self.drop_entered.lock().unwrap().take() {
                    let _ = tx.send(());
                }
                if let Some(rx) = self.drop_unblock.lock().unwrap().take() {
                    let _ = rx.recv();
                }
            }
        }

        struct SlowDropBackend {
            clock: Arc<MockClock>,
            frames_slot: Mutex<Option<Arc<dyn FrameSource>>>,
            input: Arc<MockInputController>,
        }
        impl EngineBackend for SlowDropBackend {
            fn clock(&self) -> Arc<dyn Clock> {
                Arc::clone(&self.clock) as Arc<dyn Clock>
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
                let frames = self.frames_slot.lock().unwrap().take().unwrap();
                Ok(PreparedRun {
                    frames,
                    input: Arc::clone(&self.input) as Arc<dyn InputController>,
                    guards: None,
                })
            }
            fn load_models_for_task(
                &self,
                _task: &TaskConfig,
                _asset_paths: &AssetPaths,
            ) -> Result<crate::vision::onnx_pool::TaskModels, RuntimeError> {
                Ok(crate::vision::onnx_pool::TaskModels::None)
            }
        }

        let (entered_tx, entered_rx) = std::sync::mpsc::channel::<()>();
        let (unblock_tx, unblock_rx) = std::sync::mpsc::channel::<()>();
        let _unblock = UnblockOnDrop::new(unblock_tx);

        let slow_frames: Arc<dyn FrameSource> = Arc::new(SlowDropFrameSource {
            inner: ReplayFrameSource::from_frames(Vec::new()),
            drop_entered: Mutex::new(Some(entered_tx)),
            drop_unblock: Mutex::new(Some(unblock_rx)),
        });
        let backend = Arc::new(SlowDropBackend {
            clock: Arc::new(MockClock::new()),
            frames_slot: Mutex::new(Some(slow_frames)),
            input: Arc::new(MockInputController::new()),
        });
        let engine = Engine::with_backend(
            AppConfig::default(),
            AssetPaths::default(),
            backend,
            LogRing::new(16),
            Arc::new(|_, _, _| Ok(())),
        );

        let run_id = engine.start(dummy_cooking_task()).expect("start");
        // Worker drops ctx, enters mark_done(), takes frames out of Mutex, and now blocks inside
        // SlowDropFrameSource::drop()!
        recv_bounded(&entered_rx, "worker entering SlowDropFrameSource::drop inside mark_done");

        // Concurrent bounded stop MUST NOT block on `frames` Mutex; it must return within budget.
        let t0 = Instant::now();
        let outcome = engine.stop_with_outcome(Duration::from_millis(60));
        let elapsed = t0.elapsed();
        assert_eq!(outcome, EngineStopOutcome::TimedOut { run_id });
        assert!(
            elapsed < Duration::from_millis(150),
            "stop_with_outcome must not block on frames Mutex during slow FrameSource drop, took {elapsed:?}"
        );
    }

    #[test]
    fn emergency_drain_thread_spawn_failure_stays_bounded_keeps_dirty_flag_and_cleans_up_on_syscall_exit()
    {
        let (entered_tx, entered_rx) = std::sync::mpsc::channel::<()>();
        let (unblock_tx, unblock_rx) = std::sync::mpsc::channel::<()>();
        let _unblock_guard = UnblockOnDrop::new(unblock_tx);

        // Second synchronization barrier strictly AFTER `ctx.emit()` returns and BEFORE the runner
        // exits into `Engine`'s unified teardown (`input.emergency_release_all()`), proving the
        // sender's own post-syscall path performs final cleanup independently.
        let (post_emit_tx, post_emit_rx) = std::sync::mpsc::channel::<()>();
        let (release_runner_tx, release_runner_rx) = std::sync::mpsc::channel::<()>();
        let _release_runner_guard = UnblockOnDrop::new(release_runner_tx);

        let entered_slot = Arc::new(Mutex::new(Some(entered_tx)));
        let unblock_slot = Arc::new(Mutex::new(Some(unblock_rx)));
        let post_emit_slot = Arc::new(Mutex::new(Some(post_emit_tx)));
        let release_runner_slot = Arc::new(Mutex::new(Some(release_runner_rx)));

        let input = Arc::new(MockInputController::new());
        let entered_hook = Arc::clone(&entered_slot);
        let unblock_hook = Arc::clone(&unblock_slot);
        input.set_during_syscall_hook(Some(Arc::new(move || {
            if let Some(tx) = entered_hook.lock().unwrap().take() {
                let _ = tx.send(());
            }
            if let Some(rx) = unblock_hook.lock().unwrap().take() {
                let _ = rx.recv();
            }
        })));

        let clock = Arc::new(MockClock::new());
        let frame = make_frame(1, clock.now(), 1280, 720, 42);
        let frames = Arc::new(ReplayFrameSource::from_frames(vec![frame]));
        let backend = Arc::new(TestBackend {
            clock: Arc::clone(&clock),
            frames,
            input: Arc::clone(&input),
            residual_releases: Arc::new(AtomicUsize::new(0)),
            guards_shutdown_count: Arc::new(AtomicUsize::new(0)),
        });

        let engine = Engine::with_backend(
            AppConfig::default(),
            AssetPaths::default(),
            backend,
            LogRing::new(32),
            Arc::new(move |_task, ctx, _models| {
                let f = ctx.latest_frame().expect("frame");
                // Enters `during_syscall_hook` inside `MockInputController::execute_intent`,
                // blocking inside the in-flight syscall window.
                let _ = ctx.emit(
                    InputAction::KeyDown(LogicalKey::MoveForward),
                    &f,
                    DEFAULT_INTENT_TTL,
                );
                // Pause BEFORE runner returns so Engine's unified teardown has NOT started yet.
                if let Some(tx) = post_emit_slot.lock().unwrap().take() {
                    let _ = tx.send(());
                }
                if let Some(rx) = release_runner_slot.lock().unwrap().take() {
                    let _ = rx.recv();
                }
                Ok(())
            }),
        );
        engine.set_fail_emergency_drain_spawn(true);

        let run_id = engine.start(dummy_cooking_task()).expect("start engine");
        recv_bounded(&entered_rx, "worker entering blocked input syscall");

        let rel_before_stop = input.emergency_release_count();
        let t0 = Instant::now();
        let outcome = engine.stop_with_outcome(Duration::from_millis(40));
        let elapsed = t0.elapsed();

        assert_eq!(outcome, EngineStopOutcome::TimedOut { run_id });
        assert!(
            elapsed < Duration::from_millis(180),
            "spawn failure fallback must not block past stop timeout budget, took {elapsed:?}"
        );
        assert!(
            !input.is_armed(),
            "input controller must be disarmed even when drain thread spawn fails"
        );
        assert!(
            input.has_pending_cleanup(),
            "LinearizedGate::needs_cleanup dirty flag MUST remain set while syscall is still blocked and drain thread failed to spawn"
        );
        assert!(
            !input.is_released_cleanly(),
            "needs_release_on_drop must remain set while syscall is still blocked"
        );
        // Both initial emergency_release_until(dl) AND immediate fallback emergency_release_until(now)
        // emit lock-free whitelist release attempts without blocking.
        let rel_after_stop = input.emergency_release_count();
        assert!(
            rel_after_stop >= rel_before_stop + 2,
            "expected initial + immediate bounded fallback release attempts, before={rel_before_stop}, after={rel_after_stop}"
        );

        // Unblock the syscall and wait for `ctx.emit()` to return, WHILE the runner is STILL
        // paused before exiting into Engine's unified teardown!
        drop(_unblock_guard);
        recv_bounded(
            &post_emit_rx,
            "runner paused right after ctx.emit() and strictly before Engine unified teardown",
        );

        assert!(
            !input.has_pending_cleanup(),
            "sender post-syscall path must clear LinearizedGate::needs_cleanup before Engine teardown runs"
        );
        assert!(
            input.is_released_cleanly(),
            "sender post-syscall path must mark controller cleanly released before Engine teardown runs"
        );
        assert!(
            input.emergency_release_count() > rel_after_stop,
            "sender post-syscall path must emit trailing whitelist release before Engine teardown runs"
        );
        assert_eq!(
            input.held_inputs(),
            HeldInputs::empty(),
            "sender post-syscall path must clear held inputs before Engine teardown runs"
        );

        // Release second barrier so the worker finishes Engine teardown cleanly.
        drop(_release_runner_guard);
    }

    #[test]
    fn start_preflight_and_model_load_panics_cleanup_guards_never_wedge_and_allow_next_run() {
        struct CountingGuards(Arc<AtomicUsize>);
        impl ActiveSessionGuards for CountingGuards {
            fn shutdown(self: Box<Self>) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        struct PanicStageBackend {
            clock: Arc<MockClock>,
            input: Arc<MockInputController>,
            guards_shutdown: Arc<AtomicUsize>,
            panic_in_preflight: AtomicBool,
            panic_in_load_models: AtomicBool,
        }

        impl EngineBackend for PanicStageBackend {
            fn clock(&self) -> Arc<dyn Clock> {
                Arc::clone(&self.clock) as Arc<dyn Clock>
            }
            fn release_residual_inputs(&self) -> Result<(), PlatformError> {
                Ok(())
            }
            fn preflight(&self) -> Result<PreflightResult, RuntimeError> {
                if self.panic_in_preflight.swap(false, Ordering::SeqCst) {
                    panic!("simulated preflight panic");
                }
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
                    frames: Arc::new(ReplayFrameSource::from_frames(Vec::new())),
                    input: Arc::clone(&self.input) as Arc<dyn InputController>,
                    guards: Some(Box::new(CountingGuards(Arc::clone(&self.guards_shutdown)))),
                })
            }
            fn register_process_emergency_hook(&self) -> bool {
                false
            }
            fn load_models_for_task(
                &self,
                _task: &TaskConfig,
                _asset_paths: &AssetPaths,
            ) -> Result<crate::vision::onnx_pool::TaskModels, RuntimeError> {
                if self.panic_in_load_models.swap(false, Ordering::SeqCst) {
                    panic!("simulated ORT init panic in load_models_for_task");
                }
                Ok(crate::vision::onnx_pool::TaskModels::None)
            }
        }

        // Case A: Panic in `load_models_for_task` (after step 3 armed input & started guards).
        {
            let input = Arc::new(MockInputController::new());
            let guards_shutdown = Arc::new(AtomicUsize::new(0));
            let backend = Arc::new(PanicStageBackend {
                clock: Arc::new(MockClock::new()),
                input: Arc::clone(&input),
                guards_shutdown: Arc::clone(&guards_shutdown),
                panic_in_preflight: AtomicBool::new(false),
                panic_in_load_models: AtomicBool::new(true),
            });
            let engine = Engine::with_backend(
                AppConfig::default(),
                AssetPaths::default(),
                backend,
                LogRing::new(32),
                Arc::new(|_, _, _| Ok(())),
            );

            let err = engine
                .start_with_stop_signal(dummy_cooking_task(), Arc::new(StopSignal::new()))
                .expect_err("panic in load_models_for_task must become structured Err");
            assert!(
                matches!(err, EngineError::Internal(ref msg) if msg.contains("simulated ORT init panic")),
                "expected EngineError::Internal with panic message, got {err:?}"
            );
            assert!(!input.is_armed(), "input must be disarmed after preflight panic");
            assert!(
                input.emergency_release_count() >= 1,
                "emergency_release_all must be invoked after load_models_for_task panic"
            );
            assert_eq!(
                guards_shutdown.load(Ordering::SeqCst),
                1,
                "ActiveSessionGuards::shutdown must be called on load_models_for_task panic"
            );
            assert!(
                matches!(
                    engine.status_snapshot().phase,
                    EnginePhase::Stopped {
                        run_id: 1,
                        reason: StopReason::Panic(ref m)
                    } if m.contains("simulated ORT init panic")
                ),
                "phase must transition to Stopped {{ run_id: 1, reason: Panic }}: {:?}",
                engine.status_snapshot().phase
            );

            // `stop_with_outcome` must return immediately as Completed (never TimedOut / wedged).
            let t0 = Instant::now();
            let stop_outcome = engine.stop_with_outcome(Duration::from_millis(100));
            assert!(
                matches!(
                    stop_outcome,
                    EngineStopOutcome::Completed {
                        run_id: 1,
                        reason: StopReason::Panic(_)
                    }
                ),
                "stop_with_outcome must complete immediately without timing out, got {stop_outcome:?}"
            );
            assert!(t0.elapsed() < Duration::from_millis(80));

            // Subsequent run starts cleanly with run_id == 2.
            let next_run_id = engine
                .start_with_stop_signal(dummy_cooking_task(), Arc::new(StopSignal::new()))
                .expect("subsequent start after preflight panic must succeed");
            assert_eq!(next_run_id, 2);
            let done = engine
                .wait_until_stopped(Duration::from_secs(2))
                .expect("run 2 completes");
            assert_eq!(
                done.phase,
                EnginePhase::Stopped {
                    run_id: 2,
                    reason: StopReason::Completed
                }
            );
        }

        // Case B: Panic in `preflight` (before step 3).
        {
            let input = Arc::new(MockInputController::new());
            let guards_shutdown = Arc::new(AtomicUsize::new(0));
            let backend = Arc::new(PanicStageBackend {
                clock: Arc::new(MockClock::new()),
                input: Arc::clone(&input),
                guards_shutdown: Arc::clone(&guards_shutdown),
                panic_in_preflight: AtomicBool::new(true),
                panic_in_load_models: AtomicBool::new(false),
            });
            let engine = Engine::with_backend(
                AppConfig::default(),
                AssetPaths::default(),
                backend,
                LogRing::new(32),
                Arc::new(|_, _, _| Ok(())),
            );

            let err = engine
                .start_with_stop_signal(dummy_cooking_task(), Arc::new(StopSignal::new()))
                .expect_err("panic in preflight must become structured Err");
            assert!(
                matches!(err, EngineError::Internal(ref msg) if msg.contains("simulated preflight panic")),
                "expected EngineError::Internal, got {err:?}"
            );
            assert!(
                matches!(
                    engine.status_snapshot().phase,
                    EnginePhase::Stopped {
                        run_id: 1,
                        reason: StopReason::Panic(ref m)
                    } if m.contains("simulated preflight panic")
                ),
                "phase must be Stopped {{ run_id: 1, reason: Panic }}: {:?}",
                engine.status_snapshot().phase
            );
            assert!(matches!(
                engine.stop_with_outcome(Duration::from_millis(100)),
                EngineStopOutcome::Completed {
                    run_id: 1,
                    reason: StopReason::Panic(_)
                }
            ));

            let next_run_id = engine
                .start_with_stop_signal(dummy_cooking_task(), Arc::new(StopSignal::new()))
                .expect("subsequent start after preflight panic must succeed");
            assert_eq!(next_run_id, 2);
            let done = engine
                .wait_until_stopped(Duration::from_secs(2))
                .expect("run 2 completes");
            assert_eq!(
                done.phase,
                EnginePhase::Stopped {
                    run_id: 2,
                    reason: StopReason::Completed
                }
            );
        }
    }

    #[test]
    fn log_ring_hot_swaps_file_sink_and_flushes_without_losing_seq_continuity() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let root = std::env::temp_dir().join(format!(
            "petit_ring_sink_{}_{nanos}",
            std::process::id()
        ));
        let dir_a = root.join("logs_a");
        let dir_b = root.join("logs_b");

        let ring = LogRing::new(64);
        ring.push("INFO", "before_sink");

        let mut cfg_a = FileLogConfig::new(dir_a.clone(), 4);
        cfg_a.use_utc = true;
        let sink_a = FileLogWriter::with_config(cfg_a);
        assert!(ring.set_file_sink(Some(Arc::clone(&sink_a))).is_none());
        ring.push("INFO", "in_sink_a");
        ring.request_file_flush();

        let mut cfg_b = FileLogConfig::new(dir_b.clone(), 4);
        cfg_b.use_utc = true;
        let sink_b = FileLogWriter::with_config(cfg_b);
        let prev = ring
            .set_file_sink(Some(Arc::clone(&sink_b)))
            .expect("must return previous sink");
        prev.flush_and_shutdown();
        ring.push("WARN", "in_sink_b");
        let prev_b = ring.set_file_sink(None).expect("must return second sink");
        prev_b.flush_and_shutdown();

        assert_eq!(ring.latest_seq(), 3);
        assert_eq!(sink_a.written_count(), 1);
        assert_eq!(sink_b.written_count(), 1);

        let a_files: Vec<_> = fs::read_dir(&dir_a).unwrap().filter_map(|e| e.ok()).collect();
        let b_files: Vec<_> = fs::read_dir(&dir_b).unwrap().filter_map(|e| e.ok()).collect();
        assert_eq!(a_files.len(), 1);
        assert_eq!(b_files.len(), 1);
        assert!(fs::read_to_string(a_files[0].path()).unwrap().contains("in_sink_a"));
        assert!(fs::read_to_string(b_files[0].path()).unwrap().contains("in_sink_b"));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn log_ring_attach_file_sink_with_replay_captures_startup_and_post_attach_atomically() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let root = std::env::temp_dir().join(format!(
            "petit_ring_replay_{}_{nanos}",
            std::process::id()
        ));
        let dir = root.join("logs");

        let ring = LogRing::new(64);
        ring.push("INFO", "startup_1");
        ring.push("INFO", "startup_2");

        let mut cfg = FileLogConfig::new(dir.clone(), 4);
        cfg.use_utc = true;
        let sink = FileLogWriter::with_config(cfg);
        assert!(ring.attach_file_sink_with_replay(Arc::clone(&sink)).is_none());
        ring.push("WARN", "after_attach_3");
        let prev = ring.set_file_sink(None).expect("sink attached");
        prev.flush_and_shutdown();

        assert_eq!(sink.written_count(), 3);
        let files: Vec<_> = fs::read_dir(&dir).unwrap().filter_map(|e| e.ok()).collect();
        assert_eq!(files.len(), 1);
        let content = fs::read_to_string(files[0].path()).unwrap();
        let lines: Vec<_> = content.lines().collect();
        assert_eq!(lines.len(), 3, "expected 3 exact lines, got: {lines:?}");
        assert!(lines[0].contains("startup_1"));
        assert!(lines[1].contains("startup_2"));
        assert!(lines[2].contains("after_attach_3"));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn engine_status_telemetry_persists_in_stopped_and_clears_atomically_on_next_preflight() {
        let clock = Arc::new(MockClock::new());
        let frames = Arc::new(ReplayFrameSource::from_frames(vec![make_frame(
            1,
            clock.now(),
            1280,
            720,
            0,
        )]));
        let backend = Arc::new(TestBackend {
            clock: Arc::clone(&clock),
            frames,
            input: Arc::new(MockInputController::new()),
            residual_releases: Arc::new(AtomicUsize::new(0)),
            guards_shutdown_count: Arc::new(AtomicUsize::new(0)),
        });

        let runner: TaskRunnerFn = Arc::new(|task, ctx, _| {
            match task {
                TaskConfig::PondFishing(_) => {
                    ctx.update_telemetry(TaskTelemetry::Fishing(FishingLiveTelemetry {
                        mode: "pond".into(),
                        phase: "reel".into(),
                        danger: false,
                        progress: Some(0.5),
                        detail: "钓获成功".into(),
                        stats: crate::tasks::fishing::FishingSessionStats {
                            casts: 2,
                            catches: 1,
                            gold_shadow_catches: 1,
                            ..Default::default()
                        },
                        elapsed_secs: 60,
                        catches_per_hour: 60.0,
                        catch_rate_pct: 50.0,
                        last_catch_ms: Some(1_798_761_600_000),
                    }));
                }
                TaskConfig::Cooking(_) => {
                    ctx.update_telemetry(TaskTelemetry::Cooking(CookingLiveTelemetry {
                        phase: "menu".into(),
                        detail: "完成本轮烹饪".into(),
                        rounds_completed: 2,
                        max_rounds: 5,
                        hq_confirmed: 0,
                        elapsed_secs: 30,
                        rounds_per_hour: 240.0,
                    }));
                }
                TaskConfig::CoastalFishing(_) => {}
            }
            Ok(())
        });

        let engine = Arc::new(Engine::with_backend(
            AppConfig::default(),
            AssetPaths::default(),
            backend,
            LogRing::new(32),
            runner,
        ));
        assert!(engine.status_snapshot().telemetry.is_none());

        // Run 1: Fishing publishes telemetry, and Stopped retains it.
        engine
            .start(TaskConfig::PondFishing(PondFishingConfig::default()))
            .expect("fishing run 1 starts");
        let stopped1 = engine
            .wait_until_stopped(Duration::from_secs(2))
            .expect("fishing run 1 completes");
        assert!(matches!(stopped1.phase, EnginePhase::Stopped { run_id: 1, .. }));
        assert!(
            matches!(stopped1.telemetry, Some(TaskTelemetry::Fishing(ref f)) if f.stats.gold_shadow_catches == 1),
            "Stopped snapshot must retain final fishing telemetry: {:?}",
            stopped1.telemetry
        );
        assert_eq!(engine.status_snapshot().telemetry, stopped1.telemetry);

        // Run 2: Pause inside Preflight via prestart hook and assert telemetry was cleared atomically.
        let saw_cleared_in_preflight = Arc::new(AtomicBool::new(false));
        let saw_clone = Arc::clone(&saw_cleared_in_preflight);
        let eng_clone = Arc::clone(&engine);
        engine.set_prestart_test_hook(Some(Arc::new(move || {
            let snap = eng_clone.status_snapshot();
            if snap.phase == EnginePhase::Preflight && snap.telemetry.is_none() {
                saw_clone.store(true, Ordering::SeqCst);
            }
        })));

        engine
            .start(dummy_cooking_task())
            .expect("cooking run 2 starts");
        assert!(
            saw_cleared_in_preflight.load(Ordering::SeqCst),
            "Preflight entry must atomically clear previous run's telemetry (R2)"
        );
        let stopped2 = engine
            .wait_until_stopped(Duration::from_secs(2))
            .expect("cooking run 2 completes");
        assert!(
            matches!(stopped2.telemetry, Some(TaskTelemetry::Cooking(ref c)) if c.rounds_completed == 2),
            "Run 2 must publish fresh cooking telemetry: {:?}",
            stopped2.telemetry
        );
    }
}

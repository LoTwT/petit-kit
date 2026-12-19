//! Platform abstraction layer (HAL).
//!
//! Enforces Invariants 1, 2, and 3:
//! 1. Race-free linearized armed input gate (`arm`/`disarm` + `io_lock` + lock-free in-flight
//!    syscall window) and 3-step lock-free emergency release (`InputController::emergency_release_all`).
//! 2. Causal frame barrier (`Frame { seq, captured_at, system_relative_time_100ns, geometry_epoch }`),
//!    capacity-1 latest-frame overwrite slot (`FrameSlot`), `wait_frame_after_seq`,
//!    `capture_fresh_after`, QPC compositor timestamp calibration, and independent freeze watchdog.
//! 3. Timed `InputIntent { run_id, source_frame, geometry_epoch, expires_at, action }`.

pub mod crop;
pub mod emergency;

#[cfg(windows)]
pub mod win_display;
#[cfg(windows)]
pub mod win_focus;
#[cfg(windows)]
pub mod win_input;
#[cfg(windows)]
pub mod win_wgc;

use crate::game::{ClientPoint, LogicalKey};
use crate::runtime::{StopReason, StopSignal};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs::{self, File};
use std::io::BufReader;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, TryLockError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};
use thiserror::Error;

/// Minimum key/click hold pulse duration (70 ms ≈ 2+ frames at 32 fps) to avoid Unity frame-polling misses.
pub const MIN_KEY_PULSE_MS: u64 = 70;

/// Normalize a virtual-screen pixel coordinate into Windows `SendInput` absolute coordinates `[0, 65535]`
/// using the pixel-center formula `((px - origin) * 65536 + 32768) / span`.
pub fn normalize_virtual_screen_coord(px: i32, origin: i32, span: i32) -> i32 {
    let span = i64::from(span.max(1));
    let rel = i64::from(px) - i64::from(origin);
    let num = rel.saturating_mul(65_536).saturating_add(32_768);
    if num <= 0 {
        return 0;
    }
    (num / span).clamp(0, 65_535) as i32
}

/// Convert a WGC `SystemRelativeTime` (100ns QPC ticks) into a monotonic `Instant` aligned to
/// `dequeued_at` by subtracting the compositor-to-dequeue age `(now_qpc_100ns - system_relative_time_100ns)`.
///
/// This prevents backlogged frames captured BEFORE an input action (but dequeued AFTER it)
/// from falsely satisfying `capture_fresh_after(action_time)`.
pub fn estimate_capture_instant(
    dequeued_at: Instant,
    now_qpc_100ns: i64,
    system_relative_time_100ns: Option<i64>,
) -> Instant {
    let Some(srt) = system_relative_time_100ns else {
        return dequeued_at;
    };
    let delta_100ns = now_qpc_100ns.saturating_sub(srt);
    if delta_100ns <= 0 {
        return dequeued_at;
    }
    let age_ns = (delta_100ns as u64)
        .saturating_mul(100)
        .min(60_000_000_000);
    dequeued_at
        .checked_sub(Duration::from_nanos(age_ns))
        .unwrap_or(dequeued_at)
}

const ARMED_BIT: u64 = 1 << 63;
const IN_FLIGHT_MASK: u64 = !ARMED_BIT;
const DRAIN_SPIN_TIMEOUT: Duration = Duration::from_millis(10);

fn current_thread_tag() -> u64 {
    static NEXT_TID: AtomicU64 = AtomicU64::new(1);
    thread_local! {
        static TAG: u64 = NEXT_TID.fetch_add(1, Ordering::Relaxed);
    }
    TAG.with(|&t| t)
}

/// Lock-free linearization gate shared by `WinInputController` and `MockInputController`.
///
/// Guarantees:
/// - Once `disarm()` clears `ARMED_BIT`, no sender can pass `try_enter_syscall()` to start a new OS input.
/// - Any sender ALREADY inside the single OS syscall window before `disarm()` is tracked in `IN_FLIGHT_MASK`;
///   `drain_in_flight_other_thread()` waits for that short syscall to exit (skipping if same-thread panic hook)
///   so the subsequent lock-free whitelist release is guaranteed to occur AFTER all in-flight presses, and
///   zero new presses can occur after `emergency_release_all()` returns.
pub(crate) struct LinearizedGate {
    state: AtomicU64,
    active_run_id: AtomicU64,
    in_flight_thread: AtomicU64,
    needs_cleanup: AtomicBool,
}

pub(crate) struct SyscallWindowGuard<'a> {
    gate: &'a LinearizedGate,
}

impl Drop for SyscallWindowGuard<'_> {
    fn drop(&mut self) {
        self.gate.in_flight_thread.store(0, Ordering::Release);
        self.gate.state.fetch_sub(1, Ordering::Release);
    }
}

impl LinearizedGate {
    pub(crate) fn new() -> Self {
        Self {
            state: AtomicU64::new(0),
            active_run_id: AtomicU64::new(0),
            in_flight_thread: AtomicU64::new(0),
            needs_cleanup: AtomicBool::new(false),
        }
    }

    /// Arm the gate for `run_id`. Caller must hold `io_lock`.
    pub(crate) fn arm(&self, run_id: u64) {
        self.active_run_id.store(run_id, Ordering::SeqCst);
        self.state.fetch_or(ARMED_BIT, Ordering::SeqCst);
    }

    /// Atomically disarm the gate and clear `active_run_id`. Lock-free.
    pub(crate) fn disarm(&self) {
        self.state.fetch_and(!ARMED_BIT, Ordering::SeqCst);
        self.active_run_id.store(0, Ordering::SeqCst);
    }

    pub(crate) fn mark_needs_cleanup(&self) {
        self.needs_cleanup.store(true, Ordering::SeqCst);
    }

    pub(crate) fn take_needs_cleanup(&self) -> bool {
        self.needs_cleanup.swap(false, Ordering::SeqCst)
    }

    pub(crate) fn clear_needs_cleanup(&self) {
        self.needs_cleanup.store(false, Ordering::SeqCst);
    }

    pub(crate) fn is_armed(&self) -> bool {
        (self.state.load(Ordering::SeqCst) & ARMED_BIT) != 0
    }

    pub(crate) fn active_run_id(&self) -> u64 {
        self.active_run_id.load(Ordering::SeqCst)
    }

    pub(crate) fn check_armed_for(&self, run_id: u64) -> bool {
        self.is_armed() && self.active_run_id() == run_id
    }

    /// Atomically enter the OS syscall window ONLY if still armed for `run_id`.
    /// Must be called under `io_lock` immediately before executing the single atomic OS send.
    pub(crate) fn try_enter_syscall(&self, run_id: u64) -> Option<SyscallWindowGuard<'_>> {
        let tag = current_thread_tag();
        loop {
            let cur = self.state.load(Ordering::Acquire);
            if (cur & ARMED_BIT) == 0 || self.active_run_id.load(Ordering::Acquire) != run_id {
                return None;
            }
            if self
                .state
                .compare_exchange_weak(cur, cur + 1, Ordering::SeqCst, Ordering::Acquire)
                .is_ok()
            {
                self.in_flight_thread.store(tag, Ordering::Release);
                return Some(SyscallWindowGuard { gate: self });
            }
        }
    }

    /// Wait briefly for any OTHER thread already inside the short OS syscall window to finish.
    /// Returns `true` if an in-flight sender was observed (caller should emit a post-drain whitelist release).
    /// Never spins if the current thread itself owns the window (same-thread panic hook safe).
    pub(crate) fn drain_in_flight_other_thread(&self) -> bool {
        let my_tag = current_thread_tag();
        if (self.state.load(Ordering::Acquire) & IN_FLIGHT_MASK) == 0 {
            return false;
        }
        let start = Instant::now();
        while (self.state.load(Ordering::Acquire) & IN_FLIGHT_MASK) != 0 {
            if self.in_flight_thread.load(Ordering::Acquire) == my_tag {
                break;
            }
            if start.elapsed() >= DRAIN_SPIN_TIMEOUT {
                break;
            }
            thread::yield_now();
        }
        true
    }
}

/// Independent freeze watchdog thread that triggers emergency release and `StopReason::Frozen`
/// even if the capture thread itself is blocked inside a D3D11/WGC call.
pub struct FreezeWatchdog {
    started_at: Instant,
    last_frame_ms: Arc<AtomicU64>,
    shutdown: Arc<AtomicBool>,
    wake_mu: Arc<Mutex<bool>>,
    wake_cv: Arc<Condvar>,
    handle: Mutex<Option<JoinHandle<()>>>,
}

impl FreezeWatchdog {
    pub fn start(
        freeze_threshold: Duration,
        slot: Arc<FrameSlot>,
        input: Arc<dyn InputController>,
        stop: Arc<StopSignal>,
    ) -> Self {
        let started_at = Instant::now();
        let last_frame_ms = Arc::new(AtomicU64::new(0));
        let shutdown = Arc::new(AtomicBool::new(false));
        let wake_mu = Arc::new(Mutex::new(false));
        let wake_cv = Arc::new(Condvar::new());

        let t_last = Arc::clone(&last_frame_ms);
        let t_shutdown = Arc::clone(&shutdown);
        let t_mu = Arc::clone(&wake_mu);
        let t_cv = Arc::clone(&wake_cv);

        let handle = thread::Builder::new()
            .name("petit-freeze-watchdog".into())
            .spawn(move || {
                let threshold_ms = freeze_threshold.as_millis().max(1) as u64;
                while !t_shutdown.load(Ordering::Acquire) && !stop.is_stopped() {
                    let now_ms = started_at.elapsed().as_millis() as u64;
                    let last = t_last.load(Ordering::Acquire);
                    let gap_ms = now_ms.saturating_sub(last);
                    if gap_ms >= threshold_ms {
                        input.emergency_release_all();
                        stop.trigger(StopReason::Frozen);
                        slot.close();
                        break;
                    }
                    let remain = Duration::from_millis((threshold_ms - gap_ms).min(25));
                    let guard = t_mu
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    if *guard || t_shutdown.load(Ordering::Acquire) || stop.is_stopped() {
                        break;
                    }
                    let _ = t_cv
                        .wait_timeout(guard, remain)
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                }
            })
            .expect("spawn petit-freeze-watchdog");

        Self {
            started_at,
            last_frame_ms,
            shutdown,
            wake_mu,
            wake_cv,
            handle: Mutex::new(Some(handle)),
        }
    }

    /// Record a freshly received frame timestamp to reset the freeze timer.
    pub fn record_frame_arrival(&self, arrived_at: Instant) {
        let ms = arrived_at
            .saturating_duration_since(self.started_at)
            .as_millis() as u64;
        self.last_frame_ms.fetch_max(ms, Ordering::Release);
    }

    /// Check whether the elapsed time since the last recorded frame has reached `freeze_threshold`.
    pub fn is_frozen(&self, freeze_threshold: Duration) -> bool {
        let now_ms = self.started_at.elapsed().as_millis() as u64;
        let last = self.last_frame_ms.load(Ordering::Acquire);
        now_ms.saturating_sub(last) >= freeze_threshold.as_millis().max(1) as u64
    }

    pub fn shutdown(&self) {
        self.shutdown.store(true, Ordering::SeqCst);
        {
            let mut guard = self
                .wake_mu
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            *guard = true;
            self.wake_cv.notify_all();
        }
        let handle = self
            .handle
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

impl Drop for FreezeWatchdog {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// A captured BGR24 game client frame carrying causal metadata.
#[derive(Debug, Clone)]
pub struct Frame {
    pub seq: u64,
    pub captured_at: Instant,
    /// Optional WGC compositor timestamp (`Direct3D11CaptureFrame::SystemRelativeTime`) in 100ns ticks.
    pub system_relative_time_100ns: Option<i64>,
    pub geometry_epoch: u64,
    pub width: u32,
    pub height: u32,
    /// Tightly-packed `BGR` (`width * height * 3` bytes).
    pub bgr: Vec<u8>,
}

/// HDR state of the monitor hosting the game window.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HdrStatus {
    pub is_hdr: bool,
    pub is_acm_only: bool,
    pub white_nits: f32,
}

/// Live window state snapshot used for 16:9 validation, focus checks, and geometry epoch tracking.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WindowState {
    pub hwnd: isize,
    pub client_origin: [i32; 2],
    pub client_size: [u32; 2],
    pub is_foreground: bool,
    pub is_minimized: bool,
    pub geometry_epoch: u64,
}

/// Geometry properties that define a stable `geometry_epoch`.
/// Pure window translation (`client_origin` changing alone) is intentionally excluded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GeometryKey {
    pub client_size: [u32; 2],
    pub dpi: u32,
    pub monitor_handle: isize,
}

/// Thread-safe tracker for `geometry_epoch` shared between capture and input layers.
pub struct SharedGeometryState {
    epoch: AtomicU64,
    last: Mutex<Option<GeometryKey>>,
}

impl Default for SharedGeometryState {
    fn default() -> Self {
        Self::new()
    }
}

impl SharedGeometryState {
    pub fn new() -> Self {
        Self {
            epoch: AtomicU64::new(1),
            last: Mutex::new(None),
        }
    }

    /// Record an observed `(client_size, dpi, monitor_handle)` tuple.
    /// Increments `geometry_epoch` ONLY when this tuple changes (never on pure window movement).
    pub fn observe(&self, key: GeometryKey) -> u64 {
        let mut guard = self
            .last
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        match *guard {
            None => {
                *guard = Some(key);
                self.epoch.load(Ordering::SeqCst)
            }
            Some(prev) if prev == key => self.epoch.load(Ordering::SeqCst),
            Some(_) => {
                *guard = Some(key);
                self.epoch.fetch_add(1, Ordering::SeqCst) + 1
            }
        }
    }

    pub fn current_epoch(&self) -> u64 {
        self.epoch.load(Ordering::SeqCst)
    }

    pub fn current_size(&self) -> Option<[u32; 2]> {
        self.last
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .map(|k| k.client_size)
    }
}

/// Platform-level errors.
#[derive(Debug, Error)]
pub enum PlatformError {
    #[error("window unavailable: {0}")]
    WindowUnavailable(String),
    #[error("target window was closed")]
    WindowClosed,
    #[error("D3D11/DXGI device lost: {0}")]
    DeviceLost(String),
    #[error("display is in HDR mode (white_nits={white_nits:.1}); v1 requires SDR to avoid mis-detecting high-quality ingredients")]
    HdrUnsupported { white_nits: f32 },
    #[error("client area {width}x{height} is not 16:9")]
    InvalidAspectRatio { width: u32, height: u32 },
    #[error("frame stream frozen for >= {0:?}")]
    FrozenFrame(Duration),
    #[error("capture error: {0}")]
    Capture(String),
    #[error("input gate disarmed or run_id mismatch")]
    InputDisarmed,
    #[error("input rejected by live window guard: {0}")]
    InputRejected(String),
    #[error("input error: {0}")]
    Input(String),
    #[error("replay error: {0}")]
    Replay(String),
    #[error("unsupported on this OS (requires Windows 10/11)")]
    UnsupportedOs,
}

/// Lightweight monotonic clock abstraction for deterministic offline testing.
pub trait Clock: Send + Sync {
    fn now(&self) -> Instant;
    fn sleep(&self, dur: Duration);

    /// Wait for `dur` or until `stop` triggers. Returns `true` if stopped.
    fn wait_interruptible(&self, stop: &StopSignal, dur: Duration) -> bool {
        if stop.is_stopped() {
            return true;
        }
        self.sleep(dur);
        stop.is_stopped()
    }
}

/// Wall-clock implementation backed by `std::time::Instant` and `std::thread::sleep`.
#[derive(Debug, Default, Clone, Copy)]
pub struct SystemClock;

impl Clock for SystemClock {
    fn now(&self) -> Instant {
        Instant::now()
    }

    fn sleep(&self, dur: Duration) {
        std::thread::sleep(dur);
    }

    fn wait_interruptible(&self, stop: &StopSignal, dur: Duration) -> bool {
        stop.wait_timeout(dur)
    }
}

/// Deterministic mock clock whose virtual time advances immediately on `advance()` / `sleep()`.
pub struct MockClock {
    base: Instant,
    offset_ns: AtomicU64,
}

impl Default for MockClock {
    fn default() -> Self {
        Self::new()
    }
}

impl MockClock {
    pub fn new() -> Self {
        Self::with_base(Instant::now())
    }

    pub fn with_base(base: Instant) -> Self {
        Self {
            base,
            offset_ns: AtomicU64::new(0),
        }
    }

    pub fn advance(&self, dur: Duration) {
        let delta = dur.as_nanos().min(u128::from(u64::MAX)) as u64;
        self.offset_ns.fetch_add(delta, Ordering::SeqCst);
    }

    pub fn elapsed_since_base(&self) -> Duration {
        Duration::from_nanos(self.offset_ns.load(Ordering::SeqCst))
    }
}

impl Clock for MockClock {
    fn now(&self) -> Instant {
        self.base + self.elapsed_since_base()
    }

    fn sleep(&self, dur: Duration) {
        self.advance(dur);
    }
}

/// Capacity-1 latest-frame overwrite slot.
///
/// Producers overwrite the single slot without ever queuing stale frames (no unbounded FIFO).
/// Consumers can read `latest()` idempotently or wait on `wait_frame_after_seq` / `capture_fresh_after`.
#[derive(Default)]
pub struct FrameSlot {
    inner: Mutex<Option<Arc<Frame>>>,
    closed: AtomicBool,
    cv: Condvar,
}

impl FrameSlot {
    pub fn new() -> Self {
        Self::default()
    }

    /// Close the slot and wake any consumers blocked in `wait_frame_after_seq` / `capture_fresh_after`.
    pub fn close(&self) {
        self.closed.store(true, Ordering::SeqCst);
        let _guard = self.inner.lock().expect("FrameSlot poisoned");
        self.cv.notify_all();
    }

    /// Overwrite the slot with the newest frame and wake any waiting causal-barrier consumer.
    pub fn publish(&self, frame: Frame) -> Arc<Frame> {
        let arc = Arc::new(frame);
        let mut guard = self.inner.lock().expect("FrameSlot poisoned");
        *guard = Some(Arc::clone(&arc));
        self.cv.notify_all();
        arc
    }

    /// Read the latest frame without waiting or removing it.
    pub fn latest(&self) -> Option<Arc<Frame>> {
        self.inner.lock().expect("FrameSlot poisoned").clone()
    }

    /// Wait until a frame with strictly greater sequence (`frame.seq > prev_seq`) arrives.
    pub fn wait_frame_after_seq(
        &self,
        prev_seq: u64,
        timeout: Duration,
    ) -> Result<Arc<Frame>, PlatformError> {
        let deadline = Instant::now() + timeout;
        let mut guard = self.inner.lock().expect("FrameSlot poisoned");
        loop {
            if let Some(ref f) = *guard {
                if f.seq > prev_seq {
                    return Ok(Arc::clone(f));
                }
            }
            if self.closed.load(Ordering::SeqCst) {
                return Err(PlatformError::FrozenFrame(timeout));
            }
            let now = Instant::now();
            if now >= deadline {
                return Err(PlatformError::FrozenFrame(timeout));
            }
            let remain = deadline.saturating_duration_since(now);
            let (new_guard, wait_res) = self
                .cv
                .wait_timeout(guard, remain)
                .expect("FrameSlot poisoned");
            guard = new_guard;
            if wait_res.timed_out() {
                if let Some(ref f) = *guard {
                    if f.seq > prev_seq {
                        return Ok(Arc::clone(f));
                    }
                }
                return Err(PlatformError::FrozenFrame(timeout));
            }
        }
    }

    /// Wait until a frame strictly newer than `after` (`captured_at > after`) arrives,
    /// or return `FrozenFrame` on timeout.
    pub fn capture_fresh_after(
        &self,
        after: Instant,
        timeout: Duration,
    ) -> Result<Arc<Frame>, PlatformError> {
        let deadline = Instant::now() + timeout;
        let mut guard = self.inner.lock().expect("FrameSlot poisoned");
        loop {
            if let Some(ref f) = *guard {
                if f.captured_at > after {
                    return Ok(Arc::clone(f));
                }
            }
            if self.closed.load(Ordering::SeqCst) {
                return Err(PlatformError::FrozenFrame(timeout));
            }
            let now = Instant::now();
            if now >= deadline {
                return Err(PlatformError::FrozenFrame(timeout));
            }
            let remain = deadline.saturating_duration_since(now);
            let (new_guard, wait_res) = self
                .cv
                .wait_timeout(guard, remain)
                .expect("FrameSlot poisoned");
            guard = new_guard;
            if wait_res.timed_out() {
                if let Some(ref f) = *guard {
                    if f.captured_at > after {
                        return Ok(Arc::clone(f));
                    }
                }
                return Err(PlatformError::FrozenFrame(timeout));
            }
        }
    }
}

/// Abstract thread-safe causal frame source implemented by live Windows WGC and offline `ReplayFrameSource`.
pub trait FrameSource: Send + Sync {
    /// Return the latest available frame without popping/consuming it (idempotent).
    fn latest_frame(&self) -> Option<Arc<Frame>>;

    /// Block/advance until a frame with strictly higher sequence (`frame.seq > prev_seq`) is available.
    fn wait_frame_after_seq(
        &self,
        prev_seq: u64,
        timeout: Duration,
    ) -> Result<Arc<Frame>, PlatformError>;

    /// Block/advance until a frame captured strictly after `after` is available.
    fn capture_fresh_after(
        &self,
        after: Instant,
        timeout: Duration,
    ) -> Result<Arc<Frame>, PlatformError>;
}

impl FrameSource for FrameSlot {
    fn latest_frame(&self) -> Option<Arc<Frame>> {
        self.latest()
    }

    fn wait_frame_after_seq(
        &self,
        prev_seq: u64,
        timeout: Duration,
    ) -> Result<Arc<Frame>, PlatformError> {
        FrameSlot::wait_frame_after_seq(self, prev_seq, timeout)
    }

    fn capture_fresh_after(
        &self,
        after: Instant,
        timeout: Duration,
    ) -> Result<Arc<Frame>, PlatformError> {
        FrameSlot::capture_fresh_after(self, after, timeout)
    }
}

fn default_manifest_version() -> u32 {
    1
}

fn default_geometry_epoch() -> u64 {
    1
}

/// Schema for `manifest.json` inside an offline replay directory.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplayManifest {
    #[serde(default = "default_manifest_version")]
    pub version: u32,
    pub frames: Vec<ReplayFrameEntry>,
}

/// One frame entry inside `manifest.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplayFrameEntry {
    pub file: String,
    pub seq: u64,
    #[serde(default)]
    pub timestamp_ms: u64,
    #[serde(default = "default_geometry_epoch")]
    pub geometry_epoch: u64,
    #[serde(default)]
    pub system_relative_time_100ns: Option<i64>,
}

struct ReplayCursor {
    frames: Vec<Arc<Frame>>,
    cursor: usize,
}

/// Deterministic offline replay frame source for headless testing and Python-vs-Rust parity checks.
///
/// `latest_frame()` is idempotent and returns the frame at the current cursor without advancing;
/// `wait_frame_after_seq()` and `capture_fresh_after()` advance the cursor forward strictly.
pub struct ReplayFrameSource {
    state: Mutex<ReplayCursor>,
}

impl ReplayFrameSource {
    pub fn from_frames(frames: Vec<Frame>) -> Self {
        Self {
            state: Mutex::new(ReplayCursor {
                frames: frames.into_iter().map(Arc::new).collect(),
                cursor: 0,
            }),
        }
    }

    /// Load a PNG sequence described by `dir/manifest.json`, decoding each PNG to tightly-packed BGR24.
    pub fn from_dir(dir: &Path) -> Result<Self, PlatformError> {
        Self::from_dir_with_base(dir, Instant::now())
    }

    /// Load a PNG sequence from `dir/manifest.json` anchored to a specific `base_time` (e.g., `MockClock::now()`).
    pub fn from_dir_with_base(dir: &Path, base_time: Instant) -> Result<Self, PlatformError> {
        let manifest_path = dir.join("manifest.json");
        let manifest_text = fs::read_to_string(&manifest_path).map_err(|e| {
            PlatformError::Replay(format!("read {}: {e}", manifest_path.display()))
        })?;
        let manifest: ReplayManifest = serde_json::from_str(&manifest_text).map_err(|e| {
            PlatformError::Replay(format!("parse {}: {e}", manifest_path.display()))
        })?;

        let mut frames = Vec::with_capacity(manifest.frames.len());
        for entry in manifest.frames {
            let img_path = dir.join(&entry.file);
            let (width, height, bgr) = decode_png_to_bgr24(&img_path)?;
            frames.push(Frame {
                seq: entry.seq,
                captured_at: base_time + Duration::from_millis(entry.timestamp_ms),
                system_relative_time_100ns: entry.system_relative_time_100ns,
                geometry_epoch: entry.geometry_epoch,
                width,
                height,
                bgr,
            });
        }
        Ok(Self::from_frames(frames))
    }

    /// Number of frames strictly ahead of the current cursor.
    pub fn remaining(&self) -> usize {
        let guard = self.state.lock().expect("ReplayFrameSource poisoned");
        if guard.frames.is_empty() {
            0
        } else {
            guard.frames.len().saturating_sub(guard.cursor + 1)
        }
    }

    pub fn len(&self) -> usize {
        self.state.lock().expect("ReplayFrameSource poisoned").frames.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl FrameSource for ReplayFrameSource {
    fn latest_frame(&self) -> Option<Arc<Frame>> {
        let guard = self.state.lock().expect("ReplayFrameSource poisoned");
        guard.frames.get(guard.cursor).cloned()
    }

    fn wait_frame_after_seq(
        &self,
        prev_seq: u64,
        timeout: Duration,
    ) -> Result<Arc<Frame>, PlatformError> {
        let mut guard = self.state.lock().expect("ReplayFrameSource poisoned");
        for idx in guard.cursor..guard.frames.len() {
            if guard.frames[idx].seq > prev_seq {
                guard.cursor = idx;
                return Ok(Arc::clone(&guard.frames[idx]));
            }
        }
        Err(PlatformError::FrozenFrame(timeout))
    }

    fn capture_fresh_after(
        &self,
        after: Instant,
        timeout: Duration,
    ) -> Result<Arc<Frame>, PlatformError> {
        let mut guard = self.state.lock().expect("ReplayFrameSource poisoned");
        for idx in guard.cursor..guard.frames.len() {
            if guard.frames[idx].captured_at > after {
                guard.cursor = idx;
                return Ok(Arc::clone(&guard.frames[idx]));
            }
        }
        Err(PlatformError::FrozenFrame(timeout))
    }
}

/// Decode a PNG file into tightly-packed 8-bit `BGR24` bytes.
pub fn decode_png_to_bgr24(path: &Path) -> Result<(u32, u32, Vec<u8>), PlatformError> {
    let file = File::open(path)
        .map_err(|e| PlatformError::Replay(format!("open {}: {e}", path.display())))?;
    let mut decoder = png::Decoder::new(BufReader::new(file));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder
        .read_info()
        .map_err(|e| PlatformError::Replay(format!("decode header {}: {e}", path.display())))?;
    let mut buf = vec![0u8; reader.output_buffer_size()];
    let info = reader
        .next_frame(&mut buf)
        .map_err(|e| PlatformError::Replay(format!("decode pixels {}: {e}", path.display())))?;
    let bytes = &buf[..info.buffer_size()];
    let width = info.width;
    let height = info.height;
    let pixels = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| PlatformError::Replay("PNG dimensions overflow".into()))?;
    let mut bgr = Vec::with_capacity(pixels * 3);

    match info.color_type {
        png::ColorType::Rgb => {
            for px in bytes.chunks_exact(3).take(pixels) {
                bgr.push(px[2]);
                bgr.push(px[1]);
                bgr.push(px[0]);
            }
        }
        png::ColorType::Rgba => {
            for px in bytes.chunks_exact(4).take(pixels) {
                bgr.push(px[2]);
                bgr.push(px[1]);
                bgr.push(px[0]);
            }
        }
        png::ColorType::Grayscale => {
            for &g in bytes.iter().take(pixels) {
                bgr.push(g);
                bgr.push(g);
                bgr.push(g);
            }
        }
        png::ColorType::GrayscaleAlpha => {
            for px in bytes.chunks_exact(2).take(pixels) {
                bgr.push(px[0]);
                bgr.push(px[0]);
                bgr.push(px[0]);
            }
        }
        other => {
            return Err(PlatformError::Replay(format!(
                "unsupported PNG color type {other:?} in {}",
                path.display()
            )));
        }
    }

    if bgr.len() != pixels * 3 {
        return Err(PlatformError::Replay(format!(
            "short PNG buffer in {} (got {}, expected {})",
            path.display(),
            bgr.len(),
            pixels * 3
        )));
    }
    Ok((width, height, bgr))
}

/// Atomic immediate low-level input actions permitted in HAL.
///
/// Composite actions (clicks, key taps, drags) are intentionally NOT in HAL — they are
/// orchestrated by `TaskContext` using `sleep_interruptible` so HAL never sleeps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum InputAction {
    MoveAbs(ClientPoint),
    MouseLeftDown(ClientPoint),
    MouseLeftUp,
    MouseRightDown(ClientPoint),
    MouseRightUp,
    MoveRel3d { dx: i32, dy: i32 },
    KeyDown(LogicalKey),
    KeyUp(LogicalKey),
    ReleaseAll,
}

/// Authoritative set of currently held keyboard keys and mouse buttons.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HeldInputs {
    pub keys: HashSet<LogicalKey>,
    pub left_mouse: bool,
    pub right_mouse: bool,
}

impl HeldInputs {
    pub fn empty() -> Self {
        Self::default()
    }

    pub fn with_key(mut self, key: LogicalKey) -> Self {
        self.keys.insert(key);
        self
    }

    pub fn with_left_mouse(mut self, down: bool) -> Self {
        self.left_mouse = down;
        self
    }

    pub fn with_right_mouse(mut self, down: bool) -> Self {
        self.right_mouse = down;
        self
    }

    pub fn is_empty(&self) -> bool {
        self.keys.is_empty() && !self.left_mouse && !self.right_mouse
    }

    pub fn clear(&mut self) {
        self.keys.clear();
        self.left_mouse = false;
        self.right_mouse = false;
    }
}

/// Authorized, time-bounded input intent bound to a specific run, source frame, and geometry epoch.
#[derive(Debug, Clone, Copy)]
pub struct InputIntent {
    pub run_id: u64,
    pub source_frame: u64,
    pub geometry_epoch: u64,
    pub expires_at: Instant,
    pub action: InputAction,
}

/// Single authoritative input controller (Invariant 1: linearized armed gate + 3-step lock-free emergency release).
pub trait InputController: Send + Sync {
    /// Arm the controller for `run_id`.
    fn arm(&self, run_id: u64);

    /// Atomically disarm the controller so all subsequent gated inputs are rejected immediately.
    fn disarm(&self);

    /// Whether the controller is currently armed.
    fn is_armed(&self) -> bool;

    /// Active armed `run_id`, or `0` if disarmed.
    fn active_run_id(&self) -> u64;

    /// Snapshot of the target window state used for intent validation.
    fn live_window_state(&self) -> Result<WindowState, PlatformError>;

    /// Execute one atomic input intent while holding `io_lock` and validating `armed && active_run_id == intent.run_id`
    /// plus live OS window invariants. Must NEVER sleep.
    fn execute_intent(&self, intent: &InputIntent) -> Result<(), PlatformError>;

    /// Atomically reconcile held keys and left/right mouse buttons to `desired` under `io_lock`.
    /// Must NEVER sleep.
    fn set_held_inputs(
        &self,
        run_id: u64,
        geometry_epoch: u64,
        desired: &HeldInputs,
    ) -> Result<(), PlatformError>;

    /// Read the authoritative held-input state.
    fn held_inputs(&self) -> HeldInputs;

    /// 3-step lock-free emergency release:
    /// 1. Atomic `disarm()`;
    /// 2. Unconditionally emit full whitelist KEYUP + LEFTUP + RIGHTUP without taking `io_lock`,
    ///    linearizing with any concurrent in-flight OS syscall window;
    /// 3. `try_lock` `io_lock` (never block) -> clear authoritative held state and emit one more release.
    fn emergency_release_all(&self);

    /// Execute `emergency_release_all` and return elapsed wall time.
    fn emergency_release_all_timed(&self) -> Duration {
        let t0 = Instant::now();
        self.emergency_release_all();
        t0.elapsed()
    }
}

/// Event recorded by `MockInputController` for deterministic verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RecordedInput {
    Action(InputAction),
    SetHeldDiff {
        keys_up: Vec<LogicalKey>,
        keys_down: Vec<LogicalKey>,
        left_change: Option<bool>,
        right_change: Option<bool>,
    },
    EmergencyWhitelistRelease {
        keys: Vec<LogicalKey>,
        left_up: bool,
        right_up: bool,
    },
}

struct MockIoState {
    held: HeldInputs,
}

type MockSendHook = Arc<dyn Fn() + Send + Sync>;
type MockFailPredicate = Arc<dyn Fn(&InputAction) -> bool + Send + Sync>;

/// Thread-safe offline `InputController` implementing the exact same linearized gate,
/// failure-safe state commits, and 3-step lock-free emergency release protocol as `WinInputController`.
pub struct MockInputController {
    gate: LinearizedGate,
    io_lock: Mutex<MockIoState>,
    window: Mutex<WindowState>,
    log: Mutex<Vec<RecordedInput>>,
    emergency_release_count: AtomicU64,
    before_syscall_hook: Mutex<Option<MockSendHook>>,
    during_syscall_hook: Mutex<Option<MockSendHook>>,
    fail_action_predicate: Mutex<Option<MockFailPredicate>>,
    fail_set_held: AtomicBool,
}

impl Default for MockInputController {
    fn default() -> Self {
        Self::new()
    }
}

impl MockInputController {
    pub fn new() -> Self {
        Self::with_window(WindowState {
            hwnd: 1,
            client_origin: [0, 0],
            client_size: [1280, 720],
            is_foreground: true,
            is_minimized: false,
            geometry_epoch: 1,
        })
    }

    pub fn with_window(window: WindowState) -> Self {
        Self {
            gate: LinearizedGate::new(),
            io_lock: Mutex::new(MockIoState {
                held: HeldInputs::empty(),
            }),
            window: Mutex::new(window),
            log: Mutex::new(Vec::new()),
            emergency_release_count: AtomicU64::new(0),
            before_syscall_hook: Mutex::new(None),
            during_syscall_hook: Mutex::new(None),
            fail_action_predicate: Mutex::new(None),
            fail_set_held: AtomicBool::new(false),
        }
    }

    pub fn set_window_state(&self, window: WindowState) {
        *self
            .window
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = window;
    }

    /// Test hook fired under `io_lock` AFTER window/gate validation and BEFORE entering the syscall window.
    pub fn set_before_syscall_hook(&self, hook: Option<MockSendHook>) {
        *self
            .before_syscall_hook
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = hook;
    }

    /// Test hook fired INSIDE the in-flight syscall window.
    pub fn set_during_syscall_hook(&self, hook: Option<MockSendHook>) {
        *self
            .during_syscall_hook
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = hook;
    }

    /// Test helper: simulate OS `SendInput` failure for matching actions.
    pub fn set_fail_action_predicate(&self, pred: Option<MockFailPredicate>) {
        *self
            .fail_action_predicate
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = pred;
    }

    /// Test helper: simulate OS `SendInput` failure on `set_held_inputs`.
    pub fn set_fail_set_held(&self, fail: bool) {
        self.fail_set_held.store(fail, Ordering::SeqCst);
    }

    pub fn recorded(&self) -> Vec<RecordedInput> {
        self.log
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    pub fn clear_recorded(&self) {
        self.log
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clear();
    }

    pub fn emergency_release_count(&self) -> u64 {
        self.emergency_release_count.load(Ordering::SeqCst)
    }

    /// Test helper: acquire `io_lock` and run `f` while holding it (e.g. to verify
    /// `emergency_release_all()` never deadlocks when `io_lock` is already held).
    pub fn with_io_lock_held<R>(&self, f: impl FnOnce() -> R) -> R {
        let _guard = self
            .io_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        f()
    }

    fn emit_whitelist_release_unlocked(&self) {
        self.emergency_release_count.fetch_add(1, Ordering::SeqCst);
        if let Ok(mut log) = self.log.try_lock() {
            log.push(RecordedInput::EmergencyWhitelistRelease {
                keys: LogicalKey::ALL.to_vec(),
                left_up: true,
                right_up: true,
            });
        }
    }

    fn apply_pending_cleanup(&self, guard: &mut MockIoState) {
        if self.gate.take_needs_cleanup() {
            guard.held.clear();
            self.emit_whitelist_release_unlocked();
        }
    }

    fn check_gate_and_window(&self, run_id: u64, geometry_epoch: u64) -> Result<(), PlatformError> {
        if !self.gate.check_armed_for(run_id) {
            return Err(PlatformError::InputDisarmed);
        }
        let win = *self
            .window
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if win.is_minimized {
            return Err(PlatformError::InputRejected("window is minimized".into()));
        }
        if !win.is_foreground {
            return Err(PlatformError::InputRejected(
                "window is not foreground".into(),
            ));
        }
        if !crate::game::is_valid_16_9(win.client_size[0], win.client_size[1]) {
            return Err(PlatformError::InvalidAspectRatio {
                width: win.client_size[0],
                height: win.client_size[1],
            });
        }
        if win.geometry_epoch != geometry_epoch {
            return Err(PlatformError::InputRejected(
                "geometry_epoch mismatch".into(),
            ));
        }
        Ok(())
    }

    fn recover_from_send_failure(&self, guard: &mut MockIoState) {
        self.gate.disarm();
        self.gate.clear_needs_cleanup();
        guard.held.clear();
        self.emit_whitelist_release_unlocked();
    }
}

impl InputController for MockInputController {
    fn arm(&self, run_id: u64) {
        let mut guard = self
            .io_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        self.apply_pending_cleanup(&mut guard);
        self.gate.arm(run_id);
    }

    fn disarm(&self) {
        self.gate.disarm();
    }

    fn is_armed(&self) -> bool {
        self.gate.is_armed()
    }

    fn active_run_id(&self) -> u64 {
        self.gate.active_run_id()
    }

    fn live_window_state(&self) -> Result<WindowState, PlatformError> {
        Ok(*self
            .window
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()))
    }

    fn execute_intent(&self, intent: &InputIntent) -> Result<(), PlatformError> {
        if matches!(intent.action, InputAction::ReleaseAll) {
            self.emergency_release_all();
            return Ok(());
        }
        let mut guard = self
            .io_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        self.apply_pending_cleanup(&mut guard);
        self.check_gate_and_window(intent.run_id, intent.geometry_epoch)?;

        // Fire optional pre-syscall interleaving test hook AFTER check_gate_and_window.
        let before_hook = self
            .before_syscall_hook
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        if let Some(h) = before_hook {
            h();
        }

        // Linearized entry into the single atomic OS send window: fails immediately if disarmed!
        let Some(syscall_guard) = self.gate.try_enter_syscall(intent.run_id) else {
            self.apply_pending_cleanup(&mut guard);
            return Err(PlatformError::InputDisarmed);
        };

        let during_hook = self
            .during_syscall_hook
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        if let Some(h) = during_hook {
            h();
        }

        let should_fail = self
            .fail_action_predicate
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .as_ref()
            .is_some_and(|p| p(&intent.action));

        let send_res = if should_fail {
            Err(PlatformError::Input("simulated SendInput failure".into()))
        } else {
            self.log
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push(RecordedInput::Action(intent.action));
            Ok(())
        };

        drop(syscall_guard);

        if let Err(err) = send_res {
            // Send failed / partial OS state unknown: disarm, reset held state, emit whitelist release.
            self.recover_from_send_failure(&mut guard);
            return Err(err);
        }

        // Commit authoritative state ONLY after confirmed OS send success.
        match intent.action {
            InputAction::MoveAbs(_) | InputAction::MoveRel3d { .. } => {}
            InputAction::MouseLeftDown(_) => {
                guard.held.left_mouse = true;
            }
            InputAction::MouseLeftUp => {
                guard.held.left_mouse = false;
            }
            InputAction::MouseRightDown(_) => {
                guard.held.right_mouse = true;
            }
            InputAction::MouseRightUp => {
                guard.held.right_mouse = false;
            }
            InputAction::KeyDown(k) => {
                guard.held.keys.insert(k);
            }
            InputAction::KeyUp(k) => {
                guard.held.keys.remove(&k);
            }
            InputAction::ReleaseAll => unreachable!(),
        }

        if !self.gate.is_armed() || self.gate.take_needs_cleanup() {
            self.gate.clear_needs_cleanup();
            guard.held.clear();
            self.emit_whitelist_release_unlocked();
            return Err(PlatformError::InputDisarmed);
        }
        Ok(())
    }

    fn set_held_inputs(
        &self,
        run_id: u64,
        geometry_epoch: u64,
        desired: &HeldInputs,
    ) -> Result<(), PlatformError> {
        let mut guard = self
            .io_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        self.apply_pending_cleanup(&mut guard);
        self.check_gate_and_window(run_id, geometry_epoch)?;

        let keys_up: Vec<LogicalKey> = LogicalKey::ALL
            .iter()
            .copied()
            .filter(|k| guard.held.keys.contains(k) && !desired.keys.contains(k))
            .collect();
        let keys_down: Vec<LogicalKey> = LogicalKey::ALL
            .iter()
            .copied()
            .filter(|k| !guard.held.keys.contains(k) && desired.keys.contains(k))
            .collect();
        let left_change =
            (guard.held.left_mouse != desired.left_mouse).then_some(desired.left_mouse);
        let right_change =
            (guard.held.right_mouse != desired.right_mouse).then_some(desired.right_mouse);

        if keys_up.is_empty()
            && keys_down.is_empty()
            && left_change.is_none()
            && right_change.is_none()
        {
            return Ok(());
        }

        let before_hook = self
            .before_syscall_hook
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        if let Some(h) = before_hook {
            h();
        }

        let Some(syscall_guard) = self.gate.try_enter_syscall(run_id) else {
            self.apply_pending_cleanup(&mut guard);
            return Err(PlatformError::InputDisarmed);
        };

        let send_res = if self.fail_set_held.load(Ordering::SeqCst) {
            Err(PlatformError::Input(
                "simulated SendInput batch failure".into(),
            ))
        } else {
            self.log
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push(RecordedInput::SetHeldDiff {
                    keys_up,
                    keys_down,
                    left_change,
                    right_change,
                });
            Ok(())
        };

        drop(syscall_guard);

        if let Err(err) = send_res {
            self.recover_from_send_failure(&mut guard);
            return Err(err);
        }

        guard.held = desired.clone();

        if !self.gate.is_armed() || self.gate.take_needs_cleanup() {
            self.gate.clear_needs_cleanup();
            guard.held.clear();
            self.emit_whitelist_release_unlocked();
            return Err(PlatformError::InputDisarmed);
        }
        Ok(())
    }

    fn held_inputs(&self) -> HeldInputs {
        let mut guard = self
            .io_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        self.apply_pending_cleanup(&mut guard);
        guard.held.clone()
    }

    fn emergency_release_all(&self) {
        // Step 1: Atomically disarm gate so NO new sender can pass `try_enter_syscall`.
        self.gate.disarm();
        self.gate.mark_needs_cleanup();

        // Step 2: Lock-free unconditional full whitelist release.
        self.emit_whitelist_release_unlocked();

        // Linearize against any other thread already mid-syscall before Step 1:
        // wait for that short syscall window to exit, then emit a post-drain whitelist release
        // so the final event before `emergency_release_all()` returns is always a release.
        if self.gate.drain_in_flight_other_thread() {
            self.emit_whitelist_release_unlocked();
        }

        // Step 3: Non-blocking `try_lock` on `io_lock` to clear authoritative held state
        // and emit a follow-up release if the lock is immediately available.
        match self.io_lock.try_lock() {
            Ok(mut guard) => {
                self.gate.clear_needs_cleanup();
                guard.held.clear();
                self.emit_whitelist_release_unlocked();
            }
            Err(TryLockError::Poisoned(poisoned)) => {
                let mut guard = poisoned.into_inner();
                self.gate.clear_needs_cleanup();
                guard.held.clear();
                self.emit_whitelist_release_unlocked();
            }
            Err(TryLockError::WouldBlock) => {
                // Never block (prevents panic-hook deadlocks). `needs_cleanup = true` guarantees
                // the holder or next `io_lock` acquirer clears authoritative held state.
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;

    fn sample_frame(seq: u64, captured_at: Instant) -> Frame {
        Frame {
            seq,
            captured_at,
            system_relative_time_100ns: None,
            geometry_epoch: 1,
            width: 4,
            height: 4,
            bgr: vec![seq as u8; 48],
        }
    }

    #[test]
    fn frame_slot_overwrites_latest_and_satisfies_causal_barrier() {
        let slot = Arc::new(FrameSlot::new());
        let t0 = Instant::now();
        slot.publish(sample_frame(1, t0));
        // Overwrite with seq=2 before reading: slot keeps only latest (no FIFO backlog).
        slot.publish(sample_frame(2, t0));
        assert_eq!(slot.latest().unwrap().seq, 2);

        let barrier_t = Instant::now() + Duration::from_millis(15);
        let slot_bg = Arc::clone(&slot);
        let producer = thread::spawn(move || {
            thread::sleep(Duration::from_millis(25));
            slot_bg.publish(sample_frame(3, Instant::now()));
        });

        let fresh = slot
            .capture_fresh_after(barrier_t, Duration::from_millis(200))
            .expect("should observe fresh frame after barrier");
        assert_eq!(fresh.seq, 3);
        producer.join().unwrap();
    }

    #[test]
    fn frame_slot_wait_after_seq_never_returns_same_frame() {
        let slot = Arc::new(FrameSlot::new());
        let t0 = Instant::now();
        slot.publish(sample_frame(5, t0));

        // Same seq=5 must time out rather than returning seq=5 again.
        let err = slot
            .wait_frame_after_seq(5, Duration::from_millis(15))
            .unwrap_err();
        assert!(matches!(err, PlatformError::FrozenFrame(_)));

        let slot_bg = Arc::clone(&slot);
        let producer = thread::spawn(move || {
            thread::sleep(Duration::from_millis(10));
            slot_bg.publish(sample_frame(6, Instant::now()));
        });
        let next = slot
            .wait_frame_after_seq(5, Duration::from_millis(200))
            .expect("must receive strictly newer seq");
        assert_eq!(next.seq, 6);
        producer.join().unwrap();
    }

    #[test]
    fn frame_slot_detects_freeze_timeout() {
        let slot = FrameSlot::new();
        let err = slot
            .capture_fresh_after(Instant::now(), Duration::from_millis(20))
            .unwrap_err();
        assert!(matches!(err, PlatformError::FrozenFrame(_)));
    }

    #[test]
    fn qpc_capture_timestamp_rejects_backlogged_pre_action_frame() {
        let slot = FrameSlot::new();
        let action_time = Instant::now();
        thread::sleep(Duration::from_millis(10));

        // Simulate a backlogged WGC frame composed 40ms BEFORE dequeuing (30ms before action_time),
        // even though it is dequeued 10ms AFTER action_time.
        let dequeued_at = Instant::now();
        let now_qpc_100ns: i64 = 100_000_000; // 10.0s
        let stale_srt_100ns: i64 = now_qpc_100ns - 400_000; // 40ms earlier
        let stale_captured_at =
            estimate_capture_instant(dequeued_at, now_qpc_100ns, Some(stale_srt_100ns));
        assert!(stale_captured_at < action_time);

        slot.publish(Frame {
            seq: 1,
            captured_at: stale_captured_at,
            system_relative_time_100ns: Some(stale_srt_100ns),
            geometry_epoch: 1,
            width: 4,
            height: 4,
            bgr: vec![0; 48],
        });
        // Backlogged pre-action frame MUST NOT pass capture_fresh_after(action_time).
        assert!(matches!(
            slot.capture_fresh_after(action_time, Duration::from_millis(15)),
            Err(PlatformError::FrozenFrame(_))
        ));

        // Frame composed 2ms before dequeue (8ms AFTER action_time) MUST pass.
        let fresh_dequeued = Instant::now();
        let fresh_qpc_100ns: i64 = 100_500_000;
        let fresh_srt_100ns: i64 = fresh_qpc_100ns - 20_000; // 2ms old
        let fresh_captured_at =
            estimate_capture_instant(fresh_dequeued, fresh_qpc_100ns, Some(fresh_srt_100ns));
        slot.publish(Frame {
            seq: 2,
            captured_at: fresh_captured_at,
            system_relative_time_100ns: Some(fresh_srt_100ns),
            geometry_epoch: 1,
            width: 4,
            height: 4,
            bgr: vec![1; 48],
        });
        let got = slot
            .capture_fresh_after(action_time, Duration::from_millis(50))
            .expect("post-action frame should pass causal barrier");
        assert_eq!(got.seq, 2);
    }

    #[test]
    fn freeze_watchdog_fires_even_when_capture_thread_blocks() {
        let slot = Arc::new(FrameSlot::new());
        let input = Arc::new(MockInputController::new());
        input.arm(9);
        let intent = InputIntent {
            run_id: 9,
            source_frame: 1,
            geometry_epoch: 1,
            expires_at: Instant::now() + Duration::from_secs(1),
            action: InputAction::KeyDown(LogicalKey::MoveForward),
        };
        input.execute_intent(&intent).unwrap();

        let stop = Arc::new(StopSignal::new());
        // No capture thread ever publishes or calls record_frame_arrival (simulates blocked capture).
        let watchdog = FreezeWatchdog::start(
            Duration::from_millis(40),
            Arc::clone(&slot),
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::clone(&stop),
        );

        assert!(
            stop.wait_timeout(Duration::from_millis(400)),
            "watchdog must trigger stop even with zero capture-thread activity"
        );
        assert_eq!(stop.reason(), Some(StopReason::Frozen));
        assert!(!input.is_armed());
        assert!(input.held_inputs().is_empty());
        watchdog.shutdown();
    }

    #[test]
    fn pixel_center_normalization_boundary_values() {
        // 1920x1080 single monitor at origin (0, 0)
        assert_eq!(normalize_virtual_screen_coord(0, 0, 1920), 17);
        assert_eq!(normalize_virtual_screen_coord(1919, 0, 1920), 65518);
        assert_eq!(normalize_virtual_screen_coord(1920, 0, 1920), 65535);
        assert_eq!(normalize_virtual_screen_coord(-50, 0, 1920), 0);
        // 1080 height boundaries
        assert_eq!(normalize_virtual_screen_coord(0, 0, 1080), 30);
        assert_eq!(normalize_virtual_screen_coord(1079, 0, 1080), 65505);
        // Multi-monitor negative virtual screen origin
        assert_eq!(normalize_virtual_screen_coord(-1920, -1920, 3840), 8);
        assert_eq!(normalize_virtual_screen_coord(1919, -1920, 3840), 65527);
        // Degenerate 1px span
        assert_eq!(normalize_virtual_screen_coord(0, 0, 1), 32768);
    }

    #[test]
    fn geometry_state_ignores_pure_translation_and_increments_on_resize_dpi_or_monitor() {
        let state = SharedGeometryState::new();
        let k1 = GeometryKey {
            client_size: [1920, 1080],
            dpi: 120,
            monitor_handle: 10,
        };
        assert_eq!(state.observe(k1), 1);
        assert_eq!(state.observe(k1), 1);

        let k_dpi = GeometryKey { dpi: 96, ..k1 };
        assert_eq!(state.observe(k_dpi), 2);

        let k_mon = GeometryKey {
            monitor_handle: 20,
            ..k_dpi
        };
        assert_eq!(state.observe(k_mon), 3);

        let k_size = GeometryKey {
            client_size: [1280, 720],
            ..k_mon
        };
        assert_eq!(state.observe(k_size), 4);
    }

    #[test]
    fn deterministic_interleaving_blocks_press_after_emergency_release_returns() {
        // Interleaving 1: Sender passes check_gate_and_window, pauses BEFORE syscall window;
        // emergency_release_all() runs to completion; sender resumes -> MUST emit ZERO press events!
        let input = Arc::new(MockInputController::new());
        input.arm(42);

        let reached_before_send = Arc::new(Barrier::new(2));
        let release_sender = Arc::new(Barrier::new(2));
        let b1 = Arc::clone(&reached_before_send);
        let b2 = Arc::clone(&release_sender);
        input.set_before_syscall_hook(Some(Arc::new(move || {
            b1.wait();
            b2.wait();
        })));

        let inp_sender = Arc::clone(&input);
        let sender = thread::spawn(move || {
            let intent = InputIntent {
                run_id: 42,
                source_frame: 1,
                geometry_epoch: 1,
                expires_at: Instant::now() + Duration::from_secs(1),
                action: InputAction::MouseLeftDown(ClientPoint { x: 100, y: 100 }),
            };
            inp_sender.execute_intent(&intent)
        });

        reached_before_send.wait();
        input.emergency_release_all();
        let len_after_estop = input.recorded().len();
        release_sender.wait();

        let res = sender.join().unwrap();
        assert!(matches!(res, Err(PlatformError::InputDisarmed)));
        let events = input.recorded();
        assert!(
            !events
                .iter()
                .any(|e| matches!(e, RecordedInput::Action(InputAction::MouseLeftDown(_)))),
            "no press event may be emitted when emergency_release_all ran before syscall entry"
        );
        assert!(len_after_estop >= 1);
        assert!(input.held_inputs().is_empty());

        // Interleaving 2: Sender is ALREADY inside the syscall window when emergency_release_all starts;
        // emergency_release_all drains the in-flight window and emits a trailing whitelist release,
        // so ZERO press events appear after emergency_release_all returns!
        let input2 = Arc::new(MockInputController::new());
        input2.arm(43);
        let entered_syscall = Arc::new(Barrier::new(2));
        let b_in = Arc::clone(&entered_syscall);
        input2.set_during_syscall_hook(Some(Arc::new(move || {
            b_in.wait();
            thread::sleep(Duration::from_millis(3));
        })));

        let inp2 = Arc::clone(&input2);
        let sender2 = thread::spawn(move || {
            let intent = InputIntent {
                run_id: 43,
                source_frame: 1,
                geometry_epoch: 1,
                expires_at: Instant::now() + Duration::from_secs(1),
                action: InputAction::KeyDown(LogicalKey::MoveForward),
            };
            inp2.execute_intent(&intent)
        });

        entered_syscall.wait();
        input2.emergency_release_all();
        let events_at_return = input2.recorded();
        let _ = sender2.join().unwrap();

        assert!(
            matches!(
                events_at_return.last(),
                Some(RecordedInput::EmergencyWhitelistRelease { .. })
            ),
            "last event before emergency_release_all returns must be EmergencyWhitelistRelease, got {:?}",
            events_at_return
        );
        // Verify no press event was appended after emergency_release_all returned.
        let events_final = input2.recorded();
        assert!(
            !events_final[events_at_return.len()..]
                .iter()
                .any(|e| matches!(e, RecordedInput::Action(_))),
            "no action may be emitted after emergency_release_all returned"
        );
        assert!(input2.held_inputs().is_empty());
    }

    #[test]
    fn send_failure_disarms_resets_held_inputs_and_releases_whitelist() {
        let input = MockInputController::new();
        input.arm(5);
        let down = InputIntent {
            run_id: 5,
            source_frame: 1,
            geometry_epoch: 1,
            expires_at: Instant::now() + Duration::from_secs(1),
            action: InputAction::KeyDown(LogicalKey::MoveForward),
        };
        input.execute_intent(&down).unwrap();
        assert!(input.held_inputs().keys.contains(&LogicalKey::MoveForward));

        // Fail specifically on KeyUp -> controller must disarm, clear held state, and emit whitelist release.
        input.set_fail_action_predicate(Some(Arc::new(|a| matches!(a, InputAction::KeyUp(_)))));
        let up = InputIntent {
            action: InputAction::KeyUp(LogicalKey::MoveForward),
            ..down
        };
        assert!(matches!(input.execute_intent(&up), Err(PlatformError::Input(_))));
        assert!(!input.is_armed());
        assert!(input.held_inputs().is_empty());
        assert!(input.emergency_release_count() >= 1);

        // Fail on set_held_inputs -> must not leave unconfirmed keys recorded in held_inputs.
        input.set_fail_action_predicate(None);
        input.arm(6);
        input.set_fail_set_held(true);
        let desired = HeldInputs::empty()
            .with_key(LogicalKey::Sprint)
            .with_left_mouse(true);
        assert!(matches!(
            input.set_held_inputs(6, 1, &desired),
            Err(PlatformError::Input(_))
        ));
        assert!(!input.is_armed());
        assert!(input.held_inputs().is_empty());
    }

    #[test]
    fn emergency_release_lock_free_path_never_deadlocks_while_io_lock_held() {
        let input = MockInputController::new();
        input.arm(7);
        let intent = InputIntent {
            run_id: 7,
            source_frame: 1,
            geometry_epoch: 1,
            expires_at: Instant::now() + Duration::from_secs(1),
            action: InputAction::KeyDown(LogicalKey::Interact),
        };
        input.execute_intent(&intent).unwrap();

        // Simulate panic hook firing on the same thread while `io_lock` is already held!
        input.with_io_lock_held(|| {
            input.emergency_release_all();
        });

        assert!(!input.is_armed());
        assert!(input.emergency_release_count() >= 1);
        let recorded = input.recorded();
        let has_full_whitelist = recorded.iter().any(|ev| match ev {
            RecordedInput::EmergencyWhitelistRelease {
                keys,
                left_up,
                right_up,
            } => keys.as_slice() == LogicalKey::ALL && *left_up && *right_up,
            _ => false,
        });
        assert!(
            has_full_whitelist,
            "emergency_release_all must emit full LogicalKey::ALL + left/right mouse up"
        );
    }

    #[test]
    fn replay_from_dir_and_mock_clock_deterministic_playback() {
        let tmp = std::env::temp_dir().join(format!(
            "petit_kit_replay_test_{}_{}",
            std::process::id(),
            Instant::now().elapsed().as_nanos()
        ));
        fs::create_dir_all(&tmp).unwrap();

        // Write two 4x4 RGB PNG frames with known colors (R=10,G=20,B=30) and (R=40,G=50,B=60).
        for (name, rgb) in [("f1.png", [10u8, 20, 30]), ("f2.png", [40u8, 50, 60])] {
            let file = File::create(tmp.join(name)).unwrap();
            let mut enc = png::Encoder::new(file, 4, 4);
            enc.set_color(png::ColorType::Rgb);
            enc.set_depth(png::BitDepth::Eight);
            let mut w = enc.write_header().unwrap();
            let mut pixels = Vec::with_capacity(4 * 4 * 3);
            for _ in 0..16 {
                pixels.extend_from_slice(&rgb);
            }
            w.write_image_data(&pixels).unwrap();
        }

        let manifest = ReplayManifest {
            version: 1,
            frames: vec![
                ReplayFrameEntry {
                    file: "f1.png".into(),
                    seq: 10,
                    timestamp_ms: 0,
                    geometry_epoch: 1,
                    system_relative_time_100ns: Some(1_000_000),
                },
                ReplayFrameEntry {
                    file: "f2.png".into(),
                    seq: 11,
                    timestamp_ms: 33,
                    geometry_epoch: 1,
                    system_relative_time_100ns: Some(1_330_000),
                },
            ],
        };
        fs::write(
            tmp.join("manifest.json"),
            serde_json::to_string_pretty(&manifest).unwrap(),
        )
        .unwrap();

        let clock = MockClock::new();
        let src = ReplayFrameSource::from_dir_with_base(&tmp, clock.now()).unwrap();

        // latest_frame() is idempotent
        let a = src.latest_frame().unwrap();
        let b = src.latest_frame().unwrap();
        assert_eq!(a.seq, 10);
        assert_eq!(b.seq, 10);
        // RGB (10, 20, 30) decoded to BGR (30, 20, 10)
        assert_eq!(&a.bgr[0..3], &[30, 20, 10]);
        assert_eq!(a.system_relative_time_100ns, Some(1_000_000));

        // wait_frame_after_seq advances strictly to seq=11
        let next = src
            .wait_frame_after_seq(10, Duration::from_millis(50))
            .unwrap();
        assert_eq!(next.seq, 11);
        assert_eq!(&next.bgr[0..3], &[60, 50, 40]);

        // MockClock advances without wall sleep
        let t0 = clock.now();
        clock.sleep(Duration::from_secs(5));
        assert_eq!(clock.now().saturating_duration_since(t0), Duration::from_secs(5));

        let _ = fs::remove_dir_all(&tmp);
    }
}

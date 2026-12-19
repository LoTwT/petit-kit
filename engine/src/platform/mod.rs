//! Platform abstraction layer (HAL).
//!
//! Enforces Invariants 1, 2, and 3:
//! 1. Race-free armed input gate (`arm`/`disarm` + `io_lock`) and 3-step lock-free
//!    emergency release (`InputController::emergency_release_all`) directly in HAL.
//! 2. Causal frame barrier (`Frame { seq, captured_at, system_relative_time_100ns, geometry_epoch }`),
//!    capacity-1 latest-frame overwrite slot (`FrameSlot`), `wait_frame_after_seq`,
//!    `capture_fresh_after`, and freeze detection.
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
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs::{self, File};
use std::io::BufReader;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, TryLockError};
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
    fn wait_interruptible(&self, stop: &crate::runtime::StopSignal, dur: Duration) -> bool {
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

    fn wait_interruptible(&self, stop: &crate::runtime::StopSignal, dur: Duration) -> bool {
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

/// Single authoritative input controller (Invariant 1: race-free armed gate + 3-step lock-free emergency release).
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
    /// 2. Unconditionally emit full whitelist KEYUP + LEFTUP + RIGHTUP without taking any lock;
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

/// Thread-safe offline `InputController` implementing the exact same atomic gate and 3-step
/// lock-free emergency release protocol as `WinInputController`.
pub struct MockInputController {
    armed: AtomicBool,
    active_run_id: AtomicU64,
    needs_cleanup: AtomicBool,
    io_lock: Mutex<MockIoState>,
    window: Mutex<WindowState>,
    log: Mutex<Vec<RecordedInput>>,
    emergency_release_count: AtomicU64,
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
            armed: AtomicBool::new(false),
            active_run_id: AtomicU64::new(0),
            needs_cleanup: AtomicBool::new(false),
            io_lock: Mutex::new(MockIoState {
                held: HeldInputs::empty(),
            }),
            window: Mutex::new(window),
            log: Mutex::new(Vec::new()),
            emergency_release_count: AtomicU64::new(0),
        }
    }

    pub fn set_window_state(&self, window: WindowState) {
        *self
            .window
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = window;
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
        if self.needs_cleanup.swap(false, Ordering::SeqCst) {
            guard.held.clear();
            self.emit_whitelist_release_unlocked();
        }
    }

    fn check_gate_and_window(&self, run_id: u64, geometry_epoch: u64) -> Result<(), PlatformError> {
        if !self.armed.load(Ordering::SeqCst) || self.active_run_id.load(Ordering::SeqCst) != run_id
        {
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
}

impl InputController for MockInputController {
    fn arm(&self, run_id: u64) {
        let mut guard = self
            .io_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        self.apply_pending_cleanup(&mut guard);
        self.active_run_id.store(run_id, Ordering::SeqCst);
        self.armed.store(true, Ordering::SeqCst);
    }

    fn disarm(&self) {
        self.armed.store(false, Ordering::SeqCst);
        self.active_run_id.store(0, Ordering::SeqCst);
    }

    fn is_armed(&self) -> bool {
        self.armed.load(Ordering::SeqCst)
    }

    fn active_run_id(&self) -> u64 {
        self.active_run_id.load(Ordering::SeqCst)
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
        self.log
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(RecordedInput::Action(intent.action));

        // Close any concurrent disarm window while still holding `io_lock`.
        if !self.armed.load(Ordering::SeqCst) || self.needs_cleanup.load(Ordering::SeqCst) {
            self.needs_cleanup.store(false, Ordering::SeqCst);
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
        let left_change = (guard.held.left_mouse != desired.left_mouse).then_some(desired.left_mouse);
        let right_change =
            (guard.held.right_mouse != desired.right_mouse).then_some(desired.right_mouse);

        guard.held = desired.clone();

        if !keys_up.is_empty()
            || !keys_down.is_empty()
            || left_change.is_some()
            || right_change.is_some()
        {
            self.log
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push(RecordedInput::SetHeldDiff {
                    keys_up,
                    keys_down,
                    left_change,
                    right_change,
                });
        }

        if !self.armed.load(Ordering::SeqCst) || self.needs_cleanup.load(Ordering::SeqCst) {
            self.needs_cleanup.store(false, Ordering::SeqCst);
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
        // Step 1: Atomically disarm gate and mark authoritative state for cleanup.
        self.disarm();
        self.needs_cleanup.store(true, Ordering::SeqCst);

        // Step 2: Lock-free unconditional full whitelist release.
        self.emit_whitelist_release_unlocked();

        // Step 3: Non-blocking `try_lock` on `io_lock` to clear authoritative held state
        // and emit a follow-up release covering any concurrent in-flight input.
        match self.io_lock.try_lock() {
            Ok(mut guard) => {
                self.needs_cleanup.store(false, Ordering::SeqCst);
                guard.held.clear();
                self.emit_whitelist_release_unlocked();
            }
            Err(TryLockError::Poisoned(poisoned)) => {
                let mut guard = poisoned.into_inner();
                self.needs_cleanup.store(false, Ordering::SeqCst);
                guard.held.clear();
                self.emit_whitelist_release_unlocked();
            }
            Err(TryLockError::WouldBlock) => {
                // Another stack frame / thread holds `io_lock`; Step 2 already released OS keys,
                // and `needs_cleanup = true` guarantees the holder or next `io_lock` acquirer
                // clears authoritative held state and re-emits release.
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;
    use std::thread;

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
    fn input_gate_rejects_concurrent_inflight_emits_after_disarm() {
        let input = Arc::new(MockInputController::new());
        input.arm(42);

        let threads = 6usize;
        let start_barrier = Arc::new(Barrier::new(threads + 1));
        let stop_flag = Arc::new(AtomicBool::new(false));
        let post_disarm_accepted = Arc::new(AtomicU64::new(0));
        let disarmed_flag = Arc::new(AtomicBool::new(false));

        let mut handles = Vec::new();
        for _ in 0..threads {
            let inp = Arc::clone(&input);
            let bar = Arc::clone(&start_barrier);
            let stop = Arc::clone(&stop_flag);
            let disarmed = Arc::clone(&disarmed_flag);
            let bad = Arc::clone(&post_disarm_accepted);
            handles.push(thread::spawn(move || {
                bar.wait();
                while !stop.load(Ordering::Relaxed) {
                    let was_disarmed_before = disarmed.load(Ordering::SeqCst);
                    let intent = InputIntent {
                        run_id: 42,
                        source_frame: 1,
                        geometry_epoch: 1,
                        expires_at: Instant::now() + Duration::from_secs(1),
                        action: InputAction::KeyDown(LogicalKey::MoveForward),
                    };
                    let res = inp.execute_intent(&intent);
                    if was_disarmed_before && res.is_ok() {
                        bad.fetch_add(1, Ordering::SeqCst);
                    }
                }
            }));
        }

        start_barrier.wait();
        thread::sleep(Duration::from_millis(5));
        input.emergency_release_all();
        disarmed_flag.store(true, Ordering::SeqCst);
        thread::sleep(Duration::from_millis(10));
        stop_flag.store(true, Ordering::SeqCst);

        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(
            post_disarm_accepted.load(Ordering::SeqCst),
            0,
            "zero intents may succeed after disarm"
        );
        assert!(
            input.held_inputs().is_empty(),
            "held inputs must be cleared after emergency_release_all"
        );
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

//! Platform abstraction layer (HAL).
//!
//! Enforces Invariants 1, 2, and 3:
//! 1. Emergency release (`InputController::emergency_release_all`) runs directly in HAL.
//! 2. Causal frame barrier (`Frame { seq, captured_at, geometry_epoch }`), capacity-1
//!    latest-frame overwrite slot (`FrameSlot`), `capture_fresh_after(t)`, and freeze detection.
//! 3. Timed `InputIntent { run_id, source_frame, geometry_epoch, expires_at, action }`.

pub mod crop;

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
use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};
use thiserror::Error;

/// A captured BGR24 game client frame carrying causal metadata.
#[derive(Debug, Clone)]
pub struct Frame {
    pub seq: u64,
    pub captured_at: Instant,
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

/// Platform-level errors.
#[derive(Debug, Error)]
pub enum PlatformError {
    #[error("window unavailable: {0}")]
    WindowUnavailable(String),
    #[error("display is in HDR mode (white_nits={white_nits:.1}); v1 requires SDR to avoid mis-detecting high-quality ingredients")]
    HdrUnsupported { white_nits: f32 },
    #[error("client area {width}x{height} is not 16:9")]
    InvalidAspectRatio { width: u32, height: u32 },
    #[error("frame stream frozen for >= {0:?}")]
    FrozenFrame(Duration),
    #[error("capture error: {0}")]
    Capture(String),
    #[error("input error: {0}")]
    Input(String),
    #[error("unsupported on this OS (requires Windows 10/11)")]
    UnsupportedOs,
}

/// Capacity-1 latest-frame overwrite slot.
///
/// Producers overwrite the single slot without ever queuing stale frames (no unbounded FIFO).
/// Consumers can request the latest frame or block on `wait_fresh_after(t)` for a causal barrier.
#[derive(Default)]
pub struct FrameSlot {
    inner: Mutex<Option<Arc<Frame>>>,
    cv: Condvar,
}

impl FrameSlot {
    pub fn new() -> Self {
        Self::default()
    }

    /// Overwrite the slot with the newest frame and wake any waiting causal-barrier consumer.
    pub fn publish(&self, frame: Frame) -> Arc<Frame> {
        let arc = Arc::new(frame);
        let mut guard = self.inner.lock().expect("FrameSlot poisoned");
        *guard = Some(Arc::clone(&arc));
        self.cv.notify_all();
        arc
    }

    /// Read the latest frame without waiting.
    pub fn latest(&self) -> Option<Arc<Frame>> {
        self.inner.lock().expect("FrameSlot poisoned").clone()
    }

    /// Wait until a frame with `captured_at >= after` arrives, or return `FrozenFrame` on timeout.
    pub fn capture_fresh_after(
        &self,
        after: Instant,
        timeout: Duration,
    ) -> Result<Arc<Frame>, PlatformError> {
        let deadline = Instant::now() + timeout;
        let mut guard = self.inner.lock().expect("FrameSlot poisoned");
        loop {
            if let Some(ref f) = *guard {
                if f.captured_at >= after {
                    return Ok(Arc::clone(f));
                }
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
                    if f.captured_at >= after {
                        return Ok(Arc::clone(f));
                    }
                }
                return Err(PlatformError::FrozenFrame(timeout));
            }
        }
    }
}

/// Abstract frame source implemented by live Windows WGC and offline `ReplayFrameSource`.
pub trait FrameSource: Send {
    fn latest_frame(&mut self, timeout: Duration) -> Result<Arc<Frame>, PlatformError>;
    fn capture_fresh_after(
        &mut self,
        after: Instant,
        timeout: Duration,
    ) -> Result<Arc<Frame>, PlatformError>;
}

/// Deterministic offline replay frame source for headless testing and Python-vs-Rust parity checks.
pub struct ReplayFrameSource {
    frames: VecDeque<Arc<Frame>>,
}

impl ReplayFrameSource {
    pub fn from_frames(frames: Vec<Frame>) -> Self {
        Self {
            frames: frames.into_iter().map(Arc::new).collect(),
        }
    }

    pub fn remaining(&self) -> usize {
        self.frames.len()
    }
}

impl FrameSource for ReplayFrameSource {
    fn latest_frame(&mut self, timeout: Duration) -> Result<Arc<Frame>, PlatformError> {
        self.frames
            .pop_front()
            .ok_or(PlatformError::FrozenFrame(timeout))
    }

    fn capture_fresh_after(
        &mut self,
        after: Instant,
        timeout: Duration,
    ) -> Result<Arc<Frame>, PlatformError> {
        while let Some(f) = self.frames.pop_front() {
            if f.captured_at >= after {
                return Ok(f);
            }
        }
        Err(PlatformError::FrozenFrame(timeout))
    }
}

/// Concrete low-level input actions permitted by the engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputAction {
    MoveAbs(ClientPoint),
    ClickLeft(ClientPoint),
    ClickRight(ClientPoint),
    MouseLeftDown(ClientPoint),
    MouseLeftUp,
    MoveRel3d { dx: i32, dy: i32 },
    KeyTap { key: LogicalKey, hold_ms: u64 },
    KeyDown(LogicalKey),
    KeyUp(LogicalKey),
    ReleaseAll,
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

/// Single authoritative input controller (Invariant 1: emergency release bypasses all task/UI layers).
pub trait InputController: Send + Sync {
    fn execute(&self, action: InputAction) -> Result<(), PlatformError>;
    /// Immediately release all currently held keyboard keys and mouse buttons.
    /// Must never block on inference, task loops, or UI threads.
    fn emergency_release_all(&self);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    #[test]
    fn frame_slot_overwrites_latest_and_satisfies_causal_barrier() {
        let slot = Arc::new(FrameSlot::new());
        let t0 = Instant::now();
        slot.publish(Frame {
            seq: 1,
            captured_at: t0,
            geometry_epoch: 1,
            width: 4,
            height: 4,
            bgr: vec![0; 48],
        });
        // Overwrite with seq=2 before reading: slot keeps only latest (no FIFO backlog).
        slot.publish(Frame {
            seq: 2,
            captured_at: t0,
            geometry_epoch: 1,
            width: 4,
            height: 4,
            bgr: vec![1; 48],
        });
        assert_eq!(slot.latest().unwrap().seq, 2);

        let barrier_t = Instant::now() + Duration::from_millis(15);
        let slot_bg = Arc::clone(&slot);
        let producer = thread::spawn(move || {
            thread::sleep(Duration::from_millis(25));
            slot_bg.publish(Frame {
                seq: 3,
                captured_at: Instant::now(),
                geometry_epoch: 1,
                width: 4,
                height: 4,
                bgr: vec![2; 48],
            });
        });

        let fresh = slot
            .capture_fresh_after(barrier_t, Duration::from_millis(200))
            .expect("should observe fresh frame after barrier");
        assert_eq!(fresh.seq, 3);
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
}

//! Runtime supervision & safety invariants.
//!
//! - Single-task mutual exclusion (`RunLock`)
//! - Focus-loss / hotkey immediate stop flag
//! - `InputIntent` authorization validator (run_id, geometry_epoch, expiry, window foreground)
//! - Bounded log ring buffer (`LogRing`, ready for thin NSH `recent_logs` polling)
//! - Mandatory UID-masked PNG persistence (`save_uid_masked_png`)

use crate::game::mask_uid_bgr24;
use crate::platform::{Frame, InputIntent, WindowState};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::fs::{self, File};
use std::io::BufWriter;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use thiserror::Error;

/// Maximum number of log entries retained in the bounded in-memory ring.
pub const DEFAULT_LOG_RING_CAPACITY: usize = 512;

#[derive(Debug, Error)]
pub enum RuntimeError {
    #[error("another task is already running")]
    TaskAlreadyRunning,
    #[error("intent rejected: {0}")]
    IntentRejected(&'static str),
    #[error("diagnostic save failed: {0}")]
    DiagnosticIo(String),
}

/// Shared stop token triggered by global OS hotkey, focus loss, or user cancel.
#[derive(Debug, Default)]
pub struct StopSignal {
    stopped: AtomicBool,
    reason: Mutex<Option<String>>,
}

impl StopSignal {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn trigger(&self, reason: impl Into<String>) {
        if !self.stopped.swap(true, Ordering::SeqCst) {
            let mut guard = self.reason.lock().expect("StopSignal reason poisoned");
            *guard = Some(reason.into());
        }
    }

    pub fn is_stopped(&self) -> bool {
        self.stopped.load(Ordering::SeqCst)
    }

    pub fn reason(&self) -> Option<String> {
        self.reason
            .lock()
            .expect("StopSignal reason poisoned")
            .clone()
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
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LogEntry {
    pub seq: u64,
    pub timestamp_ms: u64,
    pub level: String,
    pub message: String,
}

/// Thread-safe bounded ring buffer for runtime logs.
pub struct LogRing {
    cap: usize,
    next_seq: AtomicU64,
    entries: Mutex<VecDeque<LogEntry>>,
}

impl LogRing {
    pub fn new(capacity: usize) -> Arc<Self> {
        let cap = capacity.max(1);
        Arc::new(Self {
            cap,
            next_seq: AtomicU64::new(1),
            entries: Mutex::new(VecDeque::with_capacity(cap)),
        })
    }

    pub fn push(&self, level: &str, message: impl Into<String>) {
        let seq = self.next_seq.fetch_add(1, Ordering::Relaxed);
        let timestamp_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        let mut guard = self.entries.lock().expect("LogRing poisoned");
        if guard.len() >= self.cap {
            guard.pop_front();
        }
        guard.push_back(LogEntry {
            seq,
            timestamp_ms,
            level: level.to_string(),
            message: message.into(),
        });
    }

    pub fn recent(&self, limit: usize) -> Vec<LogEntry> {
        let guard = self.entries.lock().expect("LogRing poisoned");
        let n = limit.min(guard.len());
        guard.iter().skip(guard.len() - n).cloned().collect()
    }
}

/// Persist a BGR24 `Frame` as an RGB PNG with the bottom-right player UID unconditionally blacked out.
/// Returns the masked rectangle and verifies zero non-zero bytes remain inside the UID region.
pub fn save_uid_masked_png(path: &Path, frame: &Frame) -> Result<crate::game::ClientRect, RuntimeError> {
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
    let (_, residual) = crate::vision::probe_metrics::verify_uid_mask_zeroed(
        &bgr_copy,
        frame.width,
        frame.height,
    );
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
    let file = File::create(path)
        .map_err(|e| RuntimeError::DiagnosticIo(format!("create file: {e}")))?;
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
    Ok(masked_rect)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::platform::InputAction;
    use std::time::Duration;

    #[test]
    fn run_lock_enforces_single_task_mutex() {
        let lock = RunLock::new();
        let g1 = lock.try_acquire().expect("first acquire succeeds");
        assert_eq!(g1.run_id(), 1);
        assert!(matches!(
            lock.try_acquire(),
            Err(RuntimeError::TaskAlreadyRunning)
        ));
        drop(g1);
        let g2 = lock.try_acquire().expect("re-acquire after drop succeeds");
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

        stop.trigger("hotkey");
        assert!(validate_intent(&valid, 7, &stop, &win, now).is_err());
    }

    #[test]
    fn log_ring_stays_bounded() {
        let ring = LogRing::new(3);
        for i in 1..=5 {
            ring.push("INFO", format!("msg-{i}"));
        }
        let entries = ring.recent(10);
        assert_eq!(entries.len(), 3);
        assert_eq!(entries[0].message, "msg-3");
        assert_eq!(entries[2].message, "msg-5");
    }
}

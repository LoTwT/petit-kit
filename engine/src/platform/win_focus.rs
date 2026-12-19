//! Independent OS global hotkey thread & foreground focus watcher.
//!
//! Enforces Invariant 1: both global emergency-stop hotkey and focus loss call
//! `InputController::emergency_release_all()` directly on the watcher/hotkey thread
//! without waiting on any task loop, ONNX inference, or UI shell.
//! Neither thread ever joins itself; shutdown is owned externally by `Engine` (via `Drop`).

use crate::platform::win_display::{is_window_foreground, is_window_minimized, is_window_valid};
use crate::platform::InputController;
use crate::runtime::{StopReason, StopSignal};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};
use windows::Win32::Foundation::{LPARAM, WPARAM};
use windows::Win32::System::Threading::GetCurrentThreadId;
use windows::Win32::UI::Input::KeyboardAndMouse::{
    RegisterHotKey, UnregisterHotKey, HOT_KEY_MODIFIERS, MOD_NOREPEAT,
};
use windows::Win32::UI::WindowsAndMessaging::{
    GetMessageW, PostThreadMessageW, MSG, WM_HOTKEY, WM_QUIT,
};

/// Default emergency-stop hotkey: `VK_F10` (`0x79`).
pub const DEFAULT_ESTOP_VK: u32 = 0x79;
const HOTKEY_ID: i32 = 0x504B; // "PK"

/// Telemetry recorded when an emergency stop fires.
#[derive(Debug, Default)]
pub struct EstopMetrics {
    pub release_latency_ns: AtomicU64,
}

impl EstopMetrics {
    pub fn record_ns(&self, ns: u64) {
        let _ = self
            .release_latency_ns
            .compare_exchange(0, ns.max(1), Ordering::SeqCst, Ordering::SeqCst);
    }

    pub fn latency_us(&self) -> Option<f64> {
        let ns = self.release_latency_ns.load(Ordering::SeqCst);
        if ns == 0 {
            None
        } else {
            Some(ns as f64 / 1_000.0)
        }
    }
}

/// Guard owning the dedicated OS hotkey thread and focus-loss watcher thread.
pub struct SafetyGuard {
    shutdown: Arc<AtomicBool>,
    hotkey_tid: u32,
    hotkey_handle: Option<JoinHandle<()>>,
    focus_handle: Option<JoinHandle<()>>,
    metrics: Arc<EstopMetrics>,
}

impl SafetyGuard {
    /// Start the dedicated OS hotkey thread (`vk`, e.g. `DEFAULT_ESTOP_VK`) and optional
    /// foreground focus-loss watcher for `target_hwnd`.
    pub fn start(
        target_hwnd: isize,
        watch_focus: bool,
        hotkey_vk: u32,
        input: Arc<dyn InputController>,
        stop: Arc<StopSignal>,
    ) -> Result<Self, String> {
        let shutdown = Arc::new(AtomicBool::new(false));
        let metrics = Arc::new(EstopMetrics::default());

        let (tx, rx) = std::sync::mpsc::channel::<Result<u32, String>>();
        let hk_input = Arc::clone(&input);
        let hk_stop = Arc::clone(&stop);
        let hk_metrics = Arc::clone(&metrics);
        let hotkey_handle = thread::Builder::new()
            .name("petit-estop-hotkey".into())
            .spawn(move || {
                let tid = unsafe { GetCurrentThreadId() };
                if let Err(e) = unsafe {
                    RegisterHotKey(
                        None,
                        HOTKEY_ID,
                        HOT_KEY_MODIFIERS(MOD_NOREPEAT.0),
                        hotkey_vk,
                    )
                } {
                    let _ = tx.send(Err(format!("RegisterHotKey(vk=0x{hotkey_vk:X}): {e}")));
                    return;
                }
                let _ = tx.send(Ok(tid));

                let mut msg = MSG::default();
                while unsafe { GetMessageW(&mut msg, None, 0, 0) }.as_bool() {
                    if msg.message == WM_HOTKEY && msg.wParam.0 as i32 == HOTKEY_ID {
                        let elapsed = hk_input.emergency_release_all_timed();
                        hk_metrics.record_ns(elapsed.as_nanos() as u64);
                        hk_stop.trigger(StopReason::Hotkey);
                    }
                }
                let _ = unsafe { UnregisterHotKey(None, HOTKEY_ID) };
            })
            .map_err(|e| format!("spawn hotkey thread: {e}"))?;

        let hotkey_tid = rx
            .recv()
            .map_err(|_| "hotkey thread exited unexpectedly".to_string())??;

        let focus_handle = if watch_focus {
            let f_shutdown = Arc::clone(&shutdown);
            let f_input = Arc::clone(&input);
            let f_stop = Arc::clone(&stop);
            let f_metrics = Arc::clone(&metrics);
            Some(
                thread::Builder::new()
                    .name("petit-focus-watcher".into())
                    .spawn(move || {
                        while !f_shutdown.load(Ordering::Relaxed) && !f_stop.is_stopped() {
                            if !is_window_valid(target_hwnd) {
                                let t0 = Instant::now();
                                f_input.emergency_release_all();
                                f_metrics.record_ns(t0.elapsed().as_nanos() as u64);
                                f_stop.trigger(StopReason::WindowClosed);
                                break;
                            }
                            if !is_window_foreground(target_hwnd)
                                || is_window_minimized(target_hwnd)
                            {
                                let t0 = Instant::now();
                                f_input.emergency_release_all();
                                f_metrics.record_ns(t0.elapsed().as_nanos() as u64);
                                f_stop.trigger(StopReason::FocusLost);
                                break;
                            }
                            thread::sleep(Duration::from_millis(5));
                        }
                    })
                    .map_err(|e| format!("spawn focus watcher thread: {e}"))?,
            )
        } else {
            None
        };

        Ok(Self {
            shutdown,
            hotkey_tid,
            hotkey_handle: Some(hotkey_handle),
            focus_handle,
            metrics,
        })
    }

    pub fn metrics(&self) -> Arc<EstopMetrics> {
        Arc::clone(&self.metrics)
    }
}

impl Drop for SafetyGuard {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::SeqCst);
        if self.hotkey_tid != 0 {
            let _ = unsafe { PostThreadMessageW(self.hotkey_tid, WM_QUIT, WPARAM(0), LPARAM(0)) };
        }
        if let Some(h) = self.hotkey_handle.take() {
            if h.thread().id() != thread::current().id() {
                let _ = h.join();
            }
        }
        if let Some(h) = self.focus_handle.take() {
            if h.thread().id() != thread::current().id() {
                let _ = h.join();
            }
        }
    }
}

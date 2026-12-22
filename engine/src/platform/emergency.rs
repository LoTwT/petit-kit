//! Process-level lock-free emergency key/mouse release registry.
//!
//! Designed to be safely called from `std::panic::set_hook` and Windows
//! `SetConsoleCtrlHandler` without ever blocking on a mutex that a panicking
//! thread may already hold.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Once, OnceLock};

/// Process-wide test serialization lock for unit tests that install/trigger global panic hooks
/// or interact with the process-wide emergency release registry.
#[cfg(test)]
pub(crate) static GLOBAL_HOOK_TEST_LOCK: Mutex<()> = Mutex::new(());

#[cfg(test)]
pub(crate) fn lock_global_hook_tests() -> std::sync::MutexGuard<'static, ()> {
    GLOBAL_HOOK_TEST_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

pub type EmergencyCallback = Arc<dyn Fn() + Send + Sync + 'static>;

struct Registry {
    next_id: AtomicU64,
    callbacks: Mutex<Vec<(u64, EmergencyCallback)>>,
}

static REGISTRY: OnceLock<Registry> = OnceLock::new();
static PANIC_HOOK_ONCE: Once = Once::new();
#[cfg(windows)]
static CTRL_HANDLER_ONCE: Once = Once::new();

fn registry() -> &'static Registry {
    REGISTRY.get_or_init(|| Registry {
        next_id: AtomicU64::new(1),
        callbacks: Mutex::new(Vec::new()),
    })
}

/// RAII handle that unregisters a process-level emergency release callback on drop.
pub struct EmergencyReleaseGuard {
    id: u64,
}

impl Drop for EmergencyReleaseGuard {
    fn drop(&mut self) {
        unregister_emergency_release(self.id);
    }
}

/// Register a lock-free emergency release callback that will fire on process panic or Ctrl+C.
pub fn register_emergency_release(cb: EmergencyCallback) -> EmergencyReleaseGuard {
    let reg = registry();
    let id = reg.next_id.fetch_add(1, Ordering::Relaxed);
    let mut guard = reg
        .callbacks
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    guard.push((id, cb));
    EmergencyReleaseGuard { id }
}

fn unregister_emergency_release(id: u64) {
    let reg = registry();
    let mut guard = reg
        .callbacks
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    guard.retain(|(entry_id, _)| *entry_id != id);
}

/// Non-blocking raw OS whitelist release (Windows `SendInput` key-up sweep only; never invokes
/// registered callbacks or blocks on cross-thread drain waits). Safe for bounded quit budgets
/// when no `InputController` handle has been registered yet (e.g. during `Preflight`).
pub fn trigger_raw_whitelist_release_nonblocking() {
    #[cfg(windows)]
    {
        let _ = crate::platform::win_input::send_raw_whitelist_release();
    }
}

/// Return the current number of registered process-level emergency release callbacks.
pub fn registered_emergency_callback_count() -> usize {
    let reg = registry();
    reg.callbacks
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .len()
}

/// Invoke registered process-level emergency release callbacks ONLY, without directly executing
/// raw OS `send_raw_whitelist_release()`.
///
/// Note: already-registered live callbacks themselves (e.g. a live `WinInputController` registered
/// by an active run) may still trigger OS whitelist release when invoked.
///
/// Uses `try_lock` so it never deadlocks; returns the number of callbacks invoked.
pub fn trigger_registered_emergency_callbacks_only() -> usize {
    let reg = registry();
    if let Ok(guard) = reg.callbacks.try_lock() {
        let callbacks: Vec<EmergencyCallback> =
            guard.iter().map(|(_, cb)| Arc::clone(cb)).collect();
        drop(guard);
        let count = callbacks.len();
        for cb in callbacks {
            cb();
        }
        count
    } else {
        0
    }
}

/// Non-blocking process-wide emergency release trigger.
///
/// Uses `try_lock` so it NEVER deadlocks if called from a panic hook while another
/// stack frame on the same thread holds the registry lock. On Windows, unconditionally
/// sends a direct raw `SendInput` whitelist release regardless of registry lock state.
pub fn trigger_process_emergency_release() {
    #[cfg(windows)]
    {
        let _ = crate::platform::win_input::send_raw_whitelist_release();
    }

    let _ = trigger_registered_emergency_callbacks_only();
}

/// Install a process-wide panic hook that triggers `trigger_process_emergency_release()`
/// before chaining to the previously installed panic hook. Safe to call multiple times.
pub fn install_panic_emergency_hook() {
    PANIC_HOOK_ONCE.call_once(|| {
        let prev = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            trigger_process_emergency_release();
            prev(info);
        }));
    });
}

/// Install a Windows `SetConsoleCtrlHandler` callback that triggers lock-free emergency
/// input release on Ctrl+C / Ctrl+Break / Console Close / Shutdown.
#[cfg(windows)]
pub fn install_console_ctrl_emergency_handler() {
    use windows::core::BOOL;
    use windows::Win32::System::Console::SetConsoleCtrlHandler;

    unsafe extern "system" fn handler(_ctrl_type: u32) -> BOOL {
        trigger_process_emergency_release();
        // Return FALSE (0) so default/subsequent handlers still terminate cleanly.
        BOOL(0)
    }

    CTRL_HANDLER_ONCE.call_once(|| {
        let _ = unsafe { SetConsoleCtrlHandler(Some(handler), true) };
    });
}

/// No-op on non-Windows platforms.
#[cfg(not(windows))]
pub fn install_console_ctrl_emergency_handler() {}

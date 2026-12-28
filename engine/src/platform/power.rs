//! Windows active-task display & system keep-awake RAII guard (`SetThreadExecutionState`).
//!
//! Prevents idle display sleep during long-running automation tasks (which would stop WGC
//! capture frames and false-trigger `FreezeWatchdog`), restoring `ES_CONTINUOUS` automatically
//! on normal exit, early error, `SafetyStop`, or panic unwind on the exact owning thread.
//! On non-Windows hosts this provides a zero-side-effect no-op guard.

use std::marker::PhantomData;

/// RAII guard preventing Windows idle system/display sleep for the lifetime of an active task
/// worker thread (`!Send + !Sync` so `acquire` and `Drop` always execute on the same thread).
pub struct DisplayAwakeGuard {
    #[cfg(windows)]
    active: bool,
    #[cfg(test)]
    on_drop: Option<Box<dyn FnOnce()>>,
    _not_send_sync: PhantomData<*mut ()>,
}

impl DisplayAwakeGuard {
    /// Acquire `ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED` on Windows;
    /// zero-side-effect no-op on non-Windows platforms.
    pub fn acquire() -> Self {
        #[cfg(windows)]
        {
            use windows::Win32::System::Power::{
                SetThreadExecutionState, ES_CONTINUOUS, ES_DISPLAY_REQUIRED, ES_SYSTEM_REQUIRED,
            };
            let prev = unsafe {
                SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED)
            };
            let active = prev.0 != 0;
            if !active {
                tracing::warn!(
                    "SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED) returned 0"
                );
            } else {
                tracing::debug!("acquired Windows display & system keep-awake execution state");
            }
            Self {
                active,
                #[cfg(test)]
                on_drop: None,
                _not_send_sync: PhantomData,
            }
        }
        #[cfg(not(windows))]
        {
            Self {
                #[cfg(test)]
                on_drop: None,
                _not_send_sync: PhantomData,
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn acquire_with_test_hooks<F1, F2>(on_acquire: F1, on_drop: F2) -> Self
    where
        F1: FnOnce(),
        F2: FnOnce() + 'static,
    {
        on_acquire();
        Self {
            #[cfg(windows)]
            active: false,
            on_drop: Some(Box::new(on_drop)),
            _not_send_sync: PhantomData,
        }
    }
}

impl Drop for DisplayAwakeGuard {
    fn drop(&mut self) {
        #[cfg(test)]
        if let Some(cb) = self.on_drop.take() {
            cb();
        }
        #[cfg(windows)]
        if self.active {
            use windows::Win32::System::Power::{SetThreadExecutionState, ES_CONTINUOUS};
            let prev = unsafe { SetThreadExecutionState(ES_CONTINUOUS) };
            if prev.0 == 0 {
                tracing::warn!("SetThreadExecutionState(ES_CONTINUOUS) restore returned 0");
            } else {
                tracing::debug!("restored Windows thread execution state to ES_CONTINUOUS");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::DisplayAwakeGuard;
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    #[test]
    fn display_awake_guard_acquires_and_restores_on_drop_and_panic_unwind() {
        let acquired = Arc::new(AtomicUsize::new(0));
        let released = Arc::new(AtomicUsize::new(0));

        // 1. Normal scope exit restores once.
        {
            let a = Arc::clone(&acquired);
            let r = Arc::clone(&released);
            let _g = DisplayAwakeGuard::acquire_with_test_hooks(
                move || {
                    a.fetch_add(1, Ordering::SeqCst);
                },
                move || {
                    r.fetch_add(1, Ordering::SeqCst);
                },
            );
            assert_eq!(acquired.load(Ordering::SeqCst), 1);
            assert_eq!(released.load(Ordering::SeqCst), 0);
        }
        assert_eq!(released.load(Ordering::SeqCst), 1);

        // 2. Panic unwind still restores cleanly.
        let a = Arc::clone(&acquired);
        let r = Arc::clone(&released);
        let res = catch_unwind(AssertUnwindSafe(|| {
            let _g = DisplayAwakeGuard::acquire_with_test_hooks(
                move || {
                    a.fetch_add(1, Ordering::SeqCst);
                },
                move || {
                    r.fetch_add(1, Ordering::SeqCst);
                },
            );
            panic!("simulated worker panic");
        }));
        assert!(res.is_err());
        assert_eq!(acquired.load(Ordering::SeqCst), 2);
        assert_eq!(released.load(Ordering::SeqCst), 2);

        // 3. Direct OS/no-op constructor & Drop never panics.
        let _real = DisplayAwakeGuard::acquire();
    }
}

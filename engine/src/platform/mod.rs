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
pub mod power;
pub mod win_overlay;

pub use power::DisplayAwakeGuard;
pub use win_overlay::OverlayController;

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
use std::cell::Cell;
use std::collections::HashSet;
use std::fs::{self, File};
use std::io::BufReader;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, TryLockError, Weak};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};
use thiserror::Error;

/// Minimum key/click hold pulse duration (70 ms ≈ 2+ frames at 32 fps) to avoid Unity frame-polling misses.
pub const MIN_KEY_PULSE_MS: u64 = 70;

/// Maximum compositor-to-dequeue age considered reliable for WGC QPC timestamp conversion.
pub const MAX_RELIABLE_CAPTURE_AGE: Duration = Duration::from_secs(5);

/// Maximum future skew tolerated when WGC `SystemRelativeTime` (DWM compositor predicted
/// presentation time) slightly leads `QueryPerformanceCounter` at dequeue (`50 ms` = `500_000`
/// in 100ns ticks). Larger negative deltas fail closed as unreliable.
pub const MAX_FUTURE_CAPTURE_SKEW: Duration = Duration::from_millis(50);

/// Default bounded join timeout when tearing down capture threads that may block in OS/GPU drivers.
pub const DEFAULT_CAPTURE_SHUTDOWN_TIMEOUT: Duration = Duration::from_millis(500);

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

/// Physical screen-space rectangle using Win32 half-open `[left, right) × [top, bottom)` semantics
/// (shared by `GetClientRect`, `MONITORINFO::rcWork`, and `GetClipCursor`/`ClipCursor`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScreenRect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

/// Safe inset (`4 px`) applied inside `client_rect ∩ monitor_work_rect` for R6 cursor confinement.
pub const SAFE_CURSOR_INSET_PX: i32 = 4;

/// Compute the safe cursor confinement rectangle `inset(client_rect ∩ monitor_work_rect, inset_px)`.
///
/// Returns `None` if the intersection after applying `inset_px` has width or height `< 16 px`
/// (e.g., off-screen, minimized, or degenerate window).
pub fn compute_safe_cursor_rect(
    client_rect: ScreenRect,
    monitor_work_rect: ScreenRect,
    inset_px: i32,
) -> Option<ScreenRect> {
    let inset = inset_px.max(0);
    let left = client_rect.left.max(monitor_work_rect.left).saturating_add(inset);
    let top = client_rect.top.max(monitor_work_rect.top).saturating_add(inset);
    let right = client_rect.right.min(monitor_work_rect.right).saturating_sub(inset);
    let bottom = client_rect.bottom.min(monitor_work_rect.bottom).saturating_sub(inset);
    if right - left < 16 || bottom - top < 16 {
        return None;
    }
    Some(ScreenRect {
        left,
        top,
        right,
        bottom,
    })
}

/// Closed-interval check whether an existing OS clip rectangle (`GetClipCursor`) is already
/// confined inside `safe_rect` (R6 Invariant 1).
///
/// Uses closed-interval `<=` comparisons so Unity's `0×0` or `1×1` `CursorLockMode.Locked`
/// center clip rectangle is recognized as already confined, preventing `WinInputController`
/// from ever touching `SetCursorPos` or `ClipCursor` when the game already locks the pointer.
pub fn is_clip_already_confined(current_clip: ScreenRect, safe_rect: ScreenRect) -> bool {
    if current_clip.left > current_clip.right || current_clip.top > current_clip.bottom {
        return false;
    }
    current_clip.left >= safe_rect.left
        && current_clip.top >= safe_rect.top
        && current_clip.right <= safe_rect.right
        && current_clip.bottom <= safe_rect.bottom
}

/// Returns `true` when physical screen point `pt` lies inside half-open `rect`.
pub fn is_point_inside_rect(pt: [i32; 2], rect: ScreenRect) -> bool {
    pt[0] >= rect.left && pt[0] < rect.right && pt[1] >= rect.top && pt[1] < rect.bottom
}

/// Safe in-client cursor anchor `(0.35 * W, 0.55 * H)` used only when the OS cursor is
/// unconfined and currently outside `safe_rect` prior to a 3D `MoveRel3d` or initial mouse hold.
pub fn safe_cursor_anchor(safe_rect: ScreenRect) -> [i32; 2] {
    let w = i64::from(safe_rect.right - safe_rect.left).max(1);
    let h = i64::from(safe_rect.bottom - safe_rect.top).max(1);
    let x = (i64::from(safe_rect.left) + (w * 35) / 100)
        .clamp(i64::from(safe_rect.left), i64::from(safe_rect.right - 1)) as i32;
    let y = (i64::from(safe_rect.top) + (h * 55) / 100)
        .clamp(i64::from(safe_rect.top), i64::from(safe_rect.bottom - 1)) as i32;
    [x, y]
}

/// Convert a WGC `SystemRelativeTime` (100ns QPC ticks) into a monotonic `Instant` aligned to
/// `dequeued_at` by subtracting the compositor-to-dequeue age `(now_qpc_100ns - system_relative_time_100ns)`.
///
/// Tolerates slight DWM compositor predicted presentation lead up to [`MAX_FUTURE_CAPTURE_SKEW`]
/// (`50 ms`, i.e. `-500_000 <= delta_100ns < 0`), clamping age to `Duration::ZERO` so reliable
/// frames on high-refresh-rate displays are not rejected. Returns `None` if either timestamp is
/// missing, negative drift exceeds `MAX_FUTURE_CAPTURE_SKEW`, or positive age exceeds
/// [`MAX_RELIABLE_CAPTURE_AGE`] (`5 s`). Callers mark such frames `captured_at_reliable = false`
/// so `capture_fresh_after` never accepts unverified backlogged frames.
pub fn estimate_capture_instant(
    dequeued_at: Instant,
    now_qpc_100ns: Option<i64>,
    system_relative_time_100ns: Option<i64>,
) -> Option<Instant> {
    let now_qpc = now_qpc_100ns?;
    let srt = system_relative_time_100ns?;
    let delta_100ns = now_qpc.checked_sub(srt)?;
    if delta_100ns < 0 {
        let max_future_100ns = (MAX_FUTURE_CAPTURE_SKEW.as_nanos() / 100) as i64;
        if delta_100ns >= -max_future_100ns {
            return Some(dequeued_at);
        }
        return None;
    }
    let age_ns = (delta_100ns as u64).checked_mul(100)?;
    let age = Duration::from_nanos(age_ns);
    if age > MAX_RELIABLE_CAPTURE_AGE {
        return None;
    }
    dequeued_at.checked_sub(age)
}

const ARMED_BIT: u64 = 1 << 63;
const IN_FLIGHT_MASK: u64 = !ARMED_BIT;

thread_local! {
    /// Depth of active OS syscall windows on the current thread.
    /// Prevents a same-thread panic hook from waiting on itself during emergency release.
    static IN_SYSCALL_THIS_THREAD: Cell<usize> = const { Cell::new(0) };
}

/// Outcome of an ownership-checked global whitelist release attempt.
#[derive(Debug)]
pub(crate) enum ReleaseAttempt {
    /// Active owner confirmed and full OS whitelist release succeeded.
    Released,
    /// Active owner confirmed, but OS whitelist release failed (caller must NOT mark clean).
    Failed(PlatformError),
    /// Ownership has already moved to a newer generation; no OS release was emitted.
    StaleOwner,
}

/// Lock-free RAII guard tracking an in-flight OS input or whitelist release operation
/// owned by a verified generation.
pub(crate) struct OwnershipOpGuard<'a> {
    ownership: &'a InputOwnership,
}

impl Drop for OwnershipOpGuard<'_> {
    fn drop(&mut self) {
        self.ownership.in_flight_ops.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Purely atomic, lock-free input-queue ownership arbiter (zero `RwLock` / `Mutex`).
///
/// Protocol:
/// - Both normal OS send paths (`execute_intent`, `set_held_inputs`) and emergency/drop
///   whitelist release paths enter via `try_enter_op(my_gen)`:
///   1. `in_flight_ops.fetch_add(1, SeqCst)` (decremented on guard drop);
///   2. Check `active_gen.load(SeqCst) == my_gen`; if stale, drop guard and abort without
///      issuing any OS `SendInput`;
///   3. Otherwise issue OS `SendInput` completely lock-free (emergency release can never
///      block behind any write lock or handover thread).
/// - `claim_next_generation()` (called only on startup/arm, never on the emergency path):
///   1. `let new_gen = active_gen.fetch_add(1, SeqCst) + 1` (immediately invalidates every
///      older generation for both normal sends and releases);
///   2. Spin/yield until `in_flight_ops.load(SeqCst) == 0` so any already-started OS call
///      from an older generation completes before the new generation begins.
pub struct InputOwnership {
    active_gen: AtomicU64,
    in_flight_ops: AtomicUsize,
}

impl Default for InputOwnership {
    fn default() -> Self {
        Self::new()
    }
}

impl InputOwnership {
    pub fn new() -> Self {
        Self {
            active_gen: AtomicU64::new(0),
            in_flight_ops: AtomicUsize::new(0),
        }
    }

    /// Process-global ownership arbiter used by `WinInputController` and `WinEngineBackend`.
    pub fn global() -> &'static Arc<Self> {
        static GLOBAL: OnceLock<Arc<InputOwnership>> = OnceLock::new();
        GLOBAL.get_or_init(|| Arc::new(InputOwnership::new()))
    }

    /// Advance to a fresh monotonic generation and wait lock-free until all in-flight OS
    /// operations from older generations have drained (`in_flight_ops == 0`).
    /// Never called on the emergency release path.
    pub fn claim_next_generation(&self) -> u64 {
        let new_gen = self.active_gen.fetch_add(1, Ordering::SeqCst) + 1;
        let mut spins: u32 = 0;
        while self.in_flight_ops.load(Ordering::SeqCst) != 0 {
            if spins < 64 {
                std::hint::spin_loop();
                spins += 1;
            } else {
                thread::yield_now();
            }
        }
        new_gen
    }

    /// Atomically claim a fresh generation and execute a preflight residual-key release
    /// under lock-free ownership verification.
    pub fn claim_and_release(
        &self,
        release_fn: impl FnOnce() -> Result<(), PlatformError>,
    ) -> Result<(), PlatformError> {
        let gen_token = self.claim_next_generation();
        match self.emit_release_if_owner(gen_token, release_fn) {
            ReleaseAttempt::Released => Ok(()),
            ReleaseAttempt::Failed(err) => Err(err),
            ReleaseAttempt::StaleOwner => Err(PlatformError::Input(
                "input ownership superseded during residual release".into(),
            )),
        }
    }

    pub fn current_gen(&self) -> u64 {
        self.active_gen.load(Ordering::SeqCst)
    }

    /// Lock-free atomic entry guard for any OS send or whitelist release belonging to `owner_gen`.
    /// Uses `SeqCst` store-then-load symmetry with `claim_next_generation()` so it is impossible
    /// for a stale op to enter while `claim_next_generation()` observes `in_flight_ops == 0`.
    pub(crate) fn try_enter_op(&self, owner_gen: u64) -> Option<OwnershipOpGuard<'_>> {
        if owner_gen == 0 {
            return None;
        }
        self.in_flight_ops.fetch_add(1, Ordering::SeqCst);
        let guard = OwnershipOpGuard { ownership: self };
        if self.active_gen.load(Ordering::SeqCst) != owner_gen {
            return None;
        }
        Some(guard)
    }

    /// Execute `release_fn` lock-free ONLY if `owner_gen` matches the current active generation.
    pub(crate) fn emit_release_if_owner(
        &self,
        owner_gen: u64,
        release_fn: impl FnOnce() -> Result<(), PlatformError>,
    ) -> ReleaseAttempt {
        let Some(_op_guard) = self.try_enter_op(owner_gen) else {
            return ReleaseAttempt::StaleOwner;
        };
        match release_fn() {
            Ok(()) => ReleaseAttempt::Released,
            Err(err) => ReleaseAttempt::Failed(err),
        }
    }
}

/// Lock-free linearization gate shared by `WinInputController` and `MockInputController`.
///
/// Guarantees:
/// - Once `disarm()` clears `ARMED_BIT`, no sender can pass `try_enter_syscall()` to start a new OS input.
/// - Any sender ALREADY inside the single OS syscall window before `disarm()` is tracked in `IN_FLIGHT_MASK`;
///   for any other thread (`!IN_SYSCALL_THIS_THREAD`), `drain_in_flight_other_thread()` waits on a `Condvar`
///   with NO timeout truncation until `in_flight == 0` so the trailing lock-free whitelist release is strictly
///   ordered AFTER every in-flight press and ZERO presses can occur after `emergency_release_all()` returns.
pub(crate) struct LinearizedGate {
    state: AtomicU64,
    active_run_id: AtomicU64,
    needs_cleanup: AtomicBool,
    needs_release_on_drop: AtomicBool,
    drain_waiters: AtomicUsize,
    drain_mu: Mutex<()>,
    drain_cv: Condvar,
}

pub(crate) struct SyscallWindowGuard<'a> {
    gate: &'a LinearizedGate,
}

impl Drop for SyscallWindowGuard<'_> {
    fn drop(&mut self) {
        IN_SYSCALL_THIS_THREAD.with(|depth| {
            depth.set(depth.get().saturating_sub(1));
        });
        let prev = self.gate.state.fetch_sub(1, Ordering::SeqCst);
        if (prev & IN_FLIGHT_MASK) == 1 && self.gate.drain_waiters.load(Ordering::SeqCst) > 0 {
            let _guard = self
                .gate
                .drain_mu
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            self.gate.drain_cv.notify_all();
        }
    }
}

impl LinearizedGate {
    pub(crate) fn new() -> Self {
        Self {
            state: AtomicU64::new(0),
            active_run_id: AtomicU64::new(0),
            needs_cleanup: AtomicBool::new(false),
            needs_release_on_drop: AtomicBool::new(false),
            drain_waiters: AtomicUsize::new(0),
            drain_mu: Mutex::new(()),
            drain_cv: Condvar::new(),
        }
    }

    /// Arm the gate for `run_id`. Caller must hold `io_lock`.
    pub(crate) fn arm(&self, run_id: u64) {
        self.needs_release_on_drop.store(true, Ordering::SeqCst);
        self.active_run_id.store(run_id, Ordering::SeqCst);
        self.state.fetch_or(ARMED_BIT, Ordering::SeqCst);
    }

    /// Atomically disarm the gate and clear `active_run_id`. Lock-free.
    pub(crate) fn disarm(&self) {
        self.state.fetch_and(!ARMED_BIT, Ordering::SeqCst);
        self.active_run_id.store(0, Ordering::SeqCst);
    }

    pub(crate) fn mark_released_cleanly(&self) {
        if !self.is_armed() {
            self.needs_release_on_drop.store(false, Ordering::SeqCst);
        }
    }

    pub(crate) fn needs_release_on_drop(&self) -> bool {
        self.needs_release_on_drop.load(Ordering::SeqCst)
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

    /// Read-only inspection of the `needs_cleanup` dirty flag without consuming it.
    #[cfg(test)]
    pub(crate) fn has_pending_cleanup(&self) -> bool {
        self.needs_cleanup.load(Ordering::SeqCst)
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
                IN_SYSCALL_THIS_THREAD.with(|depth| {
                    depth.set(depth.get().saturating_add(1));
                });
                return Some(SyscallWindowGuard { gate: self });
            }
        }
    }

    /// Wait on `drain_cv` until all OTHER threads already inside the OS syscall window exit
    /// (`in_flight == 0`), with no timeout truncation.
    ///
    /// Returns `true` when it is safe and required to emit an unconditional trailing whitelist
    /// release (i.e., caller is NOT a same-thread panic hook currently inside the syscall window).
    /// Returns `false` ONLY if the current thread itself is inside the syscall window.
    pub(crate) fn drain_in_flight_other_thread(&self) -> bool {
        matches!(
            self.drain_in_flight_other_thread_opt(None),
            DrainOutcome::Drained
        )
    }

    /// Bounded variant of `drain_in_flight_other_thread` waiting at most until `deadline`.
    pub(crate) fn drain_in_flight_other_thread_until(&self, deadline: Instant) -> DrainOutcome {
        self.drain_in_flight_other_thread_opt(Some(deadline))
    }

    fn drain_in_flight_other_thread_opt(&self, deadline: Option<Instant>) -> DrainOutcome {
        if IN_SYSCALL_THIS_THREAD.with(|depth| depth.get() > 0) {
            return DrainOutcome::SameThread;
        }
        if (self.state.load(Ordering::SeqCst) & IN_FLIGHT_MASK) != 0 {
            self.drain_waiters.fetch_add(1, Ordering::SeqCst);
            let mut guard = self
                .drain_mu
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let mut timed_out = false;
            while (self.state.load(Ordering::SeqCst) & IN_FLIGHT_MASK) != 0 {
                match deadline {
                    None => {
                        guard = self
                            .drain_cv
                            .wait(guard)
                            .unwrap_or_else(|poisoned| poisoned.into_inner());
                    }
                    Some(dl) => {
                        let now = Instant::now();
                        if now >= dl {
                            timed_out = true;
                            break;
                        }
                        let remain = dl.saturating_duration_since(now);
                        let (next_guard, _) = self
                            .drain_cv
                            .wait_timeout(guard, remain)
                            .unwrap_or_else(|poisoned| poisoned.into_inner());
                        guard = next_guard;
                    }
                }
            }
            drop(guard);
            self.drain_waiters.fetch_sub(1, Ordering::SeqCst);
            if timed_out && (self.state.load(Ordering::SeqCst) & IN_FLIGHT_MASK) != 0 {
                return DrainOutcome::TimedOut;
            }
        }
        DrainOutcome::Drained
    }
}

/// Outcome of draining cross-thread in-flight OS input syscalls.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DrainOutcome {
    /// All other threads have exited the syscall window; trailing whitelist release is required.
    Drained,
    /// Current thread itself is inside the syscall window; skip self-wait.
    SameThread,
    /// Deadline elapsed while another thread remained inside the syscall window.
    TimedOut,
}

/// Thread handle supporting bounded-timeout join so a thread blocked inside an OS/GPU call
/// never hangs `Engine::stop()` or `Drop` indefinitely.
pub struct BoundedThreadHandle {
    exited: Arc<(Mutex<bool>, Condvar)>,
    handle: Mutex<Option<JoinHandle<()>>>,
    /// Set once a bounded join times out and detaches the thread, so subsequent `join_bounded()`
    /// calls (e.g. `WgcFrameSource::drop()` after `WgcFrameSource::shutdown()`) return immediately
    /// instead of sleeping another full timeout window (R2.1).
    detached: AtomicBool,
}

/// RAII signal dropped at thread exit (including on panic) to wake bounded joiners.
pub struct ThreadExitSignal {
    exited: Arc<(Mutex<bool>, Condvar)>,
}

impl Drop for ThreadExitSignal {
    fn drop(&mut self) {
        let mut done = self
            .exited
            .0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *done = true;
        self.exited.1.notify_all();
    }
}

impl BoundedThreadHandle {
    /// Create a matched `(exited_signal, factory)` pair for wrapping a spawned thread.
    pub fn spawn(
        name: impl Into<String>,
        f: impl FnOnce() + Send + 'static,
    ) -> std::io::Result<Self> {
        let exited = Arc::new((Mutex::new(false), Condvar::new()));
        let sig = ThreadExitSignal {
            exited: Arc::clone(&exited),
        };
        let handle = thread::Builder::new().name(name.into()).spawn(move || {
            let _exit_sig = sig;
            f();
        })?;
        Ok(Self {
            exited,
            handle: Mutex::new(Some(handle)),
            detached: AtomicBool::new(false),
        })
    }

    /// Wait up to `timeout` for the thread to finish; if it exits in time, joins cleanly and
    /// returns `true`. If it remains blocked past `timeout`, detaches without blocking and
    /// returns `false`. Idempotent: once detached, subsequent calls return immediately without
    /// waiting another `timeout` window.
    pub fn join_bounded(&self, timeout: Duration) -> bool {
        if self.detached.load(Ordering::Acquire) {
            return *self
                .exited
                .0
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }

        let deadline = Instant::now() + timeout;
        let finished = {
            let mut done = self
                .exited
                .0
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            while !*done {
                let now = Instant::now();
                if now >= deadline {
                    break;
                }
                let remain = deadline.saturating_duration_since(now);
                let (new_done, _) = self
                    .exited
                    .1
                    .wait_timeout(done, remain)
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                done = new_done;
            }
            *done
        };

        let handle = self
            .handle
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take();

        if finished {
            if let Some(h) = handle {
                if h.thread().id() != thread::current().id() {
                    let _ = h.join();
                }
            }
            true
        } else {
            // Detach blocked thread so `stop()` / `Drop` never hangs permanently or waits twice.
            self.detached.store(true, Ordering::Release);
            drop(handle);
            false
        }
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
    /// Start an independent freeze watchdog holding only a `Weak<dyn InputController>` so it
    /// never extends the lifetime of an old controller across run generations.
    /// Closes `slot` on ANY exit (freeze, external stop, or shutdown) so frame waiters wake promptly.
    pub fn start(
        freeze_threshold: Duration,
        slot: Arc<FrameSlot>,
        input: Weak<dyn InputController>,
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
                        if !t_shutdown.load(Ordering::Acquire) {
                            if let Some(inp) = input.upgrade() {
                                inp.emergency_release_all();
                            }
                            stop.trigger(StopReason::Frozen);
                        }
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
                // Always close `slot` on any exit (freeze, user stop, hotkey/focus loss, or shutdown)
                // so a worker thread waiting on `FrameSlot` wakes immediately.
                slot.close();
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
    /// Whether `captured_at` is backed by a verified compositor/capture timestamp (not a raw dequeue fallback).
    /// Strict causal `capture_fresh_after` rejects frames with `captured_at_reliable == false`.
    pub captured_at_reliable: bool,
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
    #[error("replay loading cancelled")]
    ReplayCancelled,
    #[error("unsupported on this OS (requires Windows 10/11)")]
    UnsupportedOs,
}

/// Lightweight monotonic + wall-clock abstraction for deterministic offline testing.
pub trait Clock: Send + Sync {
    fn now(&self) -> Instant;
    fn sleep(&self, dur: Duration);

    /// Current Unix wall-clock timestamp in milliseconds (used by daily fishing ledger rollover
    /// and live telemetry timestamps). `MockClock` overrides this to advance deterministically
    /// alongside virtual monotonic time.
    fn system_time_ms(&self) -> u64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0)
    }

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

/// Deterministic mock clock whose virtual monotonic and wall-clock times advance together
/// immediately on `advance()` / `sleep()`.
pub struct MockClock {
    base: Instant,
    offset_ns: AtomicU64,
    base_system_time_ms: AtomicU64,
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
        let now_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        Self {
            base,
            offset_ns: AtomicU64::new(0),
            base_system_time_ms: AtomicU64::new(now_ms),
        }
    }

    /// Construct a deterministic `MockClock` anchored at a fixed Unix wall-clock timestamp `ms`.
    pub fn with_system_time_ms(base_system_time_ms: u64) -> Self {
        Self {
            base: Instant::now(),
            offset_ns: AtomicU64::new(0),
            base_system_time_ms: AtomicU64::new(base_system_time_ms),
        }
    }

    /// Override the base Unix wall-clock timestamp (virtual `offset_ns` continues to add on top).
    pub fn set_system_time_ms(&self, base_system_time_ms: u64) {
        self.base_system_time_ms
            .store(base_system_time_ms, Ordering::SeqCst);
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

    fn system_time_ms(&self) -> u64 {
        let elapsed_ms = self.elapsed_since_base().as_millis().min(u128::from(u64::MAX)) as u64;
        self.base_system_time_ms
            .load(Ordering::SeqCst)
            .saturating_add(elapsed_ms)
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

    /// Wait until a reliable frame strictly newer than `after`
    /// (`captured_at_reliable && captured_at > after`) arrives, or return `FrozenFrame` on timeout.
    pub fn capture_fresh_after(
        &self,
        after: Instant,
        timeout: Duration,
    ) -> Result<Arc<Frame>, PlatformError> {
        let deadline = Instant::now() + timeout;
        let mut guard = self.inner.lock().expect("FrameSlot poisoned");
        let log_frozen = |latest: Option<(u64, bool, Instant)>, closed: bool| {
            let now = Instant::now();
            let signed_age_ms = |ts: Instant| -> i64 {
                if now >= ts {
                    now.duration_since(ts).as_millis() as i64
                } else {
                    -(ts.duration_since(now).as_millis() as i64)
                }
            };
            tracing::warn!(
                timeout_ms = timeout.as_millis() as u64,
                slot_closed = closed,
                latest_seq = latest.map(|(seq, _, _)| seq),
                latest_reliable = latest.map(|(_, reliable, _)| reliable),
                latest_age_ms = latest.map(|(_, _, ts)| signed_age_ms(ts)),
                after_age_ms = signed_age_ms(after),
                "FrameSlot::capture_fresh_after returning FrozenFrame"
            );
        };
        loop {
            if let Some(ref f) = *guard {
                if f.captured_at_reliable && f.captured_at > after {
                    return Ok(Arc::clone(f));
                }
            }
            if self.closed.load(Ordering::SeqCst) {
                let snap = guard
                    .as_ref()
                    .map(|f| (f.seq, f.captured_at_reliable, f.captured_at));
                drop(guard);
                log_frozen(snap, true);
                return Err(PlatformError::FrozenFrame(timeout));
            }
            let now = Instant::now();
            if now >= deadline {
                let snap = guard
                    .as_ref()
                    .map(|f| (f.seq, f.captured_at_reliable, f.captured_at));
                drop(guard);
                log_frozen(snap, false);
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
                    if f.captured_at_reliable && f.captured_at > after {
                        return Ok(Arc::clone(f));
                    }
                }
                let snap = guard
                    .as_ref()
                    .map(|f| (f.seq, f.captured_at_reliable, f.captured_at));
                let closed = self.closed.load(Ordering::SeqCst);
                drop(guard);
                log_frozen(snap, closed);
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

    /// Immediately wake any consumer blocked in `wait_frame_after_seq` / `capture_fresh_after`
    /// when a run stops (e.g., user stop, hotkey, focus loss, or freeze).
    fn close(&self) {}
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

    fn close(&self) {
        FrameSlot::close(self);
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
        let never_cancel = AtomicBool::new(false);
        Self::from_dir_with_cancel(dir, base_time, &never_cancel)
    }

    /// Load a PNG sequence from `dir/manifest.json` anchored to `base_time`, checking `cancel`
    /// before reading the manifest and before decoding each frame so Ctrl+C stops preloading immediately.
    pub fn from_dir_with_cancel(
        dir: &Path,
        base_time: Instant,
        cancel: &AtomicBool,
    ) -> Result<Self, PlatformError> {
        Self::from_dir_with_cancel_hook(dir, base_time, cancel, |_| {})
    }

    fn from_dir_with_cancel_hook(
        dir: &Path,
        base_time: Instant,
        cancel: &AtomicBool,
        mut on_decoded: impl FnMut(usize),
    ) -> Result<Self, PlatformError> {
        if cancel.load(Ordering::Acquire) {
            return Err(PlatformError::ReplayCancelled);
        }
        let manifest_path = dir.join("manifest.json");
        let manifest_text = fs::read_to_string(&manifest_path).map_err(|e| {
            PlatformError::Replay(format!("read {}: {e}", manifest_path.display()))
        })?;
        let manifest: ReplayManifest = serde_json::from_str(&manifest_text).map_err(|e| {
            PlatformError::Replay(format!("parse {}: {e}", manifest_path.display()))
        })?;

        let mut frames = Vec::with_capacity(manifest.frames.len());
        for (idx, entry) in manifest.frames.into_iter().enumerate() {
            if cancel.load(Ordering::Acquire) {
                return Err(PlatformError::ReplayCancelled);
            }
            let img_path = dir.join(&entry.file);
            let (width, height, bgr) = decode_png_to_bgr24(&img_path)?;
            frames.push(Frame {
                seq: entry.seq,
                captured_at: base_time + Duration::from_millis(entry.timestamp_ms),
                captured_at_reliable: true,
                system_relative_time_100ns: entry.system_relative_time_100ns,
                geometry_epoch: entry.geometry_epoch,
                width,
                height,
                bgr,
            });
            on_decoded(idx);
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
            if guard.frames[idx].captured_at_reliable && guard.frames[idx].captured_at > after {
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
    /// If a previous emergency release failed and cleanup is still pending, retries the release
    /// and returns `Err` WITHOUT advancing ownership or opening the gate if cleanup still fails.
    fn arm(&self, run_id: u64) -> Result<(), PlatformError>;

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

    /// Atomically release any currently held inputs NOT present in `keep` under `io_lock`.
    ///
    /// Computes `effective = live_held ∩ keep` inside the same `io_lock` critical section and
    /// NEVER emits any `KeyDown` / `MouseLeftDown` / `MouseRightDown` event, even if a reentrant
    /// hook or concurrent caller released inputs after the caller's snapshot. Must NEVER sleep.
    fn release_held_inputs_not_in(
        &self,
        run_id: u64,
        geometry_epoch: u64,
        keep: &HeldInputs,
    ) -> Result<(), PlatformError>;

    /// Read the authoritative held-input state.
    fn held_inputs(&self) -> HeldInputs;

    /// 3-step lock-free emergency release:
    /// 1. Atomic `disarm()`;
    /// 2. Unconditionally emit full whitelist KEYUP + LEFTUP + RIGHTUP without taking `io_lock`,
    ///    linearizing with any concurrent in-flight OS syscall window;
    /// 3. `try_lock` `io_lock` (never block) -> clear authoritative held state and emit one more release.
    fn emergency_release_all(&self);

    /// Bounded variant of `emergency_release_all`: immediately disarms the gate and executes the
    /// ownership-checked first whitelist release, then waits at most until `deadline` for any
    /// other thread's in-flight OS syscall to drain before issuing the unconditional trailing
    /// whitelist release.
    ///
    /// Returns `true` if draining and trailing release completed (or caller is in-syscall / stale),
    /// or `false` if `deadline` elapsed while another thread remained inside the syscall window.
    /// When `false` is returned, the caller MUST finish `emergency_release_all()` on a background
    /// thread so Invariant 1's trailing whitelist release still runs once the syscall exits.
    fn emergency_release_until(&self, _deadline: Instant) -> bool {
        self.emergency_release_all();
        true
    }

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
    ownership: Arc<InputOwnership>,
    owner_gen: AtomicU64,
    io_lock: Mutex<MockIoState>,
    window: Mutex<WindowState>,
    log: Mutex<Vec<RecordedInput>>,
    emergency_release_count: AtomicU64,
    release_thread_names: Mutex<Vec<String>>,
    before_syscall_hook: Mutex<Option<MockSendHook>>,
    during_syscall_hook: Mutex<Option<MockSendHook>>,
    after_syscall_hook: Mutex<Option<MockSendHook>>,
    before_drain_hook: Mutex<Option<MockSendHook>>,
    fail_action_predicate: Mutex<Option<MockFailPredicate>>,
    fail_set_held: AtomicBool,
    fail_emergency_release: AtomicBool,
    shared_release_counter: Option<Arc<AtomicU64>>,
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
            ownership: Arc::new(InputOwnership::new()),
            owner_gen: AtomicU64::new(0),
            io_lock: Mutex::new(MockIoState {
                held: HeldInputs::empty(),
            }),
            window: Mutex::new(window),
            log: Mutex::new(Vec::new()),
            emergency_release_count: AtomicU64::new(0),
            release_thread_names: Mutex::new(Vec::new()),
            before_syscall_hook: Mutex::new(None),
            during_syscall_hook: Mutex::new(None),
            after_syscall_hook: Mutex::new(None),
            before_drain_hook: Mutex::new(None),
            fail_action_predicate: Mutex::new(None),
            fail_set_held: AtomicBool::new(false),
            fail_emergency_release: AtomicBool::new(false),
            shared_release_counter: None,
        }
    }

    /// Share an `InputOwnership` arbiter across multiple `MockInputController` generations
    /// (matching `WinInputController`'s process-global `InputOwnership::global()` semantics).
    pub fn with_ownership(mut self, ownership: Arc<InputOwnership>) -> Self {
        self.ownership = ownership;
        self
    }

    /// Attach a shared OS-level release counter (simulating the shared Windows input queue across generations).
    pub fn with_shared_release_counter(mut self, counter: Arc<AtomicU64>) -> Self {
        self.shared_release_counter = Some(counter);
        self
    }

    /// Test helper: inject failure on emergency whitelist release calls.
    pub fn set_fail_emergency_release(&self, fail: bool) {
        self.fail_emergency_release.store(fail, Ordering::SeqCst);
    }

    /// Returns `true` if this controller has completed a clean release (or was never armed).
    pub fn is_released_cleanly(&self) -> bool {
        !self.gate.needs_release_on_drop()
    }

    /// Test helper: inspect `LinearizedGate::needs_cleanup` without consuming it.
    #[cfg(test)]
    pub fn has_pending_cleanup(&self) -> bool {
        self.gate.has_pending_cleanup()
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

    /// Test hook fired AFTER dropping `SyscallWindowGuard` (`in_flight == 0`) while still holding `io_lock`.
    pub fn set_after_syscall_hook(&self, hook: Option<MockSendHook>) {
        *self
            .after_syscall_hook
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = hook;
    }

    /// Test hook fired inside `emergency_release_all()` AFTER the initial release and BEFORE `drain_in_flight_other_thread()`.
    pub fn set_before_drain_hook(&self, hook: Option<MockSendHook>) {
        *self
            .before_drain_hook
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

    /// Return the thread names that have emitted an emergency whitelist release on this controller.
    pub fn emergency_release_thread_names(&self) -> Vec<String> {
        self.release_thread_names
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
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

    fn emit_whitelist_release_if_owner(&self) -> ReleaseAttempt {
        let gen_token = self.owner_gen.load(Ordering::SeqCst);
        self.ownership.emit_release_if_owner(gen_token, || {
            if self.fail_emergency_release.load(Ordering::SeqCst) {
                tracing::error!("simulated MockInputController emergency whitelist release failure");
                return Err(PlatformError::Input(
                    "simulated emergency whitelist release failure".into(),
                ));
            }
            self.emergency_release_count.fetch_add(1, Ordering::SeqCst);
            if let Ok(mut names) = self.release_thread_names.try_lock() {
                let name = std::thread::current()
                    .name()
                    .unwrap_or("<unnamed>")
                    .to_string();
                names.push(name);
            }
            if let Some(ref shared) = self.shared_release_counter {
                shared.fetch_add(1, Ordering::SeqCst);
            }
            if let Ok(mut log) = self.log.try_lock() {
                log.push(RecordedInput::EmergencyWhitelistRelease {
                    keys: LogicalKey::ALL.to_vec(),
                    left_up: true,
                    right_up: true,
                });
            }
            Ok(())
        })
    }

    fn apply_pending_cleanup(&self, guard: &mut MockIoState) -> Result<(), PlatformError> {
        if self.gate.take_needs_cleanup() {
            match self.emit_whitelist_release_if_owner() {
                ReleaseAttempt::Released | ReleaseAttempt::StaleOwner => {
                    guard.held.clear();
                    self.gate.mark_released_cleanly();
                    Ok(())
                }
                ReleaseAttempt::Failed(err) => {
                    self.gate.mark_needs_cleanup();
                    Err(err)
                }
            }
        } else {
            Ok(())
        }
    }

    fn reject_if_stale_owner(&self, guard: &mut MockIoState) -> Result<(), PlatformError> {
        let my_gen = self.owner_gen.load(Ordering::SeqCst);
        if my_gen == 0 || self.ownership.current_gen() != my_gen {
            self.gate.disarm();
            self.gate.clear_needs_cleanup();
            guard.held.clear();
            self.gate.mark_released_cleanly();
            return Err(PlatformError::Input("input ownership superseded".into()));
        }
        Ok(())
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
        match self.emit_whitelist_release_if_owner() {
            ReleaseAttempt::Released | ReleaseAttempt::StaleOwner => {
                self.gate.clear_needs_cleanup();
                guard.held.clear();
                self.gate.mark_released_cleanly();
            }
            ReleaseAttempt::Failed(_) => {
                self.gate.mark_needs_cleanup();
            }
        }
    }

    fn apply_held_inputs_locked(
        &self,
        run_id: u64,
        geometry_epoch: u64,
        target: &HeldInputs,
        release_only: bool,
    ) -> Result<(), PlatformError> {
        let mut guard = self
            .io_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let _ = self.apply_pending_cleanup(&mut guard);
        if !self.gate.check_armed_for(run_id) {
            return Err(PlatformError::InputDisarmed);
        }
        self.reject_if_stale_owner(&mut guard)?;
        self.check_gate_and_window(run_id, geometry_epoch)?;

        // Under `release_only`, compute `effective = live_held ∩ target` inside `io_lock` so
        // no KeyDown / MouseDown event can ever be synthesized from a stale snapshot.
        let effective_desired = if release_only {
            HeldInputs {
                keys: guard
                    .held
                    .keys
                    .intersection(&target.keys)
                    .copied()
                    .collect(),
                left_mouse: guard.held.left_mouse && target.left_mouse,
                right_mouse: guard.held.right_mouse && target.right_mouse,
            }
        } else {
            target.clone()
        };

        let keys_up: Vec<LogicalKey> = LogicalKey::ALL
            .iter()
            .copied()
            .filter(|k| guard.held.keys.contains(k) && !effective_desired.keys.contains(k))
            .collect();
        let keys_down: Vec<LogicalKey> = if release_only {
            Vec::new()
        } else {
            LogicalKey::ALL
                .iter()
                .copied()
                .filter(|k| !guard.held.keys.contains(k) && effective_desired.keys.contains(k))
                .collect()
        };
        let left_change = (guard.held.left_mouse != effective_desired.left_mouse)
            .then_some(effective_desired.left_mouse);
        let right_change = (guard.held.right_mouse != effective_desired.right_mouse)
            .then_some(effective_desired.right_mouse);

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
            let _ = self.apply_pending_cleanup(&mut guard);
            return Err(PlatformError::InputDisarmed);
        };
        let my_gen = self.owner_gen.load(Ordering::SeqCst);
        let Some(ownership_guard) = self.ownership.try_enter_op(my_gen) else {
            drop(syscall_guard);
            self.gate.disarm();
            self.gate.clear_needs_cleanup();
            guard.held.clear();
            self.gate.mark_released_cleanly();
            return Err(PlatformError::Input("input ownership superseded".into()));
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

        drop(ownership_guard);
        drop(syscall_guard);

        let after_hook = self
            .after_syscall_hook
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        if let Some(h) = after_hook {
            h();
        }

        if let Err(err) = send_res {
            self.recover_from_send_failure(&mut guard);
            return Err(err);
        }

        guard.held = effective_desired;

        if !self.gate.is_armed() || self.gate.take_needs_cleanup() {
            match self.emit_whitelist_release_if_owner() {
                ReleaseAttempt::Released | ReleaseAttempt::StaleOwner => {
                    self.gate.clear_needs_cleanup();
                    guard.held.clear();
                    self.gate.mark_released_cleanly();
                }
                ReleaseAttempt::Failed(_) => {
                    self.gate.mark_needs_cleanup();
                }
            }
            return Err(PlatformError::InputDisarmed);
        }
        Ok(())
    }
}

impl InputController for MockInputController {
    fn arm(&self, run_id: u64) -> Result<(), PlatformError> {
        let mut guard = self
            .io_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        self.apply_pending_cleanup(&mut guard)?;
        let new_gen = self.ownership.claim_next_generation();
        self.owner_gen.store(new_gen, Ordering::SeqCst);
        self.gate.arm(run_id);
        Ok(())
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
        let _ = self.apply_pending_cleanup(&mut guard);
        if !self.gate.check_armed_for(intent.run_id) {
            return Err(PlatformError::InputDisarmed);
        }
        self.reject_if_stale_owner(&mut guard)?;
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
            let _ = self.apply_pending_cleanup(&mut guard);
            return Err(PlatformError::InputDisarmed);
        };
        let my_gen = self.owner_gen.load(Ordering::SeqCst);
        let Some(ownership_guard) = self.ownership.try_enter_op(my_gen) else {
            drop(syscall_guard);
            self.gate.disarm();
            self.gate.clear_needs_cleanup();
            guard.held.clear();
            self.gate.mark_released_cleanly();
            return Err(PlatformError::Input("input ownership superseded".into()));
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

        drop(ownership_guard);
        drop(syscall_guard);

        let after_hook = self
            .after_syscall_hook
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        if let Some(h) = after_hook {
            h();
        }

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
            match self.emit_whitelist_release_if_owner() {
                ReleaseAttempt::Released | ReleaseAttempt::StaleOwner => {
                    self.gate.clear_needs_cleanup();
                    guard.held.clear();
                    self.gate.mark_released_cleanly();
                }
                ReleaseAttempt::Failed(_) => {
                    self.gate.mark_needs_cleanup();
                }
            }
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
        self.apply_held_inputs_locked(run_id, geometry_epoch, desired, false)
    }

    fn release_held_inputs_not_in(
        &self,
        run_id: u64,
        geometry_epoch: u64,
        keep: &HeldInputs,
    ) -> Result<(), PlatformError> {
        self.apply_held_inputs_locked(run_id, geometry_epoch, keep, true)
    }

    fn held_inputs(&self) -> HeldInputs {
        let mut guard = self
            .io_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let _ = self.apply_pending_cleanup(&mut guard);
        guard.held.clone()
    }

    fn emergency_release_all(&self) {
        let _ = self.emergency_release_inner(None);
    }

    fn emergency_release_until(&self, deadline: Instant) -> bool {
        self.emergency_release_inner(Some(deadline))
    }
}

impl MockInputController {
    fn emergency_release_inner(&self, deadline: Option<Instant>) -> bool {
        // Step 1: Atomically disarm gate so NO new sender can pass `try_enter_syscall`.
        self.gate.disarm();
        self.gate.mark_needs_cleanup();

        // Step 2: Ownership-checked immediate full whitelist release.
        // If ownership has already moved to a newer run generation, NEVER emit global key-ups.
        let first = self.emit_whitelist_release_if_owner();
        if matches!(first, ReleaseAttempt::StaleOwner) {
            if let Ok(mut guard) = self.io_lock.try_lock() {
                self.gate.clear_needs_cleanup();
                guard.held.clear();
                self.gate.mark_released_cleanly();
            }
            return true;
        }

        if let Ok(hook_guard) = self.before_drain_hook.try_lock() {
            if let Some(h) = hook_guard.clone() {
                drop(hook_guard);
                h();
            }
        }

        // Wait on Condvar (unbounded or until `deadline`) for any other thread already inside the
        // OS syscall window before Step 1, then UNCONDITIONALLY emit an ownership-checked trailing
        // whitelist release. Only mark cleanly released if confirmed succeeded (or ownership moved).
        let drain_outcome = match deadline {
            None => {
                if self.gate.drain_in_flight_other_thread() {
                    DrainOutcome::Drained
                } else {
                    DrainOutcome::SameThread
                }
            }
            Some(dl) => self.gate.drain_in_flight_other_thread_until(dl),
        };
        let release_confirmed = match drain_outcome {
            DrainOutcome::TimedOut => return false,
            DrainOutcome::SameThread => false,
            DrainOutcome::Drained => match self.emit_whitelist_release_if_owner() {
                ReleaseAttempt::Released | ReleaseAttempt::StaleOwner => {
                    self.gate.mark_released_cleanly();
                    true
                }
                ReleaseAttempt::Failed(_) => false,
            },
        };

        // Step 3: Non-blocking `try_lock` on `io_lock`; clear authoritative held state ONLY when
        // full whitelist release was confirmed (preserving held state for retry/Drop on failure).
        if release_confirmed {
            match self.io_lock.try_lock() {
                Ok(mut guard) => {
                    self.gate.clear_needs_cleanup();
                    guard.held.clear();
                    self.gate.mark_released_cleanly();
                }
                Err(TryLockError::Poisoned(poisoned)) => {
                    let mut guard = poisoned.into_inner();
                    self.gate.clear_needs_cleanup();
                    guard.held.clear();
                    self.gate.mark_released_cleanly();
                }
                Err(TryLockError::WouldBlock) => {}
            }
        }
        true
    }
}

impl Drop for MockInputController {
    fn drop(&mut self) {
        let held_non_empty = !self
            .io_lock
            .get_mut()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .held
            .is_empty();
        if self.gate.needs_release_on_drop() || held_non_empty {
            self.emergency_release_all();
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
            captured_at_reliable: true,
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
    fn qpc_capture_timestamp_rejects_backlogged_missing_and_anomalous_frames() {
        let slot = FrameSlot::new();
        let action_time = Instant::now();
        thread::sleep(Duration::from_millis(10));

        // 1. Missing QPC / missing SystemRelativeTime / small future skew clamping / excessive
        //    negative drift / excessive age.
        let dequeued_at = Instant::now();
        assert_eq!(estimate_capture_instant(dequeued_at, None, Some(100_000)), None);
        assert_eq!(estimate_capture_instant(dequeued_at, Some(100_000), None), None);
        assert_eq!(
            estimate_capture_instant(dequeued_at, Some(1_000_000), Some(1_100_000)),
            Some(dequeued_at),
            "-10ms compositor future skew must clamp to dequeued_at and remain reliable"
        );
        assert_eq!(
            estimate_capture_instant(dequeued_at, Some(1_000_000), Some(1_500_000)),
            Some(dequeued_at),
            "-50ms boundary future skew (MAX_FUTURE_CAPTURE_SKEW) must remain reliable"
        );
        assert_eq!(
            estimate_capture_instant(dequeued_at, Some(1_000_000), Some(1_510_000)),
            None,
            "-51ms future skew exceeding MAX_FUTURE_CAPTURE_SKEW must be rejected as unreliable"
        );
        assert_eq!(
            estimate_capture_instant(dequeued_at, Some(100_000_000), Some(0)),
            None,
            "age > MAX_RELIABLE_CAPTURE_AGE must be rejected as unreliable"
        );

        // An unreliable frame (even with dequeued_at > action_time) MUST be rejected by capture_fresh_after.
        slot.publish(Frame {
            seq: 1,
            captured_at: dequeued_at,
            captured_at_reliable: false,
            system_relative_time_100ns: None,
            geometry_epoch: 1,
            width: 4,
            height: 4,
            bgr: vec![0; 48],
        });
        assert!(matches!(
            slot.capture_fresh_after(action_time, Duration::from_millis(15)),
            Err(PlatformError::FrozenFrame(_))
        ));

        // 2. Backlogged WGC frame composed 40ms BEFORE dequeuing (30ms before action_time) MUST be rejected.
        let now_qpc_100ns: i64 = 100_000_000;
        let stale_srt_100ns: i64 = now_qpc_100ns - 400_000; // 40ms earlier
        let stale_captured_at =
            estimate_capture_instant(dequeued_at, Some(now_qpc_100ns), Some(stale_srt_100ns))
                .expect("valid backlogged timestamp should convert");
        assert!(stale_captured_at < action_time);

        slot.publish(Frame {
            seq: 2,
            captured_at: stale_captured_at,
            captured_at_reliable: true,
            system_relative_time_100ns: Some(stale_srt_100ns),
            geometry_epoch: 1,
            width: 4,
            height: 4,
            bgr: vec![0; 48],
        });
        assert!(matches!(
            slot.capture_fresh_after(action_time, Duration::from_millis(15)),
            Err(PlatformError::FrozenFrame(_))
        ));

        // 3. Reliable post-action frame composed 2ms before dequeue MUST pass.
        let fresh_dequeued = Instant::now();
        let fresh_qpc_100ns: i64 = 100_500_000;
        let fresh_srt_100ns: i64 = fresh_qpc_100ns - 20_000; // 2ms old
        let fresh_captured_at =
            estimate_capture_instant(fresh_dequeued, Some(fresh_qpc_100ns), Some(fresh_srt_100ns))
                .expect("valid post-action timestamp should convert");
        slot.publish(Frame {
            seq: 3,
            captured_at: fresh_captured_at,
            captured_at_reliable: true,
            system_relative_time_100ns: Some(fresh_srt_100ns),
            geometry_epoch: 1,
            width: 4,
            height: 4,
            bgr: vec![1; 48],
        });
        let got = slot
            .capture_fresh_after(action_time, Duration::from_millis(50))
            .expect("post-action frame should pass causal barrier");
        assert_eq!(got.seq, 3);
    }

    #[test]
    fn freeze_watchdog_fires_even_when_capture_thread_blocks() {
        let slot = Arc::new(FrameSlot::new());
        let input = Arc::new(MockInputController::new());
        input.arm(9).unwrap();
        let intent = InputIntent {
            run_id: 9,
            source_frame: 1,
            geometry_epoch: 1,
            expires_at: Instant::now() + Duration::from_secs(1),
            action: InputAction::KeyDown(LogicalKey::MoveForward),
        };
        input.execute_intent(&intent).unwrap();

        let stop = Arc::new(StopSignal::new());
        let input_dyn: Arc<dyn InputController> = Arc::clone(&input) as Arc<dyn InputController>;
        // No capture thread ever publishes or calls record_frame_arrival (simulates blocked capture).
        let watchdog = FreezeWatchdog::start(
            Duration::from_millis(40),
            Arc::clone(&slot),
            Arc::downgrade(&input_dyn),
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
        input.arm(42).unwrap();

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

        // Interleaving 2: Sender is ALREADY inside the syscall window and paused for >30ms
        // (well past any old 10ms timeout). emergency_release_all() MUST wait on Condvar without
        // timing out early, let the delayed press finish, and emit a trailing whitelist release
        // strictly AFTER the delayed press before returning.
        let input2 = Arc::new(MockInputController::new());
        input2.arm(43).unwrap();
        let entered_syscall = Arc::new(Barrier::new(2));
        let (resume_tx, resume_rx) = std::sync::mpsc::channel::<()>();
        let resume_rx = Arc::new(Mutex::new(resume_rx));
        let b_in = Arc::clone(&entered_syscall);
        let rx_hook = Arc::clone(&resume_rx);
        input2.set_during_syscall_hook(Some(Arc::new(move || {
            b_in.wait();
            let _ = rx_hook.lock().unwrap().recv();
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
        // Resume the paused sender from a helper thread after 40ms (> 30ms).
        let unblocker = thread::spawn(move || {
            thread::sleep(Duration::from_millis(40));
            let _ = resume_tx.send(());
        });

        let t_estop = Instant::now();
        input2.emergency_release_all();
        let estop_elapsed = t_estop.elapsed();
        let events_at_return = input2.recorded();
        unblocker.join().unwrap();
        let _ = sender2.join().unwrap();

        assert!(
            estop_elapsed >= Duration::from_millis(30),
            "emergency_release_all must drain in-flight syscall via Condvar without 10ms timeout truncation (elapsed={estop_elapsed:?})"
        );
        let press_pos = events_at_return
            .iter()
            .position(|e| matches!(e, RecordedInput::Action(InputAction::KeyDown(LogicalKey::MoveForward))))
            .expect("delayed press should have completed before emergency_release_all returned");
        let last_release_pos = events_at_return
            .iter()
            .rposition(|e| matches!(e, RecordedInput::EmergencyWhitelistRelease { .. }))
            .expect("trailing whitelist release must be recorded");
        assert!(
            last_release_pos > press_pos,
            "trailing EmergencyWhitelistRelease must strictly follow the delayed press: {events_at_return:?}"
        );
        let events_final = input2.recorded();
        assert!(
            !events_final[events_at_return.len()..]
                .iter()
                .any(|e| matches!(e, RecordedInput::Action(_))),
            "zero new press actions may occur after emergency_release_all returned"
        );
        assert!(input2.held_inputs().is_empty());

        // Interleaving 3: Same-thread panic hook firing INSIDE the syscall window never deadlocks.
        let input3 = Arc::new(MockInputController::new());
        input3.arm(44).unwrap();
        let inp3_cb = Arc::clone(&input3);
        input3.set_during_syscall_hook(Some(Arc::new(move || {
            inp3_cb.emergency_release_all();
        })));
        let intent3 = InputIntent {
            run_id: 44,
            source_frame: 1,
            geometry_epoch: 1,
            expires_at: Instant::now() + Duration::from_secs(1),
            action: InputAction::KeyDown(LogicalKey::Interact),
        };
        let _ = input3.execute_intent(&intent3);
        assert!(!input3.is_armed());
        assert!(input3.held_inputs().is_empty());

        // Interleaving 4 (Round 3 #1): Sender enters syscall window -> estop disarms and emits
        // first release -> sender completes KeyDown and drops SyscallWindowGuard (in_flight == 0)
        // while STILL holding io_lock -> estop enters drain (sees in_flight == 0) -> MUST STILL
        // unconditionally emit trailing whitelist release before returning (even though try_lock fails).
        let input4 = Arc::new(MockInputController::new());
        input4.arm(45).unwrap();
        let sender_in_syscall = Arc::new(Barrier::new(2));
        let allow_sender_press = Arc::new(Barrier::new(2));
        let sender_exited_syscall = Arc::new(Barrier::new(2));
        let allow_sender_unlock = Arc::new(Barrier::new(2));

        let b_in4 = Arc::clone(&sender_in_syscall);
        let b_press4 = Arc::clone(&allow_sender_press);
        input4.set_during_syscall_hook(Some(Arc::new(move || {
            b_in4.wait();
            b_press4.wait();
        })));

        let b_exited4 = Arc::clone(&sender_exited_syscall);
        let b_unlock4 = Arc::clone(&allow_sender_unlock);
        input4.set_after_syscall_hook(Some(Arc::new(move || {
            b_exited4.wait();
            b_unlock4.wait();
        })));

        let b_press4_e = Arc::clone(&allow_sender_press);
        let b_exited4_e = Arc::clone(&sender_exited_syscall);
        input4.set_before_drain_hook(Some(Arc::new(move || {
            // First whitelist release just completed; now let sender record KeyDown and drop
            // SyscallWindowGuard (in_flight -> 0) while still holding io_lock.
            b_press4_e.wait();
            b_exited4_e.wait();
        })));

        let inp4 = Arc::clone(&input4);
        let sender4 = thread::spawn(move || {
            let intent = InputIntent {
                run_id: 45,
                source_frame: 1,
                geometry_epoch: 1,
                expires_at: Instant::now() + Duration::from_secs(1),
                action: InputAction::KeyDown(LogicalKey::MoveForward),
            };
            inp4.execute_intent(&intent)
        });

        sender_in_syscall.wait();
        input4.emergency_release_all();
        // Inspect log at the EXACT moment emergency_release_all() returned (while sender STILL holds io_lock!).
        let events_at_return4 = input4.recorded();
        allow_sender_unlock.wait();
        let _ = sender4.join().unwrap();

        let press_pos4 = events_at_return4
            .iter()
            .position(|e| {
                matches!(
                    e,
                    RecordedInput::Action(InputAction::KeyDown(LogicalKey::MoveForward))
                )
            })
            .expect("sender press should be recorded before emergency_release_all returned");
        let last_release_pos4 = events_at_return4
            .iter()
            .rposition(|e| matches!(e, RecordedInput::EmergencyWhitelistRelease { .. }))
            .expect("trailing whitelist release must be recorded before emergency_release_all returned");
        assert!(
            last_release_pos4 > press_pos4,
            "trailing EmergencyWhitelistRelease must follow press completed between first release and drain: {events_at_return4:?}"
        );
        assert!(input4.held_inputs().is_empty());

        // Drop semantics check (Round 3 #3): cleanly released controller emits 0 extra releases on Drop;
        // armed/unreleased controller DOES emit a safety release on Drop.
        let shared_os = Arc::new(AtomicU64::new(0));
        {
            let clean = MockInputController::new().with_shared_release_counter(Arc::clone(&shared_os));
            clean.arm(50).unwrap();
            clean.emergency_release_all();
            let before_drop = shared_os.load(Ordering::SeqCst);
            drop(clean);
            assert_eq!(
                shared_os.load(Ordering::SeqCst),
                before_drop,
                "dropping a cleanly disarmed & released controller must NOT re-emit global release"
            );
        }
        {
            let dirty = MockInputController::new().with_shared_release_counter(Arc::clone(&shared_os));
            dirty.arm(51).unwrap();
            let before_drop = shared_os.load(Ordering::SeqCst);
            drop(dirty);
            assert!(
                shared_os.load(Ordering::SeqCst) > before_drop,
                "dropping an armed/unreleased controller must still emit safety release"
            );
        }
    }

    #[test]
    fn stale_upgraded_controller_and_delayed_stop_never_release_next_generation() {
        let ownership = Arc::new(InputOwnership::new());
        let shared_os = Arc::new(AtomicU64::new(0));

        // Run 1 controller claims ownership generation 1 and holds MoveForward.
        let run1_inp = Arc::new(
            MockInputController::new()
                .with_ownership(Arc::clone(&ownership))
                .with_shared_release_counter(Arc::clone(&shared_os)),
        );
        run1_inp.arm(1).unwrap();
        run1_inp
            .execute_intent(&InputIntent {
                run_id: 1,
                source_frame: 1,
                geometry_epoch: 1,
                expires_at: Instant::now() + Duration::from_secs(1),
                action: InputAction::KeyDown(LogicalKey::MoveForward),
            })
            .unwrap();

        // Simulate an old capture thread that ALREADY succeeded `Weak::upgrade()` into a strong
        // `Arc<dyn InputController>` BEFORE Run 1 shut down, and was preempted on a channel.
        let run1_dyn: Arc<dyn InputController> = Arc::clone(&run1_inp) as Arc<dyn InputController>;
        let run1_weak = Arc::downgrade(&run1_dyn);
        let (upgraded_tx, upgraded_rx) = std::sync::mpsc::channel::<()>();
        let (resume_tx, resume_rx) = std::sync::mpsc::channel::<()>();
        let old_thread = thread::spawn(move || {
            let strong = run1_weak.upgrade().expect("upgrade succeeds while Run 1 alive");
            let _ = upgraded_tx.send(());
            let _ = resume_rx.recv_timeout(Duration::from_secs(5));
            // Resumes AFTER Run 2 has claimed ownership and pressed W!
            strong.emergency_release_all();
            drop(strong);
        });
        upgraded_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("old thread upgraded strong ref");

        // Also hold a clone simulating a delayed `Engine::stop()` that copied `input1` before lock exit.
        let delayed_stop_ref = Arc::clone(&run1_dyn);

        // Run 1 finishes cleanly; Run 2 starts, claims ownership generation 2, and presses W.
        run1_inp.emergency_release_all();
        drop(run1_inp);
        drop(run1_dyn);

        let run2_inp = Arc::new(
            MockInputController::new()
                .with_ownership(Arc::clone(&ownership))
                .with_shared_release_counter(Arc::clone(&shared_os)),
        );
        run2_inp.arm(2).unwrap();
        run2_inp
            .execute_intent(&InputIntent {
                run_id: 2,
                source_frame: 1,
                geometry_epoch: 1,
                expires_at: Instant::now() + Duration::from_secs(1),
                action: InputAction::KeyDown(LogicalKey::MoveForward),
            })
            .unwrap();
        let os_releases_before_old_resumes = shared_os.load(Ordering::SeqCst);

        // Resume both the stale upgraded thread AND the delayed stop handle during Run 2!
        let _ = resume_tx.send(());
        old_thread.join().unwrap();
        delayed_stop_ref.emergency_release_all();
        drop(delayed_stop_ref);

        assert_eq!(
            shared_os.load(Ordering::SeqCst),
            os_releases_before_old_resumes,
            "stale generation controller & delayed stop must emit ZERO global OS releases during Run 2"
        );
        assert!(
            run2_inp.is_armed()
                && run2_inp.held_inputs().keys.contains(&LogicalKey::MoveForward),
            "Run 2 must remain armed and still hold MoveForward"
        );
        run2_inp.emergency_release_all();
    }

    #[test]
    fn emergency_release_failure_keeps_dirty_flag_for_drop_unless_superseded() {
        // Case A: Release fails while still active owner -> not marked clean, held state kept,
        // and Drop retries the safety release once OS SendInput recovers.
        let ownership_a = Arc::new(InputOwnership::new());
        let shared_os_a = Arc::new(AtomicU64::new(0));
        {
            let inp = MockInputController::new()
                .with_ownership(Arc::clone(&ownership_a))
                .with_shared_release_counter(Arc::clone(&shared_os_a));
            inp.arm(10).unwrap();
            inp.execute_intent(&InputIntent {
                run_id: 10,
                source_frame: 1,
                geometry_epoch: 1,
                expires_at: Instant::now() + Duration::from_secs(1),
                action: InputAction::KeyDown(LogicalKey::MoveForward),
            })
            .unwrap();

            inp.set_fail_emergency_release(true);
            inp.emergency_release_all();
            assert!(!inp.is_armed());
            assert!(
                !inp.is_released_cleanly(),
                "failed emergency release must NOT mark controller cleanly released"
            );
            assert!(
                inp.held_inputs().keys.contains(&LogicalKey::MoveForward),
                "held inputs must not be discarded when emergency release failed"
            );
            assert_eq!(shared_os_a.load(Ordering::SeqCst), 0);

            // Allow OS send to succeed on Drop fallback while still active owner.
            inp.set_fail_emergency_release(false);
        }
        assert!(
            shared_os_a.load(Ordering::SeqCst) >= 1,
            "Drop must retry safety release when earlier emergency release failed and owner is still active"
        );

        // Case B: Release fails on Run 1, then Run 2 claims ownership -> Run 1's Drop MUST skip OS release.
        let ownership_b = Arc::new(InputOwnership::new());
        let shared_os_b = Arc::new(AtomicU64::new(0));
        let inp1 = MockInputController::new()
            .with_ownership(Arc::clone(&ownership_b))
            .with_shared_release_counter(Arc::clone(&shared_os_b));
        inp1.arm(20).unwrap();
        inp1.set_fail_emergency_release(true);
        inp1.emergency_release_all();
        assert!(!inp1.is_released_cleanly());

        let inp2 = MockInputController::new()
            .with_ownership(Arc::clone(&ownership_b))
            .with_shared_release_counter(Arc::clone(&shared_os_b));
        inp2.arm(21).unwrap();
        inp2.execute_intent(&InputIntent {
            run_id: 21,
            source_frame: 1,
            geometry_epoch: 1,
            expires_at: Instant::now() + Duration::from_secs(1),
            action: InputAction::KeyDown(LogicalKey::Interact),
        })
        .unwrap();
        let before_stale_drop = shared_os_b.load(Ordering::SeqCst);

        inp1.set_fail_emergency_release(false);
        drop(inp1);
        assert_eq!(
            shared_os_b.load(Ordering::SeqCst),
            before_stale_drop,
            "dropping a dirty stale-generation controller must NEVER emit global release during Run 2"
        );
        assert!(inp2.is_armed() && inp2.held_inputs().keys.contains(&LogicalKey::Interact));
        inp2.emergency_release_all();
    }

    #[test]
    fn superseded_controller_cannot_send_press_or_release_next_generation() {
        let ownership = Arc::new(InputOwnership::new());
        let shared_os = Arc::new(AtomicU64::new(0));

        // Controller 1 claims generation 1 and is armed.
        let c1 = Arc::new(
            MockInputController::new()
                .with_ownership(Arc::clone(&ownership))
                .with_shared_release_counter(Arc::clone(&shared_os)),
        );
        c1.arm(1).unwrap();

        // Simulate a concurrent preflight/handover advancing ownership (even if preflight release
        // fails after advancing ownership) and then controller 2 claiming ownership and pressing W.
        let _ = ownership.claim_and_release(|| {
            Err(PlatformError::Input("simulated preflight release failure".into()))
        });
        assert!(ownership.current_gen() >= 2);

        // Controller 1 MUST NOT be able to emit any press via execute_intent or set_held_inputs.
        let stale_err = c1
            .execute_intent(&InputIntent {
                run_id: 1,
                source_frame: 1,
                geometry_epoch: 1,
                expires_at: Instant::now() + Duration::from_secs(1),
                action: InputAction::KeyDown(LogicalKey::MoveForward),
            })
            .unwrap_err();
        assert!(
            matches!(stale_err, PlatformError::Input(ref m) if m.contains("ownership superseded")),
            "expected ownership superseded error, got {stale_err:?}"
        );
        assert!(c1.recorded().is_empty(), "superseded controller must emit zero presses");

        // Also test the race window: controller 1b passes check_gate_and_window, pauses in
        // before_syscall_hook while controller 2 claims ownership and holds Interact, then resumes.
        let c1b = Arc::new(
            MockInputController::new()
                .with_ownership(Arc::clone(&ownership))
                .with_shared_release_counter(Arc::clone(&shared_os)),
        );
        c1b.arm(10).unwrap();
        let (entered_tx, entered_rx) = std::sync::mpsc::channel::<()>();
        let (resume_tx, resume_rx) = std::sync::mpsc::channel::<()>();
        let resume_rx = Arc::new(Mutex::new(resume_rx));
        let rx_hook = Arc::clone(&resume_rx);
        c1b.set_before_syscall_hook(Some(Arc::new(move || {
            let _ = entered_tx.send(());
            let _ = rx_hook.lock().unwrap().recv_timeout(Duration::from_secs(5));
        })));

        let c1b_sender = Arc::clone(&c1b);
        let sender = thread::spawn(move || {
            c1b_sender.execute_intent(&InputIntent {
                run_id: 10,
                source_frame: 1,
                geometry_epoch: 1,
                expires_at: Instant::now() + Duration::from_secs(1),
                action: InputAction::KeyDown(LogicalKey::Sprint),
            })
        });
        entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("c1b paused before syscall");

        // Controller 2 claims ownership and presses Interact while c1b is poised to enter syscall.
        let c2 = Arc::new(
            MockInputController::new()
                .with_ownership(Arc::clone(&ownership))
                .with_shared_release_counter(Arc::clone(&shared_os)),
        );
        c2.arm(20).unwrap();
        c2.execute_intent(&InputIntent {
            run_id: 20,
            source_frame: 1,
            geometry_epoch: 1,
            expires_at: Instant::now() + Duration::from_secs(1),
            action: InputAction::KeyDown(LogicalKey::Interact),
        })
        .unwrap();
        let releases_before_stale = shared_os.load(Ordering::SeqCst);

        // Resume c1b: try_enter_op must reject it, and subsequent emergency_release_all / Drop
        // must emit ZERO global releases into c2.
        let _ = resume_tx.send(());
        let race_err = sender.join().unwrap().unwrap_err();
        assert!(
            matches!(race_err, PlatformError::Input(ref m) if m.contains("ownership superseded")),
            "race-window send must be rejected as ownership superseded, got {race_err:?}"
        );
        assert!(c1b.recorded().is_empty(), "superseded race-window send must emit zero presses");

        c1b.emergency_release_all();
        drop(c1b);
        c1.emergency_release_all();
        drop(c1);

        assert_eq!(
            shared_os.load(Ordering::SeqCst),
            releases_before_stale,
            "superseded controllers must never emit global OS releases into active controller 2"
        );
        assert!(c2.is_armed() && c2.held_inputs().keys.contains(&LogicalKey::Interact));
        c2.emergency_release_all();
    }

    #[test]
    fn lock_free_emergency_first_release_never_blocks_during_paused_send_or_handover() {
        // Part 1: Active owner has a sender paused inside the OS syscall window (`in_flight_ops == 1`).
        // Emergency release Step 2 MUST complete its first whitelist release immediately lock-free
        // BEFORE the paused sender is unblocked.
        let ownership = Arc::new(InputOwnership::new());
        let shared_os = Arc::new(AtomicU64::new(0));
        let c1 = Arc::new(
            MockInputController::new()
                .with_ownership(Arc::clone(&ownership))
                .with_shared_release_counter(Arc::clone(&shared_os)),
        );
        c1.arm(1).unwrap();

        let (in_syscall_tx, in_syscall_rx) = std::sync::mpsc::channel::<()>();
        let (unblock_sender_tx, unblock_sender_rx) = std::sync::mpsc::channel::<()>();
        let unblock_sender_rx = Arc::new(Mutex::new(unblock_sender_rx));
        let rx_send = Arc::clone(&unblock_sender_rx);
        c1.set_during_syscall_hook(Some(Arc::new(move || {
            let _ = in_syscall_tx.send(());
            let _ = rx_send.lock().unwrap().recv_timeout(Duration::from_secs(5));
        })));

        let (first_release_done_tx, first_release_done_rx) = std::sync::mpsc::channel::<()>();
        c1.set_before_drain_hook(Some(Arc::new(move || {
            let _ = first_release_done_tx.send(());
        })));

        let c1_send = Arc::clone(&c1);
        let sender = thread::spawn(move || {
            c1_send.execute_intent(&InputIntent {
                run_id: 1,
                source_frame: 1,
                geometry_epoch: 1,
                expires_at: Instant::now() + Duration::from_secs(1),
                action: InputAction::KeyDown(LogicalKey::MoveForward),
            })
        });
        in_syscall_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("sender entered syscall window");

        let c1_estop = Arc::clone(&c1);
        let estop = thread::spawn(move || c1_estop.emergency_release_all());

        // First whitelist release MUST complete immediately while sender is still paused!
        first_release_done_rx
            .recv_timeout(Duration::from_millis(500))
            .expect("lock-free first whitelist release must never block on paused sender");
        assert_eq!(
            shared_os.load(Ordering::SeqCst),
            1,
            "first lock-free whitelist release must already be emitted while sender is paused"
        );

        let _ = unblock_sender_tx.send(());
        estop.join().unwrap();
        let _ = sender.join().unwrap();
        assert!(
            shared_os.load(Ordering::SeqCst) >= 2,
            "trailing whitelist release must also run after paused sender finishes"
        );
        assert!(
            matches!(
                c1.recorded().last(),
                Some(RecordedInput::EmergencyWhitelistRelease { .. })
            ),
            "final event after emergency release must be a whitelist release"
        );

        // Part 2: While a gen-2 sender is paused inside syscall (`in_flight_ops == 1`), a handover
        // thread calls `claim_next_generation()` (bumping active_gen to 3 and spinning on drain).
        // Because `InputOwnership` has ZERO RwLock, ownership-checked release probes NEVER block
        // behind the handover thread.
        let c2 = Arc::new(
            MockInputController::new()
                .with_ownership(Arc::clone(&ownership))
                .with_shared_release_counter(Arc::clone(&shared_os)),
        );
        c2.arm(2).unwrap();
        let gen2 = ownership.current_gen();

        let (in_sys2_tx, in_sys2_rx) = std::sync::mpsc::channel::<()>();
        let (unblock2_tx, unblock2_rx) = std::sync::mpsc::channel::<()>();
        let unblock2_rx = Arc::new(Mutex::new(unblock2_rx));
        let rx2 = Arc::clone(&unblock2_rx);
        c2.set_during_syscall_hook(Some(Arc::new(move || {
            let _ = in_sys2_tx.send(());
            let _ = rx2.lock().unwrap().recv_timeout(Duration::from_secs(5));
        })));

        let c2_send = Arc::clone(&c2);
        let sender2 = thread::spawn(move || {
            c2_send.execute_intent(&InputIntent {
                run_id: 2,
                source_frame: 1,
                geometry_epoch: 1,
                expires_at: Instant::now() + Duration::from_secs(1),
                action: InputAction::KeyDown(LogicalKey::Interact),
            })
        });
        in_sys2_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("gen2 sender entered syscall window");

        let own_claim = Arc::clone(&ownership);
        let claimer = thread::spawn(move || own_claim.claim_next_generation());

        let wait_bump = Instant::now();
        while ownership.current_gen() == gen2 {
            assert!(
                wait_bump.elapsed() < Duration::from_secs(2),
                "claim_next_generation must advance active_gen immediately"
            );
            thread::yield_now();
        }
        let gen3 = ownership.current_gen();
        assert_eq!(gen3, gen2 + 1);

        // Even while `claimer` is spinning for gen2's in-flight op to drain:
        // - stale gen2 release probe returns StaleOwner immediately (zero lock wait)
        // - active gen3 release probe executes immediately (zero lock wait)
        let stale_probe = ownership.emit_release_if_owner(gen2, || Ok(()));
        assert!(matches!(stale_probe, ReleaseAttempt::StaleOwner));
        let active_probe = ownership.emit_release_if_owner(gen3, || Ok(()));
        assert!(matches!(active_probe, ReleaseAttempt::Released));

        // Unblock gen2 sender -> claimer finishes immediately and returns gen3.
        let _ = unblock2_tx.send(());
        assert_eq!(claimer.join().unwrap(), gen3);
        let _ = sender2.join().unwrap();
    }

    #[test]
    fn arm_refuses_to_open_gate_when_pending_cleanup_release_fails_until_recovery() {
        let ownership = Arc::new(InputOwnership::new());
        let shared_os = Arc::new(AtomicU64::new(0));
        let inp = MockInputController::new()
            .with_ownership(Arc::clone(&ownership))
            .with_shared_release_counter(Arc::clone(&shared_os));

        inp.arm(1).unwrap();
        let gen_after_first_arm = ownership.current_gen();
        inp.execute_intent(&InputIntent {
            run_id: 1,
            source_frame: 1,
            geometry_epoch: 1,
            expires_at: Instant::now() + Duration::from_secs(1),
            action: InputAction::KeyDown(LogicalKey::MoveForward),
        })
        .unwrap();

        // Fail emergency release -> controller disarms but remains dirty (`needs_cleanup == true`).
        inp.set_fail_emergency_release(true);
        inp.emergency_release_all();
        assert!(!inp.is_armed());
        assert!(!inp.is_released_cleanly());
        assert_eq!(shared_os.load(Ordering::SeqCst), 0);

        // Retrying `arm(2)` while cleanup release still fails MUST fail, keep gate closed, and
        // NOT advance ownership generation.
        let arm_err = inp.arm(2).unwrap_err();
        assert!(matches!(arm_err, PlatformError::Input(_)));
        assert!(!inp.is_armed(), "failed pending cleanup must refuse to arm gate");
        assert!(!inp.is_released_cleanly());
        assert_eq!(
            ownership.current_gen(),
            gen_after_first_arm,
            "failed arm() must not advance InputOwnership generation"
        );
        assert!(
            inp.held_inputs().keys.contains(&LogicalKey::MoveForward),
            "held inputs must remain tracked until cleanup release succeeds"
        );

        // Once OS release recovers, `arm(2)` completes pending cleanup release, clears held state,
        // advances ownership, and opens the gate.
        inp.set_fail_emergency_release(false);
        inp.arm(2).unwrap();
        assert!(inp.is_armed());
        assert_eq!(inp.active_run_id(), 2);
        assert_eq!(ownership.current_gen(), gen_after_first_arm + 1);
        assert!(inp.held_inputs().is_empty());
        assert!(
            shared_os.load(Ordering::SeqCst) >= 1,
            "recovery arm() must have confirmed the pending whitelist release first"
        );

        inp.emergency_release_all();
    }

    #[test]
    fn send_failure_disarms_resets_held_inputs_and_releases_whitelist() {
        let input = MockInputController::new();
        input.arm(5).unwrap();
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
        input.arm(6).unwrap();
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
        input.arm(7).unwrap();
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

    #[test]
    fn replay_from_dir_with_cancel_stops_decoding_subsequent_frames_immediately() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let tmp = std::env::temp_dir().join(format!(
            "petit_replay_cancel_test_{}_{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&tmp).unwrap();

        // Create only 2 valid PNGs; entry #3 points to a missing file so attempting to decode
        // it would fail with `PlatformError::Replay` instead of `PlatformError::ReplayCancelled`.
        for (name, rgb) in [("f1.png", [10u8, 20, 30]), ("f2.png", [40u8, 50, 60])] {
            let file = File::create(tmp.join(name)).unwrap();
            let mut enc = png::Encoder::new(std::io::BufWriter::new(file), 4, 4);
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
                    seq: 1,
                    timestamp_ms: 0,
                    geometry_epoch: 1,
                    system_relative_time_100ns: None,
                },
                ReplayFrameEntry {
                    file: "f2.png".into(),
                    seq: 2,
                    timestamp_ms: 100,
                    geometry_epoch: 1,
                    system_relative_time_100ns: None,
                },
                ReplayFrameEntry {
                    file: "missing_f3.png".into(),
                    seq: 3,
                    timestamp_ms: 200,
                    geometry_epoch: 1,
                    system_relative_time_100ns: None,
                },
            ],
        };
        fs::write(
            tmp.join("manifest.json"),
            serde_json::to_string_pretty(&manifest).unwrap(),
        )
        .unwrap();

        // 1. Trigger cancel deterministically right after decoding frame #2 (idx == 1).
        let cancel = AtomicBool::new(false);
        let mut decoded = 0usize;
        let res = ReplayFrameSource::from_dir_with_cancel_hook(
            &tmp,
            Instant::now(),
            &cancel,
            |idx| {
                decoded += 1;
                if idx == 1 {
                    cancel.store(true, Ordering::SeqCst);
                }
            },
        );
        assert!(
            matches!(res, Err(PlatformError::ReplayCancelled)),
            "expected ReplayCancelled before decoding frame #3, got {:?}",
            res.err()
        );
        assert_eq!(decoded, 2, "frame #3 must never be decoded after cancel");

        // 2. Pre-set cancel returns ReplayCancelled immediately without decoding any frame.
        let pre_cancel = AtomicBool::new(true);
        let res_pre = ReplayFrameSource::from_dir_with_cancel(&tmp, Instant::now(), &pre_cancel);
        assert!(matches!(res_pre, Err(PlatformError::ReplayCancelled)));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn r4_frame_slot_capture_fresh_after_logs_frozen_outside_lock_without_reentrant_deadlock() {
        struct ReentrantSlotSubscriber {
            slot: Arc<FrameSlot>,
            events_seen: Arc<AtomicUsize>,
        }

        impl tracing::Subscriber for ReentrantSlotSubscriber {
            fn enabled(&self, _metadata: &tracing::Metadata<'_>) -> bool {
                true
            }
            fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
                tracing::span::Id::from_u64(1)
            }
            fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}
            fn record_follows_from(
                &self,
                _span: &tracing::span::Id,
                _follows: &tracing::span::Id,
            ) {
            }
            fn event(&self, _event: &tracing::Event<'_>) {
                // Re-acquires `slot.inner.lock()` synchronously inside `tracing::warn!`.
                // If `capture_fresh_after` held `FrameSlot.inner` while logging, this would deadlock.
                let _ = self.slot.latest();
                self.events_seen.fetch_add(1, Ordering::SeqCst);
            }
            fn enter(&self, _span: &tracing::span::Id) {}
            fn exit(&self, _span: &tracing::span::Id) {}
        }

        let slot = Arc::new(FrameSlot::new());
        let events_seen = Arc::new(AtomicUsize::new(0));
        let sub = ReentrantSlotSubscriber {
            slot: Arc::clone(&slot),
            events_seen: Arc::clone(&events_seen),
        };

        tracing::subscriber::with_default(sub, || {
            let anchor = Instant::now();
            // 1. Timeout path must drop lock before `tracing::warn!`.
            let err_timeout = slot
                .capture_fresh_after(anchor, Duration::from_millis(10))
                .expect_err("empty slot must time out");
            assert!(matches!(err_timeout, PlatformError::FrozenFrame(_)));

            // 2. Closed-slot path must also drop lock before `tracing::warn!`.
            slot.close();
            let err_closed = slot
                .capture_fresh_after(anchor, Duration::from_millis(10))
                .expect_err("closed slot must return FrozenFrame");
            assert!(matches!(err_closed, PlatformError::FrozenFrame(_)));
        });

        assert!(
            events_seen.load(Ordering::SeqCst) >= 2,
            "expected re-entrant subscriber to observe both FrozenFrame warnings without deadlocking"
        );
    }

    #[test]
    fn batch3_r6_cursor_confinement_geometry_invariants() {
        // 1. Windowed 2560x1440 client on 3840x2160 monitor with 40px taskbar -> safe_rect inset 4px.
        let client = ScreenRect {
            left: 100,
            top: 80,
            right: 2660,
            bottom: 1520,
        };
        let work = ScreenRect {
            left: 0,
            top: 0,
            right: 3840,
            bottom: 2120,
        };
        let safe = compute_safe_cursor_rect(client, work, SAFE_CURSOR_INSET_PX).unwrap();
        assert_eq!(
            safe,
            ScreenRect {
                left: 104,
                top: 84,
                right: 2656,
                bottom: 1516,
            }
        );

        // 2. Unity CursorLockMode.Locked 0x0 and 1x1 clip rects inside safe_rect -> already_confined!
        let unity_0x0 = ScreenRect {
            left: 1380,
            top: 800,
            right: 1380,
            bottom: 800,
        };
        let unity_1x1 = ScreenRect {
            left: 1380,
            top: 800,
            right: 1381,
            bottom: 801,
        };
        assert!(is_clip_already_confined(unity_0x0, safe));
        assert!(is_clip_already_confined(unity_1x1, safe));
        assert!(is_clip_already_confined(safe, safe));

        // 3. Unconstrained desktop clip rect (0..3840 x 0..2160) -> NOT confined!
        let full_desktop = ScreenRect {
            left: 0,
            top: 0,
            right: 3840,
            bottom: 2160,
        };
        assert!(!is_clip_already_confined(full_desktop, safe));

        // 4. Inverted clip rect fails closed (`false`).
        assert!(!is_clip_already_confined(
            ScreenRect {
                left: 500,
                top: 500,
                right: 400,
                bottom: 600,
            },
            safe
        ));

        // 5. Partial off-screen window clamps against monitor rcWork (including negative multi-monitor coords).
        let left_monitor_work = ScreenRect {
            left: -1920,
            top: 0,
            right: 0,
            bottom: 1040,
        };
        let overhanging_client = ScreenRect {
            left: -2000,
            top: 20,
            right: -80,
            bottom: 1100,
        };
        let clamped = compute_safe_cursor_rect(overhanging_client, left_monitor_work, 4).unwrap();
        assert_eq!(
            clamped,
            ScreenRect {
                left: -1916,
                top: 24,
                right: -84,
                bottom: 1036,
            }
        );

        // 6. Anchor lies inside safe_rect at (0.35*W, 0.55*H), and outside points are detected.
        let anchor = safe_cursor_anchor(safe);
        assert!(is_point_inside_rect(anchor, safe));
        assert!(!is_point_inside_rect([10, 10], safe));
        assert!(!is_point_inside_rect([safe.right, safe.top], safe));
        assert_eq!(anchor, [104 + ((2552 * 35) / 100), 84 + ((1432 * 55) / 100)]);

        // 7. Degenerate/disjoint intersection returns None.
        assert!(compute_safe_cursor_rect(
            ScreenRect {
                left: 5000,
                top: 0,
                right: 6000,
                bottom: 720,
            },
            work,
            4
        )
        .is_none());
    }
}

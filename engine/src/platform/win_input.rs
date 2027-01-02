//! Single authoritative Windows `SendInput` controller.
//!
//! Enforces Invariant 1:
//! - Linearized armed input gate (`arm(run_id)` / `disarm()` + `io_lock` + lock-free in-flight
//!   syscall window) with live OS window checks (`IsWindow`, `IsIconic`, `GetForegroundWindow`,
//!   `GetClientRect` 16:9, `geometry_epoch`) inside `io_lock`.
//! - Every action (including `MouseLeftDown` / `MouseRightDown` move+press) is prepared completely
//!   BEFORE entering the syscall window and dispatched in ONE single atomic `SendInput` call.
//! - Authoritative `HeldInputs` is updated ONLY after confirmed `SendInput` success; any OS send
//!   failure disarms, resets authoritative state, and emits a full whitelist release.
//! - Zero `sleep` anywhere inside `WinInputController` or while holding `io_lock`.
//! - 3-step lock-free `emergency_release_all()` releasing the full `LogicalKey::ALL` whitelist
//!   plus left/right mouse buttons without blocking on `io_lock`.

use crate::game::{is_valid_16_9, ClientPoint, LogicalKey};
use crate::platform::win_display::{
    hwnd_from_raw, is_window_foreground, is_window_minimized, is_window_valid, query_window_dpi,
    query_window_geometry, query_window_monitor, ThreadDpiGuard,
};
use crate::platform::{
    compute_safe_cursor_rect, is_clip_already_confined, is_point_inside_rect,
    normalize_virtual_screen_coord, safe_cursor_anchor, GeometryKey, HeldInputs, InputAction,
    InputController, InputIntent, InputOwnership, LinearizedGate, PlatformError, ReleaseAttempt,
    ScreenRect, SharedGeometryState, WindowState, SAFE_CURSOR_INSET_PX,
};
use std::mem::{size_of, zeroed};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, TryLockError};
use std::time::Instant;
use windows::Win32::Foundation::{POINT, RECT};
use windows::Win32::Graphics::Gdi::{
    ClientToScreen, GetMonitorInfoW, MonitorFromWindow, MONITORINFO, MONITOR_DEFAULTTONEAREST,
};
use windows::Win32::UI::Input::KeyboardAndMouse::{
    GetAsyncKeyState, MapVirtualKeyW, SendInput, INPUT, INPUT_0, INPUT_KEYBOARD, INPUT_MOUSE,
    KEYBDINPUT, KEYEVENTF_KEYUP, KEYEVENTF_SCANCODE, MAPVK_VK_TO_VSC, MOUSEEVENTF_ABSOLUTE,
    MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP, MOUSEEVENTF_MOVE, MOUSEEVENTF_RIGHTDOWN,
    MOUSEEVENTF_RIGHTUP, MOUSEEVENTF_VIRTUALDESK, MOUSEINPUT, MOUSE_EVENT_FLAGS, VIRTUAL_KEY,
};
use windows::Win32::UI::WindowsAndMessaging::{
    ClipCursor, GetClipCursor, GetCursorPos, GetSystemMetrics, SetCursorPos, SM_CXVIRTUALSCREEN,
    SM_CYVIRTUALSCREEN, SM_XVIRTUALSCREEN, SM_YVIRTUALSCREEN,
};

pub use crate::platform::MIN_KEY_PULSE_MS;

/// Lock-free flag recording whether `WinInputController` currently holds a microsecond-scoped
/// `ClipCursor` rect around a single `SendInput` batch. Checked & cleared lock-free inside
/// `send_raw_whitelist_release()` and `emergency_release_inner()` so a clip can NEVER leak across
/// emergency stop, `FocusLost`, or panic unwind (`R6` Invariant 4).
static CURSOR_CLIP_ACTIVE: AtomicBool = AtomicBool::new(false);

/// Lock-free emergency release of any active `WinInputController` cursor clip.
#[inline]
fn release_active_cursor_clip_lock_free() {
    if CURSOR_CLIP_ACTIVE.swap(false, Ordering::SeqCst) {
        let _ = unsafe { ClipCursor(None) };
    }
}

/// Query `inset(ClientRect ∩ MonitorFromWindow(MONITOR_DEFAULTTONEAREST).rcWork, 4 px)` in
/// PMv2 physical screen coordinates (`R6` Invariant 2).
fn query_safe_cursor_rect(hwnd_raw: isize) -> Option<ScreenRect> {
    let _dpi = ThreadDpiGuard::enter_pmv2();
    let hwnd = hwnd_from_raw(hwnd_raw);
    let geom = query_window_geometry(hwnd).ok()?;
    let client_rect = ScreenRect {
        left: geom.client_origin[0],
        top: geom.client_origin[1],
        right: geom.client_origin[0].saturating_add(geom.client_size[0]),
        bottom: geom.client_origin[1].saturating_add(geom.client_size[1]),
    };
    let hmon = unsafe { MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST) };
    if hmon.is_invalid() {
        return None;
    }
    let mut mi: MONITORINFO = unsafe { zeroed() };
    mi.cbSize = size_of::<MONITORINFO>() as u32;
    if !unsafe { GetMonitorInfoW(hmon, &mut mi) }.as_bool() {
        return None;
    }
    let work_rect = ScreenRect {
        left: mi.rcWork.left,
        top: mi.rcWork.top,
        right: mi.rcWork.right,
        bottom: mi.rcWork.bottom,
    };
    compute_safe_cursor_rect(client_rect, work_rect, SAFE_CURSOR_INSET_PX)
}

/// Microsecond-scoped RAII cursor confinement guard (`R6` Invariants 1–4):
/// - Acquired ONLY around a single `send_inputs(&batch)` inside `io_lock + syscall_guard` for
///   `MoveRel3d` and initial `LEFTDOWN`/`RIGHTDOWN` holds (NEVER across `sleep` or hold guards).
/// - If `GetClipCursor` is already confined inside `safe_rect` (e.g. Unity `0×0`/`1×1` lock),
///   performs ZERO `SetCursorPos` / `ClipCursor` mutations.
/// - Otherwise, if the unconfined OS cursor sits outside `safe_rect`, moves it to the in-client
///   anchor `(0.35*W, 0.55*H)` and clips to `safe_rect` for the duration of `send_inputs(&batch)`.
/// - `Drop` unconditionally restores `ClipCursor(None)` and clears `CURSOR_CLIP_ACTIVE`.
struct ScopedCursorClip {
    _private: (),
}

impl ScopedCursorClip {
    fn enter_for_window(hwnd_raw: isize) -> Option<Self> {
        let _dpi = ThreadDpiGuard::enter_pmv2();
        let safe = query_safe_cursor_rect(hwnd_raw)?;

        let mut cur_clip = RECT::default();
        if unsafe { GetClipCursor(&mut cur_clip) }.is_ok() {
            let clip_rect = ScreenRect {
                left: cur_clip.left,
                top: cur_clip.top,
                right: cur_clip.right,
                bottom: cur_clip.bottom,
            };
            if is_clip_already_confined(clip_rect, safe) {
                return None;
            }
        }

        let mut cur_pt = POINT::default();
        if unsafe { GetCursorPos(&mut cur_pt) }.is_ok()
            && !is_point_inside_rect([cur_pt.x, cur_pt.y], safe)
        {
            let anchor = safe_cursor_anchor(safe);
            let _ = unsafe { SetCursorPos(anchor[0], anchor[1]) };
        }

        let clip = RECT {
            left: safe.left,
            top: safe.top,
            right: safe.right,
            bottom: safe.bottom,
        };
        // Set flag BEFORE `ClipCursor(Some)` so a concurrent emergency release cannot miss it.
        CURSOR_CLIP_ACTIVE.store(true, Ordering::SeqCst);
        if unsafe { ClipCursor(Some(&clip)) }.is_ok() {
            Some(Self { _private: () })
        } else {
            CURSOR_CLIP_ACTIVE.store(false, Ordering::SeqCst);
            None
        }
    }
}

impl Drop for ScopedCursorClip {
    fn drop(&mut self) {
        let _ = unsafe { ClipCursor(None) };
        CURSOR_CLIP_ACTIVE.store(false, Ordering::SeqCst);
    }
}

struct WinIoState {
    held: HeldInputs,
}

/// Single Windows `SendInput` controller bound to one game `HWND`.
pub struct WinInputController {
    hwnd_raw: isize,
    enforce_16_9: bool,
    geometry_state: Arc<SharedGeometryState>,
    ownership: Arc<InputOwnership>,
    owner_gen: AtomicU64,
    gate: LinearizedGate,
    io_lock: Mutex<WinIoState>,
}

impl WinInputController {
    pub fn new(hwnd_raw: isize) -> Self {
        Self::with_geometry_state(hwnd_raw, Arc::new(SharedGeometryState::new()), true)
    }

    pub fn with_geometry_state(
        hwnd_raw: isize,
        geometry_state: Arc<SharedGeometryState>,
        enforce_16_9: bool,
    ) -> Self {
        Self {
            hwnd_raw,
            enforce_16_9,
            geometry_state,
            ownership: Arc::clone(InputOwnership::global()),
            owner_gen: AtomicU64::new(0),
            gate: LinearizedGate::new(),
            io_lock: Mutex::new(WinIoState {
                held: HeldInputs::empty(),
            }),
        }
    }

    pub fn geometry_state(&self) -> Arc<SharedGeometryState> {
        Arc::clone(&self.geometry_state)
    }

    /// Map a client-area physical pixel point to virtual-screen coordinates.
    pub fn client_to_screen(&self, pt: ClientPoint) -> Result<[i32; 2], PlatformError> {
        let _dpi = ThreadDpiGuard::enter_pmv2();
        let mut p = POINT { x: pt.x, y: pt.y };
        if !unsafe { ClientToScreen(hwnd_from_raw(self.hwnd_raw), &mut p) }.as_bool() {
            return Err(PlatformError::Input("ClientToScreen failed".into()));
        }
        Ok([p.x, p.y])
    }

    /// Read the current cursor position in physical screen coordinates (PMv2).
    pub fn get_cursor_pos() -> Result<[i32; 2], PlatformError> {
        let _dpi = ThreadDpiGuard::enter_pmv2();
        let mut p = POINT::default();
        unsafe { GetCursorPos(&mut p) }
            .map_err(|e| PlatformError::Input(format!("GetCursorPos: {e}")))?;
        Ok([p.x, p.y])
    }

    /// Query Windows OS key state (`GetAsyncKeyState`): returns true if the virtual key is down.
    pub fn is_vk_down(vk: u16) -> bool {
        (unsafe { GetAsyncKeyState(i32::from(vk)) } as u16 & 0x8000) != 0
    }

    fn build_mouse_abs_input(&self, pt: ClientPoint) -> Result<INPUT, PlatformError> {
        let screen_xy = self.client_to_screen(pt)?;
        let _dpi = ThreadDpiGuard::enter_pmv2();
        let vx = unsafe { GetSystemMetrics(SM_XVIRTUALSCREEN) };
        let vy = unsafe { GetSystemMetrics(SM_YVIRTUALSCREEN) };
        let vw = unsafe { GetSystemMetrics(SM_CXVIRTUALSCREEN) }.max(1);
        let vh = unsafe { GetSystemMetrics(SM_CYVIRTUALSCREEN) }.max(1);

        let nx = normalize_virtual_screen_coord(screen_xy[0], vx, vw);
        let ny = normalize_virtual_screen_coord(screen_xy[1], vy, vh);

        Ok(mouse_input(
            nx,
            ny,
            MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
        ))
    }

    fn emit_whitelist_release_if_owner(&self) -> ReleaseAttempt {
        let gen_token = self.owner_gen.load(Ordering::SeqCst);
        self.ownership
            .emit_release_if_owner(gen_token, send_raw_whitelist_release)
    }

    fn apply_pending_cleanup(&self, guard: &mut WinIoState) -> Result<(), PlatformError> {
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

    fn reject_if_stale_owner(&self, guard: &mut WinIoState) -> Result<(), PlatformError> {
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

    fn recover_from_send_failure(&self, guard: &mut WinIoState) {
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

    fn verify_live_gate_and_window(
        &self,
        run_id: u64,
        expected_epoch: u64,
    ) -> Result<(), PlatformError> {
        if !self.gate.check_armed_for(run_id) {
            return Err(PlatformError::InputDisarmed);
        }
        if !is_window_valid(self.hwnd_raw) {
            return Err(PlatformError::WindowClosed);
        }
        if is_window_minimized(self.hwnd_raw) {
            return Err(PlatformError::InputRejected("window is minimized".into()));
        }
        if !is_window_foreground(self.hwnd_raw) {
            return Err(PlatformError::InputRejected(
                "window is not foreground".into(),
            ));
        }

        let geom = query_window_geometry(hwnd_from_raw(self.hwnd_raw))
            .map_err(|e| PlatformError::WindowUnavailable(e.into()))?;
        let cw = geom.client_size[0] as u32;
        let ch = geom.client_size[1] as u32;
        if self.enforce_16_9 && !is_valid_16_9(cw, ch) {
            return Err(PlatformError::InvalidAspectRatio {
                width: cw,
                height: ch,
            });
        }

        let live_epoch = self.geometry_state.observe(GeometryKey {
            client_size: [cw, ch],
            dpi: query_window_dpi(self.hwnd_raw),
            monitor_handle: query_window_monitor(self.hwnd_raw),
        });
        if live_epoch != expected_epoch {
            return Err(PlatformError::InputRejected(format!(
                "geometry_epoch mismatch (live={live_epoch}, intent={expected_epoch})"
            )));
        }
        Ok(())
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
        self.verify_live_gate_and_window(run_id, geometry_epoch)?;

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

        let mut batch: Vec<INPUT> = Vec::with_capacity(LogicalKey::ALL.len() + 2);
        for key in LogicalKey::ALL {
            let was_down = guard.held.keys.contains(&key);
            let want_down = effective_desired.keys.contains(&key);
            if was_down && !want_down {
                batch.push(key_input(key.default_vk(), true));
            }
        }
        if !release_only {
            for key in LogicalKey::ALL {
                let was_down = guard.held.keys.contains(&key);
                let want_down = effective_desired.keys.contains(&key);
                if !was_down && want_down {
                    batch.push(key_input(key.default_vk(), false));
                }
            }
        }
        let mut initial_mouse_down = false;
        if guard.held.left_mouse && !effective_desired.left_mouse {
            batch.push(mouse_input(0, 0, MOUSEEVENTF_LEFTUP));
        } else if !release_only && !guard.held.left_mouse && effective_desired.left_mouse {
            batch.push(mouse_input(0, 0, MOUSEEVENTF_LEFTDOWN));
            initial_mouse_down = true;
        }
        if guard.held.right_mouse && !effective_desired.right_mouse {
            batch.push(mouse_input(0, 0, MOUSEEVENTF_RIGHTUP));
        } else if !release_only && !guard.held.right_mouse && effective_desired.right_mouse {
            batch.push(mouse_input(0, 0, MOUSEEVENTF_RIGHTDOWN));
            initial_mouse_down = true;
        }

        if batch.is_empty() {
            return Ok(());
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
        let clip_guard = if initial_mouse_down {
            ScopedCursorClip::enter_for_window(self.hwnd_raw)
        } else {
            None
        };
        let send_res = send_inputs(&batch);
        drop(clip_guard);
        drop(ownership_guard);
        drop(syscall_guard);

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

/// Lock-free raw OS release of every whitelisted logical key + left/right mouse buttons,
/// plus lock-free cleanup of any active `WinInputController` cursor clip (`R6` Invariant 4).
/// Returns `Err` and logs via `tracing::error!` if `SendInput` fails or sends fewer than all events.
/// Safe to invoke from panic hooks, `SetConsoleCtrlHandler`, or `emergency_release_all()`.
pub fn send_raw_whitelist_release() -> Result<(), PlatformError> {
    release_active_cursor_clip_lock_free();
    let mut batch: Vec<INPUT> = Vec::with_capacity(LogicalKey::ALL.len() + 2);
    for key in LogicalKey::ALL {
        batch.push(key_input(key.default_vk(), true));
    }
    batch.push(mouse_input(0, 0, MOUSEEVENTF_LEFTUP));
    batch.push(mouse_input(0, 0, MOUSEEVENTF_RIGHTUP));
    if let Err(err) = send_inputs(&batch) {
        tracing::error!("emergency whitelist SendInput release failed: {err}");
        return Err(err);
    }
    Ok(())
}

impl InputController for WinInputController {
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
        if !is_window_valid(self.hwnd_raw) {
            return Err(PlatformError::WindowClosed);
        }
        let is_minimized = is_window_minimized(self.hwnd_raw);
        let is_foreground = is_window_foreground(self.hwnd_raw);
        let (client_origin, client_size, epoch) =
            match query_window_geometry(hwnd_from_raw(self.hwnd_raw)) {
                Ok(g) => {
                    let size = [g.client_size[0] as u32, g.client_size[1] as u32];
                    let epoch = self.geometry_state.observe(GeometryKey {
                        client_size: size,
                        dpi: query_window_dpi(self.hwnd_raw),
                        monitor_handle: query_window_monitor(self.hwnd_raw),
                    });
                    (g.client_origin, size, epoch)
                }
                Err(_) => ([0, 0], [0, 0], self.geometry_state.current_epoch()),
            };
        Ok(WindowState {
            hwnd: self.hwnd_raw,
            client_origin,
            client_size,
            is_foreground,
            is_minimized,
            geometry_epoch: epoch,
        })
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
        self.verify_live_gate_and_window(intent.run_id, intent.geometry_epoch)?;

        // Prepare the complete atomic `SendInput` batch BEFORE entering the linearized syscall window.
        let mut batch: Vec<INPUT> = Vec::with_capacity(2);
        match intent.action {
            InputAction::MoveAbs(pt) => {
                batch.push(self.build_mouse_abs_input(pt)?);
            }
            InputAction::MouseLeftDown(pt) => {
                batch.push(self.build_mouse_abs_input(pt)?);
                batch.push(mouse_input(0, 0, MOUSEEVENTF_LEFTDOWN));
            }
            InputAction::MouseLeftUp => {
                batch.push(mouse_input(0, 0, MOUSEEVENTF_LEFTUP));
            }
            InputAction::MouseRightDown(pt) => {
                batch.push(self.build_mouse_abs_input(pt)?);
                batch.push(mouse_input(0, 0, MOUSEEVENTF_RIGHTDOWN));
            }
            InputAction::MouseRightUp => {
                batch.push(mouse_input(0, 0, MOUSEEVENTF_RIGHTUP));
            }
            InputAction::MoveRel3d { dx, dy } => {
                batch.push(mouse_input(dx, dy, MOUSEEVENTF_MOVE));
            }
            InputAction::KeyDown(key) => {
                batch.push(key_input(key.default_vk(), false));
            }
            InputAction::KeyUp(key) => {
                batch.push(key_input(key.default_vk(), true));
            }
            InputAction::ReleaseAll => unreachable!(),
        }

        // Atomically enter the OS syscall window ONLY if still armed for `intent.run_id`.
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
        let clip_guard = if matches!(intent.action, InputAction::MoveRel3d { .. }) {
            ScopedCursorClip::enter_for_window(self.hwnd_raw)
        } else {
            None
        };
        let send_res = send_inputs(&batch);
        drop(clip_guard);
        drop(ownership_guard);
        drop(syscall_guard);

        if let Err(err) = send_res {
            // Partial/failed send leaves OS state uncertain: disarm, reset held state, release all.
            self.recover_from_send_failure(&mut guard);
            return Err(err);
        }

        // Commit authoritative held state ONLY after confirmed OS `SendInput` success.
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
            InputAction::KeyDown(key) => {
                guard.held.keys.insert(key);
            }
            InputAction::KeyUp(key) => {
                guard.held.keys.remove(&key);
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

impl WinInputController {
    fn emergency_release_inner(&self, deadline: Option<Instant>) -> bool {
        use crate::platform::DrainOutcome;

        // Step 1: Atomically disarm gate so NO new sender can enter the syscall window, and
        // immediately clear any active `WinInputController` cursor clip lock-free.
        self.gate.disarm();
        self.gate.mark_needs_cleanup();
        release_active_cursor_clip_lock_free();

        // Step 2: Ownership-checked immediate full whitelist release (immediate physical key-up).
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

        // Drain any other thread already inside the short `SendInput` syscall via Condvar
        // (unbounded or bounded by `deadline`), then UNCONDITIONALLY emit an ownership-checked
        // trailing whitelist release. Only mark cleanly released if full release succeeded (or
        // ownership moved).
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

impl Drop for WinInputController {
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

fn mouse_input(dx: i32, dy: i32, flags: MOUSE_EVENT_FLAGS) -> INPUT {
    INPUT {
        r#type: INPUT_MOUSE,
        Anonymous: INPUT_0 {
            mi: MOUSEINPUT {
                dx,
                dy,
                mouseData: 0,
                dwFlags: flags,
                time: 0,
                dwExtraInfo: 0,
            },
        },
    }
}

fn key_input(vk: u16, key_up: bool) -> INPUT {
    let scan = unsafe { MapVirtualKeyW(u32::from(vk), MAPVK_VK_TO_VSC) } as u16;
    let mut flags = KEYEVENTF_SCANCODE;
    if key_up {
        flags |= KEYEVENTF_KEYUP;
    }
    INPUT {
        r#type: INPUT_KEYBOARD,
        Anonymous: INPUT_0 {
            ki: KEYBDINPUT {
                wVk: VIRTUAL_KEY(0),
                wScan: scan,
                dwFlags: flags,
                time: 0,
                dwExtraInfo: 0,
            },
        },
    }
}

fn send_inputs(inputs: &[INPUT]) -> Result<(), PlatformError> {
    if inputs.is_empty() {
        return Ok(());
    }
    let sent = unsafe { SendInput(inputs, size_of::<INPUT>() as i32) };
    if sent as usize != inputs.len() {
        return Err(PlatformError::Input(format!(
            "SendInput sent {sent}/{} events (possible UIPI / privilege mismatch)",
            inputs.len()
        )));
    }
    Ok(())
}

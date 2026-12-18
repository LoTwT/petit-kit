//! Single authoritative Windows `SendInput` controller.
//!
//! Enforces Invariant 1: `emergency_release_all()` executes directly in HAL,
//! releasing every held keyboard key and mouse button immediately without waiting
//! on task threads, inference, or UI.

use crate::game::{ClientPoint, LogicalKey};
use crate::platform::win_display::{hwnd_from_raw, ThreadDpiGuard};
use crate::platform::{InputAction, InputController, PlatformError};
use std::collections::HashSet;
use std::mem::size_of;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::thread;
use std::time::{Duration, Instant};
use windows::Win32::Foundation::POINT;
use windows::Win32::Graphics::Gdi::ClientToScreen;
use windows::Win32::UI::Input::KeyboardAndMouse::{
    GetAsyncKeyState, MapVirtualKeyW, SendInput, INPUT, INPUT_0, INPUT_KEYBOARD, INPUT_MOUSE,
    KEYBDINPUT, KEYEVENTF_KEYUP, KEYEVENTF_SCANCODE, MAPVK_VK_TO_VSC, MOUSEEVENTF_ABSOLUTE,
    MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP, MOUSEEVENTF_MOVE, MOUSEEVENTF_RIGHTDOWN,
    MOUSEEVENTF_RIGHTUP, MOUSEEVENTF_VIRTUALDESK, MOUSEINPUT, MOUSE_EVENT_FLAGS, VIRTUAL_KEY,
};
use windows::Win32::UI::WindowsAndMessaging::{
    GetCursorPos, GetSystemMetrics, SM_CXVIRTUALSCREEN, SM_CYVIRTUALSCREEN, SM_XVIRTUALSCREEN,
    SM_YVIRTUALSCREEN,
};

/// Minimum key-hold duration to avoid Unity / game-loop frame-drop misses.
pub const MIN_KEY_PULSE_MS: u64 = 20;

/// Single Windows `SendInput` controller bound to one game `HWND`.
pub struct WinInputController {
    hwnd_raw: isize,
    held_keys: Mutex<HashSet<u16>>,
    left_down: AtomicBool,
    right_down: AtomicBool,
}

impl WinInputController {
    pub fn new(hwnd_raw: isize) -> Self {
        Self {
            hwnd_raw,
            held_keys: Mutex::new(HashSet::new()),
            left_down: AtomicBool::new(false),
            right_down: AtomicBool::new(false),
        }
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

    /// Directly execute `emergency_release_all` and return the measured wall-clock elapsed time.
    pub fn emergency_release_all_timed(&self) -> Duration {
        let t0 = Instant::now();
        self.emergency_release_all();
        t0.elapsed()
    }

    fn send_mouse_abs(&self, screen_xy: [i32; 2], extra_flags: MOUSE_EVENT_FLAGS) -> Result<(), PlatformError> {
        let _dpi = ThreadDpiGuard::enter_pmv2();
        let vx = unsafe { GetSystemMetrics(SM_XVIRTUALSCREEN) };
        let vy = unsafe { GetSystemMetrics(SM_YVIRTUALSCREEN) };
        let vw = unsafe { GetSystemMetrics(SM_CXVIRTUALSCREEN) }.max(1);
        let vh = unsafe { GetSystemMetrics(SM_CYVIRTUALSCREEN) }.max(1);

        // Windows SendInput absolute coordinate mapping: [0, 65535] maps across [0, vw - 1].
        let denom_x = (vw - 1).max(1) as i64;
        let denom_y = (vh - 1).max(1) as i64;
        let nx = (((i64::from(screen_xy[0] - vx) * 65535) + denom_x / 2) / denom_x)
            .clamp(0, 65535) as i32;
        let ny = (((i64::from(screen_xy[1] - vy) * 65535) + denom_y / 2) / denom_y)
            .clamp(0, 65535) as i32;

        let input = mouse_input(
            nx,
            ny,
            MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK | extra_flags,
        );
        send_inputs(&[input])
    }

    fn send_key(&self, vk: u16, up: bool) -> Result<(), PlatformError> {
        let input = key_input(vk, up);
        send_inputs(&[input])
    }
}

impl InputController for WinInputController {
    fn execute(&self, action: InputAction) -> Result<(), PlatformError> {
        match action {
            InputAction::MoveAbs(pt) => {
                let sxy = self.client_to_screen(pt)?;
                self.send_mouse_abs(sxy, MOUSE_EVENT_FLAGS(0))
            }
            InputAction::ClickLeft(pt) => {
                let sxy = self.client_to_screen(pt)?;
                self.send_mouse_abs(sxy, MOUSE_EVENT_FLAGS(0))?;
                self.left_down.store(true, Ordering::SeqCst);
                send_inputs(&[mouse_input(0, 0, MOUSEEVENTF_LEFTDOWN)])?;
                thread::sleep(Duration::from_millis(MIN_KEY_PULSE_MS));
                let res = send_inputs(&[mouse_input(0, 0, MOUSEEVENTF_LEFTUP)]);
                self.left_down.store(false, Ordering::SeqCst);
                res
            }
            InputAction::ClickRight(pt) => {
                let sxy = self.client_to_screen(pt)?;
                self.send_mouse_abs(sxy, MOUSE_EVENT_FLAGS(0))?;
                self.right_down.store(true, Ordering::SeqCst);
                send_inputs(&[mouse_input(0, 0, MOUSEEVENTF_RIGHTDOWN)])?;
                thread::sleep(Duration::from_millis(MIN_KEY_PULSE_MS));
                let res = send_inputs(&[mouse_input(0, 0, MOUSEEVENTF_RIGHTUP)]);
                self.right_down.store(false, Ordering::SeqCst);
                res
            }
            InputAction::MouseLeftDown(pt) => {
                let sxy = self.client_to_screen(pt)?;
                self.send_mouse_abs(sxy, MOUSE_EVENT_FLAGS(0))?;
                self.left_down.store(true, Ordering::SeqCst);
                send_inputs(&[mouse_input(0, 0, MOUSEEVENTF_LEFTDOWN)])
            }
            InputAction::MouseLeftUp => {
                self.left_down.store(false, Ordering::SeqCst);
                send_inputs(&[mouse_input(0, 0, MOUSEEVENTF_LEFTUP)])
            }
            InputAction::MoveRel3d { dx, dy } => {
                send_inputs(&[mouse_input(dx, dy, MOUSEEVENTF_MOVE)])
            }
            InputAction::KeyDown(key) => {
                let vk = key.default_vk();
                if let Ok(mut held) = self.held_keys.lock() {
                    held.insert(vk);
                }
                self.send_key(vk, false)
            }
            InputAction::KeyUp(key) => {
                let vk = key.default_vk();
                if let Ok(mut held) = self.held_keys.lock() {
                    held.remove(&vk);
                }
                self.send_key(vk, true)
            }
            InputAction::KeyTap { key, hold_ms } => {
                let vk = key.default_vk();
                if let Ok(mut held) = self.held_keys.lock() {
                    held.insert(vk);
                }
                self.send_key(vk, false)?;
                thread::sleep(Duration::from_millis(hold_ms.max(MIN_KEY_PULSE_MS)));
                let res = self.send_key(vk, true);
                if let Ok(mut held) = self.held_keys.lock() {
                    held.remove(&vk);
                }
                res
            }
            InputAction::ReleaseAll => {
                self.emergency_release_all();
                Ok(())
            }
        }
    }

    fn emergency_release_all(&self) {
        let mut batch: Vec<INPUT> = Vec::with_capacity(12);

        if let Ok(mut held) = self.held_keys.lock() {
            for vk in held.drain() {
                batch.push(key_input(vk, true));
            }
        } else {
            // Even if mutex was poisoned, defensively release all movement/interaction keys.
            for key in [
                LogicalKey::MoveForward,
                LogicalKey::MoveBackward,
                LogicalKey::MoveLeft,
                LogicalKey::MoveRight,
                LogicalKey::Interact,
                LogicalKey::Sprint,
            ] {
                batch.push(key_input(key.default_vk(), true));
            }
        }

        if self.left_down.swap(false, Ordering::SeqCst) {
            batch.push(mouse_input(0, 0, MOUSEEVENTF_LEFTUP));
        }
        if self.right_down.swap(false, Ordering::SeqCst) {
            batch.push(mouse_input(0, 0, MOUSEEVENTF_RIGHTUP));
        }

        if !batch.is_empty() {
            let _ = send_inputs(&batch);
        }
    }
}

impl Drop for WinInputController {
    fn drop(&mut self) {
        self.emergency_release_all();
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

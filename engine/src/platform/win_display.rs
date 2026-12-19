//! Windows DisplayConfig HDR detection (fail-fast for v1 SDR), PMv2 window geometry,
//! and 《星布谷地》 HWND discovery.

use crate::game::{is_petit_planet_window, is_valid_16_9};
use crate::platform::crop::{
    parse_advanced_color_info_2, parse_advanced_color_info_v1, sdr_white_level_to_nits,
    DEFAULT_SDR_WHITE_NITS,
};
use crate::platform::HdrStatus;
use std::ffi::c_void;
use std::mem::{size_of, zeroed};
use windows::core::BOOL;
use windows::Win32::Devices::Display::{
    DisplayConfigGetDeviceInfo, GetDisplayConfigBufferSizes, QueryDisplayConfig,
    DISPLAYCONFIG_DEVICE_INFO_GET_ADVANCED_COLOR_INFO,
    DISPLAYCONFIG_DEVICE_INFO_GET_SDR_WHITE_LEVEL, DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME,
    DISPLAYCONFIG_DEVICE_INFO_HEADER, DISPLAYCONFIG_DEVICE_INFO_TYPE,
    DISPLAYCONFIG_GET_ADVANCED_COLOR_INFO, DISPLAYCONFIG_MODE_INFO, DISPLAYCONFIG_PATH_INFO,
    DISPLAYCONFIG_SDR_WHITE_LEVEL, DISPLAYCONFIG_SOURCE_DEVICE_NAME, QDC_ONLY_ACTIVE_PATHS,
};
use windows::Win32::Foundation::{
    CloseHandle, ERROR_INSUFFICIENT_BUFFER, HANDLE, HWND, LPARAM, LUID, POINT, RECT, WIN32_ERROR,
};
use windows::Win32::Graphics::Dwm::{
    DwmGetWindowAttribute, DWMWA_CLOAKED, DWMWA_EXTENDED_FRAME_BOUNDS,
};
use windows::Win32::Graphics::Gdi::{
    ClientToScreen, GetMonitorInfoW, MonitorFromWindow, HMONITOR, MONITORINFOEXW,
    MONITOR_DEFAULTTONEAREST,
};
use windows::Win32::Security::{
    GetTokenInformation, TokenElevation, TOKEN_ELEVATION, TOKEN_QUERY,
};
use windows::Win32::System::Threading::{
    GetCurrentProcess, OpenProcess, OpenProcessToken, PROCESS_QUERY_LIMITED_INFORMATION,
};
use windows::Win32::UI::HiDpi::{
    GetDpiForWindow, SetProcessDpiAwarenessContext, SetThreadDpiAwarenessContext,
    DPI_AWARENESS_CONTEXT, DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2,
};
use windows::Win32::UI::WindowsAndMessaging::{
    EnumWindows, GetClassNameW, GetClientRect, GetForegroundWindow, GetWindow, GetWindowRect,
    GetWindowTextW, GetWindowThreadProcessId, IsIconic, IsWindow, IsWindowVisible,
    SetForegroundWindow, GW_HWNDPREV,
};

/// `DISPLAYCONFIG_DEVICE_INFO_GET_ADVANCED_COLOR_INFO_2` (Win11 24H2+, not yet in windows 0.61.3 enum).
const DEVICE_INFO_GET_ADVANCED_COLOR_INFO_2: i32 = 15;
const ERROR_SUCCESS_CODE: i32 = 0;

/// Exact 36-byte Win11 24H2 `DISPLAYCONFIG_GET_ADVANCED_COLOR_INFO_2` layout.
#[repr(C)]
#[derive(Clone, Copy)]
struct DisplayConfigGetAdvancedColorInfo2 {
    header: DISPLAYCONFIG_DEVICE_INFO_HEADER, // 20 bytes
    value: u32,                               // offset 20
    color_encoding: i32,                      // offset 24
    bits_per_color_channel: u32,              // offset 28
    active_color_mode: i32,                   // offset 32: 0=SDR, 1=WCG(ACM), 2=HDR
}

/// Enable Per-Monitor DPI Awareness v2 for the current process (idempotent).
pub fn enable_process_pmv2() {
    let _ = unsafe { SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2) };
}

/// RAII guard temporarily switching the calling thread to PMv2 DPI awareness.
pub struct ThreadDpiGuard {
    prev: DPI_AWARENESS_CONTEXT,
}

impl ThreadDpiGuard {
    pub fn enter_pmv2() -> Self {
        let prev =
            unsafe { SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2) };
        Self { prev }
    }
}

impl Drop for ThreadDpiGuard {
    fn drop(&mut self) {
        if !self.prev.0.is_null() {
            let _ = unsafe { SetThreadDpiAwarenessContext(self.prev) };
        }
    }
}

/// Physical pixel geometry of a target HWND in PMv2 coordinates.
#[derive(Debug, Clone, Copy)]
pub struct WindowGeometry {
    pub dwm_rect: Option<[i32; 4]>,
    pub window_rect: Option<[i32; 4]>,
    pub client_origin: [i32; 2],
    pub client_size: [i32; 2],
}

/// Summary of a discovered top-level window for Stage 0 diagnostics and target selection.
#[derive(Debug, Clone)]
pub struct DiscoveredWindow {
    pub hwnd: isize,
    pub class_name: String,
    pub title: String,
    pub is_game_match: bool,
    pub client_origin: [i32; 2],
    pub client_size: [u32; 2],
    pub dpi: u32,
    pub is_16_9: bool,
    pub is_foreground: bool,
    pub is_minimized: bool,
    pub hdr: HdrStatus,
}

/// Process UAC elevation state for UIPI preflight checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ElevationLevel {
    Standard,
    Elevated,
    Unknown,
}

/// UIPI compatibility check between the current engine process and a target game window.
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct UipiCheck {
    pub self_elevation: ElevationLevel,
    pub target_elevation: ElevationLevel,
    pub target_pid: u32,
    pub send_input_blocked_by_uipi: bool,
}

fn query_process_elevation(proc_handle: HANDLE) -> ElevationLevel {
    let mut token = HANDLE::default();
    if unsafe { OpenProcessToken(proc_handle, TOKEN_QUERY, &mut token) }.is_err() {
        return ElevationLevel::Unknown;
    }
    let mut elev = TOKEN_ELEVATION::default();
    let mut out_len = 0u32;
    let ok = unsafe {
        GetTokenInformation(
            token,
            TokenElevation,
            Some(&mut elev as *mut TOKEN_ELEVATION as *mut c_void),
            size_of::<TOKEN_ELEVATION>() as u32,
            &mut out_len,
        )
    }
    .is_ok();
    let _ = unsafe { CloseHandle(token) };
    if !ok {
        ElevationLevel::Unknown
    } else if elev.TokenIsElevated != 0 {
        ElevationLevel::Elevated
    } else {
        ElevationLevel::Standard
    }
}

/// Check whether `SendInput` from this process to `hwnd_raw` will be silently dropped by UIPI.
pub fn check_uipi_for_window(hwnd_raw: isize) -> UipiCheck {
    let self_elevation = query_process_elevation(unsafe { GetCurrentProcess() });
    let mut target_pid = 0u32;
    if hwnd_raw != 0 {
        unsafe {
            let _ = GetWindowThreadProcessId(hwnd_from_raw(hwnd_raw), Some(&mut target_pid));
        }
    }
    if target_pid == 0 {
        return UipiCheck {
            self_elevation,
            target_elevation: ElevationLevel::Unknown,
            target_pid: 0,
            send_input_blocked_by_uipi: false,
        };
    }

    let target_elevation =
        match unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, target_pid) } {
            Ok(proc_h) => {
                let level = query_process_elevation(proc_h);
                let _ = unsafe { CloseHandle(proc_h) };
                if level == ElevationLevel::Unknown && self_elevation == ElevationLevel::Standard {
                    // Opening token of a higher-integrity/elevated process fails with ACCESS_DENIED.
                    ElevationLevel::Elevated
                } else {
                    level
                }
            }
            Err(_) if self_elevation == ElevationLevel::Standard => ElevationLevel::Elevated,
            Err(_) => ElevationLevel::Unknown,
        };

    let send_input_blocked_by_uipi =
        self_elevation == ElevationLevel::Standard && target_elevation == ElevationLevel::Elevated;

    UipiCheck {
        self_elevation,
        target_elevation,
        target_pid,
        send_input_blocked_by_uipi,
    }
}

/// Objective OS-level window visibility classification for automated state tagging.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WindowVisibility {
    Foreground,
    Occluded,
    Background,
    Minimized,
    Closed,
}

pub fn query_window_dpi(hwnd_raw: isize) -> u32 {
    if hwnd_raw == 0 {
        return 96;
    }
    let dpi = unsafe { GetDpiForWindow(hwnd_from_raw(hwnd_raw)) };
    if dpi == 0 { 96 } else { dpi }
}

/// Query the monitor handle (`HMONITOR`) currently hosting `hwnd_raw`.
pub fn query_window_monitor(hwnd_raw: isize) -> isize {
    if hwnd_raw == 0 {
        return 0;
    }
    unsafe { MonitorFromWindow(hwnd_from_raw(hwnd_raw), MONITOR_DEFAULTTONEAREST) }.0 as isize
}

/// Request Windows to bring `hwnd_raw` to the foreground without `AttachThreadInput` or Alt-key hacks.
/// Returns `true` if Windows accepted the request or the window is already foreground.
pub fn request_window_foreground(hwnd_raw: isize) -> bool {
    if hwnd_raw == 0 || !is_window_valid(hwnd_raw) {
        return false;
    }
    if is_window_foreground(hwnd_raw) {
        return true;
    }
    unsafe { SetForegroundWindow(hwnd_from_raw(hwnd_raw)) }.as_bool()
}

/// Classify whether `hwnd_raw` is closed, minimized, foreground, occluded by another visible
/// window overlapping >= 10% of its client area, or simply unfocused in background.
pub fn classify_window_visibility(hwnd_raw: isize) -> WindowVisibility {
    if !is_window_valid(hwnd_raw) {
        return WindowVisibility::Closed;
    }
    if is_window_minimized(hwnd_raw) {
        return WindowVisibility::Minimized;
    }
    if is_window_foreground(hwnd_raw) {
        return WindowVisibility::Foreground;
    }

    let hwnd = hwnd_from_raw(hwnd_raw);
    let Ok(target_geom) = query_window_geometry(hwnd) else {
        return WindowVisibility::Background;
    };
    let tl = target_geom.client_origin[0];
    let tt = target_geom.client_origin[1];
    let tr = tl + target_geom.client_size[0];
    let tb = tt + target_geom.client_size[1];
    let target_area = (i64::from(target_geom.client_size[0])
        * i64::from(target_geom.client_size[1]))
    .max(1);

    let _dpi = ThreadDpiGuard::enter_pmv2();
    let mut cur = hwnd;
    let mut steps = 0usize;
    while steps < 256 {
        steps += 1;
        let Ok(prev) = (unsafe { GetWindow(cur, GW_HWNDPREV) }) else {
            break;
        };
        if prev.0.is_null() {
            break;
        }
        cur = prev;
        if !unsafe { IsWindowVisible(cur) }.as_bool() || unsafe { IsIconic(cur) }.as_bool() {
            continue;
        }
        let mut cloaked: u32 = 0;
        let _ = unsafe {
            DwmGetWindowAttribute(
                cur,
                DWMWA_CLOAKED,
                &mut cloaked as *mut u32 as *mut c_void,
                size_of::<u32>() as u32,
            )
        };
        if cloaked != 0 {
            continue;
        }

        let mut rc = RECT::default();
        let has_rc = unsafe {
            DwmGetWindowAttribute(
                cur,
                DWMWA_EXTENDED_FRAME_BOUNDS,
                &mut rc as *mut RECT as *mut c_void,
                size_of::<RECT>() as u32,
            )
        }
        .is_ok()
            || unsafe { GetWindowRect(cur, &mut rc) }.is_ok();
        if !has_rc {
            continue;
        }
        let ox = (tr.min(rc.right) - tl.max(rc.left)).max(0);
        let oy = (tb.min(rc.bottom) - tt.max(rc.top)).max(0);
        let overlap = i64::from(ox) * i64::from(oy);
        if overlap * 10 >= target_area {
            return WindowVisibility::Occluded;
        }
    }

    WindowVisibility::Background
}

pub fn hwnd_from_raw(raw: isize) -> HWND {
    HWND(raw as *mut c_void)
}

pub fn is_window_valid(hwnd_raw: isize) -> bool {
    hwnd_raw != 0 && unsafe { IsWindow(Some(hwnd_from_raw(hwnd_raw))) }.as_bool()
}

pub fn is_window_minimized(hwnd_raw: isize) -> bool {
    hwnd_raw != 0 && unsafe { IsIconic(hwnd_from_raw(hwnd_raw)) }.as_bool()
}

pub fn is_window_foreground(hwnd_raw: isize) -> bool {
    if hwnd_raw == 0 {
        return false;
    }
    let fg = unsafe { GetForegroundWindow() };
    fg.0 as isize == hwnd_raw
}

pub fn query_window_geometry(hwnd: HWND) -> Result<WindowGeometry, &'static str> {
    let _dpi_guard = ThreadDpiGuard::enter_pmv2();

    let mut dwm_rc = RECT::default();
    let dwm_rect = unsafe {
        DwmGetWindowAttribute(
            hwnd,
            DWMWA_EXTENDED_FRAME_BOUNDS,
            &mut dwm_rc as *mut RECT as *mut c_void,
            size_of::<RECT>() as u32,
        )
    }
    .is_ok()
    .then_some([dwm_rc.left, dwm_rc.top, dwm_rc.right, dwm_rc.bottom]);

    let mut win_rc = RECT::default();
    let window_rect = unsafe { GetWindowRect(hwnd, &mut win_rc) }
        .is_ok()
        .then_some([win_rc.left, win_rc.top, win_rc.right, win_rc.bottom]);

    if dwm_rect.is_none() && window_rect.is_none() {
        return Err("failed to read window outer frame rect");
    }
    let mut cli_rc = RECT::default();
    if unsafe { GetClientRect(hwnd, &mut cli_rc) }.is_err() {
        return Err("failed to read window client rect");
    }
    let mut origin = POINT { x: 0, y: 0 };
    if !unsafe { ClientToScreen(hwnd, &mut origin) }.as_bool() {
        return Err("ClientToScreen failed");
    }
    let (cw, ch) = (cli_rc.right - cli_rc.left, cli_rc.bottom - cli_rc.top);
    if cw <= 0 || ch <= 0 {
        return Err("window client size is zero");
    }
    Ok(WindowGeometry {
        dwm_rect,
        window_rect,
        client_origin: [origin.x, origin.y],
        client_size: [cw, ch],
    })
}

/// Query HDR/ACM status of the monitor hosting `hwnd_raw`.
pub fn query_window_hdr_info(hwnd_raw: isize) -> HdrStatus {
    let fallback = HdrStatus {
        is_hdr: false,
        is_acm_only: false,
        white_nits: DEFAULT_SDR_WHITE_NITS,
    };
    if hwnd_raw == 0 {
        return fallback;
    }
    let hmon: HMONITOR =
        unsafe { MonitorFromWindow(hwnd_from_raw(hwnd_raw), MONITOR_DEFAULTTONEAREST) };
    if hmon.0.is_null() {
        return fallback;
    }
    let Some(device_name) = get_monitor_device_name(hmon) else {
        return fallback;
    };
    let Some(paths) = query_active_display_paths() else {
        return fallback;
    };

    for path in &paths {
        let Some(src_name) =
            get_source_device_name(path.sourceInfo.adapterId, path.sourceInfo.id)
        else {
            continue;
        };
        if !wide_cstr_eq(&device_name, &src_name) {
            continue;
        }
        let target_adapter = path.targetInfo.adapterId;
        let target_id = path.targetInfo.id;
        let (is_hdr, is_acm_only) = query_target_color_state(target_adapter, target_id);
        let white_nits = query_target_sdr_white_nits(target_adapter, target_id);
        return HdrStatus {
            is_hdr,
            is_acm_only,
            white_nits,
        };
    }

    fallback
}

/// Enumerate visible top-level windows; if `title_filter` is `None`, returns matching game windows
/// first (or all visible titled windows if `include_all` is true).
pub fn enumerate_windows(
    title_filter: Option<&str>,
    include_all: bool,
) -> Vec<DiscoveredWindow> {
    struct EnumCtx<'a> {
        title_filter: Option<&'a str>,
        include_all: bool,
        fg: isize,
        out: Vec<DiscoveredWindow>,
    }

    unsafe extern "system" fn callback(hwnd: HWND, lparam: LPARAM) -> BOOL {
        let ctx = unsafe { &mut *(lparam.0 as *mut EnumCtx<'_>) };
        if !unsafe { IsWindowVisible(hwnd) }.as_bool() {
            return BOOL(1);
        }
        let mut title_buf = [0u16; 256];
        let tlen = unsafe { GetWindowTextW(hwnd, &mut title_buf) };
        if tlen <= 0 {
            return BOOL(1);
        }
        let title = String::from_utf16_lossy(&title_buf[..tlen as usize]);

        let mut class_buf = [0u16; 128];
        let clen = unsafe { GetClassNameW(hwnd, &mut class_buf) };
        let class_name = if clen > 0 {
            String::from_utf16_lossy(&class_buf[..clen as usize])
        } else {
            String::new()
        };

        let is_game = is_petit_planet_window(&class_name, &title);
        let matched = if let Some(substr) = ctx.title_filter {
            title.to_lowercase().contains(&substr.to_lowercase())
        } else {
            ctx.include_all || is_game
        };
        if !matched {
            return BOOL(1);
        }

        let hwnd_raw = hwnd.0 as isize;
        let is_minimized = unsafe { IsIconic(hwnd) }.as_bool();
        let (client_origin, client_size) = match query_window_geometry(hwnd) {
            Ok(g) => (
                g.client_origin,
                [g.client_size[0] as u32, g.client_size[1] as u32],
            ),
            Err(_) => ([0, 0], [0, 0]),
        };
        let is_16_9 = is_valid_16_9(client_size[0], client_size[1]);
        let hdr = query_window_hdr_info(hwnd_raw);

        ctx.out.push(DiscoveredWindow {
            hwnd: hwnd_raw,
            class_name,
            title,
            is_game_match: is_game,
            client_origin,
            client_size,
            dpi: query_window_dpi(hwnd_raw),
            is_16_9,
            is_foreground: ctx.fg == hwnd_raw,
            is_minimized,
            hdr,
        });
        BOOL(1)
    }

    let fg = unsafe { GetForegroundWindow() }.0 as isize;
    let mut ctx = EnumCtx {
        title_filter,
        include_all,
        fg,
        out: Vec::new(),
    };
    let _ = unsafe { EnumWindows(Some(callback), LPARAM(&mut ctx as *mut _ as isize)) };
    ctx.out
}

/// Resolve a target HWND from explicit `--hwnd`, `--title`, or default 《星布谷地》 matcher.
pub fn resolve_target_hwnd(
    explicit_hwnd: Option<isize>,
    title_filter: Option<&str>,
) -> Result<DiscoveredWindow, String> {
    if let Some(raw) = explicit_hwnd {
        if !is_window_valid(raw) {
            return Err(format!("HWND {raw} (0x{raw:X}) is not a valid window"));
        }
        let hwnd = hwnd_from_raw(raw);
        let mut title_buf = [0u16; 256];
        let tlen = unsafe { GetWindowTextW(hwnd, &mut title_buf) }.max(0) as usize;
        let title = String::from_utf16_lossy(&title_buf[..tlen]);
        let mut class_buf = [0u16; 128];
        let clen = unsafe { GetClassNameW(hwnd, &mut class_buf) }.max(0) as usize;
        let class_name = String::from_utf16_lossy(&class_buf[..clen]);
        let is_minimized = is_window_minimized(raw);
        let (client_origin, client_size) = match query_window_geometry(hwnd) {
            Ok(g) => (
                g.client_origin,
                [g.client_size[0] as u32, g.client_size[1] as u32],
            ),
            Err(_) => ([0, 0], [0, 0]),
        };
        return Ok(DiscoveredWindow {
            hwnd: raw,
            is_game_match: is_petit_planet_window(&class_name, &title),
            class_name,
            title,
            client_origin,
            client_size,
            dpi: query_window_dpi(raw),
            is_16_9: is_valid_16_9(client_size[0], client_size[1]),
            is_foreground: is_window_foreground(raw),
            is_minimized,
            hdr: query_window_hdr_info(raw),
        });
    }

    let found = enumerate_windows(title_filter, false);
    found.into_iter().next().ok_or_else(|| {
        if let Some(t) = title_filter {
            format!("no visible window matching title '{t}'")
        } else {
            "no 《星布谷地》 / Petit Planet window found (pass --hwnd or --title to override)"
                .to_string()
        }
    })
}

fn get_monitor_device_name(hmon: HMONITOR) -> Option<[u16; 32]> {
    let mut info: MONITORINFOEXW = unsafe { zeroed() };
    info.monitorInfo.cbSize = size_of::<MONITORINFOEXW>() as u32;
    let ok = unsafe { GetMonitorInfoW(hmon, &mut info.monitorInfo) };
    if ok.as_bool() {
        Some(info.szDevice)
    } else {
        None
    }
}

fn query_active_display_paths() -> Option<Vec<DISPLAYCONFIG_PATH_INFO>> {
    for _ in 0..3 {
        let mut path_count = 0u32;
        let mut mode_count = 0u32;
        let sz_err: WIN32_ERROR = unsafe {
            GetDisplayConfigBufferSizes(QDC_ONLY_ACTIVE_PATHS, &mut path_count, &mut mode_count)
        };
        if sz_err.0 != 0 || path_count == 0 {
            return None;
        }
        let mut paths = vec![DISPLAYCONFIG_PATH_INFO::default(); path_count as usize];
        let mut modes = vec![DISPLAYCONFIG_MODE_INFO::default(); mode_count as usize];
        let q_err: WIN32_ERROR = unsafe {
            QueryDisplayConfig(
                QDC_ONLY_ACTIVE_PATHS,
                &mut path_count,
                paths.as_mut_ptr(),
                &mut mode_count,
                modes.as_mut_ptr(),
                None,
            )
        };
        if q_err.0 == 0 {
            paths.truncate(path_count as usize);
            return Some(paths);
        }
        if q_err != ERROR_INSUFFICIENT_BUFFER {
            return None;
        }
    }
    None
}

fn get_source_device_name(adapter_id: LUID, source_id: u32) -> Option<[u16; 32]> {
    let mut req = DISPLAYCONFIG_SOURCE_DEVICE_NAME {
        header: DISPLAYCONFIG_DEVICE_INFO_HEADER {
            r#type: DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME,
            size: size_of::<DISPLAYCONFIG_SOURCE_DEVICE_NAME>() as u32,
            adapterId: adapter_id,
            id: source_id,
        },
        ..Default::default()
    };
    let rc = unsafe { DisplayConfigGetDeviceInfo(&mut req.header) };
    if rc == ERROR_SUCCESS_CODE {
        Some(req.viewGdiDeviceName)
    } else {
        None
    }
}

fn query_target_color_state(adapter_id: LUID, target_id: u32) -> (bool, bool) {
    let mut info2 = DisplayConfigGetAdvancedColorInfo2 {
        header: DISPLAYCONFIG_DEVICE_INFO_HEADER {
            r#type: DISPLAYCONFIG_DEVICE_INFO_TYPE(DEVICE_INFO_GET_ADVANCED_COLOR_INFO_2),
            size: size_of::<DisplayConfigGetAdvancedColorInfo2>() as u32,
            adapterId: adapter_id,
            id: target_id,
        },
        value: 0,
        color_encoding: 0,
        bits_per_color_channel: 0,
        active_color_mode: 0,
    };
    let rc2 = unsafe { DisplayConfigGetDeviceInfo(&mut info2.header) };
    if rc2 == ERROR_SUCCESS_CODE {
        return parse_advanced_color_info_2(info2.active_color_mode);
    }

    let mut info1 = DISPLAYCONFIG_GET_ADVANCED_COLOR_INFO {
        header: DISPLAYCONFIG_DEVICE_INFO_HEADER {
            r#type: DISPLAYCONFIG_DEVICE_INFO_GET_ADVANCED_COLOR_INFO,
            size: size_of::<DISPLAYCONFIG_GET_ADVANCED_COLOR_INFO>() as u32,
            adapterId: adapter_id,
            id: target_id,
        },
        ..Default::default()
    };
    let rc1 = unsafe { DisplayConfigGetDeviceInfo(&mut info1.header) };
    if rc1 == ERROR_SUCCESS_CODE {
        let flags = unsafe { info1.Anonymous.value };
        return (parse_advanced_color_info_v1(flags), false);
    }
    (false, false)
}

fn query_target_sdr_white_nits(adapter_id: LUID, target_id: u32) -> f32 {
    let mut req = DISPLAYCONFIG_SDR_WHITE_LEVEL {
        header: DISPLAYCONFIG_DEVICE_INFO_HEADER {
            r#type: DISPLAYCONFIG_DEVICE_INFO_GET_SDR_WHITE_LEVEL,
            size: size_of::<DISPLAYCONFIG_SDR_WHITE_LEVEL>() as u32,
            adapterId: adapter_id,
            id: target_id,
        },
        ..Default::default()
    };
    let rc = unsafe { DisplayConfigGetDeviceInfo(&mut req.header) };
    if rc == ERROR_SUCCESS_CODE {
        sdr_white_level_to_nits(req.SDRWhiteLevel)
    } else {
        DEFAULT_SDR_WHITE_NITS
    }
}

fn wide_cstr_eq(a: &[u16; 32], b: &[u16; 32]) -> bool {
    let la = a.iter().position(|&c| c == 0).unwrap_or(a.len());
    let lb = b.iter().position(|&c| c == 0).unwrap_or(b.len());
    a[..la] == b[..lb]
}

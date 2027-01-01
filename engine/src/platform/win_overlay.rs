//! Windows native layered in-game overlay (`WS_EX_LAYERED | WS_EX_NOACTIVATE | WS_EX_TRANSPARENT
//! | WS_EX_TOOLWINDOW | WS_EX_TOPMOST`) with Direct2D WARP software rasterization, DirectWrite
//! typography, premultiplied-alpha GDI fallback, and fail-closed `WDA_EXCLUDEFROMCAPTURE`.
//!
//! Safety invariants enforced on Windows (R1 / R2 / R3 / R6):
//! - **Lazy spawn**: `OverlayController::new()` spawns ZERO threads and ZERO windows until the
//!   first active/preview `update(...)` on Windows (zero window residue in tests/Mock/replay).
//! - **Immutable click-through while active (R1)**: `WS_EX_TRANSPARENT | WS_EX_NOACTIVATE` is
//!   unconditionally enforced throughout `Preflight`, `Running`, and `Stopping`; interactive drag
//!   is permitted ONLY in explicit `Idle`/`Stopped` preview mode using non-modal `SetCapture` +
//!   `WM_MOUSEMOVE` + `SetWindowPos(..., SWP_NOACTIVATE | SWP_NOZORDER)` (never `HTCAPTION`).
//! - **Fail-closed anti-capture (R6)**: before `ShowWindow(SW_SHOWNOACTIVATE)` when
//!   `anti_capture == true`, calls `SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)`. If
//!   that fails, refuses to show (never falling back to `WDA_MONITOR`).
//! - **PMv2 & unowned HWND (R6)**: enters `ThreadDpiGuard::enter_pmv2()` before `CreateWindowExW`
//!   and passes `hWndParent = None`.
//! - **Direct2D WARP CPU + recovery (R6)**: explicitly sets `D2D1_RENDER_TARGET_TYPE_SOFTWARE`
//!   and recreates on `D2DERR_RECREATE_TARGET`, falling back to premultiplied-alpha 32bpp GDI DIB.
//! - **Non-blocking shutdown (R2)**: `request_shutdown_nonblocking()` posts `WM_CLOSE` in `< 0.1 ms`
//!   without ever joining the overlay thread inside `stopSync <= 100 ms`.

use crate::runtime::overlay::OverlayConfig;
use crate::runtime::EngineStatus;
use crate::tasks::fishing::FishingDailyReport;

#[cfg(windows)]
mod imp {
    use super::*;
    use crate::platform::win_display::{
        hwnd_from_raw, is_window_foreground, is_window_minimized, is_window_valid,
        query_window_geometry, resolve_target_hwnd, ThreadDpiGuard,
    };
    use crate::runtime::overlay::{
        build_overlay_view_model, compute_overlay_rect, drag_window_origin_to_custom_coords,
        fixup_gdi_premultiplied_bgra, scale_dp_to_px, select_monitor_probe_rect,
        OverlayAnchorMode, OverlayDisplayMode, OverlayPosition, OverlayViewModel, RectI32,
    };
    use std::ffi::c_void;
    use std::mem::{size_of, zeroed};
    use std::ptr::null_mut;
    use std::sync::atomic::{AtomicBool, AtomicIsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::thread;
    use windows::core::{w, Interface, PCWSTR};
    use windows::Win32::Foundation::{
        COLORREF, D2DERR_RECREATE_TARGET, HWND, LPARAM, LRESULT, POINT, RECT, SIZE, WPARAM,
    };
    use windows::Win32::Graphics::Direct2D::Common::{
        D2D1_ALPHA_MODE_PREMULTIPLIED, D2D1_COLOR_F, D2D1_PIXEL_FORMAT, D2D_RECT_F,
    };
    use windows::Win32::Graphics::Direct2D::{
        D2D1CreateFactory, ID2D1DCRenderTarget, ID2D1Factory, D2D1_DRAW_TEXT_OPTIONS_CLIP,
        D2D1_FACTORY_TYPE_SINGLE_THREADED, D2D1_FEATURE_LEVEL_DEFAULT,
        D2D1_RENDER_TARGET_PROPERTIES, D2D1_RENDER_TARGET_TYPE_SOFTWARE,
        D2D1_RENDER_TARGET_USAGE_NONE, D2D1_ROUNDED_RECT,
    };
    use windows::Win32::Graphics::DirectWrite::{
        DWriteCreateFactory, IDWriteFactory, IDWriteTextFormat, DWRITE_FACTORY_TYPE_SHARED,
        DWRITE_FONT_STRETCH_NORMAL, DWRITE_FONT_STYLE_NORMAL, DWRITE_FONT_WEIGHT_REGULAR,
        DWRITE_FONT_WEIGHT_SEMI_BOLD, DWRITE_PARAGRAPH_ALIGNMENT_CENTER,
        DWRITE_TEXT_ALIGNMENT_LEADING, DWRITE_TEXT_ALIGNMENT_TRAILING,
    };
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_B8G8R8A8_UNORM;
    use windows::Win32::Graphics::Gdi::{
        CreateCompatibleDC, CreateDIBSection, CreateFontW, CreateSolidBrush, DeleteDC,
        DeleteObject, DrawTextW, FillRect, GetDC, GetMonitorInfoW, MonitorFromRect, ReleaseDC,
        SelectObject, SetBkMode, SetTextColor, AC_SRC_ALPHA, AC_SRC_OVER, BITMAPINFO,
        BITMAPINFOHEADER, BI_RGB, BLENDFUNCTION, CLEARTYPE_QUALITY, CLIP_DEFAULT_PRECIS,
        DEFAULT_CHARSET, DEFAULT_PITCH, DIB_RGB_COLORS, DT_END_ELLIPSIS, DT_LEFT, DT_RIGHT,
        DT_SINGLELINE, DT_VCENTER, FF_DONTCARE, HBITMAP, HDC, HGDIOBJ, MONITORINFO,
        MONITOR_DEFAULTTONEAREST, OUT_DEFAULT_PRECIS, TRANSPARENT,
    };
    use windows::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows::Win32::UI::HiDpi::GetDpiForWindow;
    use windows::Win32::UI::Input::KeyboardAndMouse::{
        RegisterHotKey, ReleaseCapture, SetCapture, UnregisterHotKey, HOT_KEY_MODIFIERS,
        MOD_NOREPEAT,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW, GetCursorPos,
        GetMessageW, GetWindowLongPtrW, GetWindowRect, KillTimer, PostMessageW, PostQuitMessage,
        RegisterClassExW, SetTimer, SetWindowDisplayAffinity, SetWindowLongPtrW, SetWindowPos,
        ShowWindow, TranslateMessage, UpdateLayeredWindow, CS_HREDRAW, CS_VREDRAW, GWL_EXSTYLE,
        HMENU, HWND_TOPMOST, MA_NOACTIVATE, MSG, SWP_FRAMECHANGED, SWP_NOACTIVATE, SWP_NOMOVE,
        SWP_NOSIZE, SWP_NOZORDER, SW_HIDE, SW_SHOWNOACTIVATE, ULW_ALPHA, WDA_EXCLUDEFROMCAPTURE,
        WDA_NONE, WM_APP, WM_CAPTURECHANGED, WM_CLOSE, WM_DESTROY, WM_HOTKEY, WM_LBUTTONDOWN,
        WM_LBUTTONUP, WM_MOUSEACTIVATE, WM_MOUSEMOVE, WM_TIMER, WNDCLASSEXW, WS_EX_LAYERED,
        WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_EX_TOPMOST, WS_EX_TRANSPARENT, WS_POPUP,
    };

    const WM_APP_REFRESH: u32 = WM_APP + 1;
    const TIMER_FOLLOW_ID: usize = 1;
    const TIMER_FOLLOW_INTERVAL_MS: u32 = 200;
    const HOTKEY_TOGGLE_ID: i32 = 0x504B; // "PK"

    struct SharedOverlayInput {
        config: OverlayConfig,
        status: EngineStatus,
        daily_report: Option<FishingDailyReport>,
        preview_active: bool,
        dragged_custom: Option<(i32, i32)>,
        /// Preserves the dragged preview position across 250 ms `statusSnapshot()` polls carrying
        /// the unchanged saved `OverlayConfig` until preview ends or `config` actually changes.
        preview_drag_override: Option<(i32, i32)>,
    }

    pub struct OverlayControllerInner {
        shared: Arc<Mutex<SharedOverlayInput>>,
        shutdown: Arc<AtomicBool>,
        hwnd_raw: Arc<AtomicIsize>,
        started: Mutex<bool>,
    }

    impl OverlayControllerInner {
        pub fn new() -> Self {
            Self {
                shared: Arc::new(Mutex::new(SharedOverlayInput {
                    config: OverlayConfig::default(),
                    status: EngineStatus {
                        phase: crate::runtime::EnginePhase::Idle,
                        estop_vk: 0x79,
                        freeze_threshold_ms: 1500,
                        telemetry: None,
                    },
                    daily_report: None,
                    preview_active: false,
                    dragged_custom: None,
                    preview_drag_override: None,
                })),
                shutdown: Arc::new(AtomicBool::new(false)),
                hwnd_raw: Arc::new(AtomicIsize::new(0)),
                started: Mutex::new(false),
            }
        }

        pub fn update(
            &self,
            config: OverlayConfig,
            status: EngineStatus,
            daily_report: Option<FishingDailyReport>,
            preview_active: bool,
        ) {
            if self.shutdown.load(Ordering::Acquire) {
                return;
            }
            let wants_thread = preview_active
                || (config.enabled
                    && matches!(
                        status.phase,
                        crate::runtime::EnginePhase::Preflight
                            | crate::runtime::EnginePhase::Running { .. }
                            | crate::runtime::EnginePhase::Stopping
                    ));

            {
                let mut guard = self
                    .shared
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                if !preview_active || guard.config != config {
                    guard.preview_drag_override = None;
                }
                guard.config = config;
                guard.status = status;
                guard.daily_report = daily_report;
                guard.preview_active = preview_active;
            }

            if wants_thread {
                self.ensure_thread_started();
            }

            let raw = self.hwnd_raw.load(Ordering::Acquire);
            if raw != 0 {
                let hwnd = HWND(raw as *mut c_void);
                let _ = unsafe { PostMessageW(Some(hwnd), WM_APP_REFRESH, WPARAM(0), LPARAM(0)) };
            }
        }

        pub fn take_dragged_custom_position(&self) -> Option<(i32, i32)> {
            self.shared
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .dragged_custom
                .take()
        }

        pub fn request_shutdown_nonblocking(&self) {
            self.shutdown.store(true, Ordering::SeqCst);
            let raw = self.hwnd_raw.load(Ordering::SeqCst);
            if raw != 0 {
                let hwnd = HWND(raw as *mut c_void);
                let _ = unsafe { PostMessageW(Some(hwnd), WM_CLOSE, WPARAM(0), LPARAM(0)) };
            }
        }

        fn ensure_thread_started(&self) {
            let mut started = self
                .started
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if *started || self.shutdown.load(Ordering::Acquire) {
                return;
            }
            *started = true;
            let shared = Arc::clone(&self.shared);
            let shutdown = Arc::clone(&self.shutdown);
            let hwnd_raw = Arc::clone(&self.hwnd_raw);
            let _ = thread::Builder::new()
                .name("petit-overlay".into())
                .spawn(move || {
                    run_overlay_thread(shared, shutdown, hwnd_raw);
                });
        }
    }

    struct D2dResources {
        factory: ID2D1Factory,
        _dwrite: IDWriteFactory,
        target: Option<ID2D1DCRenderTarget>,
        font_title: IDWriteTextFormat,
        font_headline: IDWriteTextFormat,
        font_sub: IDWriteTextFormat,
    }

    impl D2dResources {
        fn try_init() -> Option<Self> {
            let factory: ID2D1Factory =
                unsafe { D2D1CreateFactory(D2D1_FACTORY_TYPE_SINGLE_THREADED, None).ok()? };
            let dwrite: IDWriteFactory =
                unsafe { DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED).ok()? };
            let font_title = create_text_format(&dwrite, 12.0, true)?;
            let font_headline = create_text_format(&dwrite, 13.5, true)?;
            let font_sub = create_text_format(&dwrite, 11.0, false)?;
            let target = create_sw_dc_target(&factory);
            Some(Self {
                factory,
                _dwrite: dwrite,
                target,
                font_title,
                font_headline,
                font_sub,
            })
        }

        fn ensure_target(&mut self) -> Option<&ID2D1DCRenderTarget> {
            if self.target.is_none() {
                self.target = create_sw_dc_target(&self.factory);
            }
            self.target.as_ref()
        }

        fn recreate_target(&mut self) {
            self.target = create_sw_dc_target(&self.factory);
        }
    }

    fn create_sw_dc_target(factory: &ID2D1Factory) -> Option<ID2D1DCRenderTarget> {
        let props = D2D1_RENDER_TARGET_PROPERTIES {
            r#type: D2D1_RENDER_TARGET_TYPE_SOFTWARE,
            pixelFormat: D2D1_PIXEL_FORMAT {
                format: DXGI_FORMAT_B8G8R8A8_UNORM,
                alphaMode: D2D1_ALPHA_MODE_PREMULTIPLIED,
            },
            dpiX: 96.0,
            dpiY: 96.0,
            usage: D2D1_RENDER_TARGET_USAGE_NONE,
            minLevel: D2D1_FEATURE_LEVEL_DEFAULT,
        };
        unsafe { factory.CreateDCRenderTarget(&props).ok() }
    }

    fn create_text_format(
        dwrite: &IDWriteFactory,
        size_dip: f32,
        semibold: bool,
    ) -> Option<IDWriteTextFormat> {
        let weight = if semibold {
            DWRITE_FONT_WEIGHT_SEMI_BOLD
        } else {
            DWRITE_FONT_WEIGHT_REGULAR
        };
        unsafe {
            dwrite
                .CreateTextFormat(
                    w!("Microsoft YaHei UI"),
                    None,
                    weight,
                    DWRITE_FONT_STYLE_NORMAL,
                    DWRITE_FONT_STRETCH_NORMAL,
                    size_dip,
                    w!("zh-CN"),
                )
                .ok()
        }
    }

    struct DibSurface {
        hdc: HDC,
        bitmap: HBITMAP,
        old_obj: HGDIOBJ,
        bits: *mut u8,
        width: i32,
        height: i32,
    }

    impl DibSurface {
        fn new(width: i32, height: i32) -> Option<Self> {
            let w = width.max(1);
            let h = height.max(1);
            unsafe {
                let screen_dc = GetDC(None);
                let mem_dc = CreateCompatibleDC(Some(screen_dc));
                ReleaseDC(None, screen_dc);
                if mem_dc.is_invalid() {
                    return None;
                }
                let bmi = BITMAPINFO {
                    bmiHeader: BITMAPINFOHEADER {
                        biSize: size_of::<BITMAPINFOHEADER>() as u32,
                        biWidth: w,
                        biHeight: -h, // top-down DIB
                        biPlanes: 1,
                        biBitCount: 32,
                        biCompression: BI_RGB.0,
                        ..zeroed()
                    },
                    ..zeroed()
                };
                let mut bits_ptr: *mut c_void = null_mut();
                let bmp = CreateDIBSection(
                    Some(mem_dc),
                    &bmi,
                    DIB_RGB_COLORS,
                    &mut bits_ptr,
                    None,
                    0,
                )
                .ok()?;
                if bits_ptr.is_null() {
                    let _ = DeleteObject(bmp.into());
                    let _ = DeleteDC(mem_dc);
                    return None;
                }
                let old_obj = SelectObject(mem_dc, bmp.into());
                Some(Self {
                    hdc: mem_dc,
                    bitmap: bmp,
                    old_obj,
                    bits: bits_ptr as *mut u8,
                    width: w,
                    height: h,
                })
            }
        }

        fn as_bytes_mut(&mut self) -> &mut [u8] {
            let len = (self.width as usize) * (self.height as usize) * 4;
            unsafe { std::slice::from_raw_parts_mut(self.bits, len) }
        }
    }

    impl Drop for DibSurface {
        fn drop(&mut self) {
            unsafe {
                SelectObject(self.hdc, self.old_obj);
                let _ = DeleteObject(self.bitmap.into());
                let _ = DeleteDC(self.hdc);
            }
        }
    }

    struct OverlayWindowState {
        shared: Arc<Mutex<SharedOverlayInput>>,
        shutdown: Arc<AtomicBool>,
        hwnd_raw: Arc<AtomicIsize>,
        d2d: Option<D2dResources>,
        surface: Option<DibSurface>,
        hotkey_override: Option<OverlayDisplayMode>,
        last_config_display_mode: OverlayDisplayMode,
        registered_hotkey_vk: Option<u32>,
        is_shown: bool,
        drag_allowed: bool,
        dragging: bool,
        drag_start_cursor: POINT,
        drag_start_win: POINT,
        last_game_client: Option<RectI32>,
        last_game_hwnd: Option<isize>,
        last_monitor_work: RectI32,
        last_dpi: u32,
        last_anchor_mode: OverlayAnchorMode,
        applied_affinity: Option<bool>,
        anti_capture_fail_logged: bool,
    }

    impl OverlayWindowState {
        fn refresh(&mut self, hwnd: HWND) {
            if self.shutdown.load(Ordering::Acquire) {
                let _ = unsafe { DestroyWindow(hwnd) };
                return;
            }
            let (cfg, status, daily, preview_active) = {
                let guard = self
                    .shared
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                let mut cfg = guard.config.clone();
                if guard.preview_active {
                    if let Some((cx, cy)) = guard.preview_drag_override {
                        cfg.position = OverlayPosition::Custom;
                        cfg.custom_x = cx;
                        cfg.custom_y = cy;
                    }
                }
                (
                    cfg,
                    guard.status.clone(),
                    guard.daily_report.clone(),
                    guard.preview_active,
                )
            };

            if cfg.display_mode != self.last_config_display_mode {
                self.last_config_display_mode = cfg.display_mode;
                self.hotkey_override = None;
            }

            let is_active_engine = matches!(
                status.phase,
                crate::runtime::EnginePhase::Preflight
                    | crate::runtime::EnginePhase::Running { .. }
                    | crate::runtime::EnginePhase::Stopping
            );

            let vm = build_overlay_view_model(
                &cfg,
                &status,
                daily.as_ref(),
                preview_active,
                self.hotkey_override,
            );

            self.sync_click_through(hwnd, vm.interactive_drag_allowed);
            if self.dragging {
                return;
            }

            if !vm.visible {
                self.hide(hwnd);
                return;
            }

            // In `Game` anchor mode (outside explicit SettingsTab preview), show ONLY while the
            // game window exists, is not minimized, and holds foreground focus. Cache valid game
            // HWND to avoid ~9 Hz full-desktop EnumWindows + QueryDisplayConfig rescans.
            let game_client = if cfg.anchor_mode == OverlayAnchorMode::Game {
                let cached_valid = self.last_game_hwnd.filter(|&h| is_window_valid(h));
                let target_hwnd = match cached_valid {
                    Some(h) => Some(h),
                    None => {
                        let resolved = resolve_target_hwnd(None, None).ok().map(|w| w.hwnd);
                        self.last_game_hwnd = resolved;
                        resolved
                    }
                };
                match target_hwnd {
                    Some(win_hwnd) => {
                        let iconic = is_window_minimized(win_hwnd);
                        let fg = is_window_foreground(win_hwnd);
                        if iconic {
                            if !preview_active {
                                self.hide(hwnd);
                                return;
                            }
                            None
                        } else if !preview_active && !fg {
                            self.hide(hwnd);
                            return;
                        } else {
                            query_window_geometry(hwnd_from_raw(win_hwnd))
                                .ok()
                                .map(|g| {
                                    RectI32::from_xywh(
                                        g.client_origin[0],
                                        g.client_origin[1],
                                        g.client_size[0],
                                        g.client_size[1],
                                    )
                                })
                        }
                    }
                    None => {
                        if !preview_active {
                            self.hide(hwnd);
                            return;
                        }
                        None
                    }
                }
            } else {
                None
            };

            // Enforce fail-closed `WDA_EXCLUDEFROMCAPTURE` BEFORE any `ShowWindow` (R6), caching
            // the applied state and rate-limiting repeated failure logs to once per transition.
            if self.applied_affinity != Some(cfg.anti_capture) {
                let affinity = if cfg.anti_capture {
                    WDA_EXCLUDEFROMCAPTURE
                } else {
                    WDA_NONE
                };
                match unsafe { SetWindowDisplayAffinity(hwnd, affinity) } {
                    Ok(()) => {
                        self.applied_affinity = Some(cfg.anti_capture);
                        self.anti_capture_fail_logged = false;
                    }
                    Err(err) => {
                        if cfg.anti_capture {
                            if !self.anti_capture_fail_logged {
                                self.anti_capture_fail_logged = true;
                                tracing::warn!(
                                    error = %err,
                                    "SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE) failed; refusing to show overlay fail-closed"
                                );
                            }
                            self.hide(hwnd);
                            return;
                        }
                    }
                }
            }

            // R1 / Required-2: Register global `toggle_vk` ONLY while a task is actively running
            // and the overlay is actually visible (never in Idle/Stopped/preview/hidden states).
            let desired_hotkey = if is_active_engine && cfg.enabled {
                cfg.toggle_vk
            } else {
                None
            };
            self.sync_hotkey(hwnd, desired_hotkey);

            let fallback_win_rect = {
                let mut wr = RECT::default();
                if unsafe { GetWindowRect(hwnd, &mut wr) }.is_ok() {
                    RectI32::new(wr.left, wr.top, wr.right, wr.bottom)
                } else {
                    RectI32::new(0, 0, 1920, 1080)
                }
            };
            let probe_rect = select_monitor_probe_rect(&cfg, game_client, fallback_win_rect);
            let monitor_work = query_nearest_monitor_work(probe_rect);
            let dpi = unsafe { GetDpiForWindow(hwnd) }.max(96);
            let rect = compute_overlay_rect(&cfg, vm.dp_size, dpi, game_client, monitor_work);

            self.last_game_client = game_client;
            self.last_monitor_work = monitor_work;
            self.last_dpi = dpi;
            self.last_anchor_mode = cfg.anchor_mode;

            self.render_and_present(hwnd, &vm, rect, dpi);
            if !self.is_shown {
                let _ = unsafe { ShowWindow(hwnd, SW_SHOWNOACTIVATE) };
                self.is_shown = true;
            }
        }

        fn hide(&mut self, hwnd: HWND) {
            self.sync_hotkey(hwnd, None);
            if self.dragging {
                self.dragging = false;
                let _ = unsafe { ReleaseCapture() };
            }
            if self.is_shown {
                let _ = unsafe { ShowWindow(hwnd, SW_HIDE) };
                self.is_shown = false;
            }
        }

        fn sync_click_through(&mut self, hwnd: HWND, allow_drag: bool) {
            if self.drag_allowed == allow_drag {
                return;
            }
            self.drag_allowed = allow_drag;
            if !allow_drag && self.dragging {
                self.dragging = false;
                let _ = unsafe { ReleaseCapture() };
            }
            unsafe {
                let cur = GetWindowLongPtrW(hwnd, GWL_EXSTYLE) as u32;
                let base = cur | WS_EX_LAYERED.0 | WS_EX_NOACTIVATE.0 | WS_EX_TOOLWINDOW.0 | WS_EX_TOPMOST.0;
                let next = if allow_drag {
                    base & !WS_EX_TRANSPARENT.0
                } else {
                    base | WS_EX_TRANSPARENT.0
                };
                if next != cur {
                    SetWindowLongPtrW(hwnd, GWL_EXSTYLE, next as isize);
                    let _ = SetWindowPos(
                        hwnd,
                        Some(HWND_TOPMOST),
                        0,
                        0,
                        0,
                        0,
                        SWP_NOACTIVATE | SWP_NOZORDER | SWP_NOMOVE | SWP_NOSIZE | SWP_FRAMECHANGED,
                    );
                }
            }
        }

        fn sync_hotkey(&mut self, hwnd: HWND, desired_vk: Option<u32>) {
            if self.registered_hotkey_vk == desired_vk {
                return;
            }
            if self.registered_hotkey_vk.take().is_some() {
                let _ = unsafe { UnregisterHotKey(Some(hwnd), HOTKEY_TOGGLE_ID) };
            }
            if let Some(vk) = desired_vk {
                if unsafe {
                    RegisterHotKey(
                        Some(hwnd),
                        HOTKEY_TOGGLE_ID,
                        HOT_KEY_MODIFIERS(MOD_NOREPEAT.0),
                        vk,
                    )
                }
                .is_ok()
                {
                    self.registered_hotkey_vk = Some(vk);
                }
            }
        }

        fn render_and_present(
            &mut self,
            hwnd: HWND,
            vm: &OverlayViewModel,
            rect: RectI32,
            dpi: u32,
        ) {
            let w = rect.width().max(1);
            let h = rect.height().max(1);
            let need_realloc = self
                .surface
                .as_ref()
                .map_or(true, |s| s.width != w || s.height != h);
            if need_realloc {
                self.surface = DibSurface::new(w, h);
            }
            let Some(ref mut surface) = self.surface else {
                return;
            };
            surface.as_bytes_mut().fill(0);

            let rendered_d2d = try_render_d2d(&mut self.d2d, surface, vm, dpi);
            if !rendered_d2d {
                render_gdi_fallback(surface, vm, dpi);
            }

            let dst_pt = POINT {
                x: rect.left,
                y: rect.top,
            };
            let dst_sz = SIZE { cx: w, cy: h };
            let src_pt = POINT { x: 0, y: 0 };
            let blend = BLENDFUNCTION {
                BlendOp: AC_SRC_OVER as u8,
                BlendFlags: 0,
                SourceConstantAlpha: vm.opacity_alpha,
                AlphaFormat: AC_SRC_ALPHA as u8,
            };

            unsafe {
                let _ = UpdateLayeredWindow(
                    hwnd,
                    None,
                    Some(&dst_pt),
                    Some(&dst_sz),
                    Some(surface.hdc),
                    Some(&src_pt),
                    COLORREF(0),
                    Some(&blend),
                    ULW_ALPHA,
                );
                let _ = SetWindowPos(
                    hwnd,
                    Some(HWND_TOPMOST),
                    rect.left,
                    rect.top,
                    w,
                    h,
                    SWP_NOACTIVATE | SWP_NOSIZE,
                );
            }
        }
    }

    fn try_render_d2d(
        d2d_slot: &mut Option<D2dResources>,
        surface: &mut DibSurface,
        vm: &OverlayViewModel,
        dpi: u32,
    ) -> bool {
        let Some(d2d) = d2d_slot.as_mut() else {
            return false;
        };
            for attempt in 0..2 {
                let Some(target) = d2d.ensure_target() else {
                    return false;
                };
                let target = target.clone();
                let sub_rect = RECT {
                    left: 0,
                    top: 0,
                    right: surface.width,
                    bottom: surface.height,
                };
                if unsafe { target.BindDC(surface.hdc, &sub_rect) }.is_err() {
                    if attempt == 0 {
                        d2d.recreate_target();
                        continue;
                    }
                    return false;
                }
                let dpi_f = dpi.max(96) as f32;
                unsafe {
                    target.SetDpi(dpi_f, dpi_f);
                    target.BeginDraw();
                    target.Clear(Some(&D2D1_COLOR_F {
                        r: 0.0,
                        g: 0.0,
                        b: 0.0,
                        a: 0.0,
                    }));
                }

                let w_dip = (surface.width as f32) * 96.0 / dpi_f;
                let h_dip = (surface.height as f32) * 96.0 / dpi_f;
                let bg_color = if vm.danger {
                    D2D1_COLOR_F {
                        r: 0.24,
                        g: 0.08,
                        b: 0.09,
                        a: 0.94,
                    }
                } else {
                    D2D1_COLOR_F {
                        r: 0.09,
                        g: 0.10,
                        b: 0.12,
                        a: 0.94,
                    }
                };
                let border_color = if vm.danger {
                    D2D1_COLOR_F {
                        r: 0.92,
                        g: 0.30,
                        b: 0.30,
                        a: 0.95,
                    }
                } else {
                    D2D1_COLOR_F {
                        r: 0.30,
                        g: 0.34,
                        b: 0.40,
                        a: 0.85,
                    }
                };
                let fg_primary = D2D1_COLOR_F {
                    r: 0.96,
                    g: 0.97,
                    b: 0.98,
                    a: 1.0,
                };
                let fg_muted = D2D1_COLOR_F {
                    r: 0.72,
                    g: 0.76,
                    b: 0.82,
                    a: 1.0,
                };
                let fg_accent = if vm.danger {
                    D2D1_COLOR_F {
                        r: 1.0,
                        g: 0.55,
                        b: 0.55,
                        a: 1.0,
                    }
                } else {
                    D2D1_COLOR_F {
                        r: 0.58,
                        g: 0.82,
                        b: 1.0,
                        a: 1.0,
                    }
                };

                unsafe {
                    if let (Ok(bg_brush), Ok(border_brush), Ok(p_brush), Ok(m_brush), Ok(a_brush)) = (
                        target.CreateSolidColorBrush(&bg_color, None),
                        target.CreateSolidColorBrush(&border_color, None),
                        target.CreateSolidColorBrush(&fg_primary, None),
                        target.CreateSolidColorBrush(&fg_muted, None),
                        target.CreateSolidColorBrush(&fg_accent, None),
                    ) {
                        let card = D2D1_ROUNDED_RECT {
                            rect: D2D_RECT_F {
                                left: 1.0,
                                top: 1.0,
                                right: (w_dip - 1.0).max(2.0),
                                bottom: (h_dip - 1.0).max(2.0),
                            },
                            radiusX: 10.0,
                            radiusY: 10.0,
                        };
                        target.FillRoundedRectangle(&card, &bg_brush);
                        target.DrawRoundedRectangle(&card, &border_brush, 1.0, None);

                        let pad_x = 12.0f32;
                        let header_text = format!("{} [{}] · {}", vm.title, vm.scope_badge, vm.phase_badge);
                        draw_d2d_line(
                            &target,
                            &d2d.font_title,
                            &a_brush,
                            &header_text,
                            D2D_RECT_F {
                                left: pad_x,
                                top: 6.0,
                                right: (w_dip - pad_x).max(pad_x + 1.0),
                                bottom: 22.0,
                            },
                            false,
                        );
                        draw_d2d_line(
                            &target,
                            &d2d.font_headline,
                            &p_brush,
                            &vm.headline,
                            D2D_RECT_F {
                                left: pad_x,
                                top: 21.0,
                                right: (w_dip - pad_x).max(pad_x + 1.0),
                                bottom: 40.0,
                            },
                            false,
                        );
                        draw_d2d_line(
                            &target,
                            &d2d.font_sub,
                            &m_brush,
                            &vm.subline,
                            D2D_RECT_F {
                                left: pad_x,
                                top: 39.0,
                                right: (w_dip - pad_x).max(pad_x + 1.0),
                                bottom: 55.0,
                            },
                            false,
                        );

                        let mut row_y = 62.0f32;
                        for row in &vm.detail_rows {
                            if row_y + 18.0 > h_dip - 6.0 {
                                break;
                            }
                            let brush = if row.highlight { &a_brush } else { &m_brush };
                            let row_rect = D2D_RECT_F {
                                left: pad_x,
                                top: row_y,
                                right: (w_dip - pad_x).max(pad_x + 1.0),
                                bottom: row_y + 18.0,
                            };
                            draw_d2d_line(&target, &d2d.font_sub, brush, &row.left, row_rect, false);
                            draw_d2d_line(&target, &d2d.font_sub, &p_brush, &row.right, row_rect, true);
                            row_y += 20.0;
                        }
                    }
                }

                match unsafe { target.EndDraw(None, None) } {
                    Ok(()) => return true,
                    Err(err) if err.code() == D2DERR_RECREATE_TARGET && attempt == 0 => {
                        d2d.recreate_target();
                        continue;
                    }
                    Err(_) => return false,
                }
            }
            false
        }

    unsafe fn draw_d2d_line<B: Interface>(
        target: &ID2D1DCRenderTarget,
        fmt: &IDWriteTextFormat,
        brush: &B,
        text: &str,
        rect: D2D_RECT_F,
        align_right: bool,
    ) {
        unsafe {
            let _ = fmt.SetTextAlignment(if align_right {
                DWRITE_TEXT_ALIGNMENT_TRAILING
            } else {
                DWRITE_TEXT_ALIGNMENT_LEADING
            });
            let _ = fmt.SetParagraphAlignment(DWRITE_PARAGRAPH_ALIGNMENT_CENTER);
            let wide: Vec<u16> = text.encode_utf16().collect();
            if let Ok(b) = brush.cast::<windows::Win32::Graphics::Direct2D::ID2D1Brush>() {
                target.DrawText(
                    &wide,
                    fmt,
                    &rect,
                    &b,
                    D2D1_DRAW_TEXT_OPTIONS_CLIP,
                    Default::default(),
                );
            }
        }
    }

    /// GDI fallback with mandatory premultiplied-alpha DIB pixel fixup (R6).
    fn render_gdi_fallback(surface: &mut DibSurface, vm: &OverlayViewModel, dpi: u32) {
        let bg_bgr: [u8; 3] = if vm.danger {
            [0x18, 0x14, 0x3D]
        } else {
            [0x20, 0x1A, 0x17]
        };
        let bg_colorref = COLORREF(
            u32::from(bg_bgr[2]) | (u32::from(bg_bgr[1]) << 8) | (u32::from(bg_bgr[0]) << 16),
        );
        unsafe {
            let brush = CreateSolidBrush(bg_colorref);
            let full = RECT {
                left: 0,
                top: 0,
                right: surface.width,
                bottom: surface.height,
            };
            FillRect(surface.hdc, &full, brush);
            let _ = DeleteObject(brush.into());

            SetBkMode(surface.hdc, TRANSPARENT);
            let font_h = -scale_dp_to_px(13, dpi);
            let font = CreateFontW(
                font_h,
                0,
                0,
                0,
                600,
                0,
                0,
                0,
                DEFAULT_CHARSET,
                OUT_DEFAULT_PRECIS,
                CLIP_DEFAULT_PRECIS,
                CLEARTYPE_QUALITY,
                (DEFAULT_PITCH.0 | FF_DONTCARE.0) as u32,
                w!("Microsoft YaHei UI"),
            );
            let prev_font = SelectObject(surface.hdc, font.into());
            let pad = scale_dp_to_px(10, dpi);
            let line_h = scale_dp_to_px(18, dpi);

            SetTextColor(surface.hdc, COLORREF(0x00FF_D090));
            let header = format!("{} [{}] · {}", vm.title, vm.scope_badge, vm.phase_badge);
            draw_gdi_text(surface.hdc, &header, RECT { left: pad, top: scale_dp_to_px(4, dpi), right: surface.width - pad, bottom: scale_dp_to_px(4, dpi) + line_h }, false);

            SetTextColor(surface.hdc, COLORREF(0x00F6_F7FA));
            draw_gdi_text(surface.hdc, &vm.headline, RECT { left: pad, top: scale_dp_to_px(20, dpi), right: surface.width - pad, bottom: scale_dp_to_px(20, dpi) + line_h }, false);

            SetTextColor(surface.hdc, COLORREF(0x00C8_C2B8));
            draw_gdi_text(surface.hdc, &vm.subline, RECT { left: pad, top: scale_dp_to_px(38, dpi), right: surface.width - pad, bottom: scale_dp_to_px(38, dpi) + line_h }, false);

            let mut y = scale_dp_to_px(60, dpi);
            for row in &vm.detail_rows {
                if y + line_h > surface.height - scale_dp_to_px(4, dpi) {
                    break;
                }
                let r = RECT {
                    left: pad,
                    top: y,
                    right: surface.width - pad,
                    bottom: y + line_h,
                };
                draw_gdi_text(surface.hdc, &row.left, r, false);
                draw_gdi_text(surface.hdc, &row.right, r, true);
                y += scale_dp_to_px(20, dpi);
            }

            SelectObject(surface.hdc, prev_font);
            let _ = DeleteObject(font.into());
        }

        // Critical R6 fixup: repair GDI's zeroed alpha byte and premultiply BGRA for ULW_ALPHA.
        fixup_gdi_premultiplied_bgra(surface.as_bytes_mut(), bg_bgr, 238);
    }

    unsafe fn draw_gdi_text(hdc: HDC, text: &str, mut rect: RECT, right: bool) {
        let mut wide: Vec<u16> = text.encode_utf16().collect();
        let flags = if right {
            DT_RIGHT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS
        } else {
            DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS
        };
        unsafe {
            DrawTextW(hdc, &mut wide, &mut rect, flags);
        }
    }

    fn query_nearest_monitor_work(rect: RectI32) -> RectI32 {
        let win_rect = RECT {
            left: rect.left,
            top: rect.top,
            right: rect.right,
            bottom: rect.bottom,
        };
        unsafe {
            let hmon = MonitorFromRect(&win_rect, MONITOR_DEFAULTTONEAREST);
            let mut info = MONITORINFO {
                cbSize: size_of::<MONITORINFO>() as u32,
                ..zeroed()
            };
            if GetMonitorInfoW(hmon, &mut info).as_bool() {
                return RectI32::new(
                    info.rcWork.left,
                    info.rcWork.top,
                    info.rcWork.right,
                    info.rcWork.bottom,
                );
            }
        }
        RectI32::new(0, 0, 1920, 1040)
    }

    fn run_overlay_thread(
        shared: Arc<Mutex<SharedOverlayInput>>,
        shutdown: Arc<AtomicBool>,
        hwnd_raw: Arc<AtomicIsize>,
    ) {
        // R6: Enter Per-Monitor DPI Awareness v2 BEFORE RegisterClassExW / CreateWindowExW.
        let _dpi_guard = ThreadDpiGuard::enter_pmv2();

        let hinstance = unsafe { GetModuleHandleW(None).unwrap_or_default() };
        let class_name = w!("PetitKitNativeOverlayWindow");

        let wc = WNDCLASSEXW {
            cbSize: size_of::<WNDCLASSEXW>() as u32,
            style: CS_HREDRAW | CS_VREDRAW,
            lpfnWndProc: Some(overlay_wnd_proc),
            hInstance: hinstance.into(),
            lpszClassName: class_name,
            ..Default::default()
        };
        let _ = unsafe { RegisterClassExW(&wc) };

        let state = Box::new(OverlayWindowState {
            shared,
            shutdown: Arc::clone(&shutdown),
            hwnd_raw: Arc::clone(&hwnd_raw),
            d2d: D2dResources::try_init(),
            surface: None,
            hotkey_override: None,
            last_config_display_mode: OverlayDisplayMode::Compact,
            registered_hotkey_vk: None,
            is_shown: false,
            drag_allowed: false,
            dragging: false,
            drag_start_cursor: POINT::default(),
            drag_start_win: POINT::default(),
            last_game_client: None,
            last_game_hwnd: None,
            last_monitor_work: RectI32::new(0, 0, 1920, 1080),
            last_dpi: 96,
            last_anchor_mode: OverlayAnchorMode::Game,
            applied_affinity: None,
            anti_capture_fail_logged: false,
        });
        let state_ptr = Box::into_raw(state);

        // R6: Unowned top-level window (`hWndParent = None`), layered + no-activate + transparent.
        let hwnd = match unsafe {
            CreateWindowExW(
                WS_EX_LAYERED
                    | WS_EX_NOACTIVATE
                    | WS_EX_TRANSPARENT
                    | WS_EX_TOOLWINDOW
                    | WS_EX_TOPMOST,
                class_name,
                PCWSTR::null(),
                WS_POPUP,
                0,
                0,
                380,
                58,
                None,
                Some(HMENU(null_mut())),
                Some(hinstance.into()),
                Some(state_ptr as *const c_void),
            )
        } {
            Ok(h) => h,
            Err(err) => {
                tracing::warn!(error = %err, "failed to create petit-overlay HWND");
                unsafe {
                    drop(Box::from_raw(state_ptr));
                }
                return;
            }
        };

        unsafe {
            SetWindowLongPtrW(
                hwnd,
                windows::Win32::UI::WindowsAndMessaging::GWLP_USERDATA,
                state_ptr as isize,
            );
        }
        hwnd_raw.store(hwnd.0 as isize, Ordering::SeqCst);

        if shutdown.load(Ordering::SeqCst) {
            let _ = unsafe { DestroyWindow(hwnd) };
        } else {
            unsafe {
                SetTimer(Some(hwnd), TIMER_FOLLOW_ID, TIMER_FOLLOW_INTERVAL_MS, None);
                let _ = PostMessageW(Some(hwnd), WM_APP_REFRESH, WPARAM(0), LPARAM(0));
            }
        }

        let mut msg = MSG::default();
        while unsafe { GetMessageW(&mut msg, None, 0, 0) }.0 > 0 {
            unsafe {
                let _ = TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        }
        hwnd_raw.store(0, Ordering::SeqCst);
    }

    unsafe extern "system" fn overlay_wnd_proc(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        unsafe {
            let ptr = GetWindowLongPtrW(
                hwnd,
                windows::Win32::UI::WindowsAndMessaging::GWLP_USERDATA,
            ) as *mut OverlayWindowState;

            match msg {
                WM_MOUSEACTIVATE => LRESULT(MA_NOACTIVATE as isize),
                WM_APP_REFRESH | WM_TIMER => {
                    if !ptr.is_null() {
                        (*ptr).refresh(hwnd);
                    }
                    LRESULT(0)
                }
                WM_HOTKEY => {
                    if !ptr.is_null() && wparam.0 as i32 == HOTKEY_TOGGLE_ID {
                        let st = &mut *ptr;
                        let cur = st.hotkey_override.unwrap_or_else(|| {
                            st.shared
                                .lock()
                                .unwrap_or_else(|p| p.into_inner())
                                .config
                                .display_mode
                        });
                        st.hotkey_override = Some(match cur {
                            OverlayDisplayMode::Compact => OverlayDisplayMode::Expanded,
                            OverlayDisplayMode::Expanded => OverlayDisplayMode::Compact,
                        });
                        st.refresh(hwnd);
                    }
                    LRESULT(0)
                }
                WM_LBUTTONDOWN => {
                    // R1: Non-modal drag strictly inside Idle/Stopped preview mode (never HTCAPTION).
                    if !ptr.is_null() {
                        let st = &mut *ptr;
                        if st.drag_allowed {
                            let mut pt = POINT::default();
                            let mut wr = RECT::default();
                            if GetCursorPos(&mut pt).is_ok() && GetWindowRect(hwnd, &mut wr).is_ok()
                            {
                                st.dragging = true;
                                st.drag_start_cursor = pt;
                                st.drag_start_win = POINT {
                                    x: wr.left,
                                    y: wr.top,
                                };
                                SetCapture(hwnd);
                            }
                        }
                    }
                    LRESULT(0)
                }
                WM_MOUSEMOVE => {
                    if !ptr.is_null() {
                        let st = &mut *ptr;
                        if st.dragging && st.drag_allowed {
                            let mut pt = POINT::default();
                            if GetCursorPos(&mut pt).is_ok() {
                                let nx = st.drag_start_win.x + (pt.x - st.drag_start_cursor.x);
                                let ny = st.drag_start_win.y + (pt.y - st.drag_start_cursor.y);
                                let _ = SetWindowPos(
                                    hwnd,
                                    Some(HWND_TOPMOST),
                                    nx,
                                    ny,
                                    0,
                                    0,
                                    SWP_NOACTIVATE | SWP_NOZORDER | SWP_NOSIZE,
                                );
                            }
                        }
                    }
                    LRESULT(0)
                }
                WM_LBUTTONUP => {
                    if !ptr.is_null() {
                        let st = &mut *ptr;
                        if st.dragging {
                            st.dragging = false;
                            let _ = ReleaseCapture();
                            let mut wr = RECT::default();
                            if GetWindowRect(hwnd, &mut wr).is_ok() {
                                let (cx, cy) = drag_window_origin_to_custom_coords(
                                    st.last_anchor_mode,
                                    wr.left,
                                    wr.top,
                                    st.last_dpi,
                                    st.last_game_client,
                                    st.last_monitor_work,
                                );
                                if let Ok(mut shared) = st.shared.lock() {
                                    shared.dragged_custom = Some((cx, cy));
                                    shared.preview_drag_override = Some((cx, cy));
                                }
                            }
                        }
                    }
                    LRESULT(0)
                }
                WM_CAPTURECHANGED => {
                    if !ptr.is_null() {
                        (*ptr).dragging = false;
                    }
                    LRESULT(0)
                }
                WM_CLOSE => {
                    let _ = KillTimer(Some(hwnd), TIMER_FOLLOW_ID);
                    if !ptr.is_null() {
                        let st = &mut *ptr;
                        if st.registered_hotkey_vk.take().is_some() {
                            let _ = UnregisterHotKey(Some(hwnd), HOTKEY_TOGGLE_ID);
                        }
                    }
                    let _ = DestroyWindow(hwnd);
                    LRESULT(0)
                }
                WM_DESTROY => {
                    let _ = KillTimer(Some(hwnd), TIMER_FOLLOW_ID);
                    if !ptr.is_null() {
                        SetWindowLongPtrW(
                            hwnd,
                            windows::Win32::UI::WindowsAndMessaging::GWLP_USERDATA,
                            0,
                        );
                        let mut st = Box::from_raw(ptr);
                        st.hwnd_raw.store(0, Ordering::SeqCst);
                        if st.registered_hotkey_vk.take().is_some() {
                            let _ = UnregisterHotKey(Some(hwnd), HOTKEY_TOGGLE_ID);
                        }
                        drop(st);
                    }
                    PostQuitMessage(0);
                    LRESULT(0)
                }
                _ => DefWindowProcW(hwnd, msg, wparam, lparam),
            }
        }
    }
}

#[cfg(not(windows))]
mod imp {
    use super::*;

    pub struct OverlayControllerInner;

    impl OverlayControllerInner {
        pub fn new() -> Self {
            Self
        }

        pub fn update(
            &self,
            _config: OverlayConfig,
            _status: EngineStatus,
            _daily_report: Option<FishingDailyReport>,
            _preview_active: bool,
        ) {
        }

        pub fn take_dragged_custom_position(&self) -> Option<(i32, i32)> {
            None
        }

        pub fn request_shutdown_nonblocking(&self) {}
    }
}

/// Standalone native overlay lifecycle controller owned outside `Engine` (R2).
///
/// - Lazy on Windows (zero threads/windows spawned until an active/preview update arrives).
/// - Zero-cost no-op stub on non-Windows hosts.
/// - Non-blocking `request_shutdown_nonblocking()` preserves `stopSync <= 100 ms`.
pub struct OverlayController {
    inner: imp::OverlayControllerInner,
}

impl Default for OverlayController {
    fn default() -> Self {
        Self::new()
    }
}

impl OverlayController {
    pub fn new() -> Self {
        Self {
            inner: imp::OverlayControllerInner::new(),
        }
    }

    pub fn update(
        &self,
        config: OverlayConfig,
        status: EngineStatus,
        daily_report: Option<FishingDailyReport>,
        preview_active: bool,
    ) {
        self.inner
            .update(config, status, daily_report, preview_active);
    }

    pub fn take_dragged_custom_position(&self) -> Option<(i32, i32)> {
        self.inner.take_dragged_custom_position()
    }

    pub fn request_shutdown_nonblocking(&self) {
        self.inner.request_shutdown_nonblocking();
    }
}

impl Drop for OverlayController {
    fn drop(&mut self) {
        self.inner.request_shutdown_nonblocking();
    }
}

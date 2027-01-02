//! Windows Graphics Capture (WGC) 8-bit SDR (`B8G8R8A8UIntNormalized`) capturer
//! and background `WgcFrameSource`.
//!
//! - Startup `DisplayConfig` HDR fail-fast (unless explicitly bypassed for inspection).
//! - Direct `CopySubresourceRegion` crop from WGC `ID3D11Texture2D` to CPU staging texture.
//! - Latest-frame drain into capacity-1 `FrameSlot` (never builds an unbounded FIFO).
//! - `captured_at` calibrated from `Direct3D11CaptureFrame::SystemRelativeTime` via QPC so
//!   backlogged pre-action frames cannot falsely satisfy `capture_fresh_after`.
//! - `geometry_epoch` tracked strictly by `(client_size, dpi, monitor_handle)` and validated
//!   on every live geometry observation (independent of frame drops / pool recreations).
//! - Independent `FreezeWatchdog` thread triggers `emergency_release_all()` + `StopReason::Frozen`
//!   even if the capture thread blocks inside D3D11/WGC.
//! - Subscribes to `GraphicsCaptureItem.Closed` and detects `DXGI_ERROR_DEVICE_REMOVED /
//!   RESET / HUNG`, non-16:9, window close, and geometry changes without ever self-joining.

use crate::game::is_valid_16_9;
use crate::platform::crop::{
    compute_client_crop_best, strip_bgra_to_bgr, ClientCrop, CROP_ROUNDING_TOLERANCE_PX,
};
use crate::platform::win_display::{
    hwnd_from_raw, is_window_minimized, is_window_valid, query_window_dpi, query_window_geometry,
    query_window_hdr_info, query_window_monitor, WindowGeometry,
};
use crate::platform::{
    estimate_capture_instant, BoundedThreadHandle, Frame, FrameSlot, FrameSource, FreezeWatchdog,
    GeometryKey, HdrStatus, InputController, PlatformError, SharedGeometryState,
    DEFAULT_CAPTURE_SHUTDOWN_TIMEOUT,
};
use crate::runtime::{StopReason, StopSignal};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};
use windows::core::{IInspectable, Interface, HRESULT};
use windows::Foundation::TypedEventHandler;
use windows::Graphics::Capture::{
    Direct3D11CaptureFrame, Direct3D11CaptureFramePool, GraphicsCaptureItem, GraphicsCaptureSession,
};
use windows::Graphics::DirectX::Direct3D11::IDirect3DDevice;
use windows::Graphics::DirectX::DirectXPixelFormat;
use windows::Graphics::SizeInt32;
use windows::Win32::Foundation::{CloseHandle, HANDLE, HWND, WAIT_OBJECT_0};
use windows::Win32::Graphics::Direct3D::{D3D_DRIVER_TYPE_HARDWARE, D3D_FEATURE_LEVEL_11_0};
use windows::Win32::Graphics::Direct3D11::{
    D3D11CreateDevice, ID3D11Device, ID3D11DeviceContext, ID3D11Multithread, ID3D11Texture2D,
    D3D11_BOX, D3D11_CPU_ACCESS_READ, D3D11_CREATE_DEVICE_BGRA_SUPPORT, D3D11_MAPPED_SUBRESOURCE,
    D3D11_MAP_READ, D3D11_SDK_VERSION, D3D11_TEXTURE2D_DESC, D3D11_USAGE_STAGING,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_SAMPLE_DESC};
use windows::Win32::Graphics::Dxgi::{
    IDXGIDevice, DXGI_ERROR_DEVICE_HUNG, DXGI_ERROR_DEVICE_REMOVED, DXGI_ERROR_DEVICE_RESET,
};
use windows::Win32::System::Com::{CoInitializeEx, COINIT_MULTITHREADED};
use windows::Win32::System::Performance::{QueryPerformanceCounter, QueryPerformanceFrequency};
use windows::Win32::System::Threading::{CreateEventW, ResetEvent, SetEvent, WaitForSingleObject};
use windows::Win32::System::WinRT::Direct3D11::{
    CreateDirect3D11DeviceFromDXGIDevice, IDirect3DDxgiInterfaceAccess,
};
use windows::Win32::System::WinRT::Graphics::Capture::IGraphicsCaptureItemInterop;

struct EventHandle(HANDLE);
unsafe impl Send for EventHandle {}
unsafe impl Sync for EventHandle {}

impl Drop for EventHandle {
    fn drop(&mut self) {
        if !self.0.is_invalid() {
            unsafe {
                let _ = CloseHandle(self.0);
            }
        }
    }
}

fn ensure_winrt_mta() {
    thread_local! {
        static INIT: () = {
            let _ = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) };
        };
    }
    INIT.with(|_| {});
}

fn query_qpc_100ns() -> Option<i64> {
    let mut count: i64 = 0;
    let mut freq: i64 = 0;
    unsafe {
        QueryPerformanceCounter(&mut count).ok()?;
        QueryPerformanceFrequency(&mut freq).ok()?;
    }
    if freq <= 0 {
        return None;
    }
    Some(((i128::from(count) * 10_000_000) / i128::from(freq)) as i64)
}

fn is_device_lost_hresult(hr: HRESULT) -> bool {
    hr == DXGI_ERROR_DEVICE_REMOVED
        || hr == DXGI_ERROR_DEVICE_RESET
        || hr == DXGI_ERROR_DEVICE_HUNG
}

fn map_dx_error(
    context: &str,
    err: windows::core::Error,
    device: Option<&ID3D11Device>,
) -> PlatformError {
    if is_device_lost_hresult(err.code()) {
        return PlatformError::DeviceLost(format!("{context}: {err}"));
    }
    if let Some(dev) = device {
        if let Err(reason) = unsafe { dev.GetDeviceRemovedReason() } {
            return PlatformError::DeviceLost(format!("{context}: device removed ({reason})"));
        }
    }
    PlatformError::Capture(format!("{context}: {err}"))
}

struct StagingTarget {
    width: u32,
    height: u32,
    texture: ID3D11Texture2D,
}

pub struct WgcSdrCapturer {
    hwnd: HWND,
    hwnd_raw: isize,
    hdr_status: HdrStatus,
    enforce_16_9: bool,
    device: ID3D11Device,
    context: ID3D11DeviceContext,
    winrt_device: IDirect3DDevice,
    item: GraphicsCaptureItem,
    frame_pool: Direct3D11CaptureFramePool,
    session: GraphicsCaptureSession,
    frame_token: i64,
    closed_token: i64,
    item_closed: Arc<AtomicBool>,
    frame_event: Arc<EventHandle>,
    pool_size: SizeInt32,
    staging: Option<StagingTarget>,
    next_seq: u64,
    geometry_state: Arc<SharedGeometryState>,
    epoch_frame_size: Option<(u64, [u32; 2])>,
    last_unreliable_ts_warn: Option<Instant>,
}

impl WgcSdrCapturer {
    pub fn new(
        hwnd_raw: isize,
        allow_hdr: bool,
        enforce_16_9: bool,
    ) -> Result<Self, PlatformError> {
        Self::with_geometry_state(
            hwnd_raw,
            allow_hdr,
            enforce_16_9,
            Arc::new(SharedGeometryState::new()),
        )
    }

    pub fn with_geometry_state(
        hwnd_raw: isize,
        allow_hdr: bool,
        enforce_16_9: bool,
        geometry_state: Arc<SharedGeometryState>,
    ) -> Result<Self, PlatformError> {
        if !is_window_valid(hwnd_raw) {
            return Err(PlatformError::WindowUnavailable("invalid HWND".into()));
        }
        if is_window_minimized(hwnd_raw) {
            return Err(PlatformError::WindowUnavailable(
                "window is minimized".into(),
            ));
        }

        let hdr_status = query_window_hdr_info(hwnd_raw);
        if hdr_status.is_hdr && !allow_hdr {
            return Err(PlatformError::HdrUnsupported {
                white_nits: hdr_status.white_nits,
            });
        }

        let hwnd = hwnd_from_raw(hwnd_raw);
        let geom = query_window_geometry(hwnd)
            .map_err(|e| PlatformError::WindowUnavailable(e.into()))?;
        let cw = geom.client_size[0] as u32;
        let ch = geom.client_size[1] as u32;
        if enforce_16_9 && !is_valid_16_9(cw, ch) {
            return Err(PlatformError::InvalidAspectRatio {
                width: cw,
                height: ch,
            });
        }

        geometry_state.observe(GeometryKey {
            client_size: [cw, ch],
            dpi: query_window_dpi(hwnd_raw),
            monitor_handle: query_window_monitor(hwnd_raw),
        });

        ensure_winrt_mta();

        let (device, context) = create_d3d11_device()?;
        let dxgi_dev: IDXGIDevice = device
            .cast()
            .map_err(|e| PlatformError::Capture(format!("cast IDXGIDevice: {e}")))?;
        let inspectable = unsafe { CreateDirect3D11DeviceFromDXGIDevice(&dxgi_dev) }
            .map_err(|e| PlatformError::Capture(format!("CreateDirect3D11Device: {e}")))?;
        let winrt_device: IDirect3DDevice = inspectable
            .cast()
            .map_err(|e| PlatformError::Capture(format!("cast IDirect3DDevice: {e}")))?;

        let interop = windows::core::factory::<GraphicsCaptureItem, IGraphicsCaptureItemInterop>()
            .map_err(|e| PlatformError::Capture(format!("IGraphicsCaptureItemInterop: {e}")))?;
        let item: GraphicsCaptureItem = unsafe { interop.CreateForWindow(hwnd) }
            .map_err(|e| PlatformError::Capture(format!("CreateForWindow: {e}")))?;
        let item_size = item
            .Size()
            .map_err(|e| PlatformError::Capture(format!("item.Size: {e}")))?;
        if item_size.Width <= 0 || item_size.Height <= 0 {
            return Err(PlatformError::WindowUnavailable(
                "WGC item size is empty".into(),
            ));
        }

        let frame_pool = Direct3D11CaptureFramePool::CreateFreeThreaded(
            &winrt_device,
            DirectXPixelFormat::B8G8R8A8UIntNormalized,
            2,
            item_size,
        )
        .map_err(|e| map_dx_error("CreateFreeThreaded(BGRA8)", e, Some(&device)))?;

        let raw_ev = unsafe { CreateEventW(None, false, false, None) }
            .map_err(|e| PlatformError::Capture(format!("CreateEventW: {e}")))?;
        let frame_event = Arc::new(EventHandle(raw_ev));
        let ev_cb = Arc::clone(&frame_event);
        let handler = TypedEventHandler::<Direct3D11CaptureFramePool, IInspectable>::new(
            move |_pool, _args| {
                unsafe {
                    let _ = SetEvent(ev_cb.0);
                }
                Ok(())
            },
        );
        let frame_token = frame_pool
            .FrameArrived(&handler)
            .map_err(|e| PlatformError::Capture(format!("FrameArrived: {e}")))?;

        let item_closed = Arc::new(AtomicBool::new(false));
        let closed_flag = Arc::clone(&item_closed);
        let ev_closed = Arc::clone(&frame_event);
        let closed_handler =
            TypedEventHandler::<GraphicsCaptureItem, IInspectable>::new(move |_item, _args| {
                closed_flag.store(true, Ordering::SeqCst);
                unsafe {
                    let _ = SetEvent(ev_closed.0);
                }
                Ok(())
            });
        let closed_token = item
            .Closed(&closed_handler)
            .map_err(|e| PlatformError::Capture(format!("item.Closed: {e}")))?;

        let session = frame_pool
            .CreateCaptureSession(&item)
            .map_err(|e| PlatformError::Capture(format!("CreateCaptureSession: {e}")))?;
        let _ = session.SetIsBorderRequired(false);
        let _ = session.SetIsCursorCaptureEnabled(false);
        session
            .StartCapture()
            .map_err(|e| PlatformError::Capture(format!("StartCapture: {e}")))?;

        tracing::info!(
            is_hdr = hdr_status.is_hdr,
            is_acm_only = hdr_status.is_acm_only,
            white_nits = format!("{:.1}", hdr_status.white_nits),
            pool_w = item_size.Width,
            pool_h = item_size.Height,
            "wgc capture initialized"
        );

        Ok(Self {
            hwnd,
            hwnd_raw,
            hdr_status,
            enforce_16_9,
            device,
            context,
            winrt_device,
            item,
            frame_pool,
            session,
            frame_token,
            closed_token,
            item_closed,
            frame_event,
            pool_size: item_size,
            staging: None,
            next_seq: 1,
            geometry_state,
            epoch_frame_size: None,
            last_unreliable_ts_warn: None,
        })
    }

    pub fn hdr_status(&self) -> HdrStatus {
        self.hdr_status
    }

    pub fn is_closed(&self) -> bool {
        self.item_closed.load(Ordering::SeqCst)
    }

    pub fn geometry_state(&self) -> Arc<SharedGeometryState> {
        Arc::clone(&self.geometry_state)
    }

    /// Query live window geometry, immediately enforce 16:9 (when enabled), and update `geometry_state`.
    /// Runs independently of WGC frame pool sizing or frame drops so non-16:9 and geometry changes
    /// are detected immediately rather than being masked until freeze timeout.
    fn observe_live_geometry(&self) -> Result<Option<(WindowGeometry, u64)>, PlatformError> {
        if self.item_closed.load(Ordering::SeqCst) || !is_window_valid(self.hwnd_raw) {
            return Err(PlatformError::WindowClosed);
        }
        let Ok(geom) = query_window_geometry(self.hwnd) else {
            if self.item_closed.load(Ordering::SeqCst) || !is_window_valid(self.hwnd_raw) {
                return Err(PlatformError::WindowClosed);
            }
            return Ok(None);
        };
        let cw = geom.client_size[0] as u32;
        let ch = geom.client_size[1] as u32;
        if self.enforce_16_9 && !is_valid_16_9(cw, ch) {
            return Err(PlatformError::InvalidAspectRatio {
                width: cw,
                height: ch,
            });
        }
        let epoch = self.geometry_state.observe(GeometryKey {
            client_size: [cw, ch],
            dpi: query_window_dpi(self.hwnd_raw),
            monitor_handle: query_window_monitor(self.hwnd_raw),
        });
        Ok(Some((geom, epoch)))
    }

    /// Wait up to `timeout` for a genuinely new WGC frame (draining to latest).
    /// Returns `Ok(None)` if no valid frame arrived within `timeout` (or if a frame was dropped due to size mismatch).
    pub fn try_capture_next(
        &mut self,
        timeout: Duration,
    ) -> Result<Option<Frame>, PlatformError> {
        if self.item_closed.load(Ordering::SeqCst) || !is_window_valid(self.hwnd_raw) {
            return Err(PlatformError::WindowClosed);
        }
        if let Err(reason) = unsafe { self.device.GetDeviceRemovedReason() } {
            return Err(PlatformError::DeviceLost(format!(
                "D3D11 device removed: {reason}"
            )));
        }
        // Check live 16:9 and update geometry_epoch BEFORE waiting on WGC.
        let _ = self.observe_live_geometry()?;
        ensure_winrt_mta();

        let Some(raw_frame) = self.wait_for_latest_frame(timeout)? else {
            // Re-check live geometry on idle timeout so aspect/epoch changes are never hidden.
            let _ = self.observe_live_geometry()?;
            return Ok(None);
        };
        let dequeued_at = Instant::now();
        let now_qpc_100ns = query_qpc_100ns();
        let system_relative_time_100ns = raw_frame
            .SystemRelativeTime()
            .ok()
            .map(|ts| ts.Duration);
        let (captured_at, captured_at_reliable) =
            match estimate_capture_instant(dequeued_at, now_qpc_100ns, system_relative_time_100ns) {
                Some(ts) => (ts, true),
                None => {
                    let should_warn = self
                        .last_unreliable_ts_warn
                        .is_none_or(|last| dequeued_at.saturating_duration_since(last) >= Duration::from_secs(2));
                    if should_warn {
                        self.last_unreliable_ts_warn = Some(dequeued_at);
                        let delta_100ns = now_qpc_100ns
                            .zip(system_relative_time_100ns)
                            .and_then(|(q, s)| q.checked_sub(s));
                        tracing::warn!(
                            now_qpc_100ns,
                            system_relative_time_100ns,
                            delta_100ns,
                            "WGC frame marked captured_at_reliable=false due to missing or out-of-range QPC timestamp"
                        );
                    }
                    (dequeued_at, false)
                }
            };

        // Observe live geometry BEFORE pool recreation or crop extraction so resize / non-16:9
        // updates `geometry_state` or returns `InvalidAspectRatio` immediately.
        let geom_and_epoch = match self.observe_live_geometry() {
            Ok(Some(v)) => v,
            Ok(None) => {
                let _ = raw_frame.Close();
                return Ok(None);
            }
            Err(e) => {
                let _ = raw_frame.Close();
                return Err(e);
            }
        };
        let (geom, epoch) = geom_and_epoch;

        let content_size = match raw_frame.ContentSize() {
            Ok(sz) => sz,
            Err(e) => {
                let _ = raw_frame.Close();
                return Err(map_dx_error("ContentSize", e, Some(&self.device)));
            }
        };
        if content_size.Width != self.pool_size.Width
            || content_size.Height != self.pool_size.Height
        {
            let _ = raw_frame.Close();
            self.recreate_pool(content_size)?;
            return Ok(None);
        }

        let res = self.extract_frame(
            &raw_frame,
            geom,
            content_size,
            captured_at,
            captured_at_reliable,
            system_relative_time_100ns,
            epoch,
        );
        let _ = raw_frame.Close();
        res
    }

    fn wait_for_latest_frame(
        &self,
        timeout: Duration,
    ) -> Result<Option<Direct3D11CaptureFrame>, PlatformError> {
        let deadline = Instant::now() + timeout;
        loop {
            if self.item_closed.load(Ordering::SeqCst) {
                return Err(PlatformError::WindowClosed);
            }
            unsafe {
                let _ = ResetEvent(self.frame_event.0);
            }
            if let Some(frame) = self.drain_latest_frame()? {
                return Ok(Some(frame));
            }
            let now = Instant::now();
            if now >= deadline {
                return Ok(None);
            }
            let remain_ms = deadline
                .saturating_duration_since(now)
                .as_millis()
                .clamp(1, u128::from(u32::MAX - 1)) as u32;
            let wait_res = unsafe { WaitForSingleObject(self.frame_event.0, remain_ms) };
            if self.item_closed.load(Ordering::SeqCst) {
                return Err(PlatformError::WindowClosed);
            }
            if wait_res != WAIT_OBJECT_0 {
                return self.drain_latest_frame();
            }
        }
    }

    fn drain_latest_frame(&self) -> Result<Option<Direct3D11CaptureFrame>, PlatformError> {
        let mut latest: Option<Direct3D11CaptureFrame> = None;
        loop {
            match self.frame_pool.TryGetNextFrame() {
                Ok(next) => {
                    if let Some(prev) = latest.replace(next) {
                        let _ = prev.Close();
                    }
                }
                Err(e) => {
                    if is_device_lost_hresult(e.code()) {
                        if let Some(prev) = latest {
                            let _ = prev.Close();
                        }
                        return Err(PlatformError::DeviceLost(format!("TryGetNextFrame: {e}")));
                    }
                    break;
                }
            }
        }
        Ok(latest)
    }

    fn recreate_pool(&mut self, new_size: SizeInt32) -> Result<(), PlatformError> {
        if new_size.Width <= 0 || new_size.Height <= 0 {
            return Ok(());
        }
        self.frame_pool
            .Recreate(
                &self.winrt_device,
                DirectXPixelFormat::B8G8R8A8UIntNormalized,
                2,
                new_size,
            )
            .map_err(|e| map_dx_error("Recreate frame pool", e, Some(&self.device)))?;
        unsafe {
            let _ = ResetEvent(self.frame_event.0);
        }
        self.pool_size = new_size;
        self.staging = None;
        Ok(())
    }

    fn ensure_staging(&mut self, width: u32, height: u32) -> Result<&ID3D11Texture2D, PlatformError> {
        let needs_new = self
            .staging
            .as_ref()
            .is_none_or(|s| s.width != width || s.height != height);
        if needs_new {
            let desc = D3D11_TEXTURE2D_DESC {
                Width: width,
                Height: height,
                MipLevels: 1,
                ArraySize: 1,
                Format: DXGI_FORMAT_B8G8R8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Usage: D3D11_USAGE_STAGING,
                BindFlags: 0,
                CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
                MiscFlags: 0,
            };
            let mut tex: Option<ID3D11Texture2D> = None;
            unsafe { self.device.CreateTexture2D(&desc, None, Some(&mut tex)) }
                .map_err(|e| map_dx_error("CreateTexture2D(staging)", e, Some(&self.device)))?;
            let texture = tex
                .ok_or_else(|| PlatformError::Capture("staging texture was None".into()))?;
            self.staging = Some(StagingTarget {
                width,
                height,
                texture,
            });
        }
        Ok(&self.staging.as_ref().expect("staging initialized").texture)
    }

    #[allow(clippy::too_many_arguments)]
    fn extract_frame(
        &mut self,
        raw_frame: &Direct3D11CaptureFrame,
        geom: WindowGeometry,
        content_size: SizeInt32,
        captured_at: Instant,
        captured_at_reliable: bool,
        system_relative_time_100ns: Option<i64>,
        geometry_epoch: u64,
    ) -> Result<Option<Frame>, PlatformError> {
        let surface = raw_frame
            .Surface()
            .map_err(|e| map_dx_error("Surface", e, Some(&self.device)))?;
        let access: IDirect3DDxgiInterfaceAccess = surface
            .cast()
            .map_err(|e| map_dx_error("IDirect3DDxgiInterfaceAccess", e, Some(&self.device)))?;
        let src_tex: ID3D11Texture2D = unsafe { access.GetInterface() }
            .map_err(|e| map_dx_error("Surface.GetInterface", e, Some(&self.device)))?;

        let mut src_desc = D3D11_TEXTURE2D_DESC::default();
        unsafe { src_tex.GetDesc(&mut src_desc) };

        let content_wh = [
            (content_size.Width as u32).min(src_desc.Width),
            (content_size.Height as u32).min(src_desc.Height),
        ];
        let Some(crop) = compute_client_crop_best(
            geom.dwm_rect,
            geom.window_rect,
            geom.client_origin,
            geom.client_size,
            content_wh,
        )
        .or_else(|| {
            let dw = (i64::from(content_wh[0]) - i64::from(geom.client_size[0])).abs();
            let dh = (i64::from(content_wh[1]) - i64::from(geom.client_size[1])).abs();
            if dw <= CROP_ROUNDING_TOLERANCE_PX && dh <= CROP_ROUNDING_TOLERANCE_PX {
                Some(ClientCrop {
                    left: 0,
                    top: 0,
                    width: content_wh[0],
                    height: content_wh[1],
                })
            } else {
                None
            }
        }) else {
            return Ok(None);
        };

        let expected_size = [geom.client_size[0] as u32, geom.client_size[1] as u32];
        let dw = (i64::from(crop.width) - i64::from(expected_size[0])).abs();
        let dh = (i64::from(crop.height) - i64::from(expected_size[1])).abs();
        if dw > CROP_ROUNDING_TOLERANCE_PX || dh > CROP_ROUNDING_TOLERANCE_PX {
            return Ok(None);
        }
        match self.epoch_frame_size {
            Some((ep, locked)) if ep == geometry_epoch => {
                if [crop.width, crop.height] != locked {
                    return Ok(None);
                }
            }
            _ => {
                self.epoch_frame_size = Some((geometry_epoch, [crop.width, crop.height]));
            }
        }

        if self.enforce_16_9 && !is_valid_16_9(crop.width, crop.height) {
            return Err(PlatformError::InvalidAspectRatio {
                width: crop.width,
                height: crop.height,
            });
        }

        let staging = self.ensure_staging(crop.width, crop.height)?.clone();
        let src_box = D3D11_BOX {
            left: crop.left,
            top: crop.top,
            front: 0,
            right: crop.left + crop.width,
            bottom: crop.top + crop.height,
            back: 1,
        };
        unsafe {
            self.context
                .CopySubresourceRegion(&staging, 0, 0, 0, 0, &src_tex, 0, Some(&src_box));
        }

        let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
        unsafe {
            self.context
                .Map(&staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped))
        }
        .map_err(|e| map_dx_error("Map(staging)", e, Some(&self.device)))?;

        let w = crop.width as usize;
        let h = crop.height as usize;
        let row_pitch = mapped.RowPitch as usize;
        let mapped_len = (h - 1)
            .saturating_mul(row_pitch)
            .saturating_add(w.saturating_mul(4));
        let mut bgr = Vec::with_capacity(w * h * 3);
        let ok = if mapped.pData.is_null() {
            false
        } else {
            let slice =
                unsafe { std::slice::from_raw_parts(mapped.pData as *const u8, mapped_len) };
            strip_bgra_to_bgr(slice, row_pitch, w, h, &mut bgr)
        };
        unsafe { self.context.Unmap(&staging, 0) };
        if !ok {
            return Err(PlatformError::Capture("BGRA->BGR strip failed".into()));
        }

        let seq = self.next_seq;
        self.next_seq += 1;
        Ok(Some(Frame {
            seq,
            captured_at,
            captured_at_reliable,
            system_relative_time_100ns,
            geometry_epoch,
            width: crop.width,
            height: crop.height,
            bgr,
        }))
    }
}

impl Drop for WgcSdrCapturer {
    fn drop(&mut self) {
        let _ = self.item.RemoveClosed(self.closed_token);
        let _ = self.frame_pool.RemoveFrameArrived(self.frame_token);
        let _ = self.session.Close();
        let _ = self.frame_pool.Close();
    }
}

const WGC_INIT_TIMEOUT: Duration = Duration::from_secs(3);

/// Background WGC frame source feeding a capacity-1 `FrameSlot`, paired with an independent
/// `FreezeWatchdog` thread so freeze emergency-stop fires even if D3D11/WGC blocks.
///
/// Neither the capture thread nor the watchdog thread ever joins itself; teardown is always
/// owned externally by `shutdown()` / `Drop` from the Engine supervisor path and bounded by
/// `DEFAULT_CAPTURE_SHUTDOWN_TIMEOUT` so a wedged GPU driver never hangs `stop()` or `Drop`.
pub struct WgcFrameSource {
    slot: Arc<FrameSlot>,
    hdr_status: HdrStatus,
    shutdown: Arc<AtomicBool>,
    watchdog: Arc<FreezeWatchdog>,
    capture_thread: BoundedThreadHandle,
}

impl WgcFrameSource {
    pub fn start(
        hwnd_raw: isize,
        allow_hdr: bool,
        enforce_16_9: bool,
        freeze_threshold: Duration,
        geometry_state: Arc<SharedGeometryState>,
        input: Weak<dyn InputController>,
        stop: Arc<StopSignal>,
    ) -> Result<Self, PlatformError> {
        let slot = Arc::new(FrameSlot::new());
        let shutdown = Arc::new(AtomicBool::new(false));
        let (ready_tx, ready_rx) =
            std::sync::mpsc::channel::<Result<(HdrStatus, u64), PlatformError>>();

        let watchdog = Arc::new(FreezeWatchdog::start(
            freeze_threshold,
            Arc::clone(&slot),
            Weak::clone(&input),
            Arc::clone(&stop),
        ));

        let t_slot = Arc::clone(&slot);
        let t_shutdown = Arc::clone(&shutdown);
        let t_geom = Arc::clone(&geometry_state);
        let t_input = Weak::clone(&input);
        let t_stop = Arc::clone(&stop);
        let t_watchdog = Arc::clone(&watchdog);

        let release_if_active = |shutdown: &AtomicBool, input: &Weak<dyn InputController>| {
            if !shutdown.load(Ordering::Acquire) {
                if let Some(inp) = input.upgrade() {
                    inp.emergency_release_all();
                }
            }
        };

        let capture_thread = BoundedThreadHandle::spawn("petit-wgc-capture", move || {
            let mut cap = match WgcSdrCapturer::with_geometry_state(
                hwnd_raw,
                allow_hdr,
                enforce_16_9,
                Arc::clone(&t_geom),
            ) {
                Ok(c) => {
                    if t_shutdown.load(Ordering::Acquire) || t_stop.is_stopped() {
                        t_slot.close();
                        return;
                    }
                    let initial_epoch = c.geometry_state().current_epoch();
                    t_watchdog.record_frame_arrival(Instant::now());
                    let _ = ready_tx.send(Ok((c.hdr_status(), initial_epoch)));
                    c
                }
                Err(e) => {
                    let _ = ready_tx.send(Err(e));
                    t_slot.close();
                    return;
                }
            };

            let initial_epoch = cap.geometry_state().current_epoch();

            while !t_shutdown.load(Ordering::Acquire) && !t_stop.is_stopped() {
                let cap_res = cap.try_capture_next(Duration::from_millis(50));
                // Check shutdown IMMEDIATELY upon returning from any potentially blocked capture
                // call so a detached old-generation thread never touches inputs or publishes frames.
                if t_shutdown.load(Ordering::Acquire) || t_stop.is_stopped() {
                    break;
                }
                match cap_res {
                    Ok(Some(frame)) => {
                        if frame.geometry_epoch != initial_epoch
                            || t_geom.current_epoch() != initial_epoch
                        {
                            release_if_active(&t_shutdown, &t_input);
                            t_stop.trigger(StopReason::GeometryChanged);
                            break;
                        }
                        if t_watchdog.is_frozen(freeze_threshold) {
                            release_if_active(&t_shutdown, &t_input);
                            t_stop.trigger(StopReason::Frozen);
                            break;
                        }
                        t_watchdog.record_frame_arrival(Instant::now());
                        t_slot.publish(frame);
                    }
                    Ok(None) => {
                        if cap.is_closed() || !is_window_valid(hwnd_raw) {
                            release_if_active(&t_shutdown, &t_input);
                            t_stop.trigger(StopReason::WindowClosed);
                            break;
                        }
                        if t_geom.current_epoch() != initial_epoch {
                            release_if_active(&t_shutdown, &t_input);
                            t_stop.trigger(StopReason::GeometryChanged);
                            break;
                        }
                        if t_watchdog.is_frozen(freeze_threshold) {
                            release_if_active(&t_shutdown, &t_input);
                            t_stop.trigger(StopReason::Frozen);
                            break;
                        }
                    }
                    Err(PlatformError::DeviceLost(_)) => {
                        release_if_active(&t_shutdown, &t_input);
                        t_stop.trigger(StopReason::DeviceLost);
                        break;
                    }
                    Err(PlatformError::WindowClosed | PlatformError::WindowUnavailable(_)) => {
                        release_if_active(&t_shutdown, &t_input);
                        t_stop.trigger(StopReason::WindowClosed);
                        break;
                    }
                    Err(PlatformError::InvalidAspectRatio { .. }) => {
                        release_if_active(&t_shutdown, &t_input);
                        t_stop.trigger(StopReason::GeometryChanged);
                        break;
                    }
                    Err(err) => {
                        release_if_active(&t_shutdown, &t_input);
                        t_stop.trigger(StopReason::TaskError(err.to_string()));
                        break;
                    }
                }
            }
            t_slot.close();
        })
        .map_err(|e| PlatformError::Capture(format!("spawn WGC capture thread: {e}")))?;

        let (hdr_status, _initial_epoch) = match ready_rx.recv_timeout(WGC_INIT_TIMEOUT) {
            Ok(Ok(info)) => info,
            Ok(Err(e)) => {
                shutdown.store(true, Ordering::SeqCst);
                watchdog.shutdown();
                slot.close();
                let _ = capture_thread.join_bounded(DEFAULT_CAPTURE_SHUTDOWN_TIMEOUT);
                return Err(e);
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                shutdown.store(true, Ordering::SeqCst);
                watchdog.shutdown();
                slot.close();
                let _ = capture_thread.join_bounded(DEFAULT_CAPTURE_SHUTDOWN_TIMEOUT);
                return Err(PlatformError::Capture(format!(
                    "WGC capture thread initialization timed out after {:?}",
                    WGC_INIT_TIMEOUT
                )));
            }
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                shutdown.store(true, Ordering::SeqCst);
                watchdog.shutdown();
                slot.close();
                let _ = capture_thread.join_bounded(DEFAULT_CAPTURE_SHUTDOWN_TIMEOUT);
                return Err(PlatformError::Capture(
                    "WGC capture thread exited before ready".into(),
                ));
            }
        };

        Ok(Self {
            slot,
            hdr_status,
            shutdown,
            watchdog,
            capture_thread,
        })
    }

    pub fn hdr_status(&self) -> HdrStatus {
        self.hdr_status
    }

    /// Signal background capture & watchdog threads to exit and perform a bounded join so a
    /// wedged GPU/WGC driver call never hangs `Engine::stop()` or `Drop`.
    pub fn shutdown(&self) {
        self.shutdown.store(true, Ordering::SeqCst);
        self.watchdog.shutdown();
        self.slot.close();
        if !self
            .capture_thread
            .join_bounded(DEFAULT_CAPTURE_SHUTDOWN_TIMEOUT)
        {
            tracing::warn!(
                "WGC capture thread did not exit within {:?}; detaching after emergency release",
                DEFAULT_CAPTURE_SHUTDOWN_TIMEOUT
            );
        }
    }
}

impl FrameSource for WgcFrameSource {
    fn latest_frame(&self) -> Option<Arc<Frame>> {
        self.slot.latest()
    }

    fn wait_frame_after_seq(
        &self,
        prev_seq: u64,
        timeout: Duration,
    ) -> Result<Arc<Frame>, PlatformError> {
        self.slot.wait_frame_after_seq(prev_seq, timeout)
    }

    fn capture_fresh_after(
        &self,
        after: Instant,
        timeout: Duration,
    ) -> Result<Arc<Frame>, PlatformError> {
        self.slot.capture_fresh_after(after, timeout)
    }

    fn close(&self) {
        self.slot.close();
    }
}

impl Drop for WgcFrameSource {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn create_d3d11_device() -> Result<(ID3D11Device, ID3D11DeviceContext), PlatformError> {
    let feature_levels = [D3D_FEATURE_LEVEL_11_0];
    let mut device: Option<ID3D11Device> = None;
    let mut context: Option<ID3D11DeviceContext> = None;
    unsafe {
        D3D11CreateDevice(
            None,
            D3D_DRIVER_TYPE_HARDWARE,
            windows::Win32::Foundation::HMODULE::default(),
            D3D11_CREATE_DEVICE_BGRA_SUPPORT,
            Some(&feature_levels),
            D3D11_SDK_VERSION,
            Some(&mut device),
            None,
            Some(&mut context),
        )
    }
    .map_err(|e| PlatformError::Capture(format!("D3D11CreateDevice: {e}")))?;

    let device = device.ok_or_else(|| PlatformError::Capture("D3D11Device is None".into()))?;
    let context =
        context.ok_or_else(|| PlatformError::Capture("D3D11DeviceContext is None".into()))?;
    if let Ok(mt) = context.cast::<ID3D11Multithread>() {
        let _ = unsafe { mt.SetMultithreadProtected(true) };
    }
    Ok((device, context))
}

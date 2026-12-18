//! Windows Graphics Capture (WGC) 8-bit SDR (`B8G8R8A8UIntNormalized`) capturer.
//!
//! - Startup `DisplayConfig` HDR fail-fast (unless explicitly bypassed for inspection).
//! - Direct `CopySubresourceRegion` crop from WGC `ID3D11Texture2D` to CPU staging texture (zero HLSL shader needed).
//! - Latest-frame drain (closes older frames immediately to avoid double-buffer starvation).
//! - Honest arrival timestamps for freeze detection (never hides frozen streams behind stale caches).

use crate::game::is_valid_16_9;
use crate::platform::crop::{
    compute_client_crop_best, strip_bgra_to_bgr, ClientCrop, CROP_ROUNDING_TOLERANCE_PX,
};
use crate::platform::win_display::{
    hwnd_from_raw, is_window_minimized, is_window_valid, query_window_geometry,
    query_window_hdr_info, WindowGeometry,
};
use crate::platform::{Frame, HdrStatus, PlatformError};
use std::sync::Arc;
use std::time::{Duration, Instant};
use windows::core::{IInspectable, Interface};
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
use windows::Win32::Graphics::Dxgi::IDXGIDevice;
use windows::Win32::System::Com::{CoInitializeEx, COINIT_MULTITHREADED};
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
    _item: GraphicsCaptureItem,
    frame_pool: Direct3D11CaptureFramePool,
    session: GraphicsCaptureSession,
    frame_token: i64,
    frame_event: Arc<EventHandle>,
    pool_size: SizeInt32,
    staging: Option<StagingTarget>,
    next_seq: u64,
    geometry_epoch: u64,
    last_geometry: Option<([i32; 2], [i32; 2])>,
}

impl WgcSdrCapturer {
    pub fn new(
        hwnd_raw: isize,
        allow_hdr: bool,
        enforce_16_9: bool,
    ) -> Result<Self, PlatformError> {
        if !is_window_valid(hwnd_raw) {
            return Err(PlatformError::WindowUnavailable("invalid HWND".into()));
        }
        if is_window_minimized(hwnd_raw) {
            return Err(PlatformError::WindowUnavailable("window is minimized".into()));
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
        .map_err(|e| PlatformError::Capture(format!("CreateFreeThreaded(BGRA8): {e}")))?;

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

        let session = frame_pool
            .CreateCaptureSession(&item)
            .map_err(|e| PlatformError::Capture(format!("CreateCaptureSession: {e}")))?;
        let _ = session.SetIsBorderRequired(false);
        let _ = session.SetIsCursorCaptureEnabled(false);
        session
            .StartCapture()
            .map_err(|e| PlatformError::Capture(format!("StartCapture: {e}")))?;

        Ok(Self {
            hwnd,
            hwnd_raw,
            hdr_status,
            enforce_16_9,
            device,
            context,
            winrt_device,
            _item: item,
            frame_pool,
            session,
            frame_token,
            frame_event,
            pool_size: item_size,
            staging: None,
            next_seq: 1,
            geometry_epoch: 1,
            last_geometry: Some((geom.client_origin, geom.client_size)),
        })
    }

    pub fn hdr_status(&self) -> HdrStatus {
        self.hdr_status
    }

    /// Wait up to `timeout` for a genuinely new WGC frame (draining to latest).
    /// Returns `Ok(None)` if no new frame arrived within `timeout` (caller decides freeze policy).
    pub fn try_capture_next(
        &mut self,
        timeout: Duration,
    ) -> Result<Option<Frame>, PlatformError> {
        if !is_window_valid(self.hwnd_raw) {
            return Err(PlatformError::WindowUnavailable("window closed".into()));
        }
        ensure_winrt_mta();

        let Some(raw_frame) = self.wait_for_latest_frame(timeout) else {
            return Ok(None);
        };
        let arrived_at = Instant::now();

        let content_size = raw_frame
            .ContentSize()
            .map_err(|e| PlatformError::Capture(format!("ContentSize: {e}")))?;
        if content_size.Width != self.pool_size.Width
            || content_size.Height != self.pool_size.Height
        {
            let _ = raw_frame.Close();
            self.recreate_pool(content_size)?;
            return Ok(None);
        }

        let geom = match query_window_geometry(self.hwnd) {
            Ok(g) => g,
            Err(_) => {
                let _ = raw_frame.Close();
                return Ok(None);
            }
        };
        let geom_key = (geom.client_origin, geom.client_size);
        if self.last_geometry != Some(geom_key) {
            self.geometry_epoch += 1;
            self.last_geometry = Some(geom_key);
        }

        let res = self.extract_frame(&raw_frame, geom, content_size, arrived_at);
        let _ = raw_frame.Close();
        res.map(Some)
    }

    fn wait_for_latest_frame(&self, timeout: Duration) -> Option<Direct3D11CaptureFrame> {
        let deadline = Instant::now() + timeout;
        loop {
            unsafe {
                let _ = ResetEvent(self.frame_event.0);
            }
            if let Some(frame) = self.drain_latest_frame() {
                return Some(frame);
            }
            let now = Instant::now();
            if now >= deadline {
                return None;
            }
            let remain_ms = deadline
                .saturating_duration_since(now)
                .as_millis()
                .clamp(1, u128::from(u32::MAX - 1)) as u32;
            let wait_res = unsafe { WaitForSingleObject(self.frame_event.0, remain_ms) };
            if wait_res != WAIT_OBJECT_0 {
                return self.drain_latest_frame();
            }
        }
    }

    fn drain_latest_frame(&self) -> Option<Direct3D11CaptureFrame> {
        let mut latest: Option<Direct3D11CaptureFrame> = None;
        while let Ok(next) = self.frame_pool.TryGetNextFrame() {
            if let Some(prev) = latest.replace(next) {
                let _ = prev.Close();
            }
        }
        latest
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
            .map_err(|e| PlatformError::Capture(format!("Recreate frame pool: {e}")))?;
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
                .map_err(|e| PlatformError::Capture(format!("CreateTexture2D(staging): {e}")))?;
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

    fn extract_frame(
        &mut self,
        raw_frame: &Direct3D11CaptureFrame,
        geom: WindowGeometry,
        content_size: SizeInt32,
        arrived_at: Instant,
    ) -> Result<Frame, PlatformError> {
        let surface = raw_frame
            .Surface()
            .map_err(|e| PlatformError::Capture(format!("Surface: {e}")))?;
        let access: IDirect3DDxgiInterfaceAccess = surface
            .cast()
            .map_err(|e| PlatformError::Capture(format!("IDirect3DDxgiInterfaceAccess: {e}")))?;
        let src_tex: ID3D11Texture2D = unsafe { access.GetInterface() }
            .map_err(|e| PlatformError::Capture(format!("Surface.GetInterface: {e}")))?;

        let mut src_desc = D3D11_TEXTURE2D_DESC::default();
        unsafe { src_tex.GetDesc(&mut src_desc) };

        let content_wh = [
            (content_size.Width as u32).min(src_desc.Width),
            (content_size.Height as u32).min(src_desc.Height),
        ];
        let crop = compute_client_crop_best(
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
        })
        .ok_or_else(|| PlatformError::Capture("client crop out of bounds".into()))?;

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
        .map_err(|e| PlatformError::Capture(format!("Map(staging): {e}")))?;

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
            let slice = unsafe { std::slice::from_raw_parts(mapped.pData as *const u8, mapped_len) };
            strip_bgra_to_bgr(slice, row_pitch, w, h, &mut bgr)
        };
        unsafe { self.context.Unmap(&staging, 0) };
        if !ok {
            return Err(PlatformError::Capture("BGRA->BGR strip failed".into()));
        }

        let seq = self.next_seq;
        self.next_seq += 1;
        Ok(Frame {
            seq,
            captured_at: arrived_at,
            geometry_epoch: self.geometry_epoch,
            width: crop.width,
            height: crop.height,
            bgr,
        })
    }
}

impl Drop for WgcSdrCapturer {
    fn drop(&mut self) {
        let _ = self.frame_pool.RemoveFrameArrived(self.frame_token);
        let _ = self.session.Close();
        let _ = self.frame_pool.Close();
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

//! Bounded asynchronous diagnostic screenshot writer.
//!
//! - Uses a bounded `sync_channel` (default capacity 8); drops when full so control loops never block.
//! - Draws optional custom overlays and `Vec<DiagBox>` FIRST, then UNCONDITIONALLY blacks out
//!   the bottom-right player UID region and verifies zero non-zero bytes remain before PNG encoding.
//! - Enforces a rolling per-directory file retention cap (default 50 PNGs).

use crate::game::{mask_uid_bgr24, ClientRect, RefRect};
use crate::platform::Frame;
use crate::runtime::config::DEFAULT_DIAGNOSTIC_MAX_FILES;
use crate::runtime::RuntimeError;
use crate::vision::probe_metrics::verify_uid_mask_zeroed;
use std::fs::{self, File};
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, SyncSender, TrySendError};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::SystemTime;

/// Default bounded queue capacity for asynchronous diagnostic writes.
pub const DEFAULT_DIAGNOSTIC_QUEUE_CAPACITY: usize = 8;

/// Rectangle overlay drawn onto a diagnostic frame before mandatory UID masking.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DiagBox {
    pub rect: ClientRect,
    /// Line color in `BGR` byte order.
    pub bgr: [u8; 3],
    pub thickness: u32,
}

impl DiagBox {
    pub fn new(rect: ClientRect, bgr: [u8; 3], thickness: u32) -> Self {
        Self {
            rect,
            bgr,
            thickness: thickness.max(1),
        }
    }

    pub fn from_ref(
        ref_rect: RefRect,
        frame_w: u32,
        frame_h: u32,
        bgr: [u8; 3],
        thickness: u32,
    ) -> Self {
        Self::new(ref_rect.to_client(frame_w, frame_h), bgr, thickness)
    }
}

/// Optional custom drawing callback applied to the mutable BGR24 copy BEFORE UID redaction.
pub type DiagDrawFn = Box<dyn FnOnce(&mut [u8], u32, u32) + Send + 'static>;

/// One queued diagnostic image write request.
pub struct DiagnosticRequest {
    pub path: PathBuf,
    pub frame: Arc<Frame>,
    pub boxes: Vec<DiagBox>,
    pub draw: Option<DiagDrawFn>,
}

/// Bounded asynchronous diagnostic PNG writer with mandatory post-overlay UID masking
/// and rolling old-file cleanup.
pub struct DiagnosticWriter {
    tx: Mutex<Option<SyncSender<DiagnosticRequest>>>,
    handle: Mutex<Option<JoinHandle<()>>>,
    dropped: Arc<AtomicU64>,
    written: Arc<AtomicU64>,
    errors: Arc<AtomicU64>,
}

impl DiagnosticWriter {
    pub fn new(queue_capacity: usize, max_files: usize) -> Self {
        let cap = queue_capacity.max(1);
        let retain = max_files.max(1);
        let (tx, rx) = mpsc::sync_channel::<DiagnosticRequest>(cap);
        let dropped = Arc::new(AtomicU64::new(0));
        let written = Arc::new(AtomicU64::new(0));
        let errors = Arc::new(AtomicU64::new(0));

        let t_written = Arc::clone(&written);
        let t_errors = Arc::clone(&errors);

        let handle = thread::Builder::new()
            .name("petit-diag-writer".into())
            .spawn(move || {
                while let Ok(req) = rx.recv() {
                    match write_diagnostic_request(req, retain) {
                        Ok(_) => {
                            t_written.fetch_add(1, Ordering::SeqCst);
                        }
                        Err(err) => {
                            t_errors.fetch_add(1, Ordering::SeqCst);
                            tracing::warn!("diagnostic PNG write failed: {err}");
                        }
                    }
                }
            })
            .expect("spawn petit-diag-writer thread");

        Self {
            tx: Mutex::new(Some(tx)),
            handle: Mutex::new(Some(handle)),
            dropped,
            written,
            errors,
        }
    }

    pub fn with_defaults() -> Self {
        Self::new(DEFAULT_DIAGNOSTIC_QUEUE_CAPACITY, DEFAULT_DIAGNOSTIC_MAX_FILES)
    }

    /// Non-blocking enqueue. Returns `true` if accepted, `false` if the queue is full or closed.
    pub fn enqueue(&self, req: DiagnosticRequest) -> bool {
        let guard = self
            .tx
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let Some(ref tx) = *guard else {
            self.dropped.fetch_add(1, Ordering::SeqCst);
            return false;
        };
        match tx.try_send(req) {
            Ok(()) => true,
            Err(TrySendError::Full(_)) | Err(TrySendError::Disconnected(_)) => {
                self.dropped.fetch_add(1, Ordering::SeqCst);
                false
            }
        }
    }

    pub fn dropped_count(&self) -> u64 {
        self.dropped.load(Ordering::SeqCst)
    }

    pub fn written_count(&self) -> u64 {
        self.written.load(Ordering::SeqCst)
    }

    pub fn error_count(&self) -> u64 {
        self.errors.load(Ordering::SeqCst)
    }

    /// Close the channel and wait for already-queued diagnostic PNGs to finish writing.
    pub fn flush_and_shutdown(&self) {
        self.tx
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take();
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

impl Drop for DiagnosticWriter {
    fn drop(&mut self) {
        self.flush_and_shutdown();
    }
}

/// Draw hollow rectangle boxes onto a tightly-packed BGR24 buffer.
pub fn draw_diag_boxes_bgr24(bgr: &mut [u8], width: u32, height: u32, boxes: &[DiagBox]) {
    let w = width as usize;
    let h = height as usize;
    let stride = w.saturating_mul(3);
    if w == 0 || h == 0 || bgr.len() < stride.saturating_mul(h) {
        return;
    }

    let mut set_px = |x: usize, y: usize, color: [u8; 3]| {
        if x < w && y < h {
            let idx = y * stride + x * 3;
            bgr[idx] = color[0];
            bgr[idx + 1] = color[1];
            bgr[idx + 2] = color[2];
        }
    };

    for b in boxes {
        if b.rect.w == 0 || b.rect.h == 0 {
            continue;
        }
        let x0 = (b.rect.x as usize).min(w.saturating_sub(1));
        let y0 = (b.rect.y as usize).min(h.saturating_sub(1));
        let x1 = (b.rect.x.saturating_add(b.rect.w) as usize).min(w);
        let y1 = (b.rect.y.saturating_add(b.rect.h) as usize).min(h);
        if x1 <= x0 || y1 <= y0 {
            continue;
        }
        let t = (b.thickness.max(1) as usize).min((x1 - x0).min(y1 - y0));

        for dy in 0..t {
            for x in x0..x1 {
                set_px(x, y0 + dy, b.bgr);
                set_px(x, y1 - 1 - dy, b.bgr);
            }
        }
        for dx in 0..t {
            for y in y0..y1 {
                set_px(x0 + dx, y, b.bgr);
                set_px(x1 - 1 - dx, y, b.bgr);
            }
        }
    }
}

fn write_diagnostic_request(
    req: DiagnosticRequest,
    max_files: usize,
) -> Result<ClientRect, RuntimeError> {
    let width = req.frame.width;
    let height = req.frame.height;
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| RuntimeError::DiagnosticIo("frame dimensions overflow".into()))?;
    if req.frame.bgr.len() < expected || width == 0 || height == 0 {
        return Err(RuntimeError::DiagnosticIo(
            "invalid frame buffer dimensions".into(),
        ));
    }

    let mut bgr_copy = req.frame.bgr[..expected].to_vec();

    // 1. Run optional draw callback and box overlays FIRST.
    if let Some(draw_fn) = req.draw {
        draw_fn(&mut bgr_copy, width, height);
    }
    if !req.boxes.is_empty() {
        draw_diag_boxes_bgr24(&mut bgr_copy, width, height, &req.boxes);
    }

    // 2. Unconditionally mask bottom-right player UID LAST and assert 0 non-zero bytes.
    let masked_rect = mask_uid_bgr24(&mut bgr_copy, width, height);
    let (_, residual) = verify_uid_mask_zeroed(&bgr_copy, width, height);
    if residual != 0 {
        return Err(RuntimeError::DiagnosticIo(format!(
            "UID mask invariant violation: {residual} non-zero bytes remained"
        )));
    }

    // 3. Convert BGR -> RGB and encode PNG.
    for px in bgr_copy.chunks_exact_mut(3) {
        px.swap(0, 2);
    }

    if let Some(parent) = req.path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| RuntimeError::DiagnosticIo(format!("create_dir_all: {e}")))?;
        }
    }
    let file = File::create(&req.path)
        .map_err(|e| RuntimeError::DiagnosticIo(format!("create file: {e}")))?;
    let w = BufWriter::new(file);
    let mut encoder = png::Encoder::new(w, width, height);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder
        .write_header()
        .map_err(|e| RuntimeError::DiagnosticIo(format!("png header: {e}")))?;
    writer
        .write_image_data(&bgr_copy)
        .map_err(|e| RuntimeError::DiagnosticIo(format!("png write: {e}")))?;

    // 4. Enforce rolling file retention cap in the target directory.
    if let Some(parent) = req.path.parent() {
        if !parent.as_os_str().is_empty() {
            prune_old_pngs(parent, max_files);
        }
    }

    Ok(masked_rect)
}

/// Remove the oldest `.png` files in `dir` until at most `max_files` remain.
pub fn prune_old_pngs(dir: &Path, max_files: usize) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut pngs: Vec<(SystemTime, String, PathBuf)> = entries
        .flatten()
        .filter_map(|entry| {
            let path = entry.path();
            if path
                .extension()
                .and_then(|s| s.to_str())
                .is_none_or(|ext| !ext.eq_ignore_ascii_case("png"))
            {
                return None;
            }
            let modified = entry
                .metadata()
                .ok()
                .and_then(|m| m.modified().ok())
                .unwrap_or(SystemTime::UNIX_EPOCH);
            let name = entry.file_name().to_string_lossy().into_owned();
            Some((modified, name, path))
        })
        .collect();

    if pngs.len() <= max_files {
        return;
    }

    // Sort oldest first; tie-break by filename lexicographically so same-ms writes prune deterministically.
    pngs.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let excess = pngs.len() - max_files;
    for (_, _, path) in pngs.into_iter().take(excess) {
        let _ = fs::remove_file(path);
    }
}

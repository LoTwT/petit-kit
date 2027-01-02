//! Bounded asynchronous diagnostic screenshot writer.
//!
//! - Uses a bounded `sync_channel` (default capacity 8); drops when full so control loops never block.
//! - Constrains every output to a single validated filename inside `output_dir` prefixed with
//!   `DIAGNOSTIC_FILE_PREFIX` (`"petit_diag_"`), rejecting path traversal (`..`, `/`, `\`, absolute paths).
//! - Draws optional custom overlays and `Vec<DiagBox>` FIRST, then UNCONDITIONALLY blacks out
//!   the bottom-right player UID region and verifies zero non-zero bytes remain before PNG encoding.
//! - Enforces a rolling retention cap (default 50 PNGs) strictly over `petit_diag_*.png` files
//!   owned by this writer, never deleting unrelated screenshots in the same directory.
//! - Security boundary (v1): re-verifies `output_dir` and its existing ancestors are not symlinks
//!   or Windows Reparse Points right before PNG creation AND again right before rolling cleanup,
//!   combined with `create_new(true)` (`O_CREAT | O_EXCL`) to prevent overwriting terminal file
//!   symlinks and per-file `symlink_metadata` checks during pruning. v1 does NOT claim to defend
//!   against a local privileged/concurrent attacker atomically swapping a parent directory mid-write
//!   or mid-prune (kernel directory-handle TOCTOU mitigation would require `openat`/`O_NOFOLLOW` or
//!   Win32 directory-handle relative opens).

use crate::game::{mask_uid_bgr24, ClientRect, RefRect};
use crate::platform::Frame;
use crate::runtime::config::{validate_output_dir_syntax, DEFAULT_DIAGNOSTIC_MAX_FILES};
use crate::runtime::RuntimeError;
use crate::vision::probe_metrics::verify_uid_mask_zeroed;
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, ErrorKind, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, SyncSender, TrySendError};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{SystemTime, UNIX_EPOCH};

/// Default bounded queue capacity for asynchronous diagnostic writes.
pub const DEFAULT_DIAGNOSTIC_QUEUE_CAPACITY: usize = 8;

/// Ownership prefix applied to every diagnostic PNG written and pruned by `DiagnosticWriter`.
pub const DIAGNOSTIC_FILE_PREFIX: &str = "petit_diag_";

/// Validate and normalize a single diagnostic filename (rejecting path separators, `..`,
/// absolute paths, and empty names). Guarantees output starts with `DIAGNOSTIC_FILE_PREFIX`
/// and ends with `.png`.
pub fn sanitize_diagnostic_filename(raw: &str) -> Result<String, RuntimeError> {
    if raw.is_empty()
        || raw.contains('/')
        || raw.contains('\\')
        || raw.bytes().any(|b| b < 0x20 || b == 0x7f)
    {
        return Err(RuntimeError::DiagnosticIo(format!(
            "invalid diagnostic filename '{raw}': must be a single relative filename without path separators"
        )));
    }
    let path = Path::new(raw);
    if path.is_absolute() {
        return Err(RuntimeError::DiagnosticIo(format!(
            "invalid diagnostic filename '{raw}': absolute paths are forbidden"
        )));
    }
    let mut comps = path.components();
    let Some(Component::Normal(single)) = comps.next() else {
        return Err(RuntimeError::DiagnosticIo(format!(
            "invalid diagnostic filename '{raw}': path traversal is forbidden"
        )));
    };
    if comps.next().is_some() {
        return Err(RuntimeError::DiagnosticIo(format!(
            "invalid diagnostic filename '{raw}': must not contain nested path components"
        )));
    }
    let name = single.to_string_lossy();
    let with_prefix = if name.starts_with(DIAGNOSTIC_FILE_PREFIX) {
        name.into_owned()
    } else {
        format!("{DIAGNOSTIC_FILE_PREFIX}{name}")
    };
    let with_ext = if with_prefix.to_ascii_lowercase().ends_with(".png") {
        with_prefix
    } else {
        format!("{with_prefix}.png")
    };
    Ok(with_ext)
}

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
    /// Single filename (no path separators or `..`); resolved strictly inside `DiagnosticWriter`'s directory.
    pub filename: String,
    pub frame: Arc<Frame>,
    pub boxes: Vec<DiagBox>,
    pub draw: Option<DiagDrawFn>,
    /// Optional structured JSON sidecar saved atomically beside the PNG (`<stem>.json`) via
    /// `create_new(true)` and pruned together with its owning PNG.
    pub metadata_json: Option<String>,
}

struct QueuedDiagnostic {
    safe_name: String,
    frame: Arc<Frame>,
    boxes: Vec<DiagBox>,
    draw: Option<DiagDrawFn>,
    metadata_json: Option<String>,
}

/// Bounded asynchronous diagnostic PNG writer with mandatory post-overlay UID masking,
/// strict directory containment, symlink-safe exclusive file creation (`create_new`),
/// and owned-prefix rolling file cleanup.
pub struct DiagnosticWriter {
    output_dir: PathBuf,
    tx: Mutex<Option<SyncSender<QueuedDiagnostic>>>,
    handle: Mutex<Option<JoinHandle<()>>>,
    dropped: Arc<AtomicU64>,
    written: Arc<AtomicU64>,
    errors: Arc<AtomicU64>,
}

impl DiagnosticWriter {
    pub fn new(output_dir: PathBuf, queue_capacity: usize, max_files: usize) -> Self {
        let cap = queue_capacity.max(1);
        let retain = max_files.max(1);
        let (tx, rx) = mpsc::sync_channel::<QueuedDiagnostic>(cap);
        let dropped = Arc::new(AtomicU64::new(0));
        let written = Arc::new(AtomicU64::new(0));
        let errors = Arc::new(AtomicU64::new(0));

        let t_dir = output_dir.clone();
        let t_written = Arc::clone(&written);
        let t_errors = Arc::clone(&errors);

        let handle = thread::Builder::new()
            .name("petit-diag-writer".into())
            .spawn(move || {
                let mut seq: u64 = 0;
                while let Ok(req) = rx.recv() {
                    seq = seq.saturating_add(1);
                    match write_diagnostic_request(req, &t_dir, retain, seq) {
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
            output_dir,
            tx: Mutex::new(Some(tx)),
            handle: Mutex::new(Some(handle)),
            dropped,
            written,
            errors,
        }
    }

    pub fn with_defaults(output_dir: PathBuf) -> Self {
        Self::new(
            output_dir,
            DEFAULT_DIAGNOSTIC_QUEUE_CAPACITY,
            DEFAULT_DIAGNOSTIC_MAX_FILES,
        )
    }

    pub fn output_dir(&self) -> &Path {
        &self.output_dir
    }

    /// Non-blocking enqueue. Validates `req.filename` to stay strictly within `output_dir`.
    /// Returns `true` if accepted, `false` if filename is invalid or queue is full/closed.
    pub fn enqueue(&self, req: DiagnosticRequest) -> bool {
        let safe_name = match sanitize_diagnostic_filename(&req.filename) {
            Ok(name) => name,
            Err(err) => {
                self.errors.fetch_add(1, Ordering::SeqCst);
                tracing::warn!("{err}");
                return false;
            }
        };
        let queued = QueuedDiagnostic {
            safe_name,
            frame: req.frame,
            boxes: req.boxes,
            draw: req.draw,
            metadata_json: req.metadata_json,
        };
        let guard = self
            .tx
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let Some(ref tx) = *guard else {
            self.dropped.fetch_add(1, Ordering::SeqCst);
            return false;
        };
        match tx.try_send(queued) {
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
    for b in boxes {
        crate::vision::cv::draw_rect_bgr(bgr, width, height, b.rect, b.bgr, b.thickness);
    }
}

/// Create a diagnostic PNG file strictly via `OpenOptions::create_new(true)` (`O_CREAT | O_EXCL`),
/// which atomically refuses to follow pre-existing symlinks or truncate external targets.
///
/// If the requested name already exists as a symlink, returns an error immediately. If it already
/// exists as a regular file, retries with a unique `<stem>_<ts_ms>_<seq>.png` filename (still using
/// `create_new(true)`).
fn create_diagnostic_file_exclusive(
    output_dir: &Path,
    safe_name: &str,
    seq: u64,
) -> Result<(File, PathBuf), RuntimeError> {
    let primary = output_dir.join(safe_name);
    match OpenOptions::new().write(true).create_new(true).open(&primary) {
        Ok(file) => return Ok((file, primary)),
        Err(err) if err.kind() == ErrorKind::AlreadyExists => {
            if let Ok(meta) = fs::symlink_metadata(&primary) {
                if meta.file_type().is_symlink() {
                    return Err(RuntimeError::DiagnosticIo(format!(
                        "refusing to write diagnostic over existing symlink {}",
                        primary.display()
                    )));
                }
            }
        }
        Err(err) => {
            return Err(RuntimeError::DiagnosticIo(format!(
                "create file {}: {err}",
                primary.display()
            )));
        }
    }

    let stem = safe_name
        .strip_suffix(".png")
        .or_else(|| safe_name.strip_suffix(".PNG"))
        .unwrap_or(safe_name);
    let ts_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);

    for attempt in 0u32..16 {
        let unique_name = if attempt == 0 {
            format!("{stem}_{ts_ms}_{seq}.png")
        } else {
            format!("{stem}_{ts_ms}_{seq}_{attempt}.png")
        };
        let candidate = output_dir.join(unique_name);
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => return Ok((file, candidate)),
            Err(err) if err.kind() == ErrorKind::AlreadyExists => {
                if let Ok(meta) = fs::symlink_metadata(&candidate) {
                    if meta.file_type().is_symlink() {
                        return Err(RuntimeError::DiagnosticIo(format!(
                            "refusing to write diagnostic over existing symlink {}",
                            candidate.display()
                        )));
                    }
                }
                continue;
            }
            Err(err) => {
                return Err(RuntimeError::DiagnosticIo(format!(
                    "create file {}: {err}",
                    candidate.display()
                )));
            }
        }
    }

    Err(RuntimeError::DiagnosticIo(format!(
        "failed to allocate unique diagnostic file for {safe_name}"
    )))
}

pub(crate) fn is_symlink_or_reparse(meta: &fs::Metadata) -> bool {
    if meta.file_type().is_symlink() {
        return true;
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
        if (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0 {
            return true;
        }
    }
    false
}

/// On macOS, OS-owned root symlinks (`/var -> private/var`, `/tmp -> private/tmp`,
/// `/etc -> private/etc`) exist above temp workspaces and are not user-controlled traversal.
pub(crate) fn is_macos_os_root_symlink(prefix: &Path) -> bool {
    #[cfg(target_os = "macos")]
    {
        matches!(prefix.to_str(), Some("/var" | "/tmp" | "/etc"))
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = prefix;
        false
    }
}

fn check_existing_output_dir_segment(path: &Path, field_name: &str) -> Result<(), RuntimeError> {
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            if is_symlink_or_reparse(&meta) && !is_macos_os_root_symlink(path) {
                return Err(RuntimeError::DiagnosticIo(format!(
                    "{field_name} refuses symlink or reparse point '{}'",
                    path.display()
                )));
            }
            if !meta.is_dir() && !(is_symlink_or_reparse(&meta) && is_macos_os_root_symlink(path)) {
                return Err(RuntimeError::DiagnosticIo(format!(
                    "{field_name} path component '{}' exists and is not a directory",
                    path.display()
                )));
            }
            Ok(())
        }
        Err(err) if err.kind() == ErrorKind::NotFound => Ok(()),
        Err(err) => Err(RuntimeError::DiagnosticIo(format!(
            "inspect {field_name} component '{}': {err}",
            path.display()
        ))),
    }
}

/// Re-verify right before writing or pruning that `output_dir` and every existing ancestor
/// component along the path is a real directory (not a symlink or Windows Reparse Point), creating
/// missing directory segments component-by-component without following symlinks.
///
/// Note (v1 boundary): this is a path-level pre-write / pre-prune check paired with
/// `create_new(true)` / `O_NOFOLLOW` for terminal files; it does not eliminate kernel-level
/// parent-directory swap TOCTOU against a concurrent local attacker.
pub(crate) fn ensure_output_dir_safe_for_write(
    output_dir: &Path,
    field_name: &str,
) -> Result<(), RuntimeError> {
    validate_output_dir_syntax(field_name, output_dir).map_err(RuntimeError::DiagnosticIo)?;

    let mut cur = PathBuf::new();
    let mut checked_any = false;
    for comp in output_dir.components() {
        match comp {
            Component::CurDir => continue,
            Component::Prefix(p) => {
                cur.push(p.as_os_str());
                continue;
            }
            Component::RootDir => {
                cur.push(Component::RootDir.as_os_str());
                continue;
            }
            Component::ParentDir => {
                cur.push(comp.as_os_str());
                checked_any = true;
                check_existing_output_dir_segment(&cur, field_name)?;
                continue;
            }
            Component::Normal(seg) => {
                cur.push(seg);
                checked_any = true;
            }
        }

        match fs::symlink_metadata(&cur) {
            Ok(meta) => {
                if is_symlink_or_reparse(&meta) && !is_macos_os_root_symlink(&cur) {
                    return Err(RuntimeError::DiagnosticIo(format!(
                        "{field_name} refuses symlink or reparse point '{}'",
                        cur.display()
                    )));
                }
                if !meta.is_dir()
                    && !(is_symlink_or_reparse(&meta) && is_macos_os_root_symlink(&cur))
                {
                    return Err(RuntimeError::DiagnosticIo(format!(
                        "{field_name} path component '{}' exists and is not a directory",
                        cur.display()
                    )));
                }
            }
            Err(err) if err.kind() == ErrorKind::NotFound => match fs::create_dir(&cur) {
                Ok(()) => {}
                Err(create_err) if create_err.kind() == ErrorKind::AlreadyExists => {
                    check_existing_output_dir_segment(&cur, field_name)?;
                }
                Err(create_err) => {
                    return Err(RuntimeError::DiagnosticIo(format!(
                        "create_dir {}: {create_err}",
                        cur.display()
                    )));
                }
            },
            Err(err) => {
                return Err(RuntimeError::DiagnosticIo(format!(
                    "inspect {field_name} component '{}': {err}",
                    cur.display()
                )));
            }
        }
    }

    if !checked_any {
        check_existing_output_dir_segment(output_dir, field_name)?;
    }

    // Final verification on the terminal directory immediately before creating/pruning files.
    match fs::symlink_metadata(output_dir) {
        Ok(meta) => {
            if is_symlink_or_reparse(&meta) && !is_macos_os_root_symlink(output_dir) {
                return Err(RuntimeError::DiagnosticIo(format!(
                    "{field_name} refuses symlink or reparse point '{}'",
                    output_dir.display()
                )));
            }
            if !meta.is_dir() {
                return Err(RuntimeError::DiagnosticIo(format!(
                    "{field_name} path '{}' is not a directory",
                    output_dir.display()
                )));
            }
            Ok(())
        }
        Err(err) => Err(RuntimeError::DiagnosticIo(format!(
            "verify {field_name} '{}': {err}",
            output_dir.display()
        ))),
    }
}

fn write_diagnostic_request(
    req: QueuedDiagnostic,
    output_dir: &Path,
    max_files: usize,
    seq: u64,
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

    // 3. Convert BGR -> RGB first, then re-verify `output_dir` (and its existing ancestors) is not
    //    a symlink/reparse point right before creating the PNG via exclusive open (`create_new`).
    for px in bgr_copy.chunks_exact_mut(3) {
        px.swap(0, 2);
    }

    ensure_output_dir_safe_for_write(output_dir, "diagnostics_dir")?;

    let (file, png_path) = create_diagnostic_file_exclusive(output_dir, &req.safe_name, seq)?;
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
    writer
        .finish()
        .map_err(|e| RuntimeError::DiagnosticIo(format!("png finish: {e}")))?;

    if let Some(meta_json) = req.metadata_json {
        if let Err(err) = ensure_output_dir_safe_for_write(output_dir, "diagnostics_dir") {
            tracing::warn!("skipping diagnostic JSON sidecar after directory recheck failed: {err}");
        } else {
            let sidecar_path = png_path.with_extension("json");
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&sidecar_path)
            {
                Ok(mut sf) => {
                    if let Err(err) = sf.write_all(meta_json.as_bytes()) {
                        tracing::warn!(
                            path = %sidecar_path.display(),
                            error = %err,
                            "diagnostic JSON sidecar write failed"
                        );
                    }
                }
                Err(err) => {
                    tracing::warn!(
                        path = %sidecar_path.display(),
                        error = %err,
                        "diagnostic JSON sidecar exclusive create failed"
                    );
                }
            }
        }
    }

    // 4. Re-verify `output_dir` safety again right before rolling cleanup so a directory swapped
    //    to a symlink after PNG creation cannot cause `prune_owned_diagnostic_pngs` to delete
    //    files in an external target directory.
    if let Err(err) = ensure_output_dir_safe_for_write(output_dir, "diagnostics_dir") {
        tracing::warn!(
            "skipping diagnostic prune after directory safety recheck failed: {err}"
        );
    } else {
        prune_owned_diagnostic_pngs(output_dir, max_files);
    }

    Ok(masked_rect)
}

/// Remove the oldest writer-owned regular `petit_diag_*.png` files in `dir` until at most
/// `max_files` remain. Re-verifies `dir` is not a symlink/reparse point before reading entries
/// and re-checks each candidate via `symlink_metadata` immediately before `remove_file`;
/// unrelated `.png` files and symlinks in `dir` are never counted or removed.
pub fn prune_owned_diagnostic_pngs(dir: &Path, max_files: usize) {
    if let Err(err) = ensure_output_dir_safe_for_write(dir, "diagnostics_dir") {
        tracing::warn!("refusing to prune diagnostic directory '{}': {err}", dir.display());
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut pngs: Vec<(SystemTime, String, PathBuf)> = entries
        .flatten()
        .filter_map(|entry| {
            let path = entry.path();
            let meta = fs::symlink_metadata(&path).ok()?;
            if is_symlink_or_reparse(&meta) || !meta.file_type().is_file() {
                return None;
            }
            let name = entry.file_name().to_string_lossy().into_owned();
            if !name.starts_with(DIAGNOSTIC_FILE_PREFIX)
                || !name.to_ascii_lowercase().ends_with(".png")
            {
                return None;
            }
            let modified = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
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
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if is_symlink_or_reparse(&meta) || !meta.file_type().is_file() {
            continue;
        }
        let sidecar = path.with_extension("json");
        let _ = fs::remove_file(&path);
        if let Ok(smeta) = fs::symlink_metadata(&sidecar) {
            if !is_symlink_or_reparse(&smeta) && smeta.file_type().is_file() {
                let _ = fs::remove_file(sidecar);
            }
        }
    }
}

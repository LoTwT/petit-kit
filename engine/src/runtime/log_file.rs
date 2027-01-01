//! Bounded asynchronous rolling file log writer (`petit-log-writer`).
//!
//! Safety & performance invariants:
//! - Bounded `sync_channel` (`DEFAULT_LOG_QUEUE_CAPACITY = 1024`): full queue drops lines and
//!   increments `dropped_count` without ever blocking `tracing`, control loops, or emergency stop.
//! - Lazy directory and file creation: touches disk only when the first log entry is written,
//!   keeping read-only tests and zero-log sessions free of filesystem residue.
//! - Symlink / Windows Reparse Point protection on every open and prune (`logs_dir` verified
//!   component-by-component; new files use `create_new(true)`; existing append targets check
//!   `symlink_metadata` + Unix `O_NOFOLLOW`; size rotation closes and opens a new `_NN.log`
//!   segment instead of `fs::rename`ing an active open file).
//! - Owned-prefix rolling retention: only regular files matching `petit_kit_*.log` are pruned.
//! - Non-blocking `request_flush()` for tight quit deadlines (`stopSync <= 100 ms`).

use crate::runtime::diagnostics::{ensure_output_dir_safe_for_write, is_symlink_or_reparse};
use crate::runtime::localtime::LocalDateTime;
use crate::runtime::{LogEntry, RuntimeError};
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError, SyncSender, TrySendError};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime};

/// Owned filename prefix for rolling runtime logs; pruning ONLY removes files with this prefix.
pub const LOG_FILE_PREFIX: &str = "petit_kit_";
/// Default bounded async channel capacity for file log records.
pub const DEFAULT_LOG_QUEUE_CAPACITY: usize = 1024;
/// Default per-file size cap before rolling to the next `_NN.log` segment (`10 MiB`).
pub const DEFAULT_LOG_MAX_FILE_BYTES: u64 = 10 * 1024 * 1024;
/// Periodic buffered flush cadence for normal `INFO`/`DEBUG` traffic.
pub const DEFAULT_LOG_FLUSH_INTERVAL: Duration = Duration::from_secs(1);

const MAX_DAILY_SEGMENTS: u32 = 999;

enum FileLogCommand {
    Write(LogEntry),
    Flush,
    FlushSync(mpsc::SyncSender<()>),
    Shutdown,
}

/// Configuration for [`FileLogWriter`].
#[derive(Debug, Clone)]
pub struct FileLogConfig {
    pub output_dir: PathBuf,
    pub max_files: usize,
    pub queue_capacity: usize,
    pub max_file_bytes: u64,
    pub flush_interval: Duration,
    /// When `true` (tests), format timestamps in UTC so date keys are TZ-independent.
    pub use_utc: bool,
}

impl FileLogConfig {
    pub fn new(output_dir: PathBuf, max_files: usize) -> Self {
        Self {
            output_dir,
            max_files: max_files.max(1),
            queue_capacity: DEFAULT_LOG_QUEUE_CAPACITY,
            max_file_bytes: DEFAULT_LOG_MAX_FILE_BYTES,
            flush_interval: DEFAULT_LOG_FLUSH_INTERVAL,
            use_utc: false,
        }
    }
}

/// Bounded asynchronous rolling file log writer backed by a single `petit-log-writer` thread.
pub struct FileLogWriter {
    tx: Mutex<Option<SyncSender<FileLogCommand>>>,
    worker: Mutex<Option<JoinHandle<()>>>,
    output_dir: PathBuf,
    max_files: usize,
    written_count: Arc<AtomicU64>,
    dropped_count: Arc<AtomicU64>,
    error_count: Arc<AtomicU64>,
}

impl FileLogWriter {
    pub fn new(output_dir: PathBuf, max_files: usize) -> Arc<Self> {
        Self::with_config(FileLogConfig::new(output_dir, max_files))
    }

    pub fn with_config(cfg: FileLogConfig) -> Arc<Self> {
        let cap = cfg.queue_capacity.max(1);
        let (tx, rx) = mpsc::sync_channel::<FileLogCommand>(cap);
        let written_count = Arc::new(AtomicU64::new(0));
        let dropped_count = Arc::new(AtomicU64::new(0));
        let error_count = Arc::new(AtomicU64::new(0));

        let output_dir = cfg.output_dir.clone();
        let max_files = cfg.max_files.max(1);
        let written_w = Arc::clone(&written_count);
        let error_w = Arc::clone(&error_count);

        let handle = thread::Builder::new()
            .name("petit-log-writer".into())
            .spawn(move || {
                run_log_writer_loop(rx, cfg, &written_w, &error_w);
            })
            .ok();

        Arc::new(Self {
            tx: Mutex::new(if handle.is_some() { Some(tx) } else { None }),
            worker: Mutex::new(handle),
            output_dir,
            max_files,
            written_count,
            dropped_count,
            error_count,
        })
    }

    pub fn output_dir(&self) -> &Path {
        &self.output_dir
    }

    pub fn max_files(&self) -> usize {
        self.max_files
    }

    pub fn written_count(&self) -> u64 {
        self.written_count.load(Ordering::Relaxed)
    }

    pub fn dropped_count(&self) -> u64 {
        self.dropped_count.load(Ordering::Relaxed)
    }

    pub fn error_count(&self) -> u64 {
        self.error_count.load(Ordering::Relaxed)
    }

    /// Non-blocking enqueue of a log record. Drops immediately when the queue is full or closed.
    pub fn enqueue(&self, entry: LogEntry) -> bool {
        let tx = {
            let guard = self
                .tx
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.clone()
        };
        let Some(tx) = tx else {
            self.dropped_count.fetch_add(1, Ordering::Relaxed);
            return false;
        };
        match tx.try_send(FileLogCommand::Write(entry)) {
            Ok(()) => true,
            Err(TrySendError::Full(_)) | Err(TrySendError::Disconnected(_)) => {
                self.dropped_count.fetch_add(1, Ordering::Relaxed);
                false
            }
        }
    }

    /// Signal the background worker to flush buffered bytes without blocking the caller.
    /// Safe to invoke inside tight quit budgets such as `stopSync <= 100 ms`.
    pub fn request_flush(&self) {
        let tx = {
            let guard = self
                .tx
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.clone()
        };
        if let Some(tx) = tx {
            let _ = tx.try_send(FileLogCommand::Flush);
        }
    }

    fn send_shutdown_signal(&self) {
        let tx = self
            .tx
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take();
        if let Some(tx) = tx {
            let _ = tx.try_send(FileLogCommand::Shutdown);
        }
    }

    /// Signal graceful shutdown and detach the worker `JoinHandle` without blocking the calling
    /// thread. The background worker drains pending entries, flushes, and exits asynchronously, so
    /// dropping this `FileLogWriter` after hot-swapping out of `LogRing` will never block the
    /// caller (e.g. NSH core/UI thread during `saveConfig` / `resetConfig`).
    pub fn request_shutdown_nonblocking(&self) {
        self.send_shutdown_signal();
        let _detached = self
            .worker
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take();
    }

    /// Wait up to `timeout` for all currently queued log entries to be flushed to disk.
    pub fn flush_wait(&self, timeout: Duration) -> bool {
        let tx = {
            let guard = self
                .tx
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.clone()
        };
        let Some(tx) = tx else {
            return false;
        };
        let (done_tx, done_rx) = mpsc::sync_channel::<()>(1);
        if tx.send(FileLogCommand::FlushSync(done_tx)).is_err() {
            return false;
        }
        done_rx.recv_timeout(timeout).is_ok()
    }

    /// Flush pending records and join the worker thread (for deterministic teardown / tests).
    pub fn flush_and_shutdown(&self) {
        self.send_shutdown_signal();
        let handle = self
            .worker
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

impl Drop for FileLogWriter {
    fn drop(&mut self) {
        self.flush_and_shutdown();
    }
}

struct ActiveSegment {
    date_key: String,
    segment_idx: u32,
    bytes_written: u64,
    writer: BufWriter<File>,
    dirty: bool,
    last_flush: Instant,
}

fn run_log_writer_loop(
    rx: mpsc::Receiver<FileLogCommand>,
    cfg: FileLogConfig,
    written_count: &AtomicU64,
    error_count: &AtomicU64,
) {
    let mut active: Option<ActiveSegment> = None;

    loop {
        let cmd = if active.as_ref().is_some_and(|s| s.dirty) {
            match rx.recv_timeout(cfg.flush_interval) {
                Ok(cmd) => cmd,
                Err(RecvTimeoutError::Timeout) => {
                    if let Some(seg) = active.as_mut() {
                        flush_segment(seg, error_count);
                    }
                    continue;
                }
                Err(RecvTimeoutError::Disconnected) => break,
            }
        } else {
            match rx.recv() {
                Ok(cmd) => cmd,
                Err(_) => break,
            }
        };

        match cmd {
            FileLogCommand::Write(entry) => {
                if let Err(_) = write_log_entry(&mut active, &cfg, &entry) {
                    error_count.fetch_add(1, Ordering::Relaxed);
                } else {
                    written_count.fetch_add(1, Ordering::Relaxed);
                }
            }
            FileLogCommand::Flush => {
                if let Some(seg) = active.as_mut() {
                    flush_segment(seg, error_count);
                }
            }
            FileLogCommand::FlushSync(done_tx) => {
                if let Some(seg) = active.as_mut() {
                    flush_segment(seg, error_count);
                }
                let _ = done_tx.try_send(());
            }
            FileLogCommand::Shutdown => break,
        }
    }

    if let Some(mut seg) = active.take() {
        flush_segment(&mut seg, error_count);
    }
}

fn flush_segment(seg: &mut ActiveSegment, error_count: &AtomicU64) {
    if !seg.dirty {
        return;
    }
    if seg.writer.flush().is_err() {
        error_count.fetch_add(1, Ordering::Relaxed);
    } else {
        seg.dirty = false;
        seg.last_flush = Instant::now();
    }
}

fn format_log_line(entry: &LogEntry, dt: LocalDateTime) -> String {
    let ts = dt.format_log_timestamp();
    let level = entry.level.to_ascii_uppercase();
    let clean_msg = entry.message.replace('\r', "");
    format!("[{ts}] [{level}] {clean_msg}\n")
}

fn segment_filename(date_key: &str, segment_idx: u32) -> String {
    if segment_idx == 0 {
        format!("{LOG_FILE_PREFIX}{date_key}.log")
    } else {
        format!("{LOG_FILE_PREFIX}{date_key}_{segment_idx:02}.log")
    }
}

fn write_log_entry(
    active: &mut Option<ActiveSegment>,
    cfg: &FileLogConfig,
    entry: &LogEntry,
) -> Result<(), RuntimeError> {
    let dt = if cfg.use_utc {
        LocalDateTime::from_unix_ms_utc(entry.timestamp_ms)
    } else {
        LocalDateTime::from_unix_ms_local(entry.timestamp_ms)
    };
    let date_key = dt.date_key();
    let line = format_log_line(entry, dt);
    let line_bytes = line.as_bytes();
    let line_len = line_bytes.len() as u64;

    let needs_rotate = match active.as_ref() {
        None => true,
        Some(seg) => {
            seg.date_key != date_key
                || (seg.bytes_written > 0
                    && seg.bytes_written.saturating_add(line_len) > cfg.max_file_bytes)
        }
    };

    if needs_rotate {
        let min_seg = match active.take() {
            Some(mut prev) => {
                let _ = prev.writer.flush();
                if prev.date_key == date_key {
                    prev.segment_idx.saturating_add(1)
                } else {
                    0
                }
            }
            None => 0,
        };

        let (seg_idx, file, existing_len, created_new) = open_safe_log_segment(
            &cfg.output_dir,
            &date_key,
            min_seg,
            cfg.max_file_bytes,
            line_len,
        )?;

        if created_new {
            let active_name = segment_filename(&date_key, seg_idx);
            let _ = prune_owned_log_files_preserving(
                &cfg.output_dir,
                cfg.max_files,
                Some(&active_name),
            );
        }

        *active = Some(ActiveSegment {
            date_key,
            segment_idx: seg_idx,
            bytes_written: existing_len,
            writer: BufWriter::new(file),
            dirty: false,
            last_flush: Instant::now(),
        });
    }

    let seg = active
        .as_mut()
        .ok_or_else(|| RuntimeError::Internal("active log segment missing".into()))?;
    seg.writer
        .write_all(line_bytes)
        .map_err(|e| RuntimeError::DiagnosticIo(format!("write log line: {e}")))?;
    seg.bytes_written = seg.bytes_written.saturating_add(line_len);
    seg.dirty = true;

    let is_urgent = entry.level.eq_ignore_ascii_case("WARN")
        || entry.level.eq_ignore_ascii_case("WARNING")
        || entry.level.eq_ignore_ascii_case("ERROR");
    if is_urgent || seg.last_flush.elapsed() >= cfg.flush_interval {
        seg.writer
            .flush()
            .map_err(|e| RuntimeError::DiagnosticIo(format!("flush log line: {e}")))?;
        seg.dirty = false;
        seg.last_flush = Instant::now();
    }

    Ok(())
}

/// Open a safe log segment for `date_key` starting from `min_seg`:
/// - Re-verifies `output_dir` (and ancestors) against symlinks / Reparse Points first.
/// - Creates absent segments strictly via `create_new(true)` (`O_CREAT | O_EXCL`).
/// - Refuses pre-existing symlinks / Reparse Points / non-regular files (advancing to next segment
///   or failing closed if exhausted).
/// - Opens existing non-full regular files in append mode with `O_NOFOLLOW` on Unix and
///   post-open symlink verification on Windows.
/// - Never calls `fs::rename` on an active log file (Windows sharing safety).
fn open_safe_log_segment(
    output_dir: &Path,
    date_key: &str,
    min_seg: u32,
    max_file_bytes: u64,
    incoming_len: u64,
) -> Result<(u32, File, u64, bool), RuntimeError> {
    ensure_output_dir_safe_for_write(output_dir, "logs_dir")?;

    for seg_idx in min_seg..=MAX_DAILY_SEGMENTS {
        let candidate = output_dir.join(segment_filename(date_key, seg_idx));
        match fs::symlink_metadata(&candidate) {
            Err(err) if err.kind() == ErrorKind::NotFound => {
                match OpenOptions::new()
                    .write(true)
                    .append(true)
                    .create_new(true)
                    .open(&candidate)
                {
                    Ok(file) => return Ok((seg_idx, file, 0, true)),
                    Err(err) if err.kind() == ErrorKind::AlreadyExists => continue,
                    Err(err) => {
                        return Err(RuntimeError::DiagnosticIo(format!(
                            "create log file {}: {err}",
                            candidate.display()
                        )));
                    }
                }
            }
            Ok(meta) => {
                if is_symlink_or_reparse(&meta) || !meta.is_file() {
                    if seg_idx == 0 {
                        return Err(RuntimeError::DiagnosticIo(format!(
                            "refusing to write log over symlink or non-file '{}'",
                            candidate.display()
                        )));
                    }
                    continue;
                }
                let current_len = meta.len();
                if current_len > 0 && current_len.saturating_add(incoming_len) > max_file_bytes {
                    continue;
                }
                match open_existing_append_nofollow(&candidate) {
                    Ok((file, actual_len)) => {
                        if actual_len > 0
                            && actual_len.saturating_add(incoming_len) > max_file_bytes
                        {
                            continue;
                        }
                        return Ok((seg_idx, file, actual_len, false));
                    }
                    Err(err) if is_symlink_open_rejection(&err) => {
                        return Err(RuntimeError::DiagnosticIo(format!(
                            "refusing to append to symlink log file '{}': {err}",
                            candidate.display()
                        )));
                    }
                    Err(err) if err.kind() == ErrorKind::NotFound => continue,
                    Err(err) => {
                        return Err(RuntimeError::DiagnosticIo(format!(
                            "open log file {}: {err}",
                            candidate.display()
                        )));
                    }
                }
            }
            Err(err) => {
                return Err(RuntimeError::DiagnosticIo(format!(
                    "inspect log file {}: {err}",
                    candidate.display()
                )));
            }
        }
    }

    Err(RuntimeError::DiagnosticIo(format!(
        "exhausted daily log segments for {date_key} in {}",
        output_dir.display()
    )))
}

/// Win32 `FILE_FLAG_OPEN_REPARSE_POINT`: instructs `CreateFileW` not to follow a terminal
/// symlink/junction/reparse point (ignored for normal files), so post-open `file.metadata()`
/// reliably observes `FILE_ATTRIBUTE_REPARSE_POINT` and rejects it without touching the target.
#[cfg(any(windows, test))]
const WINDOWS_FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;

fn open_existing_append_nofollow(path: &Path) -> io::Result<(File, u64)> {
    let mut opts = OpenOptions::new();
    opts.write(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(libc::O_NOFOLLOW);
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        opts.custom_flags(WINDOWS_FILE_FLAG_OPEN_REPARSE_POINT);
    }
    let file = opts.open(path)?;
    let meta = file.metadata()?;
    #[cfg(windows)]
    {
        if is_symlink_or_reparse(&meta) {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                "opened log path is a symlink or reparse point",
            ));
        }
    }
    if !meta.is_file() {
        return Err(io::Error::new(
            ErrorKind::InvalidInput,
            "opened log path is not a regular file",
        ));
    }
    Ok((file, meta.len()))
}

fn is_symlink_open_rejection(err: &io::Error) -> bool {
    #[cfg(unix)]
    if err.raw_os_error() == Some(libc::ELOOP) {
        return true;
    }
    err.kind() == ErrorKind::InvalidInput
}

/// Parse owned filename `petit_kit_<date>[_<seg>].log` into `(date_part, segment_idx)` so equal
/// filesystem `mtime` ties sort numerically (`_99.log < _100.log`) rather than lexicographically.
fn parse_owned_segment_key(name: &str) -> Option<(String, u32)> {
    let stem = name.strip_prefix(LOG_FILE_PREFIX)?.strip_suffix(".log")?;
    if let Some((date_part, seg_part)) = stem.split_once('_') {
        let seg_idx = seg_part.parse::<u32>().ok()?;
        Some((date_part.to_string(), seg_idx))
    } else {
        Some((stem.to_string(), 0))
    }
}

/// Prune only owned regular log files (`petit_kit_*.log`) inside `output_dir`, retaining the
/// newest `max_files`. Re-verifies `output_dir` against symlinks/Reparse Points first and skips
/// any symlink or unrelated file.
pub fn prune_owned_log_files(output_dir: &Path, max_files: usize) -> Result<usize, RuntimeError> {
    prune_owned_log_files_preserving(output_dir, max_files, None)
}

/// Internal rolling prune that counts `protected_name` (the newly opened active log segment)
/// toward `max_files` while guaranteeing it is never deleted, even under clock rollback or equal
/// `mtime` ties.
fn prune_owned_log_files_preserving(
    output_dir: &Path,
    max_files: usize,
    protected_name: Option<&str>,
) -> Result<usize, RuntimeError> {
    if max_files == 0 {
        return Ok(0);
    }
    ensure_output_dir_safe_for_write(output_dir, "logs_dir")?;

    let mut protected_present = false;
    let mut candidates: Vec<(SystemTime, Option<(String, u32)>, String, PathBuf)> = Vec::new();
    let entries = match fs::read_dir(output_dir) {
        Ok(rd) => rd,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(0),
        Err(err) => {
            return Err(RuntimeError::DiagnosticIo(format!(
                "read logs dir {}: {err}",
                output_dir.display()
            )));
        }
    };

    for entry in entries.flatten() {
        let name_os = entry.file_name();
        let Some(name) = name_os.to_str() else {
            continue;
        };
        if !name.starts_with(LOG_FILE_PREFIX) || !name.ends_with(".log") {
            continue;
        }
        let path = entry.path();
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if is_symlink_or_reparse(&meta) || !meta.is_file() {
            continue;
        }
        if protected_name.is_some_and(|p| p == name) {
            protected_present = true;
            continue;
        }
        let mtime = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
        candidates.push((
            mtime,
            parse_owned_segment_key(name),
            name.to_string(),
            path,
        ));
    }

    let total_owned = candidates.len() + usize::from(protected_present);
    if total_owned <= max_files {
        return Ok(0);
    }

    // Oldest first; tie-break by numeric `(date_key, segment_idx)` then filename so `_100.log`
    // is strictly newer than `_99.log` even on coarse-granularity filesystems.
    candidates.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    let to_remove = total_owned - max_files;
    let mut removed = 0usize;
    for (_, _, _, path) in candidates.into_iter().take(to_remove) {
        if let Ok(meta) = fs::symlink_metadata(&path) {
            if is_symlink_or_reparse(&meta) || !meta.is_file() {
                continue;
            }
            if fs::remove_file(&path).is_ok() {
                removed += 1;
            }
        }
    }
    Ok(removed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::UNIX_EPOCH;

    fn make_temp_dir(prefix: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "petit_log_{prefix}_{}_{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn entry(seq: u64, ts_ms: u64, level: &str, msg: &str) -> LogEntry {
        LogEntry {
            seq,
            timestamp_ms: ts_ms,
            level: level.to_string(),
            message: msg.to_string(),
        }
    }

    #[test]
    fn lazy_writer_creates_zero_files_until_first_entry() {
        let root = make_temp_dir("lazy");
        let logs_dir = root.join("logs");

        let writer = FileLogWriter::new(logs_dir.clone(), 14);
        writer.flush_and_shutdown();

        assert!(
            !logs_dir.exists(),
            "FileLogWriter must stay lazy and never create logs_dir when zero entries are written"
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn size_rotation_creates_numbered_segments_without_renaming_and_prunes_owned_only() {
        let root = make_temp_dir("rotate_prune");
        let logs_dir = root.join("logs");
        fs::create_dir_all(&logs_dir).unwrap();

        let foreign = logs_dir.join("notes.log");
        fs::write(&foreign, b"keep-me").unwrap();

        let mut cfg = FileLogConfig::new(logs_dir.clone(), 2);
        cfg.max_file_bytes = 90;
        cfg.use_utc = true;
        let writer = FileLogWriter::with_config(cfg);

        // 2027-01-01 00:00:00.000 UTC = 1798761600000 ms
        let ts = 1_798_761_600_000u64;
        for i in 1..=6u64 {
            assert!(writer.enqueue(entry(
                i,
                ts + i * 1000,
                "INFO",
                &format!("rotation payload line #{i} with enough bytes to roll"),
            )));
        }
        writer.flush_and_shutdown();

        assert_eq!(writer.written_count(), 6);
        assert_eq!(writer.error_count(), 0);
        assert_eq!(
            fs::read(&foreign).unwrap(),
            b"keep-me",
            "unrelated files must never be pruned"
        );

        let owned: Vec<String> = fs::read_dir(&logs_dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter_map(|e| e.file_name().into_string().ok())
            .filter(|n| n.starts_with(LOG_FILE_PREFIX) && n.ends_with(".log"))
            .collect();
        assert_eq!(
            owned.len(),
            2,
            "must prune owned log segments down to max_files=2, got {owned:?}"
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn full_queue_drops_without_blocking_caller() {
        let root = make_temp_dir("full_queue");
        let logs_dir = root.join("logs");

        let mut cfg = FileLogConfig::new(logs_dir.clone(), 4);
        cfg.queue_capacity = 1;
        cfg.use_utc = true;
        let writer = FileLogWriter::with_config(cfg);

        // Enqueue a burst far larger than queue_capacity=1; call must return immediately.
        let started = Instant::now();
        for i in 1..=256u64 {
            let _ = writer.enqueue(entry(i, 1_798_761_600_000 + i, "INFO", "burst"));
        }
        assert!(
            started.elapsed() < Duration::from_secs(1),
            "enqueue burst must never block caller"
        );
        writer.flush_and_shutdown();
        assert!(
            writer.written_count() + writer.dropped_count() == 256,
            "every record must be accounted as written or dropped"
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn refuses_terminal_symlink_and_symlink_logs_dir() {
        use std::os::unix::fs::symlink;

        let root = make_temp_dir("symlink_guard");
        let outside = root.join("outside.txt");
        fs::write(&outside, b"ORIGINAL_SECRET").unwrap();

        // 1. Terminal symlink inside real logs_dir
        let logs_dir = root.join("logs");
        fs::create_dir_all(&logs_dir).unwrap();
        let poisoned = logs_dir.join("petit_kit_2027-01-01.log");
        symlink(&outside, &poisoned).unwrap();

        let mut cfg = FileLogConfig::new(logs_dir.clone(), 4);
        cfg.use_utc = true;
        let writer = FileLogWriter::with_config(cfg);
        writer.enqueue(entry(1, 1_798_761_600_000, "WARN", "must not overwrite"));
        writer.flush_and_shutdown();

        assert_eq!(writer.error_count(), 1, "terminal symlink must be rejected");
        assert_eq!(
            fs::read(&outside).unwrap(),
            b"ORIGINAL_SECRET",
            "symlink target outside logs_dir must remain untouched"
        );

        // 2. Symlinked logs_dir itself
        let real_target = root.join("real_target");
        fs::create_dir_all(&real_target).unwrap();
        let sym_dir = root.join("sym_logs");
        symlink(&real_target, &sym_dir).unwrap();

        let mut cfg2 = FileLogConfig::new(sym_dir, 4);
        cfg2.use_utc = true;
        let writer2 = FileLogWriter::with_config(cfg2);
        writer2.enqueue(entry(2, 1_798_761_600_000, "ERROR", "blocked dir"));
        writer2.flush_and_shutdown();

        assert_eq!(writer2.error_count(), 1, "symlinked logs_dir must be rejected");
        assert_eq!(
            fs::read_dir(&real_target).unwrap().count(),
            0,
            "must never write inside symlinked target dir"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn windows_reparse_open_flag_matches_win32_constant() {
        assert_eq!(WINDOWS_FILE_FLAG_OPEN_REPARSE_POINT, 0x0020_0000);
    }

    #[test]
    fn request_shutdown_nonblocking_detaches_worker_before_drop() {
        let root = make_temp_dir("nonblocking_drop");
        let logs_dir = root.join("logs");

        let mut cfg = FileLogConfig::new(logs_dir.clone(), 4);
        cfg.use_utc = true;
        let writer = FileLogWriter::with_config(cfg);
        assert!(writer.enqueue(entry(1, 1_798_761_600_000, "INFO", "async drain line")));

        writer.request_shutdown_nonblocking();
        assert!(
            writer.worker.lock().unwrap().is_none(),
            "request_shutdown_nonblocking must detach JoinHandle so Drop never joins on UI thread"
        );
        assert!(writer.tx.lock().unwrap().is_none());

        let drop_start = Instant::now();
        drop(writer);
        assert!(
            drop_start.elapsed() < Duration::from_millis(50),
            "Drop after request_shutdown_nonblocking must be immediate"
        );

        // Give detached worker a brief moment to finish flushing before cleaning temp dir.
        let target = logs_dir.join("petit_kit_2027-01-01.log");
        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline {
            if fs::read_to_string(&target)
                .map(|s| s.contains("async drain line"))
                .unwrap_or(false)
            {
                break;
            }
            thread::sleep(Duration::from_millis(10));
        }
        assert!(
            fs::read_to_string(&target)
                .unwrap_or_default()
                .contains("async drain line"),
            "detached worker should still drain and flush queued entries asynchronously"
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn prune_protects_active_segment_under_clock_rollback_and_tie_breaks_numerically() {
        let root = make_temp_dir("prune_protect");
        let logs_dir = root.join("logs");
        fs::create_dir_all(&logs_dir).unwrap();

        // 1. Pre-existing owned log with a future mtime (clock rollback scenario) + max_files = 1.
        let future_file = logs_dir.join("petit_kit_2099-12-31.log");
        let f = File::create(&future_file).unwrap();
        let future_time = SystemTime::now() + Duration::from_secs(3600);
        f.set_modified(future_time).unwrap();
        drop(f);

        let mut cfg = FileLogConfig::new(logs_dir.clone(), 1);
        cfg.use_utc = true;
        let writer = FileLogWriter::with_config(cfg);
        assert!(writer.enqueue(entry(1, 1_798_761_600_000, "WARN", "active must survive")));
        writer.flush_and_shutdown();

        let active_path = logs_dir.join("petit_kit_2027-01-01.log");
        assert!(
            active_path.exists(),
            "newly opened active log segment must never be deleted by rolling prune"
        );
        assert!(
            !future_file.exists(),
            "older non-active owned file should be pruned to honor max_files=1"
        );
        assert!(
            fs::read_to_string(&active_path)
                .unwrap()
                .contains("active must survive")
        );

        // 2. Equal-mtime tie between `_99.log` and `_100.log` must keep `_100.log` (numeric order).
        let _ = fs::remove_file(&active_path);
        let seg99 = logs_dir.join("petit_kit_2027-01-01_99.log");
        let seg100 = logs_dir.join("petit_kit_2027-01-01_100.log");
        let same_time = SystemTime::now() - Duration::from_secs(10);
        for p in [&seg99, &seg100] {
            let f = File::create(p).unwrap();
            f.set_modified(same_time).unwrap();
        }
        let removed = prune_owned_log_files(&logs_dir, 1).unwrap();
        assert_eq!(removed, 1);
        assert!(
            seg100.exists() && !seg99.exists(),
            "_100.log must outrank _99.log on equal mtime tie"
        );

        let _ = fs::remove_dir_all(&root);
    }
}

//! Zero-OCR daily fishing ledger (`fishing_ledger.json`) with 06:00 game-day rollover,
//! incremental delta accounting, atomic persistence, and non-blocking in-memory queries.
//!
//! Design invariants (R3 / R4 / R5):
//! - **Zero active-session double-counting**: callers commit incremental `(delta_stats,
//!   delta_active_secs)` directly into the shared in-memory `FishingLedgerStore` as events happen,
//!   while disk checkpoints are throttled (on catch, every 30 s when dirty, or on session exit).
//! - **Zero NSH core-thread disk I/O**: `state` (pure memory, held for microseconds) and `io_lock`
//!   (held only during background/worker disk saves) are separate locks so `daily_report()` never
//!   touches disk or waits on a slow filesystem flush.
//! - **06:00 game-day ordering**: `hourly_slots` sorts hours by `(hour + 24 - reset_hour) % 24`,
//!   placing post-midnight hours `00:00..05:00` after `23:00` rather than before `06:00`.
//! - **Zero disk residue in replay/tests/read-only**: `MemoryOnly` and `ReadOnly` never write files
//!   or corrupt backups; `ReadWrite` creates `fishing_ledger.json` lazily on first committed write.

use crate::runtime::config::rename_with_transient_retry;
use crate::runtime::diagnostics::{ensure_output_dir_safe_for_write, is_symlink_or_reparse};
use crate::runtime::localtime::LocalDateTime;
use crate::runtime::telemetry::{compute_catch_rate_pct, compute_rate_per_hour};
use crate::runtime::RuntimeError;
use crate::tasks::fishing::guard::FishingSessionStats;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// Current JSON schema version for `fishing_ledger.json`.
pub const FISHING_LEDGER_VERSION: u32 = 1;

/// Default filename stored beside `petit-kit.json`.
pub const DEFAULT_LEDGER_FILENAME: &str = "fishing_ledger.json";

/// Game day resets at 06:00 local time (`06:00 -> next 05:59`).
pub const DEFAULT_GAME_DAY_RESET_HOUR: u8 = 6;

/// Number of recent game days retained inside `fishing_ledger.json`.
pub const DEFAULT_LEDGER_RETENTION_DAYS: usize = 30;

/// Default throttle interval (30 s) for non-catch disk checkpoints.
pub const DEFAULT_LEDGER_PERSIST_INTERVAL_MS: u64 = 30_000;

/// Minimum active seconds in the current hour required before emitting an estimated `catches/h`
/// (prevents unrealistic `360+ catches/h` spikes immediately after an hour rollover).
pub const MIN_CURRENT_HOUR_ESTIMATE_SECS: u64 = 60;

/// Bounded retention for corrupt-ledger `.corrupt.*.bak` backup files.
const MAX_CORRUPT_BACKUPS: usize = 3;

/// Maximum on-disk ledger file size accepted on load (prevents unbounded memory/backup copies
/// from corrupted or foreign files).
const MAX_LEDGER_FILE_BYTES: u64 = 8 * 1024 * 1024;

const MAX_TEMP_CREATE_ATTEMPTS: usize = 64;
static TEMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Resolve the default `fishing_ledger.json` path beside `config_path` (`petit-kit.json`).
pub fn ledger_path_beside(config_path: &Path) -> PathBuf {
    match config_path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(DEFAULT_LEDGER_FILENAME),
        _ => PathBuf::from(DEFAULT_LEDGER_FILENAME),
    }
}

/// Persistence mode controlling disk I/O for [`FishingLedgerStore`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FishingLedgerMode {
    /// Load from `path` (if present) and atomically persist checkpoints/session exits to `path`.
    ReadWrite(PathBuf),
    /// Load from `path` if present, never write or back up files on disk.
    ReadOnly(PathBuf),
    /// Pure in-memory ledger with zero disk reads or writes (offline replays, unit tests, Mock).
    MemoryOnly,
}

/// Per-hour zero-OCR fishing stats bucket within a game day (`hour ∈ 0..24`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct HourlyBucket {
    pub casts: u32,
    pub catches: u32,
    pub new_catches: u32,
    pub gold_shadow_catches: u32,
    pub escaped: u32,
    pub cancelled: u32,
    pub timed_out: u32,
    pub red_line_releases: u32,
    pub dialogues_dismissed: u32,
    pub auto_eats: u32,
    pub active_secs: u64,
}

impl HourlyBucket {
    fn apply_delta(&mut self, delta: &FishingSessionStats, delta_active_secs: u64) {
        self.casts = self.casts.saturating_add(delta.casts);
        self.catches = self.catches.saturating_add(delta.catches);
        self.new_catches = self.new_catches.saturating_add(delta.new_catches);
        self.gold_shadow_catches = self
            .gold_shadow_catches
            .saturating_add(delta.gold_shadow_catches);
        self.escaped = self.escaped.saturating_add(delta.escaped);
        self.cancelled = self.cancelled.saturating_add(delta.cancelled);
        self.timed_out = self.timed_out.saturating_add(delta.timed_out);
        self.red_line_releases = self
            .red_line_releases
            .saturating_add(delta.red_line_releases);
        self.dialogues_dismissed = self
            .dialogues_dismissed
            .saturating_add(delta.dialogues_dismissed);
        self.auto_eats = self.auto_eats.saturating_add(delta.auto_eats);
        self.active_secs = self.active_secs.saturating_add(delta_active_secs);
    }

    fn is_active(&self) -> bool {
        *self != Self::default()
    }
}

/// Aggregated fishing record for a single 06:00 game day (`"YYYY-MM-DD"`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct DailyLedgerRecord {
    pub game_day: String,
    pub sessions: u32,
    pub pond_catches: u32,
    pub coastal_catches: u32,
    pub stats: FishingSessionStats,
    pub active_secs: u64,
    pub hourly: BTreeMap<u8, HourlyBucket>,
}

impl DailyLedgerRecord {
    fn new(game_day: String) -> Self {
        Self {
            game_day,
            ..Default::default()
        }
    }

    fn apply_delta(
        &mut self,
        hour: u8,
        mode: &str,
        delta: &FishingSessionStats,
        delta_active_secs: u64,
        new_session: bool,
    ) {
        if new_session {
            self.sessions = self.sessions.saturating_add(1);
        }
        if delta.catches > 0 {
            match mode {
                "pond" => {
                    self.pond_catches = self.pond_catches.saturating_add(delta.catches);
                }
                "coastal" => {
                    self.coastal_catches = self.coastal_catches.saturating_add(delta.catches);
                }
                _ => {}
            }
        }
        self.stats.add_assign_delta(delta);
        self.active_secs = self.active_secs.saturating_add(delta_active_secs);

        let bucket = self.hourly.entry(hour).or_default();
        bucket.apply_delta(delta, delta_active_secs);
    }
}

/// On-disk JSON envelope for `fishing_ledger.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct FishingLedgerFile {
    pub version: u32,
    pub reset_hour: u8,
    pub days: BTreeMap<String, DailyLedgerRecord>,
}

impl Default for FishingLedgerFile {
    fn default() -> Self {
        Self {
            version: FISHING_LEDGER_VERSION,
            reset_hour: DEFAULT_GAME_DAY_RESET_HOUR,
            days: BTreeMap::new(),
        }
    }
}

fn is_valid_date_key(key: &str) -> bool {
    let bytes = key.as_bytes();
    if bytes.len() != 10 || bytes[4] != b'-' || bytes[7] != b'-' {
        return false;
    }
    if !bytes[0..4].iter().all(u8::is_ascii_digit)
        || !bytes[5..7].iter().all(u8::is_ascii_digit)
        || !bytes[8..10].iter().all(u8::is_ascii_digit)
    {
        return false;
    }
    let Ok(month) = key[5..7].parse::<u8>() else {
        return false;
    };
    let Ok(day) = key[8..10].parse::<u8>() else {
        return false;
    };
    (1..=12).contains(&month) && (1..=31).contains(&day)
}

impl FishingLedgerFile {
    fn is_valid(&self) -> bool {
        self.version == FISHING_LEDGER_VERSION
            && self.reset_hour < 24
            && self.days.iter().all(|(day_key, d)| {
                is_valid_date_key(day_key) && d.hourly.keys().all(|&h| h < 24)
            })
    }

    fn prune_old_days(&mut self, max_days: usize) {
        while self.days.len() > max_days {
            if let Some(oldest_key) = self.days.keys().next().cloned() {
                self.days.remove(&oldest_key);
            } else {
                break;
            }
        }
    }
}

/// Single hourly row inside [`FishingDailyReport`], ordered chronologically within the 06:00 game day.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HourlySlotReport {
    /// Hour of day (`0..24`).
    pub hour: u8,
    /// Display label such as `"06:00"` or `"00:00"`.
    pub label: String,
    pub catches: u32,
    pub casts: u32,
    pub gold_shadow_catches: u32,
    pub auto_eats: u32,
    pub active_secs: u64,
    /// Estimated catches per hour (`None` when `active_secs == 0`, or `< 60 s` for the active hour).
    pub catches_per_hour: Option<f32>,
    /// `true` if this slot is the current wall-clock hour.
    pub is_current_hour: bool,
}

/// Read-only daily summary DTO served to NSH UI, CLI, and Win32 Overlay with zero disk I/O.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FishingDailyReport {
    pub game_day: String,
    pub reset_hour: u8,
    pub sessions: u32,
    pub pond_catches: u32,
    pub coastal_catches: u32,
    pub stats: FishingSessionStats,
    pub active_secs: u64,
    pub catches_per_hour: f32,
    pub catch_rate_pct: f32,
    pub current_hour: u8,
    pub current_hour_catches: u32,
    pub current_hour_active_secs: u64,
    pub current_hour_estimated_per_hour: Option<f32>,
    pub previous_hour: u8,
    pub previous_hour_catches: u32,
    pub previous_hour_active_secs: u64,
    pub previous_hour_per_hour: Option<f32>,
    /// Active hours within `game_day`, strictly sorted in game-day order
    /// `(hour + 24 - reset_hour) % 24` (`06:00` first, `05:00` last).
    pub hourly_slots: Vec<HourlySlotReport>,
}

/// Map clock hour `0..24` to game-day chronological slot index `0..24` (`reset_hour` -> `0`).
pub const fn game_day_hour_slot_index(hour: u8, reset_hour: u8) -> u8 {
    ((hour as u16 + 24 - (reset_hour as u16 % 24)) % 24) as u8
}

struct LedgerState {
    file: FishingLedgerFile,
    /// Monotonic counter incremented on every in-memory mutation; dirty iff `revision > persisted_revision`.
    revision: u64,
    /// Highest `revision` confirmed persisted to disk via `save_ledger_json_atomic`.
    persisted_revision: u64,
    /// Timestamp of the last confirmed disk save (never advanced optimistically before write succeeds).
    last_persisted_wall_ms: Option<u64>,
    /// Timestamp when the current unpersisted dirty window began (used before the first confirmed save).
    first_dirty_wall_ms: Option<u64>,
    persist_interval_ms: u64,
    use_utc: bool,
}

/// Thread-safe shared fishing daily ledger store.
///
/// Uses a strict acyclic two-lock architecture (`io_lock -> state`):
/// - `daily_report()` acquires ONLY `state` for microseconds (zero disk I/O, never blocks NSH UI).
/// - `record_delta()` updates `state` in microseconds (zero JSON serialization under `state`), then
///   acquires `io_lock` and snapshots `(file, revision)` under `io_lock -> state` so concurrent
///   writers can NEVER overwrite a newer revision with an older snapshot (zero ABA lost updates),
///   and failed saves preserve dirty state and retry eligibility without 30 s suppression.
pub struct FishingLedgerStore {
    mode: FishingLedgerMode,
    state: Mutex<LedgerState>,
    io_lock: Mutex<()>,
}

impl FishingLedgerStore {
    /// Open a read-write ledger backed by `path` (lazy creation: does NOT write to disk if `path`
    /// is absent; on corrupt JSON, safely backs up via `create_new(true)` with bounded retention
    /// and starts clean).
    pub fn open_read_write(path: PathBuf) -> Arc<Self> {
        Self::new_with_options(
            FishingLedgerMode::ReadWrite(path),
            DEFAULT_LEDGER_PERSIST_INTERVAL_MS,
            false,
        )
    }

    /// Open a read-only ledger backed by `path` (never writes or creates backup files).
    pub fn open_read_only(path: PathBuf) -> Arc<Self> {
        Self::new_with_options(
            FishingLedgerMode::ReadOnly(path),
            DEFAULT_LEDGER_PERSIST_INTERVAL_MS,
            false,
        )
    }

    /// Pure in-memory ledger with zero filesystem I/O (offline replays, Mock, unit tests).
    pub fn memory_only() -> Arc<Self> {
        Self::new_with_options(
            FishingLedgerMode::MemoryOnly,
            DEFAULT_LEDGER_PERSIST_INTERVAL_MS,
            false,
        )
    }

    /// Construct a store with custom persistence interval and optional UTC clock mode (for
    /// timezone-independent deterministic unit tests).
    pub fn new_with_options(
        mode: FishingLedgerMode,
        persist_interval_ms: u64,
        use_utc: bool,
    ) -> Arc<Self> {
        let loaded = load_initial_ledger(&mode);
        Arc::new(Self {
            mode,
            state: Mutex::new(LedgerState {
                file: loaded,
                revision: 0,
                persisted_revision: 0,
                last_persisted_wall_ms: None,
                first_dirty_wall_ms: None,
                persist_interval_ms,
                use_utc,
            }),
            io_lock: Mutex::new(()),
        })
    }

    pub fn mode(&self) -> &FishingLedgerMode {
        &self.mode
    }

    /// Record an incremental session delta at wall-clock timestamp `wall_ms`.
    ///
    /// Immediately updates the in-memory ledger (so `"today"` queries stay real-time with zero
    /// double-counting), and atomically writes `fishing_ledger.json` when in `ReadWrite` mode and
    /// (`force_persist` || `delta.catches > 0` || `persist_interval_ms` has elapsed since last save).
    /// Returns `Ok(true)` if a disk write occurred, `Ok(false)` if updated in memory only.
    pub fn record_delta(
        &self,
        wall_ms: u64,
        mode: &str,
        delta: &FishingSessionStats,
        delta_active_secs: u64,
        new_session: bool,
        force_persist: bool,
    ) -> Result<bool, RuntimeError> {
        let has_change = !delta.is_zero() || delta_active_secs > 0 || new_session;
        let target_rev_to_persist: Option<u64> = {
            let mut st = self
                .state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if has_change {
                let dt = if st.use_utc {
                    LocalDateTime::from_unix_ms_utc(wall_ms)
                } else {
                    LocalDateTime::from_unix_ms_local(wall_ms)
                };
                let reset_hour = st.file.reset_hour;
                let game_day = dt.game_day_key(reset_hour);
                let rec = st
                    .file
                    .days
                    .entry(game_day.clone())
                    .or_insert_with(|| DailyLedgerRecord::new(game_day));
                rec.apply_delta(dt.hour, mode, delta, delta_active_secs, new_session);
                st.file.prune_old_days(DEFAULT_LEDGER_RETENTION_DAYS);
                st.revision = st.revision.saturating_add(1);
                st.first_dirty_wall_ms.get_or_insert(wall_ms);
            }

            let is_dirty = st.revision > st.persisted_revision;
            let anchor_ms = st.last_persisted_wall_ms.or(st.first_dirty_wall_ms);
            let interval_due =
                anchor_ms.is_some_and(|prev| wall_ms.saturating_sub(prev) >= st.persist_interval_ms);
            let should_persist = matches!(self.mode, FishingLedgerMode::ReadWrite(_))
                && is_dirty
                && (force_persist || delta.catches > 0 || interval_due);

            if should_persist {
                Some(st.revision)
            } else {
                None
            }
        };

        let Some(target_rev) = target_rev_to_persist else {
            return Ok(false);
        };

        let FishingLedgerMode::ReadWrite(ref target) = self.mode else {
            return Ok(false);
        };

        // Acquire `io_lock` BEFORE snapshotting `state` (strict DAG `io_lock -> state`) so disk
        // writes are strictly serialized in monotonic revision order and never overwrite a newer
        // revision with an older snapshot.
        let _io = self
            .io_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        let (snapshot, snap_rev) = {
            let st = self
                .state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if st.persisted_revision >= target_rev {
                return Ok(false);
            }
            (st.file.clone(), st.revision)
        };

        let json = serde_json::to_string_pretty(&snapshot)
            .map_err(|e| RuntimeError::ConfigIo(format!("serialize fishing ledger: {e}")))?;
        save_ledger_json_atomic(target, &json)?;

        {
            let mut st = self
                .state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if snap_rev > st.persisted_revision {
                st.persisted_revision = snap_rev;
            }
            st.last_persisted_wall_ms = Some(wall_ms);
            if st.persisted_revision >= st.revision {
                st.first_dirty_wall_ms = None;
            }
        }
        Ok(true)
    }

    /// Build a zero-disk-I/O daily fishing report for the 06:00 game day containing `wall_ms`.
    pub fn daily_report(&self, wall_ms: u64) -> FishingDailyReport {
        let st = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let dt = if st.use_utc {
            LocalDateTime::from_unix_ms_utc(wall_ms)
        } else {
            LocalDateTime::from_unix_ms_local(wall_ms)
        };
        let reset_hour = st.file.reset_hour;
        let game_day = dt.game_day_key(reset_hour);
        let current_hour = dt.hour;
        let previous_hour = (current_hour + 23) % 24;

        let rec = st.file.days.get(&game_day);
        let (sessions, pond_catches, coastal_catches, stats, active_secs) = match rec {
            Some(r) => (
                r.sessions,
                r.pond_catches,
                r.coastal_catches,
                r.stats.clone(),
                r.active_secs,
            ),
            None => (0, 0, 0, FishingSessionStats::default(), 0),
        };

        let cur_bucket = rec.and_then(|r| r.hourly.get(&current_hour));
        let current_hour_catches = cur_bucket.map_or(0, |b| b.catches);
        let current_hour_active_secs = cur_bucket.map_or(0, |b| b.active_secs);
        let current_hour_estimated_per_hour =
            if current_hour_active_secs >= MIN_CURRENT_HOUR_ESTIMATE_SECS {
                Some(compute_rate_per_hour(
                    current_hour_catches,
                    current_hour_active_secs,
                ))
            } else {
                None
            };

        // At `current_hour == reset_hour` (e.g. 06:00), the previous clock hour (05:00) belonged
        // to the previous game day and is not part of today's ledger record.
        let prev_bucket = if current_hour == reset_hour {
            None
        } else {
            rec.and_then(|r| r.hourly.get(&previous_hour))
        };
        let previous_hour_catches = prev_bucket.map_or(0, |b| b.catches);
        let previous_hour_active_secs = prev_bucket.map_or(0, |b| b.active_secs);
        let previous_hour_per_hour = if previous_hour_active_secs > 0 {
            Some(compute_rate_per_hour(
                previous_hour_catches,
                previous_hour_active_secs,
            ))
        } else {
            None
        };

        let mut hourly_slots: Vec<(u8, HourlySlotReport)> = rec
            .map(|r| {
                r.hourly
                    .iter()
                    .filter(|(_, b)| b.is_active())
                    .map(|(&hour, b)| {
                        let is_cur = hour == current_hour;
                        let rate = if is_cur {
                            if b.active_secs >= MIN_CURRENT_HOUR_ESTIMATE_SECS {
                                Some(compute_rate_per_hour(b.catches, b.active_secs))
                            } else {
                                None
                            }
                        } else if b.active_secs > 0 {
                            Some(compute_rate_per_hour(b.catches, b.active_secs))
                        } else {
                            None
                        };
                        let slot = HourlySlotReport {
                            hour,
                            label: format!("{hour:02}:00"),
                            catches: b.catches,
                            casts: b.casts,
                            gold_shadow_catches: b.gold_shadow_catches,
                            auto_eats: b.auto_eats,
                            active_secs: b.active_secs,
                            catches_per_hour: rate,
                            is_current_hour: is_cur,
                        };
                        (game_day_hour_slot_index(hour, reset_hour), slot)
                    })
                    .collect()
            })
            .unwrap_or_default();

        hourly_slots.sort_by_key(|(slot_idx, _)| *slot_idx);
        let hourly_slots = hourly_slots.into_iter().map(|(_, s)| s).collect();

        let catches_per_hour = compute_rate_per_hour(stats.catches, active_secs);
        let catch_rate_pct = compute_catch_rate_pct(stats.catches, stats.casts);

        FishingDailyReport {
            game_day,
            reset_hour,
            sessions,
            pond_catches,
            coastal_catches,
            stats,
            active_secs,
            catches_per_hour,
            catch_rate_pct,
            current_hour,
            current_hour_catches,
            current_hour_active_secs,
            current_hour_estimated_per_hour,
            previous_hour,
            previous_hour_catches,
            previous_hour_active_secs,
            previous_hour_per_hour,
            hourly_slots,
        }
    }
}

fn load_initial_ledger(mode: &FishingLedgerMode) -> FishingLedgerFile {
    let (path, allow_backup) = match mode {
        FishingLedgerMode::MemoryOnly => return FishingLedgerFile::default(),
        FishingLedgerMode::ReadOnly(p) => (p.as_path(), false),
        FishingLedgerMode::ReadWrite(p) => (p.as_path(), true),
    };

    match fs::symlink_metadata(path) {
        Err(err) if err.kind() == ErrorKind::NotFound => return FishingLedgerFile::default(),
        Err(err) => {
            tracing::warn!(
                path = %path.display(),
                error = %err,
                "failed to inspect fishing ledger; starting empty in memory"
            );
            return FishingLedgerFile::default();
        }
        Ok(meta) => {
            if is_symlink_or_reparse(&meta) || !meta.is_file() {
                tracing::warn!(
                    path = %path.display(),
                    "refusing to load fishing ledger from symlink or non-regular file"
                );
                return FishingLedgerFile::default();
            }
            if meta.len() > MAX_LEDGER_FILE_BYTES {
                tracing::warn!(
                    path = %path.display(),
                    bytes = meta.len(),
                    limit = MAX_LEDGER_FILE_BYTES,
                    "refusing to load oversized fishing ledger; starting empty in memory"
                );
                return FishingLedgerFile::default();
            }
        }
    }

    let raw = match fs::read_to_string(path) {
        Ok(s) => s,
        Err(err) => {
            tracing::warn!(
                path = %path.display(),
                error = %err,
                "failed to read fishing ledger; starting empty"
            );
            return FishingLedgerFile::default();
        }
    };

    match serde_json::from_str::<FishingLedgerFile>(&raw) {
        Ok(mut parsed) if parsed.is_valid() => {
            parsed.prune_old_days(DEFAULT_LEDGER_RETENTION_DAYS);
            parsed
        }
        Ok(invalid) => {
            tracing::warn!(
                path = %path.display(),
                version = invalid.version,
                reset_hour = invalid.reset_hour,
                "fishing ledger schema invalid; resetting to empty"
            );
            if allow_backup {
                backup_corrupt_ledger_bounded(path, raw.as_bytes());
            }
            FishingLedgerFile::default()
        }
        Err(err) => {
            tracing::warn!(
                path = %path.display(),
                error = %err,
                "fishing ledger JSON corrupt; resetting to empty"
            );
            if allow_backup {
                backup_corrupt_ledger_bounded(path, raw.as_bytes());
            }
            FishingLedgerFile::default()
        }
    }
}

fn backup_corrupt_ledger_bounded(target: &Path, corrupt_bytes: &[u8]) {
    let parent = match target.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    if ensure_output_dir_safe_for_write(parent, "fishing_ledger_dir").is_err() {
        return;
    }
    let stem = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(DEFAULT_LEDGER_FILENAME);
    let prefix = format!("{stem}.corrupt.");
    let pid = std::process::id();

    for attempt in 0..MAX_TEMP_CREATE_ATTEMPTS {
        let seq = TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let bak = parent.join(format!("{prefix}{pid}.{seq}.{attempt}.bak"));
        match OpenOptions::new().write(true).create_new(true).open(&bak) {
            Ok(mut f) => {
                let _ = f.write_all(corrupt_bytes);
                let _ = f.sync_all();
                break;
            }
            Err(err) if err.kind() == ErrorKind::AlreadyExists => continue,
            Err(_) => return,
        }
    }

    // Prune older corrupt backups to keep at most `MAX_CORRUPT_BACKUPS` files.
    let Ok(rd) = fs::read_dir(parent) else {
        return;
    };
    let mut backups: Vec<(std::time::SystemTime, String, PathBuf)> = Vec::new();
    for entry in rd.flatten() {
        let name_os = entry.file_name();
        let Some(name) = name_os.to_str() else {
            continue;
        };
        if !name.starts_with(&prefix) || !name.ends_with(".bak") {
            continue;
        }
        let p = entry.path();
        if let Ok(meta) = fs::symlink_metadata(&p) {
            if !is_symlink_or_reparse(&meta) && meta.is_file() {
                let mtime = meta.modified().unwrap_or(std::time::SystemTime::UNIX_EPOCH);
                backups.push((mtime, name.to_string(), p));
            }
        }
    }
    if backups.len() > MAX_CORRUPT_BACKUPS {
        backups.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let remove_count = backups.len() - MAX_CORRUPT_BACKUPS;
        for (_, _, p) in backups.into_iter().take(remove_count) {
            if let Ok(meta) = fs::symlink_metadata(&p) {
                if !is_symlink_or_reparse(&meta) && meta.is_file() {
                    let _ = fs::remove_file(&p);
                }
            }
        }
    }
}

struct TempFileCleanup {
    path: PathBuf,
    armed: bool,
}

impl TempFileCleanup {
    fn arm(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for TempFileCleanup {
    fn drop(&mut self) {
        if self.armed {
            let _ = fs::remove_file(&self.path);
        }
    }
}

fn create_unique_sibling_temp(parent: &Path, target: &Path) -> Result<(PathBuf, File), RuntimeError> {
    let stem = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(DEFAULT_LEDGER_FILENAME);
    let pid = std::process::id();
    for _ in 0..MAX_TEMP_CREATE_ATTEMPTS {
        let seq = TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let candidate = parent.join(format!(".{stem}.{pid}.{seq}.tmp"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => return Ok((candidate, file)),
            Err(err) if err.kind() == ErrorKind::AlreadyExists => continue,
            Err(err) => {
                return Err(RuntimeError::ConfigIo(format!(
                    "create ledger temp {}: {err}",
                    candidate.display()
                )));
            }
        }
    }
    Err(RuntimeError::ConfigIo(format!(
        "failed to create unique sibling temp file beside {}",
        target.display()
    )))
}

fn save_ledger_json_atomic(target: &Path, json: &str) -> Result<(), RuntimeError> {
    let parent = match target.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    ensure_output_dir_safe_for_write(parent, "fishing_ledger_dir")?;

    // Reject writing over a terminal symlink / Reparse Point / directory.
    match fs::symlink_metadata(target) {
        Err(err) if err.kind() == ErrorKind::NotFound => {}
        Ok(meta) if !is_symlink_or_reparse(&meta) && meta.is_file() => {}
        Ok(_) => {
            return Err(RuntimeError::ConfigIo(format!(
                "refusing to overwrite symlink or non-file ledger '{}'",
                target.display()
            )));
        }
        Err(err) => {
            return Err(RuntimeError::ConfigIo(format!(
                "inspect ledger {}: {err}",
                target.display()
            )));
        }
    }

    let (tmp_path, mut file) = create_unique_sibling_temp(parent, target)?;
    let mut cleanup = TempFileCleanup::arm(tmp_path.clone());
    {
        file.write_all(json.as_bytes()).map_err(|e| {
            RuntimeError::ConfigIo(format!("write ledger temp {}: {e}", tmp_path.display()))
        })?;
        file.sync_all().map_err(|e| {
            RuntimeError::ConfigIo(format!("sync ledger temp {}: {e}", tmp_path.display()))
        })?;
        // Close handle before atomic rename (required on Windows).
    }

    rename_with_transient_retry(&tmp_path, target, 4, std::time::Duration::from_millis(15))
        .map_err(|e: io::Error| {
            RuntimeError::ConfigIo(format!(
                "atomic replace {} -> {}: {e}",
                tmp_path.display(),
                target.display()
            ))
        })?;
    cleanup.disarm();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn make_temp_dir(prefix: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "petit_ledger_{prefix}_{}_{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn utc_ms(year: i32, month: u8, day: u8, hour: u8, minute: u8, second: u8) -> u64 {
        // Compute days since 1970-01-01 using Hinnant algorithm.
        let y = i64::from(year) - i64::from(month <= 2);
        let era = if y >= 0 { y } else { y - 399 } / 400;
        let yoe = (y - era * 400) as u64;
        let m = u64::from(month);
        let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + u64::from(day) - 1;
        let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
        let days = era * 146_097 + (doe as i64) - 719_468;
        let secs = (days as u64) * 86_400
            + u64::from(hour) * 3_600
            + u64::from(minute) * 60
            + u64::from(second);
        secs * 1_000
    }

    #[test]
    fn memory_only_and_read_only_perform_zero_disk_writes() {
        let root = make_temp_dir("mem_ro");
        let ro_path = root.join(DEFAULT_LEDGER_FILENAME);
        fs::write(&ro_path, "{corrupt json").unwrap();

        let ro = FishingLedgerStore::new_with_options(
            FishingLedgerMode::ReadOnly(ro_path.clone()),
            0,
            true,
        );
        let wrote = ro
            .record_delta(
                utc_ms(2027, 1, 1, 10, 0, 0),
                "pond",
                &FishingSessionStats {
                    casts: 2,
                    catches: 1,
                    ..Default::default()
                },
                60,
                true,
                true,
            )
            .unwrap();
        assert!(!wrote);
        let entries: Vec<_> = fs::read_dir(&root).unwrap().filter_map(|e| e.ok()).collect();
        assert_eq!(entries.len(), 1, "ReadOnly must never create corrupt backups or temps");

        let mem = FishingLedgerStore::new_with_options(FishingLedgerMode::MemoryOnly, 0, true);
        let wrote_mem = mem
            .record_delta(
                utc_ms(2027, 1, 1, 10, 0, 0),
                "coastal",
                &FishingSessionStats {
                    casts: 3,
                    catches: 2,
                    gold_shadow_catches: 1,
                    ..Default::default()
                },
                120,
                true,
                true,
            )
            .unwrap();
        assert!(!wrote_mem);
        let report = mem.daily_report(utc_ms(2027, 1, 1, 10, 5, 0));
        assert_eq!(report.stats.catches, 2);
        assert_eq!(report.stats.gold_shadow_catches, 1);
        assert_eq!(report.coastal_catches, 2);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn midnight_slot_ordering_game_day_cutover_and_zero_double_counting() {
        let root = make_temp_dir("cutover");
        let path = root.join(DEFAULT_LEDGER_FILENAME);
        let store = FishingLedgerStore::new_with_options(
            FishingLedgerMode::ReadWrite(path.clone()),
            30_000,
            true,
        );

        // 2027-01-01 23:30 UTC -> game day 2027-01-01, hour 23
        let t_2330 = utc_ms(2027, 1, 1, 23, 30, 0);
        assert!(store
            .record_delta(
                t_2330,
                "pond",
                &FishingSessionStats {
                    casts: 4,
                    catches: 3,
                    gold_shadow_catches: 1,
                    ..Default::default()
                },
                300,
                true,
                false, // catch triggers immediate disk checkpoint
            )
            .unwrap());

        // 2027-01-02 01:15 UTC -> STILL game day 2027-01-01, hour 1 (must sort AFTER 23:00!)
        let t_0115 = utc_ms(2027, 1, 2, 1, 15, 0);
        assert!(store
            .record_delta(
                t_0115,
                "pond",
                &FishingSessionStats {
                    casts: 2,
                    catches: 2,
                    ..Default::default()
                },
                30, // < 60s -> current hour estimate must be None
                false,
                false,
            )
            .unwrap());

        // Non-catch incremental delta 5s later (throttled on disk, visible immediately in memory!)
        let t_0115_05 = utc_ms(2027, 1, 2, 1, 15, 5);
        assert!(!store
            .record_delta(
                t_0115_05,
                "pond",
                &FishingSessionStats {
                    casts: 1,
                    escaped: 1,
                    ..Default::default()
                },
                5,
                false,
                false,
            )
            .unwrap());

        let report_before_cutover = store.daily_report(t_0115_05);
        assert_eq!(report_before_cutover.game_day, "2027-01-01");
        assert_eq!(report_before_cutover.sessions, 1);
        assert_eq!(report_before_cutover.stats.catches, 5); // 3 + 2, zero double-count
        assert_eq!(report_before_cutover.stats.casts, 7);
        assert_eq!(report_before_cutover.stats.escaped, 1);
        assert_eq!(report_before_cutover.stats.gold_shadow_catches, 1);
        assert_eq!(report_before_cutover.active_secs, 335);
        assert_eq!(
            report_before_cutover.current_hour_estimated_per_hour, None,
            "current hour < 60s must suppress noisy catches/h estimate"
        );
        let hours: Vec<u8> = report_before_cutover
            .hourly_slots
            .iter()
            .map(|s| s.hour)
            .collect();
        assert_eq!(
            hours,
            vec![23, 1],
            "post-midnight hour 01:00 must sort AFTER 23:00 in 06:00 game day"
        );

        // Add 30 more active seconds in hour 01 -> 65s >= 60s -> estimate appears.
        let t_0115_35 = utc_ms(2027, 1, 2, 1, 15, 35);
        assert!(store
            .record_delta(t_0115_35, "pond", &FishingSessionStats::default(), 30, false, false)
            .unwrap());
        let report_est = store.daily_report(t_0115_35);
        assert!(report_est.current_hour_estimated_per_hour.is_some());

        // Cross 05:59 -> 06:00 rollover on 2027-01-02: new game day "2027-01-02"!
        let t_0559 = utc_ms(2027, 1, 2, 5, 59, 50);
        let t_0600 = utc_ms(2027, 1, 2, 6, 0, 10);
        store
            .record_delta(
                t_0559,
                "coastal",
                &FishingSessionStats {
                    casts: 1,
                    catches: 1,
                    ..Default::default()
                },
                10,
                false,
                false,
            )
            .unwrap();
        store
            .record_delta(
                t_0600,
                "coastal",
                &FishingSessionStats {
                    casts: 2,
                    catches: 1,
                    ..Default::default()
                },
                120,
                false,
                true,
            )
            .unwrap();

        let prev_day = store.daily_report(t_0559);
        assert_eq!(prev_day.game_day, "2027-01-01");
        assert_eq!(prev_day.stats.catches, 6);
        assert_eq!(
            prev_day.hourly_slots.iter().map(|s| s.hour).collect::<Vec<_>>(),
            vec![23, 1, 5]
        );

        let new_day = store.daily_report(t_0600);
        assert_eq!(new_day.game_day, "2027-01-02");
        assert_eq!(new_day.stats.catches, 1);
        assert_eq!(new_day.coastal_catches, 1);
        assert_eq!(new_day.previous_hour_catches, 0, "05:00 belongs to yesterday's game day");
        assert_eq!(new_day.previous_hour_per_hour, None);

        // Reload from disk and verify full persistence.
        let reloaded = FishingLedgerStore::new_with_options(
            FishingLedgerMode::ReadOnly(path),
            30_000,
            true,
        );
        assert_eq!(reloaded.daily_report(t_0559).stats.catches, 6);
        assert_eq!(reloaded.daily_report(t_0600).stats.catches, 1);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn corrupt_ledger_recovers_with_bounded_backups() {
        let root = make_temp_dir("corrupt");
        let path = root.join(DEFAULT_LEDGER_FILENAME);

        for _ in 0..5 {
            fs::write(&path, "{broken json").unwrap();
            let store = FishingLedgerStore::new_with_options(
                FishingLedgerMode::ReadWrite(path.clone()),
                0,
                true,
            );
            assert_eq!(
                store.daily_report(utc_ms(2027, 1, 1, 12, 0, 0)).stats.catches,
                0
            );
        }

        let backups: Vec<_> = fs::read_dir(&root)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().ends_with(".bak"))
            .collect();
        assert!(
            backups.len() <= MAX_CORRUPT_BACKUPS,
            "corrupt backups must stay bounded <= {MAX_CORRUPT_BACKUPS}, got {}",
            backups.len()
        );

        // Invalid date key (e.g. "foo" > "2027-...") must fail schema validation and reset cleanly.
        fs::write(
            &path,
            r#"{"version":1,"reset_hour":6,"days":{"foo":{"game_day":"foo","sessions":1}}}"#,
        )
        .unwrap();
        let store_invalid_key = FishingLedgerStore::new_with_options(
            FishingLedgerMode::ReadOnly(path.clone()),
            0,
            true,
        );
        assert!(store_invalid_key
            .state
            .lock()
            .unwrap()
            .file
            .days
            .is_empty());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn failed_disk_save_preserves_dirty_state_and_retries_without_30s_suppression() {
        let root = make_temp_dir("retry_after_err");
        let path = root.join(DEFAULT_LEDGER_FILENAME);
        // Block the target path with a directory so `save_ledger_json_atomic` fails cleanly.
        fs::create_dir_all(&path).unwrap();

        let store = FishingLedgerStore::new_with_options(
            FishingLedgerMode::ReadWrite(path.clone()),
            30_000,
            true,
        );

        let t0 = utc_ms(2027, 1, 1, 10, 0, 0);
        // Initial non-catch delta sets first_dirty_wall_ms = t0 without writing yet.
        assert!(!store
            .record_delta(t0, "pond", &FishingSessionStats::default(), 10, true, false)
            .unwrap());

        // At t0 + 35s, interval is due -> attempts save -> fails because `path` is a dir.
        let t1 = t0 + 35_000;
        assert!(store
            .record_delta(t1, "pond", &FishingSessionStats::default(), 35, false, false)
            .is_err());

        // Unblock path; 1 second later (NOT waiting another 30s!) non-catch delta MUST retry
        // and persist immediately because `last_persisted_wall_ms` was never advanced on failure!
        fs::remove_dir(&path).unwrap();
        let t2 = t1 + 1_000;
        assert!(
            store
                .record_delta(t2, "pond", &FishingSessionStats::default(), 1, false, false)
                .unwrap(),
            "failed save must not suppress retry for 30s"
        );
        assert!(path.is_file());
        let reloaded =
            FishingLedgerStore::new_with_options(FishingLedgerMode::ReadOnly(path), 30_000, true);
        assert_eq!(reloaded.daily_report(t2).active_secs, 46);

        let _ = fs::remove_dir_all(&root);
    }
}

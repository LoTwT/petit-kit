//! Per-axis fishing flick calibration, online adaptive tracking, and atomic persistence.
//!
//! Aligned with MaaPetit's `flick_calibration.py` + `adaptive_flick.py`:
//! - Tracks horizontal & vertical `px_per_mickey` gains (in canonical `1280×720` pixels per
//!   relative mouse mickey), EMA smoothed values, recent sample windows, and confidence states.
//! - Isolates per-cast working updates (`begin_attempt` / `commit` / `discard_attempt`) so
//!   cancelled or red-ring casts never pollute persisted sensitivity.
//! - Persists atomically via a same-directory temp file + close + atomic rename (Windows/Unix
//!   compatible), and strictly forbids any disk writes in `ReadOnly` / `MemoryOnly` modes.

use crate::game::{RefPoint, REF_HEIGHT, REF_WIDTH};
use crate::runtime::RuntimeError;
use serde::{Deserialize, Serialize};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// Current JSON schema version for persisted [`FlickCalibration`] (v2 adds 3×3 perspective
/// `grid_gain` and `landing_bias`; [`CalibrationStore::load`] transparently upgrades v1 files).
pub const FLICK_CALIBRATION_VERSION: u32 = 2;

/// Legacy schema version accepted transparently by [`CalibrationStore::load`].
pub const FLICK_CALIBRATION_LEGACY_VERSION: u32 = 1;

/// Physical bounds for local 3×3 perspective grid gain multipliers (`0.0` = uncalibrated).
pub const GRID_GAIN_MIN: f64 = 0.65;
pub const GRID_GAIN_MAX: f64 = 1.55;
/// Maximum persisted landing bias magnitude per axis (720p px).
pub const MAX_LANDING_BIAS_PX: f64 = 24.0;
/// Cold-start safety damping factor applied when either axis has no confirmed calibration yet.
const COLD_START_DAMPING: f64 = 0.78;
/// EMA alpha for local 3×3 perspective gain grid cells.
const GRID_GAIN_EMA_ALPHA: f64 = 0.20;
/// EMA alpha for persistent landing bias updates.
const LANDING_BIAS_EMA_ALPHA: f64 = 0.22;

/// Default filename stored beside `petit-kit.json`.
pub const DEFAULT_CALIBRATION_FILENAME: &str = "fishing_calibration.json";

/// Default sensitivity (`1 / 3.2 = 0.3125` 720p px per mickey, matching MaaPetit's `3.2` mickeys/px).
pub const DEFAULT_PX_PER_MICKEY: f64 = 1.0 / 3.2;

/// Minimum plausible sensitivity (`1 / 40.0 = 0.025` px/mickey, aligned with `ADAPTIVE_GAIN_MAX = 40.0`).
pub const MIN_PX_PER_MICKEY: f64 = 1.0 / 40.0;

/// Maximum plausible sensitivity (`2.0` px/mickey, aligned with `0.5` mickeys/px lower bound).
pub const MAX_PX_PER_MICKEY: f64 = 2.0;

/// Maximum number of recent accepted samples retained per axis.
pub const MAX_RECENT_SAMPLES: usize = 8;

/// Minimum relative mouse command magnitude (`|sent|`) required before updating calibration.
const MIN_OBSERVE_MICKEYS: i32 = 20;

/// Minimum observed 720p pixel travel (`|travel|`) required before updating calibration.
const MIN_OBSERVE_TRAVEL_PX: f64 = 4.0;

/// EMA smoothing factor for confirmed in-band updates.
const EMA_ALPHA: f64 = 0.25;

/// Tolerance band (`±25%`) for direct EMA updates on an already-confirmed axis.
const CONFIRMED_BAND_REL: f64 = 0.25;

/// Consistency band (`±18%`) required between two candidate observations before confirming a
/// cold start or large sensitivity shift.
const CANDIDATE_MATCH_REL: f64 = 0.18;

static TEMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

#[inline]
fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

#[inline]
fn is_valid_gain(v: f64) -> bool {
    v.is_finite() && (MIN_PX_PER_MICKEY..=MAX_PX_PER_MICKEY).contains(&v)
}

/// Confidence state for one calibrated axis.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CalibrationConfidence {
    /// No verified observations yet; using default prior.
    #[default]
    Cold,
    /// Single candidate observed; awaiting a consistent second sample.
    Probing,
    /// Confirmed by at least two consistent observations.
    Confirmed,
}

/// Per-axis flick calibration state (horizontal `X` or vertical `Y`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AxisCalibration {
    /// Active sensitivity in canonical 720p pixels per mouse mickey.
    pub px_per_mickey: f64,
    /// Exponential moving average sensitivity in 720p pixels per mouse mickey.
    pub ema_px_per_mickey: f64,
    /// Total number of confirmed updates applied to this axis.
    pub sample_count: u32,
    /// Current confidence level.
    pub confidence: CalibrationConfidence,
    /// Bounded sliding window of recent accepted `px_per_mickey` observations.
    pub recent_samples: Vec<f64>,
    #[serde(skip)]
    candidate: Option<f64>,
    #[serde(skip)]
    previous_candidate: Option<f64>,
}

impl Default for AxisCalibration {
    fn default() -> Self {
        Self {
            px_per_mickey: DEFAULT_PX_PER_MICKEY,
            ema_px_per_mickey: DEFAULT_PX_PER_MICKEY,
            sample_count: 0,
            confidence: CalibrationConfidence::Cold,
            recent_samples: Vec::new(),
            candidate: None,
            previous_candidate: None,
        }
    }
}

impl AxisCalibration {
    /// Validate that all persisted fields are finite and within physical sensitivity bounds.
    pub fn is_valid(&self) -> bool {
        if !is_valid_gain(self.px_per_mickey) || !is_valid_gain(self.ema_px_per_mickey) {
            return false;
        }
        if self.recent_samples.len() > MAX_RECENT_SAMPLES {
            return false;
        }
        if !self.recent_samples.iter().copied().all(is_valid_gain) {
            return false;
        }
        if self.confidence == CalibrationConfidence::Confirmed && self.sample_count == 0 {
            return false;
        }
        true
    }

    /// Active sensitivity used while steering during an attempt.
    ///
    /// When an unconfirmed `candidate` shows higher sensitivity than our prior (meaning the mouse
    /// moved farther per mickey than expected), immediately adopt the larger `px_per_mickey` to
    /// prevent overshoot; if the candidate is slower, damp step expansion to at most `1.6x`.
    pub fn working_px_per_mickey(&self) -> f64 {
        match self.candidate {
            None => self.px_per_mickey,
            Some(cand) if is_valid_gain(cand) => {
                cand.max(self.px_per_mickey / 1.6)
                    .clamp(MIN_PX_PER_MICKEY, MAX_PX_PER_MICKEY)
            }
            Some(_) => self.px_per_mickey,
        }
    }

    /// Equivalent mouse mickeys per canonical 720p pixel (`1.0 / working_px_per_mickey()`).
    pub fn working_mickeys_per_px(&self) -> f64 {
        1.0 / self.working_px_per_mickey()
    }

    /// Observe one `(sent_mickeys -> travel_px)` motion sample on this axis.
    ///
    /// Returns `true` if the sample was accepted as a confirmed update (either in-band EMA or
    /// 2-sample confirmation), or `false` if ignored or held as a probing candidate.
    pub fn observe(&mut self, sent_mickeys: i32, travel_px: f64) -> bool {
        if sent_mickeys.abs() < MIN_OBSERVE_MICKEYS
            || !travel_px.is_finite()
            || travel_px.abs() < MIN_OBSERVE_TRAVEL_PX
        {
            return false;
        }
        let obs = travel_px / f64::from(sent_mickeys);
        // Require same-direction movement and physically valid sensitivity.
        if !is_valid_gain(obs) {
            return false;
        }

        if self.confidence == CalibrationConfidence::Confirmed
            && (obs - self.px_per_mickey).abs() <= CONFIRMED_BAND_REL * self.px_per_mickey
        {
            let ema = round4((1.0 - EMA_ALPHA) * self.ema_px_per_mickey + EMA_ALPHA * obs);
            self.ema_px_per_mickey = ema.clamp(MIN_PX_PER_MICKEY, MAX_PX_PER_MICKEY);
            self.px_per_mickey = self.ema_px_per_mickey;
            self.sample_count = self.sample_count.saturating_add(1);
            self.push_sample(round4(obs));
            self.candidate = None;
            self.previous_candidate = None;
            return true;
        }

        // Cold start or large sensitivity shift: confirm via two consistent candidates.
        let matched = [self.candidate, self.previous_candidate]
            .into_iter()
            .flatten()
            .find(|&prev| (obs - prev).abs() <= CANDIDATE_MATCH_REL * prev);

        if let Some(prev) = matched {
            let confirmed = round4((obs + prev) * 0.5).clamp(MIN_PX_PER_MICKEY, MAX_PX_PER_MICKEY);
            self.px_per_mickey = confirmed;
            self.ema_px_per_mickey = confirmed;
            self.sample_count = self.sample_count.saturating_add(1);
            self.confidence = CalibrationConfidence::Confirmed;
            self.push_sample(round4(obs));
            self.candidate = None;
            self.previous_candidate = None;
            return true;
        }

        self.previous_candidate = self.candidate;
        self.candidate = Some(obs);
        if self.confidence == CalibrationConfidence::Cold {
            self.confidence = CalibrationConfidence::Probing;
        }
        false
    }

    fn push_sample(&mut self, value: f64) {
        if self.recent_samples.len() >= MAX_RECENT_SAMPLES {
            let drain = self.recent_samples.len() + 1 - MAX_RECENT_SAMPLES;
            self.recent_samples.drain(0..drain);
        }
        self.recent_samples.push(value);
    }
}

/// Versioned horizontal & vertical flick calibration persisted as JSON (`v2` adds 3×3 screen
/// perspective gain grid and EMA landing bias; `v1` files are loaded & upgraded transparently).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FlickCalibration {
    pub version: u32,
    pub x: AxisCalibration,
    pub y: AxisCalibration,
    /// 3×3 screen-region perspective gain multiplier (`0.0` = uncalibrated, else `0.65..=1.55`).
    /// Indexed as `grid_gain[row][col]` where `row ∈ 0..3` (top/mid/bottom), `col ∈ 0..3` (left/mid/right).
    #[serde(default)]
    pub grid_gain: [[f64; 3]; 3],
    /// EMA landing bias `(dx, dy)` in canonical 720p px (`-24.0..=24.0`).
    #[serde(default)]
    pub landing_bias: [f64; 2],
}

impl Default for FlickCalibration {
    fn default() -> Self {
        Self {
            version: FLICK_CALIBRATION_VERSION,
            x: AxisCalibration::default(),
            y: AxisCalibration::default(),
            grid_gain: [[0.0; 3]; 3],
            landing_bias: [0.0, 0.0],
        }
    }
}

impl FlickCalibration {
    /// Map a canonical `1280×720` point to its `(row, col)` cell in the 3×3 perspective grid.
    pub fn grid_cell(pt: RefPoint) -> (usize, usize) {
        let col = ((pt.x.min(REF_WIDTH - 1) * 3) / REF_WIDTH) as usize;
        let row = ((pt.y.min(REF_HEIGHT - 1) * 3) / REF_HEIGHT) as usize;
        (row.min(2), col.min(2))
    }

    /// Return the active 3×3 perspective gain multiplier at `pt` (`1.0` when uncalibrated).
    pub fn grid_multiplier_at(&self, pt: RefPoint) -> f64 {
        let (r, c) = Self::grid_cell(pt);
        let v = self.grid_gain[r][c];
        if v.is_finite() && (GRID_GAIN_MIN..=GRID_GAIN_MAX).contains(&v) {
            v
        } else {
            1.0
        }
    }

    /// Update the 3×3 perspective grid multiplier at `pt` from an observed ratio `obs_ratio`.
    /// Uninitialized cells (`0.0`) smooth from the neutral `1.0` baseline rather than snapping
    /// 100% to a single noisy sample.
    pub fn observe_grid_ratio(&mut self, pt: RefPoint, obs_ratio: f64) {
        if !obs_ratio.is_finite() || !(GRID_GAIN_MIN..=GRID_GAIN_MAX).contains(&obs_ratio) {
            return;
        }
        let (r, c) = Self::grid_cell(pt);
        let cur = self.grid_gain[r][c];
        let baseline = if cur > 0.0 && (GRID_GAIN_MIN..=GRID_GAIN_MAX).contains(&cur) {
            cur
        } else {
            1.0
        };
        let next = (1.0 - GRID_GAIN_EMA_ALPHA) * baseline + GRID_GAIN_EMA_ALPHA * obs_ratio;
        self.grid_gain[r][c] = round4(next.clamp(GRID_GAIN_MIN, GRID_GAIN_MAX));
    }

    /// Update EMA landing bias `(dx, dy)` in canonical 720p pixels.
    pub fn observe_landing_bias(&mut self, dx: f64, dy: f64) {
        if !dx.is_finite() || !dy.is_finite() {
            return;
        }
        let bx = (1.0 - LANDING_BIAS_EMA_ALPHA) * self.landing_bias[0]
            + LANDING_BIAS_EMA_ALPHA * dx.clamp(-MAX_LANDING_BIAS_PX, MAX_LANDING_BIAS_PX);
        let by = (1.0 - LANDING_BIAS_EMA_ALPHA) * self.landing_bias[1]
            + LANDING_BIAS_EMA_ALPHA * dy.clamp(-MAX_LANDING_BIAS_PX, MAX_LANDING_BIAS_PX);
        self.landing_bias = [
            round4(bx.clamp(-MAX_LANDING_BIAS_PX, MAX_LANDING_BIAS_PX)),
            round4(by.clamp(-MAX_LANDING_BIAS_PX, MAX_LANDING_BIAS_PX)),
        ];
    }

    /// Validate schema version (`v1` or `v2`), both axes, 3×3 grid, and landing bias bounds.
    pub fn is_valid(&self) -> bool {
        let ver_ok = self.version == FLICK_CALIBRATION_VERSION
            || self.version == FLICK_CALIBRATION_LEGACY_VERSION;
        if !ver_ok || !self.x.is_valid() || !self.y.is_valid() {
            return false;
        }
        for row in &self.grid_gain {
            for &v in row {
                if !v.is_finite() || (v != 0.0 && !(GRID_GAIN_MIN..=GRID_GAIN_MAX).contains(&v)) {
                    return false;
                }
            }
        }
        for &b in &self.landing_bias {
            if !b.is_finite() || b.abs() > MAX_LANDING_BIAS_PX {
                return false;
            }
        }
        true
    }
}

/// Compute the default calibration JSON path in the same directory as `config_path` (`petit-kit.json`).
pub fn calibration_path_beside(config_path: &Path) -> PathBuf {
    match config_path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(DEFAULT_CALIBRATION_FILENAME),
        _ => PathBuf::from(DEFAULT_CALIBRATION_FILENAME),
    }
}

/// Persistence policy for [`CalibrationStore`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CalibrationStoreMode {
    /// Normal runtime: load from `path` (falling back to defaults if absent/corrupt) and
    /// atomically persist committed updates back to `path`.
    ReadWrite(PathBuf),
    /// Replay / inspection mode: optionally read from `path`, NEVER write to disk.
    ReadOnly(Option<PathBuf>),
    /// Pure in-memory mode: neither reads nor writes disk.
    MemoryOnly,
}

/// Guard deleting a temporary file if atomic persistence fails before rename completes.
struct TempFileCleanup {
    path: Option<PathBuf>,
}

impl TempFileCleanup {
    fn arm(path: PathBuf) -> Self {
        Self { path: Some(path) }
    }

    fn disarm(&mut self) {
        self.path = None;
    }
}

impl Drop for TempFileCleanup {
    fn drop(&mut self) {
        if let Some(ref p) = self.path {
            let _ = fs::remove_file(p);
        }
    }
}

/// Atomic JSON store for [`FlickCalibration`].
#[derive(Debug, Clone)]
pub struct CalibrationStore {
    mode: CalibrationStoreMode,
}

impl CalibrationStore {
    pub fn new(mode: CalibrationStoreMode) -> Self {
        Self { mode }
    }

    pub fn read_write(path: impl Into<PathBuf>) -> Self {
        Self::new(CalibrationStoreMode::ReadWrite(path.into()))
    }

    pub fn read_only(path: Option<PathBuf>) -> Self {
        Self::new(CalibrationStoreMode::ReadOnly(path))
    }

    pub fn memory_only() -> Self {
        Self::new(CalibrationStoreMode::MemoryOnly)
    }

    pub fn mode(&self) -> &CalibrationStoreMode {
        &self.mode
    }

    /// Load persisted calibration, gracefully degrading to [`FlickCalibration::default`] on
    /// missing file, I/O error, corrupt JSON, version mismatch, or out-of-range values.
    pub fn load(&self) -> FlickCalibration {
        let path = match &self.mode {
            CalibrationStoreMode::ReadWrite(p) => Some(p.as_path()),
            CalibrationStoreMode::ReadOnly(p) => p.as_deref(),
            CalibrationStoreMode::MemoryOnly => None,
        };
        let Some(path) = path else {
            return FlickCalibration::default();
        };
        if !path.exists() {
            return FlickCalibration::default();
        }
        let raw = match fs::read_to_string(path) {
            Ok(text) => text,
            Err(err) => {
                tracing::warn!(
                    path = %path.display(),
                    error = %err,
                    "failed to read fishing calibration; falling back to default"
                );
                return FlickCalibration::default();
            }
        };
        match serde_json::from_str::<FlickCalibration>(&raw) {
            Ok(mut cal) if cal.is_valid() => {
                // Transparently upgrade valid legacy v1 calibration files in memory to v2.
                cal.version = FLICK_CALIBRATION_VERSION;
                cal
            }
            Ok(cal) => {
                tracing::warn!(
                    path = %path.display(),
                    version = cal.version,
                    "fishing calibration failed validation; falling back to default"
                );
                FlickCalibration::default()
            }
            Err(err) => {
                tracing::warn!(
                    path = %path.display(),
                    error = %err,
                    "corrupt fishing calibration JSON; falling back to default"
                );
                FlickCalibration::default()
            }
        }
    }

    /// Atomically persist `cal` when in [`CalibrationStoreMode::ReadWrite`].
    ///
    /// Returns:
    /// - `Ok(true)` when atomically written to disk;
    /// - `Ok(false)` in `ReadOnly` / `MemoryOnly` modes (guaranteed zero disk I/O);
    /// - `Err(RuntimeError::ConfigIo)` if validation or atomic replacement fails.
    pub fn save(&self, cal: &FlickCalibration) -> Result<bool, RuntimeError> {
        self.save_with_seq(cal, || TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed) + 1)
    }

    pub(crate) fn save_with_seq<F>(
        &self,
        cal: &FlickCalibration,
        next_seq: F,
    ) -> Result<bool, RuntimeError>
    where
        F: FnMut() -> u64,
    {
        let target = match &self.mode {
            CalibrationStoreMode::ReadWrite(path) => path.as_path(),
            CalibrationStoreMode::ReadOnly(_) | CalibrationStoreMode::MemoryOnly => {
                return Ok(false);
            }
        };

        if !cal.is_valid() {
            return Err(RuntimeError::ConfigIo(
                "refusing to persist invalid FlickCalibration".into(),
            ));
        }

        let json = serde_json::to_string_pretty(cal)
            .map_err(|e| RuntimeError::ConfigIo(format!("serialize calibration: {e}")))?;

        let parent = match target.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        };
        fs::create_dir_all(parent).map_err(|e| {
            RuntimeError::ConfigIo(format!("create_dir_all {}: {e}", parent.display()))
        })?;

        // Exclusively create a new sibling temp file BEFORE arming cleanup so a colliding
        // `AlreadyExists` file owned by another writer can NEVER be deleted on error.
        let (tmp_path, file) = create_unique_sibling_temp(parent, target, next_seq)?;
        let mut cleanup = TempFileCleanup::arm(tmp_path.clone());

        {
            let mut file = file;
            file.write_all(json.as_bytes()).map_err(|e| {
                RuntimeError::ConfigIo(format!("write temp {}: {e}", tmp_path.display()))
            })?;
            file.sync_all().map_err(|e| {
                RuntimeError::ConfigIo(format!("sync temp {}: {e}", tmp_path.display()))
            })?;
            // Explicitly drop/close file handle before rename (required on Windows).
        }

        fs::rename(&tmp_path, target).map_err(|e| {
            RuntimeError::ConfigIo(format!(
                "atomic replace {} -> {}: {e}",
                tmp_path.display(),
                target.display()
            ))
        })?;
        cleanup.disarm();
        Ok(true)
    }
}

const MAX_TEMP_CREATE_ATTEMPTS: usize = 64;

fn create_unique_sibling_temp<F>(
    parent: &Path,
    target: &Path,
    mut next_seq: F,
) -> Result<(PathBuf, File), RuntimeError>
where
    F: FnMut() -> u64,
{
    let stem = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(DEFAULT_CALIBRATION_FILENAME);
    let pid = std::process::id();
    for _ in 0..MAX_TEMP_CREATE_ATTEMPTS {
        let seq = next_seq();
        let candidate = parent.join(format!(".{stem}.{pid}.{seq}.tmp"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => return Ok((candidate, file)),
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(err) => {
                return Err(RuntimeError::ConfigIo(format!(
                    "create temp {}: {err}",
                    candidate.display()
                )));
            }
        }
    }
    Err(RuntimeError::ConfigIo(format!(
        "failed to create unique sibling temp file beside {} after {MAX_TEMP_CREATE_ATTEMPTS} attempts",
        target.display()
    )))
}

/// Online adaptive tracker isolating per-cast sensitivity updates until a verified cast commits.
#[derive(Debug, Clone)]
pub struct AdaptiveFlickTracker {
    committed: FlickCalibration,
    working: FlickCalibration,
    store: CalibrationStore,
}

impl AdaptiveFlickTracker {
    /// Load initial calibration from `store` (or default) and construct a tracker.
    pub fn new(store: CalibrationStore) -> Self {
        let loaded = store.load();
        Self {
            working: loaded.clone(),
            committed: loaded,
            store,
        }
    }

    /// Construct a tracker with an explicit initial calibration (e.g. deterministic tests).
    pub fn with_calibration(calibration: FlickCalibration, store: CalibrationStore) -> Self {
        let valid = if calibration.is_valid() {
            calibration
        } else {
            FlickCalibration::default()
        };
        Self {
            working: valid.clone(),
            committed: valid,
            store,
        }
    }

    pub fn committed(&self) -> &FlickCalibration {
        &self.committed
    }

    pub fn working(&self) -> &FlickCalibration {
        &self.working
    }

    pub fn store(&self) -> &CalibrationStore {
        &self.store
    }

    /// Start an isolated aiming attempt cloned from the last committed calibration.
    pub fn begin_attempt(&mut self) {
        self.working = self.committed.clone();
    }

    /// F2: Scale uncalibrated `Cold` default prior (`DEFAULT_PX_PER_MICKEY`) by the game client's
    /// resolution ratio `(client_width / 1280.0).clamp(1.0, 2.5)` so high-resolution windows
    /// (e.g. `2560×1440` -> `2.0×`, `6.4 mickeys/720p_px` aligned with MaaPetit `5.71/7.27`)
    /// converge immediately without sluggish half-size cold-start moves.
    ///
    /// Strictly a no-op for any axis that is already `Probing` or `Confirmed`, has `sample_count > 0`,
    /// or already has an in-flight candidate observation. At `1280×720` (`scale = 1.0`), leaves
    /// `DEFAULT_PX_PER_MICKEY` untouched.
    pub fn set_cold_start_client_width(&mut self, client_width: u32) {
        if client_width == 0 {
            return;
        }
        let res_scale = (f64::from(client_width) / f64::from(REF_WIDTH)).clamp(1.0, 2.5);
        let scaled_prior =
            round4((DEFAULT_PX_PER_MICKEY / res_scale).clamp(MIN_PX_PER_MICKEY, MAX_PX_PER_MICKEY));
        let apply = |axis: &mut AxisCalibration| {
            if axis.confidence == CalibrationConfidence::Cold
                && axis.sample_count == 0
                && axis.candidate.is_none()
            {
                axis.px_per_mickey = scaled_prior;
                axis.ema_px_per_mickey = scaled_prior;
            }
        };
        apply(&mut self.committed.x);
        apply(&mut self.committed.y);
        apply(&mut self.working.x);
        apply(&mut self.working.y);
    }

    /// Discard working updates from an aborted/cancelled aiming attempt.
    pub fn discard_attempt(&mut self) {
        self.working = self.committed.clone();
    }

    /// Feed an observed `(sent_dx, sent_dy) -> (travel_dx, travel_dy)` step into the working model.
    /// Returns `(x_confirmed, y_confirmed)`.
    pub fn observe_move(
        &mut self,
        sent_dx: i32,
        sent_dy: i32,
        travel_dx: f64,
        travel_dy: f64,
    ) -> (bool, bool) {
        let ox = self.working.x.observe(sent_dx, travel_dx);
        let oy = self.working.y.observe(sent_dy, travel_dy);
        (ox, oy)
    }

    /// Position-aware variant of [`Self::observe_move`] that also updates the 3×3 perspective
    /// gain grid cell around `at_xy` once every participating global axis is already `Confirmed`
    /// (preventing cold-start global DPI divergence from polluting local perspective cells).
    pub fn observe_move_at(
        &mut self,
        sent_dx: i32,
        sent_dy: i32,
        travel_dx: f64,
        travel_dy: f64,
        at_xy: RefPoint,
    ) -> (bool, bool) {
        let uses_x = sent_dx.abs() >= 10;
        let uses_y = sent_dy.abs() >= 10;
        let participating_confirmed = (uses_x || uses_y)
            && (!uses_x || self.working.x.confidence == CalibrationConfidence::Confirmed)
            && (!uses_y || self.working.y.confidence == CalibrationConfidence::Confirmed);
        if participating_confirmed {
            let expected_x = f64::from(sent_dx) * self.working.x.working_px_per_mickey();
            let expected_y = f64::from(sent_dy) * self.working.y.working_px_per_mickey();
            let expected_dist = expected_x.hypot(expected_y);
            let actual_dist = travel_dx.hypot(travel_dy);
            if expected_dist >= 16.0 && actual_dist >= 8.0 {
                let dot = expected_x * travel_dx + expected_y * travel_dy;
                if dot > 0.0 {
                    // Ratio > 1.0 means actual travel fell short of expected (lower local
                    // px/mickey), so required mickeys/px multiplier is `expected_dist / actual_dist`.
                    let req_mul = expected_dist / actual_dist;
                    self.working.observe_grid_ratio(at_xy, req_mul);
                }
            }
        }
        self.observe_move(sent_dx, sent_dy, travel_dx, travel_dy)
    }

    /// Compute the combined segmented-braking + cold-start + 3×3 perspective-gain scale factor
    /// for a move of `(err_x, err_y)` starting near `reticle_xy`.
    pub fn damping_scale_for(&self, err_x: f64, err_y: f64, reticle_xy: RefPoint) -> f64 {
        if !(err_x.is_finite() && err_y.is_finite()) {
            return 1.0;
        }
        let dist = err_x.hypot(err_y);
        if dist < 1e-6 {
            return 1.0;
        }
        let is_cold = self.working.x.confidence == CalibrationConfidence::Cold
            || self.working.y.confidence == CalibrationConfidence::Cold;
        let brake = if dist <= 105.0 {
            1.0
        } else if is_cold {
            COLD_START_DAMPING
        } else if dist <= 220.0 {
            0.86
        } else {
            0.90
        };
        let grid_mul = self.working.grid_multiplier_at(reticle_xy);
        brake * grid_mul
    }

    /// Convert a 720p pixel error `(err_x, err_y)` into clamped relative mouse mickeys `(dx, dy)`.
    pub fn plan_move(&self, err_x: f64, err_y: f64, max_dx: i32, max_dy: i32) -> (i32, i32) {
        let max_dx = max_dx.abs();
        let max_dy = max_dy.abs();
        let raw_dx = if err_x.is_finite() {
            (err_x * self.working.x.working_mickeys_per_px()).round()
        } else {
            0.0
        };
        let raw_dy = if err_y.is_finite() {
            (err_y * self.working.y.working_mickeys_per_px()).round()
        } else {
            0.0
        };
        let dx = (raw_dx as i64).clamp(-i64::from(max_dx), i64::from(max_dx)) as i32;
        let dy = (raw_dy as i64).clamp(-i64::from(max_dy), i64::from(max_dy)) as i32;
        (dx, dy)
    }

    /// Segmented-braking + cold-start + 3×3 perspective-gain move planner (MaaPetit 甩狙 2.0):
    /// - `dist <= 105 px`: `1.0` direct 1-step convergence (prevents sluggish Zeno creep and
    ///   keeps predictive lead ahead of swimming fish)
    /// - `105 < dist <= 220 px`: `0.86` medium approach braking (or `0.78` when `Cold`)
    /// - `dist > 220 px`: `0.90` long flick braking (or `0.78` when `Cold`)
    /// - Local 3×3 perspective `grid_gain` multiplier around `reticle_xy`.
    pub fn plan_move_damped(
        &self,
        err_x: f64,
        err_y: f64,
        reticle_xy: RefPoint,
        max_dx: i32,
        max_dy: i32,
    ) -> (i32, i32) {
        if !(err_x.is_finite() && err_y.is_finite()) {
            return (0, 0);
        }
        let dist = err_x.hypot(err_y);
        if dist < 1e-6 {
            return (0, 0);
        }
        let scale = self.damping_scale_for(err_x, err_y, reticle_xy);
        self.plan_move(err_x * scale, err_y * scale, max_dx, max_dy)
    }

    /// Commit working calibration updates and persist according to [`CalibrationStoreMode`].
    ///
    /// Returns `Ok(true)` if persisted to disk, `Ok(false)` if skipped (`ReadOnly` / `MemoryOnly`).
    pub fn commit(&mut self) -> Result<bool, RuntimeError> {
        self.working.version = FLICK_CALIBRATION_VERSION;
        if self.working.is_valid() {
            self.committed = self.working.clone();
        }
        self.store.save(&self.committed)
    }
}

//! Pure-Rust Stage 2 coastal shoreline patrol navigation (`contour_2d`):
//! - Automatic ocean-side detection (`OceanSide::{Left, Right}`) with minimum ocean coverage guard
//! - 2D Euclidean distance-field (`distance_transform_l2_5x5`) equidistant shoreline contour planning
//!   with gradient-oriented Pure Pursuit
//! - Clean pluggable obstacle policy seam (`CoastalContourObstaclePolicy`, default
//!   `NoOpPierBypassPolicy`) reserved for PR-8b unified wooden-pier bypass without rewriting PR-8a
//! - Pure-Rust Hann-windowed phase-correlation directional-projection stall detection
//!   (distinguishing unmeasurable `None` from real stalls and wall-sliding)
//! - Bounded Walk-Only inland rock sidestep and bounded, interruptible 180° cliff/beach-end
//!   turnaround with strict visual confirmation before flipping `OceanSide`.
//!
//! ## Hard Invariants
//! - **Walk-Only (User Decision Q6)**: Strictly pure `WASD` via [`coastal_walk_only_held_inputs`]
//!   (ZERO `LogicalKey::Sprint` / `LShift`, ZERO right-mouse sprint).
//! - **Zero OpenCV / Zero `MoveAbs`**: All steering uses pure Rust `vision::ops` and relative yaw.

use crate::game::{LogicalKey, REF_HEIGHT, REF_WIDTH};
use crate::platform::HeldInputs;
use crate::runtime::MAX_MOVE_REL_DX;
use crate::tasks::fishing::ai::{CoastalSegResult, DEFAULT_PLAYER_XY};
use crate::vision::cv::{resize_bgr_area, BgrImage};
use crate::vision::ops::{
    connected_components_8, distance_transform_l2_5x5, morph_close_u8, morph_ellipse_kernel,
    phase_correlate_hann, resize_mask_nearest,
};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

/// Quarter-resolution planning grid (`320×180`, 4× downscale from `1280×720`).
pub const COASTAL_PLAN_DOWNSCALE: u32 = 4;
pub const COASTAL_PLAN_W: u32 = REF_WIDTH / COASTAL_PLAN_DOWNSCALE; // 320
pub const COASTAL_PLAN_H: u32 = REF_HEIGHT / COASTAL_PLAN_DOWNSCALE; // 180

/// Minimum ocean coverage ratio inside the patrol band (`y in 110..600`) required to commit
/// an [`OceanSide`] or trust coastal patrol without recovery sweep.
pub const COASTAL_MIN_OCEAN_COVERAGE: f64 = 0.04;
/// Minimum ocean ratio for active `contour_2d` planning before declaring lost coast.
pub const COASTAL_MIN_ACTIVE_OCEAN_RATIO: f64 = 0.03;
/// Minimum full-resolution ocean pixels for a connected ocean component to count as real sea.
pub const COASTAL_MIN_OCEAN_COMPONENT_PX: usize = 4_000;

/// Default `contour_2d` standoff distance from ocean boundary onto walkable sand (720p px).
pub const COASTAL_CONTOUR_STANDOFF_PX: f64 = 55.0;
/// Half-width of the extracted equidistant standoff band (720p px).
pub const COASTAL_CONTOUR_BAND_HALF_PX: f64 = 16.0;
/// Pure Pursuit near lookahead & far preview arc lengths along the contour (720p px).
pub const COASTAL_CONTOUR_LOOKAHEAD_PX: f64 = 165.0;
pub const COASTAL_CONTOUR_PREVIEW_PX: f64 = 280.0;
/// Maximum Euclidean distance from player feet to attach to a shoreline contour component.
pub const COASTAL_MAX_ATTACH_DIST_PX: f64 = 360.0;
/// Minimum forward geodesic reach along the contour before declaring coastline end / cliff dead-end.
pub const COASTAL_MIN_FORWARD_REACH_PX: f64 = 60.0;

/// Steering & yaw control constants (aligned with `coastal_fishing.py::_contour_2d_steer_step`).
pub const COASTAL_STEER_DEADBAND_DEG: f64 = 5.5;
pub const COASTAL_DIAGONAL_WALK_BEARING_DEG: f64 = 18.0;
pub const COASTAL_LATERAL_TRIM_DEADBAND_PX: f64 = 32.0;
pub const COASTAL_PIVOT_BEARING_DEG: f64 = 55.0;
pub const COASTAL_PIVOT_GAIN_PX_PER_DEG: f64 = 4.5;
pub const COASTAL_PIVOT_MAX_DX: i32 = 260;
pub const COASTAL_PIVOT_MIN_DX: i32 = 40;
pub const COASTAL_SEARCH_SWEEP_DX: i32 = 240;

/// Bounded incremental 180° turnaround constants.
pub const COASTAL_TURNAROUND_STEP_DX: i32 = 180;
pub const COASTAL_TURNAROUND_MIN_DX: i32 = 900;
pub const COASTAL_TURNAROUND_MAX_DX: i32 = 6_000;
pub const COASTAL_TURNAROUND_LOCK_BEARING_DEG: f64 = 35.0;
pub const COASTAL_TURNAROUND_LOCK_REACH_PX: f64 = 80.0;
pub const COASTAL_TURNAROUND_MIN_OCEAN_RATIO: f64 = 0.06;
pub const COASTAL_TURNAROUND_MAX_INLAND_OCEAN_RATIO: f64 = 0.25;
pub const COASTAL_TURNAROUND_MAX_AHEAD_WATER: f64 = 0.35;

/// Default visual stall threshold in 1280×720 px per walk pulse.
pub const COASTAL_DEFAULT_STALL_SHIFT_PX: f64 = 9.0;
/// Distance-to-ocean threshold indicating a solid inland wall/cliff dead-end rather than a shore rock.
pub const COASTAL_SOLID_LAND_DEADEND_DIST_PX: f64 = 95.0;
/// Maximum consecutive in-place `Pivot` commands without walking progress before escalating to
/// bounded turnaround recovery (prevents unbounded spin loops on persistently blocked shores).
pub const COASTAL_MAX_CONSECUTIVE_PIVOTS: usize = 6;
/// Maximum consecutive in-place non-walk recovery ticks (any mix of `Pivot` and `SearchSweep`
/// without `Walk` / `Sidestep` / `Turnaround`) before escalating to bounded turnaround recovery.
pub const COASTAL_MAX_CONSECUTIVE_NO_WALK_TICKS: usize = 8;
/// Consecutive `Unmeasurable` walk ticks after an `Unconfirmed` sidestep before emitting a bounded
/// camera reframe (`SearchSweep`) to seek textured ground landmarks.
pub const COASTAL_POST_SIDESTEP_UNMEASURABLE_REFRAME_TICKS: usize = 4;
/// Maximum bounded reframe attempts while remaining continuously `Unmeasurable` after an
/// `Unconfirmed` sidestep before stopping fail-closed via `SafetyStop` (never blind turnaround).
pub const COASTAL_MAX_UNMEASURABLE_REFRAME_ATTEMPTS: usize = 2;

/// Sweep multiplier sequence when ocean or coastline contour temporarily leaves view.
const COASTAL_SEARCH_SWEEP_STEPS: [i32; 8] = [1, 1, -3, -1, 4, 1, -5, -1];

// ===========================================================================
// 1. OceanSide & Coverage / Corridor Metrics
// ===========================================================================

/// Which side of the 720p top-down viewport holds the open ocean relative to patrol heading.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OceanSide {
    Left,
    Right,
}

impl OceanSide {
    /// Opposite ocean flank after a confirmed 180° turnaround.
    pub const fn opposite(self) -> Self {
        match self {
            Self::Left => Self::Right,
            Self::Right => Self::Left,
        }
    }

    /// Screen-X / yaw sign pointing inland (away from the ocean):
    /// `Left` -> `+1` (right), `Right` -> `-1` (left).
    pub const fn inland_sign(self) -> i32 {
        match self {
            Self::Left => 1,
            Self::Right => -1,
        }
    }

    /// Screen-X / yaw sign pointing seaward (toward the ocean):
    /// `Left` -> `-1` (left), `Right` -> `+1` (right).
    pub const fn seaward_sign(self) -> i32 {
        -self.inland_sign()
    }

    /// Pure walk-only strafe key moving inland away from the water edge.
    pub const fn inland_walk_key(self) -> LogicalKey {
        match self {
            Self::Left => LogicalKey::MoveRight,
            Self::Right => LogicalKey::MoveLeft,
        }
    }

    /// Pure walk-only strafe key moving seaward toward the water edge.
    pub const fn seaward_walk_key(self) -> LogicalKey {
        match self {
            Self::Left => LogicalKey::MoveLeft,
            Self::Right => LogicalKey::MoveRight,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Left => "left",
            Self::Right => "right",
        }
    }
}

/// Compute the ocean pixel fraction inside the canonical patrol band (`y in 110..600` @ 720p).
pub fn ocean_band_coverage(ocean_mask: &[u8], width: u32, height: u32) -> f64 {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || ocean_mask.len() != w * h {
        return 0.0;
    }
    let y0 = ((h as f64) * 110.0 / f64::from(REF_HEIGHT)).round() as usize;
    let y1 = (((h as f64) * 600.0 / f64::from(REF_HEIGHT)).round() as usize).min(h);
    if y1 <= y0 {
        return 0.0;
    }
    let total = (y1 - y0) * w;
    let mut hits = 0usize;
    for y in y0..y1 {
        let row = &ocean_mask[y * w..(y + 1) * w];
        hits += row.iter().filter(|&&v| v > 0).count();
    }
    hits as f64 / total as f64
}

/// Compute the ocean pixel fraction directly in the forward walking corridor
/// (`x in 540..740, y in 230..410` @ 720p).
pub fn ahead_corridor_water_ratio(ocean_mask: &[u8], width: u32, height: u32) -> f64 {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || ocean_mask.len() != w * h {
        return 0.0;
    }
    let x0 = ((w as f64) * 540.0 / f64::from(REF_WIDTH)).round() as usize;
    let x1 = (((w as f64) * 740.0 / f64::from(REF_WIDTH)).round() as usize).min(w);
    let y0 = ((h as f64) * 230.0 / f64::from(REF_HEIGHT)).round() as usize;
    let y1 = (((h as f64) * 410.0 / f64::from(REF_HEIGHT)).round() as usize).min(h);
    if x1 <= x0 || y1 <= y0 {
        return 0.0;
    }
    let total = (y1 - y0) * (x1 - x0);
    let mut hits = 0usize;
    for y in y0..y1 {
        let row = &ocean_mask[y * w..(y + 1) * w];
        hits += row[x0..x1].iter().filter(|&&v| v > 0).count();
    }
    hits as f64 / total as f64
}

/// Compute ocean fraction on the inland half opposite `ocean_side` (`y in 140..560` @ 720p).
pub fn inland_half_ocean_ratio(
    ocean_mask: &[u8],
    width: u32,
    height: u32,
    ocean_side: OceanSide,
) -> f64 {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || ocean_mask.len() != w * h {
        return 0.0;
    }
    let y0 = ((h as f64) * 140.0 / f64::from(REF_HEIGHT)).round() as usize;
    let y1 = (((h as f64) * 560.0 / f64::from(REF_HEIGHT)).round() as usize).min(h);
    let (x0, x1) = match ocean_side {
        OceanSide::Left => (
            (((w as f64) * 680.0 / f64::from(REF_WIDTH)).round() as usize).min(w),
            w,
        ),
        OceanSide::Right => (
            0usize,
            (((w as f64) * 600.0 / f64::from(REF_WIDTH)).round() as usize).min(w),
        ),
    };
    if x1 <= x0 || y1 <= y0 {
        return 0.0;
    }
    let total = (y1 - y0) * (x1 - x0);
    let mut hits = 0usize;
    for y in y0..y1 {
        let row = &ocean_mask[y * w..(y + 1) * w];
        hits += row[x0..x1].iter().filter(|&&v| v > 0).count();
    }
    hits as f64 / total as f64
}

/// Infer [`OceanSide`] (`Left` or `Right`) from a raw ocean mask (`width × height`), returning
/// `None` whenever both halves fall below [`COASTAL_MIN_OCEAN_COVERAGE`] (minimum ocean coverage
/// guardrail preventing blind walking or casting when the sea is not in view).
pub fn detect_ocean_side_from_mask(
    ocean_mask: &[u8],
    width: u32,
    height: u32,
) -> Option<OceanSide> {
    let w = width as usize;
    let h = height as usize;
    if w < 2 || h < 2 || ocean_mask.len() != w * h {
        return None;
    }
    let y0 = ((h as f64) * 110.0 / f64::from(REF_HEIGHT)).round() as usize;
    let y1 = (((h as f64) * 600.0 / f64::from(REF_HEIGHT)).round() as usize).min(h);
    if y1 <= y0 {
        return None;
    }
    let mid = w / 2;
    let rows = y1 - y0;
    let left_total = rows * mid;
    let right_total = rows * (w - mid);
    if left_total == 0 || right_total == 0 {
        return None;
    }
    let mut left_hits = 0usize;
    let mut right_hits = 0usize;
    for y in y0..y1 {
        let row = &ocean_mask[y * w..(y + 1) * w];
        left_hits += row[..mid].iter().filter(|&&v| v > 0).count();
        right_hits += row[mid..].iter().filter(|&&v| v > 0).count();
    }
    let left_ratio = left_hits as f64 / left_total as f64;
    let right_ratio = right_hits as f64 / right_total as f64;
    if left_ratio.max(right_ratio) < COASTAL_MIN_OCEAN_COVERAGE {
        return None;
    }
    if left_ratio >= right_ratio {
        Some(OceanSide::Left)
    } else {
        Some(OceanSide::Right)
    }
}

/// Infer [`OceanSide`] from [`CoastalSegResult`] with minimum ocean coverage protection.
pub fn detect_ocean_side(seg: &CoastalSegResult) -> Option<OceanSide> {
    detect_ocean_side_from_mask(&seg.ocean_mask, seg.width, seg.height)
}

// ===========================================================================
// 2. PR-8b Pluggable Wooden-Pier Bypass Seam (`CoastalContourObstaclePolicy`)
// ===========================================================================

/// Per-frame augmentation emitted by [`CoastalContourObstaclePolicy::augment_blocked_mask`].
///
/// [`NoOpPierBypassPolicy`] returns `CoastalObstacleAugment::default()`, keeping the distance
/// field purely ocean-driven. PR-8b's [`UnifiedPierBypassPolicy`](crate::tasks::coastal::UnifiedPierBypassPolicy)
/// merges `coastal_seg` class 2 (`wooden_pier`) with 2-frame debounce and `pier_bottom_y`
/// gating/hysteresis behind this interface.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CoastalObstacleAugment {
    /// `true` when additional obstacle geometry (e.g. dilated wooden pier) was merged into the
    /// quarter-resolution blocked mask and pier bypass is actively engaged.
    pub obstacle_active: bool,
    /// Allow `contour_2d` planning even if ocean coverage alone drops below threshold while
    /// actively rounding an obstacle (PR-8b pier bypass).
    pub allow_without_ocean: bool,
    /// Optional lookahead override (720p px) while actively rounding an obstacle.
    pub lookahead_override_px: Option<f64>,
    /// Additional standoff padding (720p px) added to `desired_offset_px`.
    pub standoff_bonus_px: f64,
    /// `true` when an active wooden pier is currently beside/near the player (`pier_bottom_y` gate).
    pub pier_beside_player: bool,
    /// Quarter-resolution (`320×180`) pier obstacle cells merged into `blocked_small` (`0` when inactive).
    pub merged_pier_cells: usize,
    /// Observed 98th-percentile pier bottom Y in 720p coordinates (`None` when absent).
    pub pier_bottom_y: Option<f64>,
    /// Observed 2nd-percentile pier top Y in 720p coordinates (`None` when absent).
    pub pier_top_y: Option<f64>,
    /// Current consecutive enter-debounce frame count (`0` when idle or active).
    pub enter_debounce_frames: usize,
    /// Current consecutive clear-debounce frame count while active (`0` when not clearing).
    pub clear_debounce_frames: usize,
}

impl CoastalObstacleAugment {
    /// Returns `true` when wooden-pier bypass is actively engaged for this frame.
    pub const fn is_pier_bypass_active(&self) -> bool {
        self.obstacle_active
    }

    /// Equivalent 720p area of `merged_pier_cells` (`merged_pier_cells * 16`).
    pub const fn merged_pier_px_720(&self) -> usize {
        self.merged_pier_cells
            .saturating_mul((COASTAL_PLAN_DOWNSCALE * COASTAL_PLAN_DOWNSCALE) as usize)
    }
}

/// Pluggable contour-obstacle policy seam reserved for PR-8b wooden-pier bypass.
pub trait CoastalContourObstaclePolicy {
    /// Inspect `seg` and optionally merge extra obstacle pixels (`255` = blocked) into the
    /// quarter-resolution `blocked_small` (`small_w × small_h`) prior to `distance_transform_l2_5x5`.
    fn augment_blocked_mask(
        &mut self,
        seg: &CoastalSegResult,
        ocean_side: OceanSide,
        blocked_small: &mut [u8],
        small_w: u32,
        small_h: u32,
    ) -> CoastalObstacleAugment;

    /// Reset transient policy state (e.g. 2-frame debounce or active bypass state) after a
    /// turnaround or catch settlement.
    fn reset(&mut self) {}
}

/// PR-8a default obstacle policy: pure ocean distance field (no `wooden_pier` contour merging).
#[derive(Debug, Default, Clone, Copy)]
pub struct NoOpPierBypassPolicy;

impl CoastalContourObstaclePolicy for NoOpPierBypassPolicy {
    fn augment_blocked_mask(
        &mut self,
        _seg: &CoastalSegResult,
        _ocean_side: OceanSide,
        _blocked_small: &mut [u8],
        _small_w: u32,
        _small_h: u32,
    ) -> CoastalObstacleAugment {
        CoastalObstacleAugment::default()
    }
}

// ===========================================================================
// 3. `contour_2d` Equidistant Coastline Pure-Pursuit Planner
// ===========================================================================

/// Tuning parameters for [`plan_coastal_contour_2d`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CoastalContourOptions {
    pub desired_offset_px: f64,
    pub band_half_px: f64,
    pub lookahead_px: f64,
    pub preview_px: f64,
    pub player_xy: (f64, f64),
}

impl Default for CoastalContourOptions {
    fn default() -> Self {
        Self {
            desired_offset_px: COASTAL_CONTOUR_STANDOFF_PX,
            band_half_px: COASTAL_CONTOUR_BAND_HALF_PX,
            lookahead_px: COASTAL_CONTOUR_LOOKAHEAD_PX,
            preview_px: COASTAL_CONTOUR_PREVIEW_PX,
            player_xy: DEFAULT_PLAYER_XY,
        }
    }
}

/// Single-frame 2D equidistant coastline Pure Pursuit plan.
#[derive(Debug, Clone, PartialEq)]
pub struct CoastalContourPlan {
    pub ocean_side: OceanSide,
    pub found: bool,
    /// `true` when the forward shoreline contour terminates (cliff / beach dead-end).
    pub at_coast_end: bool,
    /// Pure Pursuit bearing to near lookahead point (`0°` straight ahead, `< 0` left, `> 0` right).
    pub bearing_deg: f64,
    /// Bearing to far preview point (`~280 px`) anticipating sharp bends.
    pub preview_bearing_deg: f64,
    /// Signed lateral offset of nearest contour seed relative to player (`< 0` left, `> 0` right).
    pub signed_lateral_px: f64,
    /// Full 2D vector `(dx, dy)` in `1280×720` px from player to nearest point on the contour band.
    pub nearest_offset_xy: (f64, f64),
    /// Euclidean distance from player feet to nearest point on the standoff contour (720p px).
    pub dist_to_lane_px: f64,
    /// Euclidean distance from player feet to nearest ocean/blocked pixel (720p px).
    pub player_ocean_dist_px: f64,
    /// Directed forward geodesic arc length available along the contour (720p px).
    pub reach_px: f64,
    /// Near lookahead target point in `1280×720` coordinates.
    pub target_xy: (f64, f64),
    /// Far preview target point in `1280×720` coordinates.
    pub preview_xy: (f64, f64),
    /// Ocean pixel fraction inside the patrol band (`y in 110..600`).
    pub ocean_ratio: f64,
    /// Ocean pixel fraction inside the forward walking corridor.
    pub ahead_water_ratio: f64,
    /// Ocean pixel fraction on the inland half opposite `ocean_side`.
    pub inland_ocean_ratio: f64,
    /// `true` for synthetic recovery turns (must never satisfy return-to-coastline checks).
    pub is_recovery_turn: bool,
    /// Metadata returned by [`CoastalContourObstaclePolicy`] (PR-8b hook).
    pub obstacle_augment: CoastalObstacleAugment,
}

impl CoastalContourPlan {
    /// Returns `true` strictly when a real forward shoreline contour is attached.
    pub fn has_attached_route(&self) -> bool {
        self.found
            && !self.at_coast_end
            && !self.is_recovery_turn
            && self.reach_px >= COASTAL_MIN_FORWARD_REACH_PX
    }

    pub fn missing(
        ocean_side: OceanSide,
        ocean_ratio: f64,
        ahead_water_ratio: f64,
        inland_ocean_ratio: f64,
        player_ocean_dist_px: f64,
        obstacle_augment: CoastalObstacleAugment,
    ) -> Self {
        Self {
            ocean_side,
            found: false,
            at_coast_end: false,
            bearing_deg: 0.0,
            preview_bearing_deg: 0.0,
            signed_lateral_px: 0.0,
            nearest_offset_xy: (0.0, 0.0),
            dist_to_lane_px: f64::INFINITY,
            player_ocean_dist_px,
            reach_px: 0.0,
            target_xy: DEFAULT_PLAYER_XY,
            preview_xy: DEFAULT_PLAYER_XY,
            ocean_ratio,
            ahead_water_ratio,
            inland_ocean_ratio,
            is_recovery_turn: false,
            obstacle_augment,
        }
    }
}

fn mask_hud_corners_small(mask: &mut [u8], sw: usize, sh: usize) {
    let clear_rect = |m: &mut [u8], x0: usize, y0: usize, x1: usize, y1: usize| {
        for y in y0.min(sh)..y1.min(sh) {
            let row = &mut m[y * sw..(y + 1) * sw];
            row[x0.min(sw)..x1.min(sw)].fill(0);
        }
    };
    let wf = sw as f64;
    let hf = sh as f64;
    clear_rect(
        mask,
        0,
        0,
        (wf * 190.0 / 1280.0).round() as usize,
        (hf * 115.0 / 720.0).round() as usize,
    );
    clear_rect(
        mask,
        (wf * 0.58).round() as usize,
        0,
        sw,
        (hf * 110.0 / 720.0).round() as usize,
    );
    clear_rect(
        mask,
        (wf * 0.86).round() as usize,
        (hf * 0.72).round() as usize,
        sw,
        sh,
    );
    clear_rect(
        mask,
        0,
        (hf * 0.85).round() as usize,
        (wf * 0.17).round() as usize,
        sh,
    );
}

fn segment_crosses_blocked_small(
    blocked_s: &[u8],
    sw: usize,
    sh: usize,
    a_s: (f64, f64),
    b_s: (f64, f64),
) -> bool {
    let dist = (b_s.0 - a_s.0).hypot(b_s.1 - a_s.1);
    if dist < 6.0 {
        return false;
    }
    let samples = 20usize;
    let mut hits = 0usize;
    for i in 0..=samples {
        let t = 0.16 + 0.70 * (i as f64 / samples as f64);
        let x = (a_s.0 + (b_s.0 - a_s.0) * t).round().clamp(0.0, (sw - 1) as f64) as usize;
        let y = (a_s.1 + (b_s.1 - a_s.1) * t).round().clamp(0.0, (sh - 1) as f64) as usize;
        if blocked_s[y * sw + x] > 0 {
            hits += 1;
        }
    }
    (hits as f64 / (samples + 1) as f64) >= 0.30
}

#[inline]
fn screen_bearing_deg(tx: f64, ty: f64, player_xy: (f64, f64)) -> f64 {
    let dx = tx - player_xy.0;
    let dy = player_xy.1 - ty;
    if dx.abs() < 1e-6 && dy.abs() < 1e-6 {
        0.0
    } else {
        dx.atan2(dy).to_degrees()
    }
}

/// Compute local unit coastline forward tangent `(tx, ty)` at quarter-res `(x, y)` from the
/// land-side Euclidean distance field `dist`, oriented strictly so `ocean_side` stays on the
/// desired flank (`Left` -> inland gradient on right; `Right` -> inland gradient on left).
fn local_contour_forward_tangent(
    dist: &[f32],
    sw: usize,
    sh: usize,
    x: usize,
    y: usize,
    ocean_side: OceanSide,
) -> Option<(f64, f64)> {
    let r = 2usize;
    let xm = x.saturating_sub(r);
    let xp = (x + r).min(sw - 1);
    let ym = y.saturating_sub(r);
    let yp = (y + r).min(sh - 1);
    let gx = f64::from(dist[y * sw + xp] - dist[y * sw + xm]);
    let gy = f64::from(dist[yp * sw + x] - dist[ym * sw + x]);
    let (tx, ty) = match ocean_side {
        OceanSide::Left => (gy, -gx),
        OceanSide::Right => (-gy, gx),
    };
    let norm = tx.hypot(ty);
    if !norm.is_finite() || norm < 0.15 {
        None
    } else {
        Some((tx / norm, ty / norm))
    }
}

/// Directed geodesic BFS over the selected contour component that marches strictly in the
/// forward shoreline direction keeping `ocean_side` on the active flank.
fn directed_contour_bfs(
    labels: &[u32],
    target_label: u32,
    dist_field: &[f32],
    sw: usize,
    sh: usize,
    sx: usize,
    sy: usize,
    ocean_side: OceanSide,
) -> (Vec<f32>, f32) {
    let mut arc_map = vec![-1.0f32; sw * sh];
    if sx >= sw || sy >= sh || labels[sy * sw + sx] != target_label {
        return (arc_map, 0.0);
    }
    let mut queue = VecDeque::with_capacity(256);
    arc_map[sy * sw + sx] = 0.0;
    queue.push_back((sx, sy));

    let nbrs: [(isize, isize, f32, f64, f64); 8] = [
        (-1, 0, 1.0, -1.0, 0.0),
        (1, 0, 1.0, 1.0, 0.0),
        (0, -1, 1.0, 0.0, -1.0),
        (0, 1, 1.0, 0.0, 1.0),
        (-1, -1, 1.4142, -0.70710678, -0.70710678),
        (1, -1, 1.4142, 0.70710678, -0.70710678),
        (-1, 1, 1.4142, -0.70710678, 0.70710678),
        (1, 1, 1.4142, 0.70710678, 0.70710678),
    ];

    let mut max_arc = 0.0f32;
    while let Some((cx, cy)) = queue.pop_front() {
        let cd = arc_map[cy * sw + cx];
        if cd > max_arc {
            max_arc = cd;
        }
        let tangent = local_contour_forward_tangent(dist_field, sw, sh, cx, cy, ocean_side);
        for (dx, dy, weight, ux, uy) in nbrs {
            let nx = cx as isize + dx;
            let ny = cy as isize + dy;
            if nx < 0 || ny < 0 || nx >= sw as isize || ny >= sh as isize {
                continue;
            }
            let nidx = (ny as usize) * sw + (nx as usize);
            if labels[nidx] != target_label {
                continue;
            }
            if let Some((tx, ty)) = tangent {
                let dot = ux * tx + uy * ty;
                // Allow forward steps and mild lateral band crossings, reject backward travel.
                if dot < -0.15 {
                    continue;
                }
            }
            let nd = cd + weight;
            if arc_map[nidx] < 0.0 || nd < arc_map[nidx] {
                arc_map[nidx] = nd;
                queue.push_back((nx as usize, ny as usize));
            }
        }
    }
    (arc_map, max_arc)
}

fn sample_contour_frontier(
    arc_map: &[f32],
    sw: usize,
    sh: usize,
    max_arc_cells: f32,
    target_arc_cells: f32,
) -> Option<(f64, f64)> {
    let target = target_arc_cells.clamp(0.0, max_arc_cells);
    let lo = (target - 2.5).max(0.0);
    let hi = target + 2.5;
    let mut sum_x = 0.0f64;
    let mut sum_y = 0.0f64;
    let mut cnt = 0usize;
    for y in 0..sh {
        let row = &arc_map[y * sw..(y + 1) * sw];
        for (x, &d) in row.iter().enumerate() {
            if d >= 0.0 && d >= lo && d <= hi {
                sum_x += x as f64;
                sum_y += y as f64;
                cnt += 1;
            }
        }
    }
    if cnt == 0 {
        let fallback_lo = (max_arc_cells - 1.5).max(0.0);
        for y in 0..sh {
            let row = &arc_map[y * sw..(y + 1) * sw];
            for (x, &d) in row.iter().enumerate() {
                if d >= fallback_lo {
                    sum_x += x as f64;
                    sum_y += y as f64;
                    cnt += 1;
                }
            }
        }
    }
    if cnt == 0 {
        None
    } else {
        let scale = f64::from(COASTAL_PLAN_DOWNSCALE);
        Some(((sum_x / cnt as f64) * scale, (sum_y / cnt as f64) * scale))
    }
}

fn extract_standoff_band_small(
    land_u8: &[u8],
    dist: &[f32],
    sw: u32,
    sh: u32,
    standoff_px: f64,
    band_half_px: f64,
) -> Option<Vec<u8>> {
    let sw_u = sw as usize;
    let sh_u = sh as usize;
    let scale_f = COASTAL_PLAN_DOWNSCALE as f32;
    let lo = (standoff_px - band_half_px).max(4.0) as f32;
    let hi = (standoff_px + band_half_px) as f32;
    let margin = 3usize;

    let mut band = vec![0u8; sw_u * sh_u];
    let mut count = 0usize;
    for y in margin..sh_u.saturating_sub(margin) {
        let row = y * sw_u;
        for x in margin..sw_u.saturating_sub(margin) {
            let i = row + x;
            let d_px = dist[i] * scale_f;
            if land_u8[i] > 0 && d_px >= lo && d_px <= hi {
                band[i] = 255;
                count += 1;
            }
        }
    }
    if count < 6 {
        return None;
    }
    mask_hud_corners_small(&mut band, sw_u, sh_u);
    let k3 = morph_ellipse_kernel(3, 3).ok()?;
    let closed = morph_close_u8(&band, sw, sh, &k3).ok()?;
    if closed.iter().filter(|&&v| v > 0).count() < 6 {
        None
    } else {
        Some(closed)
    }
}

/// Compute a 2D equidistant coastline Pure Pursuit plan from `seg` using pure-Rust
/// `distance_transform_l2_5x5`, invoking `obstacle_policy` (PR-8b pier bypass seam) before the
/// distance transform.
pub fn plan_coastal_contour_2d(
    seg: &CoastalSegResult,
    ocean_side: OceanSide,
    obstacle_policy: &mut dyn CoastalContourObstaclePolicy,
    opts: CoastalContourOptions,
) -> CoastalContourPlan {
    let expected = (seg.width as usize).saturating_mul(seg.height as usize);
    if seg.width == 0 || seg.height == 0 || seg.ocean_mask.len() != expected {
        return CoastalContourPlan::missing(
            ocean_side,
            0.0,
            0.0,
            0.0,
            f64::INFINITY,
            CoastalObstacleAugment::default(),
        );
    }

    let ocean_ratio = ocean_band_coverage(&seg.ocean_mask, seg.width, seg.height);
    let ahead_water_ratio = ahead_corridor_water_ratio(&seg.ocean_mask, seg.width, seg.height);
    let inland_ocean_ratio =
        inland_half_ocean_ratio(&seg.ocean_mask, seg.width, seg.height, ocean_side);

    let sw = COASTAL_PLAN_W;
    let sh = COASTAL_PLAN_H;
    let sw_u = sw as usize;
    let sh_u = sh as usize;
    let scale = f64::from(COASTAL_PLAN_DOWNSCALE);

    let Ok(oc_raw) = resize_mask_nearest(&seg.ocean_mask, seg.width, seg.height, sw, sh) else {
        return CoastalContourPlan::missing(
            ocean_side,
            ocean_ratio,
            ahead_water_ratio,
            inland_ocean_ratio,
            f64::INFINITY,
            CoastalObstacleAugment::default(),
        );
    };
    let oc_bin: Vec<u8> = oc_raw
        .into_iter()
        .map(|v| if v > 0 { 255 } else { 0 })
        .collect();

    // Keep real ocean components >= COASTAL_MIN_OCEAN_COMPONENT_PX, preferring border-touching sea
    // so isolated inland blue puddles never create closed contour loops.
    let min_oc_s = (COASTAL_MIN_OCEAN_COMPONENT_PX
        / ((COASTAL_PLAN_DOWNSCALE * COASTAL_PLAN_DOWNSCALE) as usize))
        .max(20) as u32;
    let mut border_s = vec![0u8; sw_u * sh_u];
    let mut fallback_s = vec![0u8; sw_u * sh_u];
    let mut border_cells = 0usize;
    let mut fallback_cells = 0usize;
    if let Ok(cc_oc) = connected_components_8(&oc_bin, sw, sh) {
        for st in &cc_oc.stats {
            if st.area < min_oc_s {
                continue;
            }
            let touches_border = st.left <= 1
                || st.top <= 1
                || (st.left + st.width) >= sw.saturating_sub(1)
                || (st.top + st.height) >= sh.saturating_sub(1);
            for y in (st.top as usize)..((st.top + st.height) as usize) {
                let row = y * sw_u;
                for x in (st.left as usize)..((st.left + st.width) as usize) {
                    if cc_oc.labels[row + x] == st.label {
                        fallback_s[row + x] = 255;
                        fallback_cells += 1;
                        if touches_border {
                            border_s[row + x] = 255;
                            border_cells += 1;
                        }
                    }
                }
            }
        }
    }

    let mut blocked_s = if border_cells >= min_oc_s as usize {
        border_s
    } else {
        fallback_s
    };
    let has_ocean = border_cells.max(fallback_cells) >= min_oc_s as usize
        && ocean_ratio >= COASTAL_MIN_ACTIVE_OCEAN_RATIO;

    // Invoke PR-8b pluggable obstacle policy seam BEFORE computing the L2 distance field.
    let augment = obstacle_policy.augment_blocked_mask(seg, ocean_side, &mut blocked_s, sw, sh);
    if !has_ocean && !augment.allow_without_ocean {
        return CoastalContourPlan::missing(
            ocean_side,
            ocean_ratio,
            ahead_water_ratio,
            inland_ocean_ratio,
            f64::INFINITY,
            augment,
        );
    }

    let land_u8: Vec<u8> = blocked_s
        .iter()
        .map(|&v| if v == 0 { 255 } else { 0 })
        .collect();
    let Ok(dist) = distance_transform_l2_5x5(&land_u8, sw, sh) else {
        return CoastalContourPlan::missing(
            ocean_side,
            ocean_ratio,
            ahead_water_ratio,
            inland_ocean_ratio,
            f64::INFINITY,
            augment,
        );
    };

    let px_s = (opts.player_xy.0 / scale)
        .round()
        .clamp(0.0, (sw_u - 1) as f64) as usize;
    let py_s = (opts.player_xy.1 / scale)
        .round()
        .clamp(0.0, (sh_u - 1) as f64) as usize;
    let player_ocean_dist_px = f64::from(dist[py_s * sw_u + px_s]) * scale;

    let d_target = (opts.desired_offset_px + augment.standoff_bonus_px).max(24.0);
    let band_half = opts.band_half_px.max(8.0);
    let band = extract_standoff_band_small(&land_u8, &dist, sw, sh, d_target, band_half).or_else(
        || {
            extract_standoff_band_small(
                &land_u8,
                &dist,
                sw,
                sh,
                (d_target * 0.55).max(16.0),
                band_half,
            )
        },
    );

    let Some(band) = band else {
        let mut miss = CoastalContourPlan::missing(
            ocean_side,
            ocean_ratio,
            ahead_water_ratio,
            inland_ocean_ratio,
            player_ocean_dist_px,
            augment,
        );
        if has_ocean && ahead_water_ratio >= 0.48 {
            miss.at_coast_end = true;
        }
        return miss;
    };

    let Ok(cc_band) = connected_components_8(&band, sw, sh) else {
        return CoastalContourPlan::missing(
            ocean_side,
            ocean_ratio,
            ahead_water_ratio,
            inland_ocean_ratio,
            player_ocean_dist_px,
            augment,
        );
    };

    let mut candidates: Vec<(f64, f64, u32, usize, usize)> = Vec::new();
    for st in &cc_band.stats {
        if st.area < 6 {
            continue;
        }
        let mut best_d = f64::INFINITY;
        let mut best_pt = (0usize, 0usize);
        for y in (st.top as usize)..((st.top + st.height) as usize) {
            let row = &cc_band.labels[y * sw_u..(y + 1) * sw_u];
            for x in (st.left as usize)..((st.left + st.width) as usize) {
                if row[x] == st.label {
                    let d = ((x as f64) - (px_s as f64))
                        .hypot((y as f64) - (py_s as f64))
                        * scale;
                    if d < best_d {
                        best_d = d;
                        best_pt = (x, y);
                    }
                }
            }
        }
        if best_d > COASTAL_MAX_ATTACH_DIST_PX {
            continue;
        }
        let crosses = segment_crosses_blocked_small(
            &blocked_s,
            sw_u,
            sh_u,
            (px_s as f64, py_s as f64),
            (best_pt.0 as f64, best_pt.1 as f64),
        );
        let penalty = if crosses { 220.0 } else { 0.0 } + if st.area < 16 { 90.0 } else { 0.0 };
        candidates.push((best_d + penalty, best_d, st.label, best_pt.0, best_pt.1));
    }
    candidates.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));

    let Some(&(_score, dmin, lbl, sx, sy)) = candidates.first() else {
        let mut miss = CoastalContourPlan::missing(
            ocean_side,
            ocean_ratio,
            ahead_water_ratio,
            inland_ocean_ratio,
            player_ocean_dist_px,
            augment,
        );
        if has_ocean && ahead_water_ratio >= 0.48 {
            miss.at_coast_end = true;
        }
        return miss;
    };

    let (arc_map, max_arc_cells) =
        directed_contour_bfs(&cc_band.labels, lbl, &dist, sw_u, sh_u, sx, sy, ocean_side);
    let reach_px = f64::from(max_arc_cells) * scale;
    let dist_to_lane_px = (dmin - band_half).max(0.0);
    let seed_x = (sx as f64) * scale;
    let seed_y = (sy as f64) * scale;
    let nearest_offset_xy = (seed_x - opts.player_xy.0, seed_y - opts.player_xy.1);
    let signed_lateral_px = nearest_offset_xy.0;

    let base_look = augment.lookahead_override_px.unwrap_or(opts.lookahead_px);
    let eff_look_px = (base_look - 0.35 * (dist_to_lane_px - 100.0).max(0.0)).max(95.0);
    let near_xy = sample_contour_frontier(
        &arc_map,
        sw_u,
        sh_u,
        max_arc_cells,
        (eff_look_px / scale) as f32,
    )
    .unwrap_or((seed_x, seed_y));
    let far_xy = sample_contour_frontier(
        &arc_map,
        sw_u,
        sh_u,
        max_arc_cells,
        (opts.preview_px.max(eff_look_px) / scale) as f32,
    )
    .unwrap_or(near_xy);

    let bearing_deg = screen_bearing_deg(near_xy.0, near_xy.1, opts.player_xy);
    let preview_bearing_deg = screen_bearing_deg(far_xy.0, far_xy.1, opts.player_xy);
    let inland_blocked_ratio = inland_half_ocean_ratio(&blocked_s, sw, sh, ocean_side);
    // An inland pier detour is only considered open when the near contour still progresses
    // forward/inland (`|bearing| < 120°`, not doubling back behind the player) AND the merged
    // ocean+pier blocked mask leaves the inland half open.
    let pier_inland_detour_open = augment.obstacle_active
        && reach_px >= COASTAL_MIN_FORWARD_REACH_PX
        && bearing_deg.abs() < 120.0
        && inland_blocked_ratio < COASTAL_TURNAROUND_MAX_INLAND_OCEAN_RATIO;
    let hairpin_dead_end = ahead_water_ratio >= 0.45
        && (bearing_deg.abs() >= 120.0
            || (preview_bearing_deg.abs() >= 130.0
                && inland_ocean_ratio.max(inland_blocked_ratio) >= 0.25));
    let at_coast_end = reach_px < COASTAL_MIN_FORWARD_REACH_PX
        || (ahead_water_ratio >= 0.48 && reach_px < 95.0 && !pier_inland_detour_open)
        || hairpin_dead_end;

    CoastalContourPlan {
        ocean_side,
        found: true,
        at_coast_end,
        bearing_deg,
        preview_bearing_deg,
        signed_lateral_px,
        nearest_offset_xy,
        dist_to_lane_px,
        player_ocean_dist_px,
        reach_px,
        target_xy: near_xy,
        preview_xy: far_xy,
        ocean_ratio,
        ahead_water_ratio,
        inland_ocean_ratio,
        is_recovery_turn: false,
        obstacle_augment: augment,
    }
}

// ===========================================================================
// 4. Walk-Only Keys, Steering Law & Directional-Projection Stall Detection
// ===========================================================================

/// Build a strictly walk-only [`HeldInputs`] set (`WASD` only — ZERO `LShift` / mouse buttons).
pub fn coastal_walk_only_held_inputs(keys: &[LogicalKey]) -> HeldInputs {
    let mut held = HeldInputs::empty();
    for &key in keys {
        if matches!(
            key,
            LogicalKey::MoveForward
                | LogicalKey::MoveBackward
                | LogicalKey::MoveLeft
                | LogicalKey::MoveRight
        ) {
            held.keys.insert(key);
        }
    }
    held
}

/// Convert `WASD` keys into a unit ground-plane direction vector `(vx, vy)`
/// (`MoveForward` -> `(0, -1)`, `MoveRight` -> `(+1, 0)`).
pub fn coastal_walk_keys_unit_vector(keys: &[LogicalKey]) -> (f64, f64) {
    let mut vx = 0.0f64;
    let mut vy = 0.0f64;
    for &k in keys {
        match k {
            LogicalKey::MoveLeft => vx -= 1.0,
            LogicalKey::MoveRight => vx += 1.0,
            LogicalKey::MoveForward => vy -= 1.0,
            LogicalKey::MoveBackward => vy += 1.0,
            _ => {}
        }
    }
    let norm = vx.hypot(vy);
    if norm > 1e-6 {
        (vx / norm, vy / norm)
    } else {
        (0.0, 0.0)
    }
}

/// Invert a `WASD` key set for reversing displacement during shore return.
pub fn invert_coastal_walk_keys(keys: &[LogicalKey]) -> Vec<LogicalKey> {
    keys.iter()
        .filter_map(|&k| match k {
            LogicalKey::MoveForward => Some(LogicalKey::MoveBackward),
            LogicalKey::MoveBackward => Some(LogicalKey::MoveForward),
            LogicalKey::MoveLeft => Some(LogicalKey::MoveRight),
            LogicalKey::MoveRight => Some(LogicalKey::MoveLeft),
            _ => None,
        })
        .collect()
}

/// Map `bearing_deg` and lateral contour offset into pure walk-only `WASD` keys.
pub fn bearing_to_coastal_walk_keys(bearing_deg: f64, signed_lateral_px: f64) -> Vec<LogicalKey> {
    let mut keys = vec![LogicalKey::MoveForward];
    if bearing_deg <= -COASTAL_DIAGONAL_WALK_BEARING_DEG {
        keys.push(LogicalKey::MoveLeft);
    } else if bearing_deg >= COASTAL_DIAGONAL_WALK_BEARING_DEG {
        keys.push(LogicalKey::MoveRight);
    } else if signed_lateral_px <= -COASTAL_LATERAL_TRIM_DEADBAND_PX {
        keys.push(LogicalKey::MoveLeft);
    } else if signed_lateral_px >= COASTAL_LATERAL_TRIM_DEADBAND_PX {
        keys.push(LogicalKey::MoveRight);
    }
    keys
}

/// Pure 2D contour steering law returning `(need_pivot, yaw_dx)` (aligned with
/// `coastal_fishing.py::_contour_2d_steer_step`, strictly bounded within `MAX_MOVE_REL_DX`).
pub fn contour_2d_steer_step(bearing_deg: f64, last_bearing_deg: f64) -> (bool, i32) {
    if !bearing_deg.is_finite() {
        return (false, 0);
    }
    let prev = if last_bearing_deg.is_finite() {
        last_bearing_deg
    } else {
        0.0
    };
    if bearing_deg.abs() > COASTAL_PIVOT_BEARING_DEG {
        let raw = (bearing_deg * COASTAL_PIVOT_GAIN_PX_PER_DEG).round() as i32;
        let mag = raw
            .abs()
            .clamp(COASTAL_PIVOT_MIN_DX, COASTAL_PIVOT_MAX_DX.min(MAX_MOVE_REL_DX));
        let dx = if raw < 0 { -mag } else { mag };
        return (true, dx);
    }
    if bearing_deg.abs() <= COASTAL_STEER_DEADBAND_DEG {
        return (false, 0);
    }
    let (gain, cap) = if prev * bearing_deg < 0.0 && prev.abs() < 35.0 {
        (2.0, 155)
    } else if bearing_deg.abs() >= 16.0 && prev * bearing_deg > 0.0 {
        (3.6, 195)
    } else {
        (2.6, 155)
    };
    let dx = ((bearing_deg * gain).round() as i32).clamp(-cap, cap);
    (false, if dx.abs() >= 12 { dx } else { 0 })
}

/// Result of projecting measured phase-correlation visual shift onto commanded walk direction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MotionAssessment {
    /// Phase correlation was too weak / textureless to judge motion (NOT treated as a stall).
    Unmeasurable,
    /// Visual shift confirmed real movement along the commanded direction.
    Progressed {
        total_shift_px: f64,
        expected_proj_px: f64,
        shift_px: (f64, f64),
    },
    /// Visual shift confirmed stagnation or pure wall-sliding perpendicular to commanded travel.
    Stalled {
        total_shift_px: f64,
        expected_proj_px: f64,
        shift_px: (f64, f64),
    },
}

/// Project measured visual shift `(dx, dy)` onto the expected world-scroll direction `(-vx, -vy)`
/// produced by holding `keys` (`MoveForward` -> world scrolls down `(0, +1)`).
///
/// Explicitly distinguishes `None` ([`MotionAssessment::Unmeasurable`]) from confirmed stagnation
/// or sideways wall-sliding ([`MotionAssessment::Stalled`]).
pub fn evaluate_walk_progress(
    keys: &[LogicalKey],
    shift_px: Option<(f64, f64)>,
    min_shift_px: f64,
) -> MotionAssessment {
    let Some((dx, dy)) = shift_px else {
        return MotionAssessment::Unmeasurable;
    };
    if !dx.is_finite() || !dy.is_finite() {
        return MotionAssessment::Unmeasurable;
    }
    let (vx, vy) = coastal_walk_keys_unit_vector(keys);
    let total_shift_px = dx.hypot(dy);
    if vx == 0.0 && vy == 0.0 {
        return MotionAssessment::Unmeasurable;
    }
    // World scenery scrolls opposite to character motion direction `(-vx, -vy)`.
    let expected_proj_px = dx * (-vx) + dy * (-vy);
    let thr = min_shift_px.max(1.0);
    if total_shift_px < thr || expected_proj_px < thr * 0.5 {
        MotionAssessment::Stalled {
            total_shift_px,
            expected_proj_px,
            shift_px: (dx, dy),
        }
    } else {
        MotionAssessment::Progressed {
            total_shift_px,
            expected_proj_px,
            shift_px: (dx, dy),
        }
    }
}

fn phase_correlate_roi(
    prev: &BgrImage,
    cur: &BgrImage,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    mask_center_player: bool,
) -> Option<(f64, f64)> {
    let w = prev.width();
    let h = prev.height();
    let cw = x1.saturating_sub(x0);
    let ch = y1.saturating_sub(y0);
    if cw < 32 || ch < 32 {
        return None;
    }
    const PATCH_W: u32 = 160;
    const PATCH_H: u32 = 96;

    let prep = |img: &BgrImage| -> Option<Vec<f32>> {
        let mut crop_bgr = Vec::with_capacity((cw * ch * 3) as usize);
        let src = img.data();
        let stride = (w as usize) * 3;
        for y in y0..y1 {
            let start = (y as usize) * stride + (x0 as usize) * 3;
            crop_bgr.extend_from_slice(&src[start..start + (cw as usize) * 3]);
        }
        let small = resize_bgr_area(&crop_bgr, cw, ch, PATCH_W, PATCH_H).ok()?;
        let data = small.data();
        let n = (PATCH_W * PATCH_H) as usize;
        let mut gray = Vec::with_capacity(n);
        let mut sum = 0.0f64;
        for px in data.chunks_exact(3) {
            let g = 0.114 * f64::from(px[0]) + 0.587 * f64::from(px[1]) + 0.299 * f64::from(px[2]);
            sum += g;
            gray.push(g as f32);
        }
        let mean = (sum / (n as f64)) as f32;
        if mask_center_player {
            let pw = PATCH_W as usize;
            for y in 34..74 {
                let row = &mut gray[y * pw..(y + 1) * pw];
                row[64..96].fill(mean);
            }
        }
        Some(gray)
    };

    let p1 = prep(prev)?;
    let p2 = prep(cur)?;
    let pc = phase_correlate_hann(&p1, &p2, PATCH_W, PATCH_H).ok()?;
    if !pc.shift_x.is_finite() || !pc.shift_y.is_finite() || pc.response < 0.05 {
        return None;
    }
    let scale_x = (f64::from(cw) / f64::from(PATCH_W)) * (f64::from(REF_WIDTH) / f64::from(w));
    let scale_y = (f64::from(ch) / f64::from(PATCH_H)) * (f64::from(REF_HEIGHT) / f64::from(h));
    Some((pc.shift_x * scale_x, pc.shift_y * scale_y))
}

/// Measure signed world visual shift `(dx, dy)` in canonical `1280×720` pixels between two
/// consecutive coastal frames via pure-Rust 2D Hann-windowed `phase_correlate_hann`.
///
/// Prefers the inland half opposite `ocean_side` so animated surf caustics do not mask real rock
/// stalls; falls back to the player-masked central band if the inland half is textureless, and
/// returns `None` when correlation response is below `0.05`.
pub fn measure_coastal_ground_shift_px(
    prev: &BgrImage,
    cur: &BgrImage,
    ocean_side: Option<OceanSide>,
) -> Option<(f64, f64)> {
    if prev.width() != cur.width()
        || prev.height() != cur.height()
        || prev.width() < 64
        || prev.height() < 64
    {
        return None;
    }
    let w = prev.width();
    let h = prev.height();
    let sx = |x_ref: f64| -> u32 {
        ((f64::from(w) * x_ref / f64::from(REF_WIDTH)).round() as u32).min(w)
    };
    let sy = |y_ref: f64| -> u32 {
        ((f64::from(h) * y_ref / f64::from(REF_HEIGHT)).round() as u32).min(h)
    };

    let y0 = sy(120.0);
    let y1 = sy(560.0);
    if let Some(side) = ocean_side {
        let (x0, x1) = match side {
            OceanSide::Left => (sx(680.0), sx(1150.0)),
            OceanSide::Right => (sx(130.0), sx(600.0)),
        };
        if let Some(shift) = phase_correlate_roi(prev, cur, x0, y0, x1, y1, false) {
            return Some(shift);
        }
    }

    phase_correlate_roi(prev, cur, sx(200.0), y0, sx(1080.0), y1, true)
}

// ===========================================================================
// 5. Stateful Coastal Patrol Controller (`contour_2d` + Sidestep + Turnaround)
// ===========================================================================

/// Configuration for [`CoastalPatrolController`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CoastalPatrolConfig {
    pub contour: CoastalContourOptions,
    /// Duration of one patrol walk pulse (ms).
    pub walk_pulse_ms: u64,
    /// Settle duration after an in-place pivot, search sweep, or turnaround step (ms).
    pub pivot_settle_ms: u64,
    /// Consecutive confirmed directional stalls before attempting a rock sidestep or turnaround.
    pub stall_confirm_ticks: usize,
    /// Minimum visual ground shift (720p px) counted as real walking progress.
    pub stall_min_shift_px: f64,
    /// Maximum Walk-Only inland sidestep attempts before escalating to 180° turnaround.
    pub max_sidestep_attempts: usize,
    /// Maximum inland-strafe + forward-probe steps executed inside a single sidestep maneuver.
    pub sidestep_max_steps: usize,
    /// Duration of each inland/forward walk pulse inside sidestep (ms).
    pub sidestep_pulse_ms: u64,
    /// Minimum ocean coverage required to allow inland sidestep (prevents drifting inland).
    pub sidestep_min_ocean_ratio: f64,
    /// Consecutive coast-end frames before triggering a 180° turnaround.
    pub coast_end_confirm_ticks: usize,
    /// Consecutive lost-coast search ticks before escalating to a 180° turnaround.
    pub lost_coast_turnaround_ticks: usize,
    /// Maximum consecutive in-place `Pivot` commands without walking progress before escalating
    /// to a bounded 180° turnaround.
    pub max_consecutive_pivots: usize,
    /// Maximum consecutive in-place recovery ticks across ANY mix of `Pivot` and `SearchSweep`
    /// without walking progress before escalating to a bounded 180° turnaround.
    pub max_consecutive_no_walk_ticks: usize,
    /// Consecutive `Unmeasurable` walk ticks after an `Unconfirmed` sidestep before emitting a
    /// bounded camera reframe (`SearchSweep`) seeking textured ground.
    pub post_sidestep_unmeasurable_reframe_ticks: usize,
    /// Maximum bounded reframe attempts while remaining continuously `Unmeasurable` after an
    /// `Unconfirmed` sidestep before failing closed via `SafetyStopUnmeasurable`.
    pub max_unmeasurable_reframe_attempts: usize,
    /// Per-step yaw increment during bounded 180° turnaround (`move_rel` dx).
    pub turnaround_step_dx: i32,
    /// Minimum cumulative yaw before checking reverse coastline lock during turnaround.
    pub turnaround_min_dx: i32,
    /// Hard upper bound on cumulative yaw during a single turnaround (last step clipped to budget).
    pub turnaround_max_dx: i32,
}

impl Default for CoastalPatrolConfig {
    fn default() -> Self {
        Self {
            contour: CoastalContourOptions::default(),
            walk_pulse_ms: 160,
            pivot_settle_ms: 80,
            stall_confirm_ticks: 2,
            stall_min_shift_px: COASTAL_DEFAULT_STALL_SHIFT_PX,
            max_sidestep_attempts: 2,
            sidestep_max_steps: 2,
            sidestep_pulse_ms: 180,
            sidestep_min_ocean_ratio: 0.06,
            coast_end_confirm_ticks: 2,
            lost_coast_turnaround_ticks: 4,
            max_consecutive_pivots: COASTAL_MAX_CONSECUTIVE_PIVOTS,
            max_consecutive_no_walk_ticks: COASTAL_MAX_CONSECUTIVE_NO_WALK_TICKS,
            post_sidestep_unmeasurable_reframe_ticks:
                COASTAL_POST_SIDESTEP_UNMEASURABLE_REFRAME_TICKS,
            max_unmeasurable_reframe_attempts: COASTAL_MAX_UNMEASURABLE_REFRAME_ATTEMPTS,
            turnaround_step_dx: COASTAL_TURNAROUND_STEP_DX,
            turnaround_min_dx: COASTAL_TURNAROUND_MIN_DX,
            turnaround_max_dx: COASTAL_TURNAROUND_MAX_DX,
        }
    }
}

/// Walk-only patrol command emitted by [`CoastalPatrolController`].
///
/// Strictly enforces User Decision Q6 (Walk-Only): ZERO `LShift`, ZERO right-mouse sprint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CoastalPatrolCommand {
    /// Walk forward/diagonally with `WASD` and optional bounded relative yaw trim.
    Walk {
        keys: Vec<LogicalKey>,
        yaw_dx: i32,
        pulse_ms: u64,
    },
    /// Stop walking and rotate camera horizontally in place (`move_rel`, zero `MoveAbs`).
    Pivot {
        yaw_dx: i32,
        settle_ms: u64,
    },
    /// Execute a bounded Walk-Only inland rock sidestep + forward probe.
    Sidestep {
        inland_key: LogicalKey,
        max_steps: usize,
        pulse_ms: u64,
        settle_ms: u64,
    },
    /// Execute a bounded, interruptible segmented 180° turnaround (last step clipped to budget).
    /// Callers MUST visually confirm the reverse coastline and opposite [`OceanSide`] before
    /// invoking [`CoastalPatrolController::commit_turnaround`]`(true)`.
    Turnaround {
        turn_sign: i32,
        step_dx: i32,
        min_total_dx: i32,
        max_total_dx: i32,
        settle_ms: u64,
    },
    /// Rotate camera in place to reacquire ocean/coastline when coverage is insufficient.
    SearchSweep {
        yaw_dx: i32,
        settle_ms: u64,
    },
    /// Bounded post-sidestep low-texture recovery budget exhausted without confirming progress or
    /// a textured stall; caller must release inputs and return `RuntimeError::SafetyStop` instead
    /// of looping infinitely or blindly triggering a 180° turnaround.
    SafetyStopUnmeasurable {
        reframe_attempts: usize,
        unmeasurable_ticks: usize,
    },
}

/// Stateful coastal shoreline patrol controller integrating `OceanSide` tracking, `contour_2d`
/// Pure Pursuit, directional-projection stall recovery (inland sidestep), and cliff/beach-end
/// 180° turnaround.
#[derive(Debug, Clone)]
pub struct CoastalPatrolController {
    cfg: CoastalPatrolConfig,
    ocean_side: Option<OceanSide>,
    last_bearing_deg: f64,
    stall_streak: usize,
    sidestep_attempts: usize,
    coast_end_streak: usize,
    lost_coast_streak: usize,
    pivot_streak: usize,
    no_walk_recovery_ticks: usize,
    post_sidestep_unmeasurable_watch: bool,
    post_sidestep_unmeasurable_ticks: usize,
    unmeasurable_reframe_attempts: usize,
    search_step_idx: usize,
    sidestep_count: u32,
    turnaround_count: u32,
}

impl CoastalPatrolController {
    pub fn new(cfg: CoastalPatrolConfig) -> Self {
        Self {
            cfg,
            ocean_side: None,
            last_bearing_deg: 0.0,
            stall_streak: 0,
            sidestep_attempts: 0,
            coast_end_streak: 0,
            lost_coast_streak: 0,
            pivot_streak: 0,
            no_walk_recovery_ticks: 0,
            post_sidestep_unmeasurable_watch: false,
            post_sidestep_unmeasurable_ticks: 0,
            unmeasurable_reframe_attempts: 0,
            search_step_idx: 0,
            sidestep_count: 0,
            turnaround_count: 0,
        }
    }

    pub const fn config(&self) -> &CoastalPatrolConfig {
        &self.cfg
    }

    pub const fn ocean_side(&self) -> Option<OceanSide> {
        self.ocean_side
    }

    pub fn set_ocean_side(&mut self, side: OceanSide) {
        self.ocean_side = Some(side);
    }

    pub const fn stall_streak(&self) -> usize {
        self.stall_streak
    }

    pub const fn sidestep_count(&self) -> u32 {
        self.sidestep_count
    }

    pub const fn turnaround_count(&self) -> u32 {
        self.turnaround_count
    }

    /// Reset transient search/stall streaks (e.g. after returning from a catch).
    pub fn reset_transient_streaks(&mut self) {
        self.stall_streak = 0;
        self.coast_end_streak = 0;
        self.lost_coast_streak = 0;
        self.pivot_streak = 0;
        self.no_walk_recovery_ticks = 0;
        self.post_sidestep_unmeasurable_watch = false;
        self.post_sidestep_unmeasurable_ticks = 0;
        self.unmeasurable_reframe_attempts = 0;
        self.search_step_idx = 0;
        self.last_bearing_deg = 0.0;
    }

    /// Update stall state using directional projection of `shift_px` onto `walk_keys`.
    ///
    /// Unmeasurable frames (`None`) break any consecutive stall streak and NEVER increment
    /// `stall_streak`. When watching a post-sidestep `Unconfirmed` low-texture state (R1-4),
    /// consecutive unmeasurable walk ticks are counted against a bounded reframe/safety-stop
    /// budget and cleared immediately once real `Progressed` or `Stalled` evidence returns.
    pub fn observe_walk_motion(
        &mut self,
        walk_keys: &[LogicalKey],
        shift_px: Option<(f64, f64)>,
    ) -> MotionAssessment {
        let assessment = evaluate_walk_progress(walk_keys, shift_px, self.cfg.stall_min_shift_px);
        match assessment {
            MotionAssessment::Progressed { .. } => {
                self.stall_streak = 0;
                self.sidestep_attempts = 0;
                self.pivot_streak = 0;
                self.no_walk_recovery_ticks = 0;
                self.post_sidestep_unmeasurable_watch = false;
                self.post_sidestep_unmeasurable_ticks = 0;
                self.unmeasurable_reframe_attempts = 0;
            }
            MotionAssessment::Stalled { .. } => {
                // R2-2: An isolated unconfirmed `Stalled` (`stall_streak < stall_confirm_ticks`)
                // MUST NOT clear `post_sidestep_unmeasurable_watch` or its recovery budget; only
                // real `Progressed` or formally entering stall recovery in `decide_command` clears
                // the low-texture guard.
                self.stall_streak = self.stall_streak.saturating_add(1);
            }
            MotionAssessment::Unmeasurable => {
                self.stall_streak = 0;
                if self.post_sidestep_unmeasurable_watch {
                    self.post_sidestep_unmeasurable_ticks =
                        self.post_sidestep_unmeasurable_ticks.saturating_add(1);
                }
            }
        }
        assessment
    }

    /// Record whether a rock sidestep maneuver definitely cleared or was blocked by the obstacle.
    pub fn note_sidestep_result(&mut self, cleared: bool) {
        self.sidestep_count = self.sidestep_count.saturating_add(1);
        self.stall_streak = 0;
        self.post_sidestep_unmeasurable_watch = false;
        self.post_sidestep_unmeasurable_ticks = 0;
        self.unmeasurable_reframe_attempts = 0;
        if cleared {
            self.sidestep_attempts = 0;
        }
    }

    /// Record a bounded sidestep whose forward probes were purely low-texture `Unmeasurable`
    /// without confirming either `Progressed` or `Stalled` (R1-4). Arms a bounded post-sidestep
    /// unmeasurable recovery watch so genuine rock deadlocks on textureless sand cannot patrol
    /// forever while avoiding blind 180° turnarounds.
    pub fn note_sidestep_unconfirmed(&mut self) {
        self.sidestep_count = self.sidestep_count.saturating_add(1);
        self.stall_streak = 0;
        self.post_sidestep_unmeasurable_watch = true;
        self.post_sidestep_unmeasurable_ticks = 0;
        self.unmeasurable_reframe_attempts = 0;
    }

    /// Detect initial [`OceanSide`] if unset, then plan `contour_2d` for the current frame.
    ///
    /// Returns `None` if `ocean_side` is still unknown (ocean coverage below guardrail) so the
    /// runner executes a bounded recovery sweep instead of blind walking.
    pub fn plan_frame(
        &mut self,
        seg: &CoastalSegResult,
        obstacle_policy: &mut dyn CoastalContourObstaclePolicy,
    ) -> Option<CoastalContourPlan> {
        let side = match self.ocean_side {
            Some(s) => s,
            None => {
                let detected = detect_ocean_side(seg)?;
                self.ocean_side = Some(detected);
                detected
            }
        };
        Some(plan_coastal_contour_2d(
            seg,
            side,
            obstacle_policy,
            self.cfg.contour,
        ))
    }

    /// Decide the next recovery sweep when [`OceanSide`] has not yet been established.
    pub fn decide_initial_search_sweep(&mut self) -> CoastalPatrolCommand {
        self.next_search_sweep(1)
    }

    /// Translate a single-frame [`CoastalContourPlan`] into a Walk-Only [`CoastalPatrolCommand`].
    pub fn decide_command(&mut self, plan: &CoastalContourPlan) -> CoastalPatrolCommand {
        let side = plan.ocean_side;

        // 1. Confirmed directional stall -> attempt bounded inland rock sidestep or escalate to 180° turnaround.
        if self.stall_streak >= self.cfg.stall_confirm_ticks.max(1) {
            self.stall_streak = 0;
            self.pivot_streak = 0;
            self.no_walk_recovery_ticks = 0;
            self.post_sidestep_unmeasurable_watch = false;
            self.post_sidestep_unmeasurable_ticks = 0;
            self.unmeasurable_reframe_attempts = 0;
            let solid_land_deadend = plan.at_coast_end
                || (plan.ahead_water_ratio < 0.15
                    && plan.player_ocean_dist_px.is_finite()
                    && plan.player_ocean_dist_px >= COASTAL_SOLID_LAND_DEADEND_DIST_PX);
            let allow_sidestep = self.sidestep_attempts < self.cfg.max_sidestep_attempts
                && plan.ocean_ratio >= self.cfg.sidestep_min_ocean_ratio
                && !solid_land_deadend
                && self.cfg.sidestep_max_steps > 0;
            if allow_sidestep {
                self.sidestep_attempts = self.sidestep_attempts.saturating_add(1);
                return CoastalPatrolCommand::Sidestep {
                    inland_key: side.inland_walk_key(),
                    max_steps: self.cfg.sidestep_max_steps,
                    pulse_ms: self.cfg.sidestep_pulse_ms,
                    settle_ms: self.cfg.pivot_settle_ms,
                };
            }
            return self.make_turnaround_command(side);
        }

        // 2. Coastline end / cliff dead-end confirmation.
        if plan.at_coast_end {
            self.pivot_streak = 0;
            self.coast_end_streak = self.coast_end_streak.saturating_add(1);
            if self.coast_end_streak >= self.cfg.coast_end_confirm_ticks.max(1) {
                self.no_walk_recovery_ticks = 0;
                return self.make_turnaround_command(side);
            }
            return self.emit_bounded_search_sweep(side, side.inland_sign());
        }
        self.coast_end_streak = 0;

        // 3. Lost coast / insufficient ocean coverage guardrail.
        let ocean_ok = plan.ocean_ratio >= COASTAL_MIN_ACTIVE_OCEAN_RATIO
            || plan.obstacle_augment.allow_without_ocean;
        if !plan.found || !ocean_ok {
            self.pivot_streak = 0;
            self.lost_coast_streak = self.lost_coast_streak.saturating_add(1);
            if self.lost_coast_streak >= self.cfg.lost_coast_turnaround_ticks.max(1) {
                self.no_walk_recovery_ticks = 0;
                return self.make_turnaround_command(side);
            }
            return self.emit_bounded_search_sweep(side, side.seaward_sign());
        }
        self.lost_coast_streak = 0;
        self.search_step_idx = 0;

        // 3b. Bounded recovery for persistent low-texture `Unmeasurable` patrol after an
        //     `Unconfirmed` sidestep (R1-4): attempt a bounded number of camera reframes seeking
        //     textured landmarks, then fail closed via `SafetyStopUnmeasurable` rather than
        //     patrolling forever or blindly flipping 180° on low-texture evidence.
        if self.post_sidestep_unmeasurable_watch {
            let reframe_every = self.cfg.post_sidestep_unmeasurable_reframe_ticks.max(1);
            if self.post_sidestep_unmeasurable_ticks >= reframe_every {
                let max_reframes = self.cfg.max_unmeasurable_reframe_attempts;
                if self.unmeasurable_reframe_attempts >= max_reframes {
                    let total_unmeasurable = self
                        .unmeasurable_reframe_attempts
                        .saturating_mul(reframe_every)
                        .saturating_add(self.post_sidestep_unmeasurable_ticks);
                    let attempts = self.unmeasurable_reframe_attempts;
                    self.post_sidestep_unmeasurable_watch = false;
                    self.post_sidestep_unmeasurable_ticks = 0;
                    self.unmeasurable_reframe_attempts = 0;
                    return CoastalPatrolCommand::SafetyStopUnmeasurable {
                        reframe_attempts: attempts,
                        unmeasurable_ticks: total_unmeasurable,
                    };
                }
                self.unmeasurable_reframe_attempts =
                    self.unmeasurable_reframe_attempts.saturating_add(1);
                self.post_sidestep_unmeasurable_ticks = 0;
                return self.next_search_sweep(side.inland_sign());
            }
        }

        // 4. Deep ocean directly blocking forward corridor -> stop walking and pivot inland
        //    (bounded across both consecutive Pivots and interleaved Pivot/SearchSweep ticks).
        if plan.ahead_water_ratio >= 0.45 {
            self.last_bearing_deg = f64::from(side.inland_sign()) * 65.0;
            return self.emit_bounded_pivot(side, side.inland_sign() * 220);
        }

        // 5. `contour_2d` Pure Pursuit steering (pivot on sharp bends, else walk-only + bounded yaw).
        let (need_pivot, yaw_dx) = contour_2d_steer_step(plan.bearing_deg, self.last_bearing_deg);
        self.last_bearing_deg = plan.bearing_deg;
        if need_pivot {
            self.emit_bounded_pivot(side, yaw_dx)
        } else {
            self.pivot_streak = 0;
            self.no_walk_recovery_ticks = 0;
            let keys = bearing_to_coastal_walk_keys(plan.bearing_deg, plan.signed_lateral_px);
            CoastalPatrolCommand::Walk {
                keys,
                yaw_dx,
                pulse_ms: self.cfg.walk_pulse_ms,
            }
        }
    }

    fn emit_bounded_pivot(&mut self, side: OceanSide, yaw_dx: i32) -> CoastalPatrolCommand {
        let pivot_cap = self.cfg.max_consecutive_pivots.max(1);
        let no_walk_cap = self.cfg.max_consecutive_no_walk_ticks.max(1);
        if self.pivot_streak >= pivot_cap || self.no_walk_recovery_ticks >= no_walk_cap {
            self.pivot_streak = 0;
            self.no_walk_recovery_ticks = 0;
            return self.make_turnaround_command(side);
        }
        self.pivot_streak = self.pivot_streak.saturating_add(1);
        self.no_walk_recovery_ticks = self.no_walk_recovery_ticks.saturating_add(1);
        CoastalPatrolCommand::Pivot {
            yaw_dx,
            settle_ms: self.cfg.pivot_settle_ms,
        }
    }

    fn emit_bounded_search_sweep(
        &mut self,
        side: OceanSide,
        base_sign: i32,
    ) -> CoastalPatrolCommand {
        let no_walk_cap = self.cfg.max_consecutive_no_walk_ticks.max(1);
        if self.no_walk_recovery_ticks >= no_walk_cap {
            self.pivot_streak = 0;
            self.no_walk_recovery_ticks = 0;
            return self.make_turnaround_command(side);
        }
        self.no_walk_recovery_ticks = self.no_walk_recovery_ticks.saturating_add(1);
        self.next_search_sweep(base_sign)
    }

    /// Build a bounded turnaround command sweeping seaward across open water (`side.seaward_sign()`,
    /// aligned with MaaPetit `coastal_fishing.py:2676`: `-1` when ocean is on the left, `+1` when
    /// on the right) until the opposite coastline locks, avoiding inland cliff/wall camera wedges.
    /// Does NOT mutate `ocean_side` or `turnaround_count` until [`Self::commit_turnaround`]`(true)`.
    pub fn make_turnaround_command(&self, side: OceanSide) -> CoastalPatrolCommand {
        CoastalPatrolCommand::Turnaround {
            turn_sign: side.seaward_sign(),
            step_dx: self.cfg.turnaround_step_dx,
            min_total_dx: self.cfg.turnaround_min_dx,
            max_total_dx: self.cfg.turnaround_max_dx,
            settle_ms: self.cfg.pivot_settle_ms,
        }
    }

    /// Visually verify whether `seg` confirms the reverse coastline with ocean firmly on the
    /// opposite flank (`old_side.opposite()`), safe inland ocean ratio, clear forward corridor,
    /// and an attached forward `contour_2d` track.
    pub fn is_turnaround_locked(
        &self,
        seg: &CoastalSegResult,
        old_side: OceanSide,
        obstacle_policy: &mut dyn CoastalContourObstaclePolicy,
    ) -> bool {
        let expected_side = old_side.opposite();
        if detect_ocean_side(seg) != Some(expected_side) {
            return false;
        }
        let ocean_ratio = ocean_band_coverage(&seg.ocean_mask, seg.width, seg.height);
        if ocean_ratio < COASTAL_TURNAROUND_MIN_OCEAN_RATIO {
            return false;
        }
        let inland_ratio =
            inland_half_ocean_ratio(&seg.ocean_mask, seg.width, seg.height, expected_side);
        if inland_ratio >= COASTAL_TURNAROUND_MAX_INLAND_OCEAN_RATIO {
            return false;
        }
        let ahead_water = ahead_corridor_water_ratio(&seg.ocean_mask, seg.width, seg.height);
        if ahead_water > COASTAL_TURNAROUND_MAX_AHEAD_WATER {
            return false;
        }
        let plan = plan_coastal_contour_2d(seg, expected_side, obstacle_policy, self.cfg.contour);
        plan.has_attached_route()
            && plan.reach_px >= COASTAL_TURNAROUND_LOCK_REACH_PX
            && plan.bearing_deg.abs() <= COASTAL_TURNAROUND_LOCK_BEARING_DEG
    }

    /// Commit or discard a turnaround attempt AFTER visual verification completes.
    ///
    /// ONLY when `confirmed == true` are `ocean_side` flipped and `turnaround_count` incremented.
    pub fn commit_turnaround(&mut self, confirmed: bool) {
        self.stall_streak = 0;
        self.sidestep_attempts = 0;
        self.coast_end_streak = 0;
        self.lost_coast_streak = 0;
        self.pivot_streak = 0;
        self.no_walk_recovery_ticks = 0;
        self.post_sidestep_unmeasurable_watch = false;
        self.post_sidestep_unmeasurable_ticks = 0;
        self.unmeasurable_reframe_attempts = 0;
        self.search_step_idx = 0;
        self.last_bearing_deg = 0.0;
        if confirmed {
            if let Some(side) = self.ocean_side {
                self.ocean_side = Some(side.opposite());
            }
            self.turnaround_count = self.turnaround_count.saturating_add(1);
        }
    }

    fn next_search_sweep(&mut self, base_sign: i32) -> CoastalPatrolCommand {
        let step_mul =
            COASTAL_SEARCH_SWEEP_STEPS[self.search_step_idx % COASTAL_SEARCH_SWEEP_STEPS.len()];
        self.search_step_idx = self.search_step_idx.saturating_add(1);
        let sign = if base_sign < 0 { -1 } else { 1 };
        let yaw_dx = (sign * step_mul * COASTAL_SEARCH_SWEEP_DX)
            .clamp(-COASTAL_PIVOT_MAX_DX, COASTAL_PIVOT_MAX_DX);
        CoastalPatrolCommand::SearchSweep {
            yaw_dx,
            settle_ms: self.cfg.pivot_settle_ms,
        }
    }
}

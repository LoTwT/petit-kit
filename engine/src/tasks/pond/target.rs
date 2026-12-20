//! Inland pond fish selection, 16:9 dual-bank perspective cast reach (`within_pond_cast_reach`),
//! `bank_aware` land-barrier rejection, shore-distance measurement, and TTL-expiring Skip Zone
//! suppression.
//!
//! Pure geometry / state module (zero ONNX inference, zero OS input).

use crate::game::{LogicalKey, REF_HEIGHT, REF_WIDTH};
use crate::tasks::fishing::ai::{
    FishDetection, DEFAULT_PLAYER_XY, FISH_EXCLUDE_ELLIPSE_RX, FISH_EXCLUDE_ELLIPSE_RY,
    PLAYER_TILE_CENTER_XY,
};
use crate::tasks::fishing::guard::TargetFishQuality;
use crate::tasks::pond::patrol::{walk_keys_unit_vector, GROUND_FORESHORTENING_Y};
use crate::vision::ops::{distance_transform_l2_3x3, resize_mask_nearest};
use serde::{Deserialize, Serialize};
use std::time::{Duration, Instant};

/// Minimum 720p Y coordinate for valid inland pond fish targets (excludes top HUD strip).
pub const INLAND_FISH_MIN_Y: f64 = 115.0;
/// Maximum Euclidean distance (720p px) from player for candidate fish selection.
pub const INLAND_FISH_MAX_DIST_PX: f64 = 560.0;

/// Standard asymmetric cast-ready bands (1280×720 px, aligned with `inland_fishing_vision.py`).
pub const INLAND_READY_MIN_Y: f64 = 255.0;
pub const INLAND_READY_MAX_DIST_PX: f64 = 355.0;
pub const INLAND_SIDE_READY_MIN_Y: f64 = 275.0;
pub const INLAND_SIDE_READY_MAX_DIST_PX: f64 = 395.0;
pub const INLAND_LOWER_READY_MIN_Y: f64 = 430.0;
pub const INLAND_LOWER_READY_MAX_DIST_PX: f64 = 520.0;
pub const INLAND_AT_SHORE_READY_MIN_Y: f64 = 200.0;
pub const INLAND_AT_SHORE_READY_MAX_DIST_PX: f64 = 335.0;
pub const INLAND_CORNER_TURN_MIN_DEG: f64 = 22.0;
pub const INLAND_CORNER_READY_MIN_Y: f64 = 175.0;
pub const INLAND_CORNER_READY_MAX_DIST_PX: f64 = 465.0;
pub const INLAND_CORNER_READY_MIN_SIDE_PX: f64 = 90.0;
/// Minimum 720p Y where `predictive_flick` + shore approach accepts wide side targets directly
/// without deferring upper-side targets outside `within_pond_cast_reach`.
pub const INLAND_DIRECT_SIDE_READY_MIN_Y: f64 = 360.0;

/// 16:9 dual-bank perspective cast-reach arc parameters (1280×720 canonical coordinates,
/// ported from `inland_fishing_vision.py::within_pond_cast_reach`).
///
/// Both recorded bank heights (`origin_y = 476.0` and `536.0`) share the same perspective
/// denominator (`1541.0`) and base semi-axes (`rx = 585.0`, `ry = 417.0`).
pub const POND_CAST_REACH_ORIGIN_YS: [f64; 2] = [476.0, 536.0];
pub const POND_CAST_REACH_RX: f64 = 585.0;
pub const POND_CAST_REACH_RY: f64 = 417.0;
pub const POND_CAST_REACH_PERSPECTIVE_Y: f64 = 1541.0;

/// Minimum water safety margin (1280×720 px) required around every sample of a predictive lead ray.
pub const SAFE_LEAD_WATER_MARGIN_PX: f64 = 10.0;

/// Conservative reach envelope margins used to prune unreachable distant fish early.
pub const INLAND_REACH_MARGIN_DIST_PX: f64 = 40.0;
pub const INLAND_REACH_MARGIN_Y_PX: f64 = 25.0;
pub const INLAND_REACH_MARGIN_SIDE_PX: f64 = 20.0;
pub const INLAND_REACH_WATER_RADIUS_PX: f64 = 36.0;
pub const INLAND_BOTTOM_FIRST_Y_WEIGHT: f64 = 1.5;

/// Land-barrier ray sampling constants (`bank_aware` land bridge / peninsula rejection).
pub const INLAND_LAND_BARRIER_MAX_SPAN_PX: f64 = 180.0;
const BARRIER_RAY_SAMPLES: usize = 32;

/// Default Skip Zone radius and TTL durations.
pub const SKIP_ZONE_RADIUS_PX: f64 = 110.0;
pub const SKIP_ZONE_TTL: Duration = Duration::from_secs(14);
pub const SKIP_ZONE_OUT_OF_RANGE_TTL: Duration = Duration::from_secs(8);

/// Default shore proximity thresholds (1280×720 px).
pub const SHORE_ALREADY_AT_EDGE_PX: f64 = 95.0;
pub const SHORE_EDGE_TARGET_PX: f64 = 85.0;

/// Reason a target region was temporarily added to [`SkipZoneTracker`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SkipZoneReason {
    OutOfRangeRed,
    AimCancelled,
    ApproachBlocked,
    EscapedOrTimedOut,
}

/// A circular temporary cooldown zone in `1280×720` screen coordinates.
#[derive(Debug, Clone, PartialEq)]
pub struct SkipZone {
    pub cx: f64,
    pub cy: f64,
    pub radius_px: f64,
    pub expires_at: Instant,
    pub reason: SkipZoneReason,
}

/// Manages temporary TTL-expiring Skip Zones so failed, out-of-range, or air-wall-blocked
/// targets are not retried in place.
#[derive(Debug, Clone, Default)]
pub struct SkipZoneTracker {
    zones: Vec<SkipZone>,
}

impl SkipZoneTracker {
    pub fn new() -> Self {
        Self { zones: Vec::new() }
    }

    pub fn active_count(&self, now: Instant) -> usize {
        self.zones.iter().filter(|z| z.expires_at > now).count()
    }

    pub fn zones(&self) -> &[SkipZone] {
        &self.zones
    }

    /// Remove all skip zones whose TTL has elapsed (`expires_at <= now`).
    pub fn prune_expired(&mut self, now: Instant) {
        self.zones.retain(|z| z.expires_at > now);
    }

    /// Record a new skip zone centered at `(cx, cy)` with explicit `radius_px` and `ttl`.
    pub fn add(
        &mut self,
        cx: f64,
        cy: f64,
        radius_px: f64,
        now: Instant,
        ttl: Duration,
        reason: SkipZoneReason,
    ) {
        self.prune_expired(now);
        let expires_at = now + ttl;
        // Refresh an overlapping zone of the same spot instead of accumulating duplicates.
        if let Some(existing) = self
            .zones
            .iter_mut()
            .find(|z| (z.cx - cx).hypot(z.cy - cy) <= radius_px * 0.45)
        {
            existing.cx = cx;
            existing.cy = cy;
            existing.radius_px = existing.radius_px.max(radius_px);
            existing.expires_at = existing.expires_at.max(expires_at);
            existing.reason = reason;
            return;
        }
        self.zones.push(SkipZone {
            cx,
            cy,
            radius_px,
            expires_at,
            reason,
        });
    }

    /// Record a skip zone using default radius (`SKIP_ZONE_RADIUS_PX`) and reason-appropriate TTL.
    pub fn record_target_failure(&mut self, cx: f64, cy: f64, now: Instant, reason: SkipZoneReason) {
        let ttl = match reason {
            SkipZoneReason::OutOfRangeRed => SKIP_ZONE_OUT_OF_RANGE_TTL,
            SkipZoneReason::AimCancelled
            | SkipZoneReason::ApproachBlocked
            | SkipZoneReason::EscapedOrTimedOut => SKIP_ZONE_TTL,
        };
        self.add(cx, cy, SKIP_ZONE_RADIUS_PX, now, ttl, reason);
    }

    /// Returns `true` if `(cx, cy)` falls inside any non-expired skip zone at `now`.
    pub fn is_skipped(&self, cx: f64, cy: f64, now: Instant) -> bool {
        self.zones
            .iter()
            .any(|z| z.expires_at > now && (cx - z.cx).hypot(cy - z.cy) <= z.radius_px)
    }

    /// Shift all active skip zones by `(dx, dy)` in `1280×720` coordinates when the player walks.
    pub fn shift(&mut self, dx: f64, dy: f64) {
        for z in &mut self.zones {
            z.cx += dx;
            z.cy += dy;
        }
    }
}

/// Returns `true` if `(cx, cy)` falls inside the 3D player character exclusion ellipse.
pub fn is_inside_player_exclusion(cx: f64, cy: f64, player_xy: (f64, f64)) -> bool {
    let nx = (cx - player_xy.0) / FISH_EXCLUDE_ELLIPSE_RX;
    let ny = (cy - player_xy.1) / FISH_EXCLUDE_ELLIPSE_RY;
    nx * nx + ny * ny <= 1.0
}

/// Returns `true` when `(fish.cx, fish.cy)` is supported by nearby pond water in `water_mask`.
pub fn fish_has_pond_water(
    fish: &FishDetection,
    water_mask: Option<&[u8]>,
    width: u32,
    height: u32,
) -> bool {
    let Some(wm) = water_mask else {
        return true;
    };
    let w = width as usize;
    let h = height as usize;
    if wm.len() != w * h || w == 0 || h == 0 {
        return true;
    }
    let sx = (fish.cx * (w as f64) / f64::from(REF_WIDTH)).round() as isize;
    let sy = (fish.cy * (h as f64) / f64::from(REF_HEIGHT)).round() as isize;
    if sx < 0 || sy < 0 || sx >= w as isize || sy >= h as isize {
        return false;
    }
    let rx = ((INLAND_REACH_WATER_RADIUS_PX * (w as f64) / f64::from(REF_WIDTH)).round() as isize)
        .max(6);
    let ry = ((INLAND_REACH_WATER_RADIUS_PX * (h as f64) / f64::from(REF_HEIGHT)).round() as isize)
        .max(6);
    let x0 = (sx - rx).max(0) as usize;
    let x1 = (sx + rx + 1).min(w as isize) as usize;
    let y0 = (sy - ry).max(0) as usize;
    let y1 = (sy + ry + 1).min(h as isize) as usize;
    for y in y0..y1 {
        let row = &wm[y * w..(y + 1) * w];
        if row[x0..x1].iter().any(|&v| v > 0) {
            return true;
        }
    }
    false
}

/// Returns `true` when `(cx, cy)` in canonical 16:9 `1280×720` coordinates lies inside both
/// recorded bank-height perspective reach arcs (`origin_y = 476.0` and `536.0`).
///
/// Rejects non-finite and out-of-frame coordinates fail-closed.
pub fn within_pond_cast_reach(cx: f64, cy: f64) -> bool {
    within_pond_cast_reach_with_scale(cx, cy, (1.0, 1.0))
}

/// Aspect-compensated variant of [`within_pond_cast_reach`] for optional non-16:9 `view_scale`.
///
/// Rejects non-finite coordinates, non-positive scales, and out-of-frame points fail-closed.
pub fn within_pond_cast_reach_with_scale(cx: f64, cy: f64, view_scale: (f64, f64)) -> bool {
    let (sx, sy) = view_scale;
    if !cx.is_finite()
        || !cy.is_finite()
        || !sx.is_finite()
        || !sy.is_finite()
        || sx <= 0.0
        || sy <= 0.0
    {
        return false;
    }
    if !(0.0..=f64::from(REF_WIDTH)).contains(&cx) || !(0.0..=f64::from(REF_HEIGHT)).contains(&cy) {
        return false;
    }
    let ux = 640.0 + (cx - 640.0) / sx;
    let uy = 360.0 + (cy - 360.0) / sy;
    if !ux.is_finite() || !uy.is_finite() {
        return false;
    }
    let dx = (ux - DEFAULT_PLAYER_XY.0) / POND_CAST_REACH_RX;
    for origin_y in POND_CAST_REACH_ORIGIN_YS {
        let dy = uy - origin_y;
        let scale = 1.0 + dy / POND_CAST_REACH_PERSPECTIVE_Y;
        if !scale.is_finite() || scale <= 0.0 {
            return false;
        }
        if dx.hypot(dy / POND_CAST_REACH_RY) > scale {
            return false;
        }
    }
    true
}

/// Convenience wrapper testing whether a [`FishDetection`] center lies inside [`within_pond_cast_reach`].
pub fn fish_within_pond_cast_reach(fish: &FishDetection) -> bool {
    within_pond_cast_reach(fish.cx, fish.cy)
}

/// Clamp a predicted landing point `target_xy` along the segment from `origin_xy` so the returned
/// coordinate lies strictly inside [`within_pond_cast_reach`] (preventing predicted leads from
/// drifting outside the 16:9 dual-bank perspective envelope).
pub fn clamp_point_to_pond_cast_reach(origin_xy: (f64, f64), target_xy: (f64, f64)) -> (f64, f64) {
    let safe_origin = if origin_xy.0.is_finite() && origin_xy.1.is_finite() {
        origin_xy
    } else {
        DEFAULT_PLAYER_XY
    };
    if !target_xy.0.is_finite() || !target_xy.1.is_finite() {
        return if within_pond_cast_reach(safe_origin.0, safe_origin.1) {
            safe_origin
        } else {
            DEFAULT_PLAYER_XY
        };
    }
    if within_pond_cast_reach(target_xy.0, target_xy.1) {
        return target_xy;
    }

    let anchor = if within_pond_cast_reach(safe_origin.0, safe_origin.1) {
        safe_origin
    } else {
        DEFAULT_PLAYER_XY
    };
    let mut lo = 0.0f64;
    let mut hi = 1.0f64;
    for _ in 0..20 {
        let mid = 0.5 * (lo + hi);
        let px = anchor.0 + (target_xy.0 - anchor.0) * mid;
        let py = anchor.1 + (target_xy.1 - anchor.1) * mid;
        if within_pond_cast_reach(px, py) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (
        anchor.0 + (target_xy.0 - anchor.0) * lo,
        anchor.1 + (target_xy.1 - anchor.1) * lo,
    )
}

/// Verify that a short predictive lead vector `(dx, dy)` starting at `(x_ref, y_ref)` stays
/// inside observed pond water with a `10 px` safety margin (`SAFE_LEAD_WATER_MARGIN_PX`),
/// clamping back along the ray to the farthest safe step when approaching a bank.
///
/// Returns `(0.0, 0.0)` when `ahead` is non-finite, `water_mask` is invalid, or even the first
/// step would touch dry land or frame borders.
pub fn safe_lead_in_water(
    water_mask: Option<&[u8]>,
    width: u32,
    height: u32,
    x_ref: f64,
    y_ref: f64,
    ahead: (f64, f64),
) -> (f64, f64) {
    let (dx, dy) = ahead;
    if !x_ref.is_finite() || !y_ref.is_finite() || !dx.is_finite() || !dy.is_finite() {
        return (0.0, 0.0);
    }
    if dx.hypot(dy) < 1e-6 {
        return (0.0, 0.0);
    }
    let Some(wm) = water_mask else {
        return (0.0, 0.0);
    };
    let w = width as usize;
    let h = height as usize;
    if wm.len() != w * h || w == 0 || h == 0 {
        return (0.0, 0.0);
    }

    let mx = ((SAFE_LEAD_WATER_MARGIN_PX * (w as f64) / f64::from(REF_WIDTH)).round() as isize)
        .max(1);
    let my = ((SAFE_LEAD_WATER_MARGIN_PX * (h as f64) / f64::from(REF_HEIGHT)).round() as isize)
        .max(1);

    let sample_is_wet = |sx_ref: f64, sy_ref: f64| -> bool {
        if !within_pond_cast_reach(sx_ref, sy_ref) {
            return false;
        }
        let cx = (sx_ref * (w as f64) / f64::from(REF_WIDTH)).round() as isize;
        let cy = (sy_ref * (h as f64) / f64::from(REF_HEIGHT)).round() as isize;
        if cx < mx || cy < my || cx >= (w as isize) - mx || cy >= (h as isize) - my {
            return false;
        }
        let x0 = (cx - mx) as usize;
        let x1 = (cx + mx + 1) as usize;
        let y0 = (cy - my) as usize;
        let y1 = (cy + my + 1) as usize;
        for y in y0..y1 {
            let row = &wm[y * w..(y + 1) * w];
            if row[x0..x1].iter().any(|&v| v == 0) {
                return false;
            }
        }
        true
    };

    const STEPS: usize = 8;
    let mut best_step = 0usize;
    for i in 0..=STEPS {
        let t = (i as f64) / (STEPS as f64);
        if !sample_is_wet(x_ref + dx * t, y_ref + dy * t) {
            break;
        }
        best_step = i;
    }
    if best_step == 0 {
        return (0.0, 0.0);
    }
    let scale = (best_step as f64) / (STEPS as f64);
    (dx * scale, dy * scale)
}

/// Conservative outer reach envelope around standard PR-7a inland cast bands.
pub fn fish_in_inland_reach_envelope(fish: &FishDetection) -> bool {
    let y = fish.cy;
    let dist = fish.dist_to_player;
    if y >= INLAND_READY_MIN_Y - INLAND_REACH_MARGIN_Y_PX
        && dist <= INLAND_READY_MAX_DIST_PX + INLAND_REACH_MARGIN_DIST_PX
    {
        return true;
    }
    if y >= INLAND_SIDE_READY_MIN_Y - INLAND_REACH_MARGIN_Y_PX
        && dist <= INLAND_SIDE_READY_MAX_DIST_PX + INLAND_REACH_MARGIN_DIST_PX
    {
        return true;
    }
    if y >= INLAND_LOWER_READY_MIN_Y - INLAND_REACH_MARGIN_Y_PX
        && dist <= INLAND_LOWER_READY_MAX_DIST_PX + INLAND_REACH_MARGIN_DIST_PX
    {
        return true;
    }
    if y >= INLAND_AT_SHORE_READY_MIN_Y - INLAND_REACH_MARGIN_Y_PX
        && dist <= INLAND_AT_SHORE_READY_MAX_DIST_PX + INLAND_REACH_MARGIN_DIST_PX
    {
        return true;
    }
    if y >= INLAND_CORNER_READY_MIN_Y - INLAND_REACH_MARGIN_Y_PX
        && dist <= INLAND_CORNER_READY_MAX_DIST_PX + INLAND_REACH_MARGIN_DIST_PX
    {
        return (fish.cx - DEFAULT_PLAYER_XY.0).abs()
            >= INLAND_CORNER_READY_MIN_SIDE_PX - INLAND_REACH_MARGIN_SIDE_PX;
    }
    false
}

/// Compute a water-side interior offset `(dx, dy)` in canonical 720p pixels from a coherent
/// shoreline crossing a local `97×97` window around `(x_ref, y_ref)` (ported from MaaPetit's
/// `adaptive_flick.py::bank_offset`).
///
/// Rejects isolated segmentation specks (`wet_mean < 0.34`), open water without a shoreline
/// (`wet_mean > 0.85` or `depth >= 26`), and discontinuous jumps across dry gaps.
pub fn bank_offset(
    water_mask: &[u8],
    width: u32,
    height: u32,
    x_ref: f64,
    y_ref: f64,
) -> Option<(i32, i32)> {
    let w = width as usize;
    let h = height as usize;
    if water_mask.len() != w * h || w == 0 || h == 0 {
        return None;
    }
    let cx = (x_ref * (w as f64) / f64::from(REF_WIDTH)).round() as isize;
    let cy = (y_ref * (h as f64) / f64::from(REF_HEIGHT)).round() as isize;
    let rx = ((48.0 * (w as f64) / f64::from(REF_WIDTH)).round() as isize).max(1);
    let ry = ((48.0 * (h as f64) / f64::from(REF_HEIGHT)).round() as isize).max(1);
    if cx < rx || cy < ry || cx >= (w as isize) - rx || cy >= (h as isize) - ry {
        return None;
    }

    let pw = (2 * rx + 1) as usize;
    let ph = (2 * ry + 1) as usize;
    let mut raw_patch = vec![0u8; pw * ph];
    let x0 = (cx - rx) as usize;
    let y0 = (cy - ry) as usize;
    for py in 0..ph {
        let src_row = &water_mask[(y0 + py) * w + x0..(y0 + py) * w + x0 + pw];
        let dst_row = &mut raw_patch[py * pw..(py + 1) * pw];
        for (dst, &v) in dst_row.iter_mut().zip(src_row.iter()) {
            *dst = if v > 0 { 255 } else { 0 };
        }
    }

    const PATCH_DIM: usize = 97;
    let patch = if pw == PATCH_DIM && ph == PATCH_DIM {
        raw_patch
    } else {
        resize_mask_nearest(&raw_patch, pw as u32, ph as u32, PATCH_DIM as u32, PATCH_DIM as u32)
            .ok()?
    };

    let mut wet_count = 0usize;
    let mut sum_x = 0.0f64;
    let mut sum_y = 0.0f64;
    let mut center_has_wet = false;
    for y in 0..PATCH_DIM {
        let row = &patch[y * PATCH_DIM..(y + 1) * PATCH_DIM];
        for (x, &v) in row.iter().enumerate() {
            if v > 0 {
                wet_count += 1;
                sum_x += x as f64;
                sum_y += y as f64;
                if (44..53).contains(&x) && (44..53).contains(&y) {
                    center_has_wet = true;
                }
            }
        }
    }

    let wet_mean = (wet_count as f64) / ((PATCH_DIM * PATCH_DIM) as f64);
    if !(0.34..=0.85).contains(&wet_mean) || !center_has_wet || wet_count == 0 {
        return None;
    }

    let nx = sum_x / (wet_count as f64) - 48.0;
    let ny = sum_y / (wet_count as f64) - 48.0;
    let length = nx.hypot(ny);
    if !length.is_finite() || length < 6.0 {
        return None;
    }

    let depth = distance_transform_l2_3x3(&patch, PATCH_DIM as u32, PATCH_DIM as u32).ok()?;
    if depth[48 * PATCH_DIM + 48] >= 26.0 {
        return None;
    }

    // Walk a short continuous wet ray toward the pond interior (no jumping across dry gaps).
    let mut started = false;
    for distance in 1..27i32 {
        let dx = (f64::from(distance) * nx / length).round() as isize;
        let dy = (f64::from(distance) * ny / length).round() as isize;
        let gx = 48isize + dx;
        let gy = 48isize + dy;
        if !(0..PATCH_DIM as isize).contains(&gx) || !(0..PATCH_DIM as isize).contains(&gy) {
            return None;
        }
        let idx = (gy as usize) * PATCH_DIM + (gx as usize);
        if patch[idx] == 0 {
            if started || distance > 5 {
                return None;
            }
            continue;
        }
        started = true;
        if depth[idx] >= 24.0 && distance >= 5 {
            return Some((dx as i32, dy as i32));
        }
    }
    None
}

/// `bank_aware` land-barrier ray check aligned with `inland_fishing_vision.py`.
///
/// Samples `BARRIER_RAY_SAMPLES` (32) points along the straight line from `player_xy` to
/// `(fish.cx, fish.cy)` in `water_mask`:
/// 1. **Water -> Land (`>= 3` dry samples) -> Water (`>= 2` wet samples)**: rejects a fish
///    sitting across a land bridge / dike separating two ponds.
/// 2. **Wide initial land peninsula (`> 180 px` before first water)**: rejects a fish sitting
///    in a far pond across a wide stretch of dry land.
/// 3. When `bank_aware == true` and all samples along `0.06..0.96` were dry on a close fish
///    (`total_dist <= 180 px`), allows the fish ONLY if its center pixel is wet AND
///    [`bank_offset`] confirms a coherent shoreline whose water-side interior points away from
///    the player (`(fx - px) * dx + (fy - py) * dy > 0`). Isolated water specks are rejected.
pub fn is_fish_separated_by_land_barrier(
    fish: &FishDetection,
    water_mask: Option<&[u8]>,
    width: u32,
    height: u32,
    player_xy: (f64, f64),
    bank_aware: bool,
) -> bool {
    let Some(wm) = water_mask else {
        return false;
    };
    let w = width as usize;
    let h = height as usize;
    if wm.len() != w * h || w == 0 || h == 0 {
        return false;
    }
    let (px, py) = player_xy;
    let (fx, fy) = (fish.cx, fish.cy);
    let total_dist = (fx - px).hypot(fy - py);
    if total_dist < 60.0 {
        return false;
    }

    let mut samples = [false; BARRIER_RAY_SAMPLES];
    for (i, slot) in samples.iter_mut().enumerate() {
        let t = 0.06 + (0.90 * (i as f64) / ((BARRIER_RAY_SAMPLES - 1) as f64));
        let sx = ((px + (fx - px) * t) * (w as f64) / f64::from(REF_WIDTH)).round() as isize;
        let sy = ((py + (fy - py) * t) * (h as f64) / f64::from(REF_HEIGHT)).round() as isize;
        let x0 = (sx - 2).max(0).min(w as isize) as usize;
        let x1 = (sx + 3).max(0).min(w as isize) as usize;
        let y0 = (sy - 2).max(0).min(h as isize) as usize;
        let y1 = (sy + 3).max(0).min(h as isize) as usize;
        if x1 <= x0 || y1 <= y0 {
            *slot = false;
            continue;
        }
        let mut wet = false;
        'patch: for y in y0..y1 {
            let row = &wm[y * w..(y + 1) * w];
            for &v in &row[x0..x1] {
                if v > 0 {
                    wet = true;
                    break 'patch;
                }
            }
        }
        *slot = wet;
    }

    // 1. Detect Water -> Land (>= 3) -> Water (>= 2) crossing (land bridge between ponds).
    let mut state = 0u8; // 0 = initial land, 1 = first water, 2 = mid land barrier
    let mut w1_run = 0usize;
    let mut land_run = 0usize;
    let mut w2_run = 0usize;
    for &in_w in &samples {
        match state {
            0 => {
                if in_w {
                    w1_run += 1;
                    if w1_run >= 2 {
                        state = 1;
                    }
                } else {
                    w1_run = 0;
                }
            }
            1 => {
                if !in_w {
                    land_run += 1;
                    if land_run >= 3 {
                        state = 2;
                    }
                } else {
                    land_run = 0;
                }
            }
            _ => {
                if in_w {
                    w2_run += 1;
                    if w2_run >= 2 {
                        return true;
                    }
                } else {
                    w2_run = 0;
                }
            }
        }
    }

    // 2. Detect wide initial dry peninsula before reaching the target pond.
    let first_w_idx = samples.iter().position(|&v| v);
    let Some(first_idx) = first_w_idx else {
        if bank_aware && total_dist <= INLAND_LAND_BARRIER_MAX_SPAN_PX {
            let ix = (fx * (w as f64) / f64::from(REF_WIDTH)).round() as isize;
            let iy = (fy * (h as f64) / f64::from(REF_HEIGHT)).round() as isize;
            if ix >= 0
                && iy >= 0
                && (ix as usize) < w
                && (iy as usize) < h
                && wm[(iy as usize) * w + (ix as usize)] > 0
            {
                if let Some((dx, dy)) = bank_offset(wm, width, height, fx, fy) {
                    if (fx - px) * f64::from(dx) + (fy - py) * f64::from(dy) > 0.0 {
                        return false;
                    }
                }
            }
        }
        return true;
    };

    let first_t = 0.06 + (0.90 * (first_idx as f64) / ((BARRIER_RAY_SAMPLES - 1) as f64));
    let land_span_px = first_t * total_dist;
    land_span_px > INLAND_LAND_BARRIER_MAX_SPAN_PX
}

/// Filter and rank candidate inland pond fish detections using PR-7a direct reach bands.
#[allow(clippy::too_many_arguments)]
pub fn filter_castable_pond_fishes(
    fishes: &[FishDetection],
    target_quality: TargetFishQuality,
    skip_zones: &SkipZoneTracker,
    now: Instant,
    water_mask: Option<&[u8]>,
    width: u32,
    height: u32,
    bank_aware: bool,
) -> Vec<FishDetection> {
    filter_castable_pond_fishes_for_aim(
        fishes,
        target_quality,
        skip_zones,
        now,
        water_mask,
        width,
        height,
        bank_aware,
        false,
    )
}

/// Filter and rank candidate inland pond fish detections with optional PR-7b
/// [`within_pond_cast_reach`] predictive reach envelope:
/// - `TargetFishQuality` (`All` / `GoldOnly` / `NormalOnly`),
/// - player sprite exclusion & outer reach envelope (expanded to 16:9 dual-bank perspective arc
///   and wide mid-lower sides when `predictive_reach == true`),
/// - water support check,
/// - `bank_aware` land-barrier rejection,
/// - active [`SkipZoneTracker`] suppression,
/// - bottom-first priority ordering (`dist_to_player - cy * 1.5`).
#[allow(clippy::too_many_arguments)]
pub fn filter_castable_pond_fishes_for_aim(
    fishes: &[FishDetection],
    target_quality: TargetFishQuality,
    skip_zones: &SkipZoneTracker,
    now: Instant,
    water_mask: Option<&[u8]>,
    width: u32,
    height: u32,
    bank_aware: bool,
    predictive_reach: bool,
) -> Vec<FishDetection> {
    let player_feet = (
        f64::from(PLAYER_TILE_CENTER_XY.0),
        f64::from(PLAYER_TILE_CENTER_XY.1),
    );
    let mut out: Vec<FishDetection> = fishes
        .iter()
        .filter(|fish| {
            if !fish.cx.is_finite() || !fish.cy.is_finite() || !fish.dist_to_player.is_finite() {
                return false;
            }
            if !target_quality.matches_detection(fish) {
                return false;
            }
            if fish.cy < INLAND_FISH_MIN_Y {
                return false;
            }
            if is_inside_player_exclusion(fish.cx, fish.cy, DEFAULT_PLAYER_XY) {
                return false;
            }
            let in_direct_reach = predictive_reach
                && (fish.cy >= INLAND_SIDE_READY_MIN_Y || within_pond_cast_reach(fish.cx, fish.cy));
            if !in_direct_reach {
                if fish.dist_to_player > INLAND_FISH_MAX_DIST_PX {
                    return false;
                }
                if !fish_in_inland_reach_envelope(fish) {
                    return false;
                }
            }
            if !fish_has_pond_water(fish, water_mask, width, height) {
                return false;
            }
            if is_fish_separated_by_land_barrier(
                fish,
                water_mask,
                width,
                height,
                player_feet,
                bank_aware,
            ) {
                return false;
            }
            if skip_zones.is_skipped(fish.cx, fish.cy, now) {
                return false;
            }
            true
        })
        .cloned()
        .collect();

    out.sort_by(|a, b| {
        let sa = a.dist_to_player - a.cy * INLAND_BOTTOM_FIRST_Y_WEIGHT;
        let sb = b.dist_to_player - b.cy * INLAND_BOTTOM_FIRST_Y_WEIGHT;
        sa.total_cmp(&sb)
            .then_with(|| a.dist_to_player.total_cmp(&b.dist_to_player))
            .then_with(|| b.confidence.total_cmp(&a.confidence))
    });
    out
}

/// Returns `true` when `fish` sits inside the PR-7a cast-ready window (excluding land-blocked fish).
#[allow(clippy::too_many_arguments)]
pub fn is_ready_to_cast_pond(
    fish: &FishDetection,
    water_mask: Option<&[u8]>,
    width: u32,
    height: u32,
    at_shore: bool,
    corner_turn_deg: f64,
    bank_aware: bool,
) -> bool {
    is_ready_to_cast_pond_for_aim(
        fish,
        water_mask,
        width,
        height,
        false,
        at_shore,
        corner_turn_deg,
        bank_aware,
        false,
        false,
    )
}

/// Returns `true` when `fish` sits inside the cast-ready band for either `DirectFlick`
/// (`predictive_reach == false`) or `PredictiveFlick` (`predictive_reach == true`, gated by
/// 16:9 dual-bank perspective [`within_pond_cast_reach`]).
#[allow(clippy::too_many_arguments)]
pub fn is_ready_to_cast_pond_for_aim(
    fish: &FishDetection,
    water_mask: Option<&[u8]>,
    width: u32,
    height: u32,
    approach_shore: bool,
    at_shore: bool,
    corner_turn_deg: f64,
    bank_aware: bool,
    predictive_reach: bool,
    defer_far_upper_side: bool,
) -> bool {
    if !fish.cx.is_finite() || !fish.cy.is_finite() || !fish.dist_to_player.is_finite() {
        return false;
    }
    let player_feet = (
        f64::from(PLAYER_TILE_CENTER_XY.0),
        f64::from(PLAYER_TILE_CENTER_XY.1),
    );
    if is_fish_separated_by_land_barrier(fish, water_mask, width, height, player_feet, bank_aware) {
        return false;
    }
    if predictive_reach {
        if at_shore {
            if within_pond_cast_reach(fish.cx, fish.cy) {
                return true;
            }
        } else if approach_shore && fish.cy >= INLAND_SIDE_READY_MIN_Y {
            if !defer_far_upper_side
                || fish.cy >= INLAND_DIRECT_SIDE_READY_MIN_Y
                || within_pond_cast_reach(fish.cx, fish.cy)
            {
                return true;
            }
        } else if fish.cy >= INLAND_READY_MIN_Y && within_pond_cast_reach(fish.cx, fish.cy) {
            return true;
        }
    } else {
        if fish.cy >= INLAND_READY_MIN_Y && fish.dist_to_player <= INLAND_READY_MAX_DIST_PX {
            return true;
        }
        if fish.cy >= INLAND_SIDE_READY_MIN_Y
            && fish.dist_to_player <= INLAND_SIDE_READY_MAX_DIST_PX
        {
            return true;
        }
        if fish.cy >= INLAND_LOWER_READY_MIN_Y
            && fish.dist_to_player <= INLAND_LOWER_READY_MAX_DIST_PX
        {
            return true;
        }
        if at_shore
            && fish.cy >= INLAND_AT_SHORE_READY_MIN_Y
            && fish.dist_to_player <= INLAND_AT_SHORE_READY_MAX_DIST_PX
        {
            return true;
        }
    }
    if water_mask.is_some()
        && corner_turn_deg.abs() >= INLAND_CORNER_TURN_MIN_DEG
        && fish.cy >= INLAND_CORNER_READY_MIN_Y
    {
        let dx = fish.cx - DEFAULT_PLAYER_XY.0;
        let turning_away = dx.abs() >= INLAND_CORNER_READY_MIN_SIDE_PX
            && dx * corner_turn_deg < 0.0;
        if turning_away
            && (fish.dist_to_player <= INLAND_CORNER_READY_MAX_DIST_PX
                || (predictive_reach
                    && approach_shore
                    && defer_far_upper_side
                    && fish.cy >= INLAND_SIDE_READY_MIN_Y))
        {
            return true;
        }
    }
    false
}

// ===========================================================================
// Shore Distance & Approach Direction Helpers (Walk-Only WASD)
// ===========================================================================

/// Choose pure walk-only `WASD` key(s) pointing from player feet `(640, 450)` toward the nearest
/// water edge along the ray to `target`.
pub fn choose_shore_approach_keys(
    target: &FishDetection,
    water_mask: Option<&[u8]>,
    width: u32,
    height: u32,
) -> Vec<LogicalKey> {
    let px = f64::from(PLAYER_TILE_CENTER_XY.0);
    let py = f64::from(PLAYER_TILE_CENTER_XY.1);
    let mut aim_x = target.cx;
    let mut aim_y = target.cy;

    if let Some(wm) = water_mask {
        let w = width as usize;
        let h = height as usize;
        if wm.len() == w * h && w > 0 && h > 0 {
            for i in 1..=24 {
                let t = f64::from(i) / 25.0;
                let rx = px + (aim_x - px) * t;
                let ry = py + (aim_y - py) * t;
                let ix = (rx * (w as f64) / f64::from(REF_WIDTH))
                    .round()
                    .clamp(0.0, (w - 1) as f64) as usize;
                let iy = (ry * (h as f64) / f64::from(REF_HEIGHT))
                    .round()
                    .clamp(0.0, (h - 1) as f64) as usize;
                if wm[iy * w + ix] > 0 {
                    aim_x = rx;
                    aim_y = ry;
                    break;
                }
            }
        }
    }

    let dx = aim_x - px;
    let dy = aim_y - py;
    let mut keys = Vec::with_capacity(2);
    if dx < -65.0 {
        keys.push(LogicalKey::MoveLeft);
    } else if dx > 65.0 {
        keys.push(LogicalKey::MoveRight);
    }
    if dy < -125.0 {
        if keys.is_empty() || (dy < -165.0 && dy.abs() > dx.abs() * 0.75) {
            keys.push(LogicalKey::MoveForward);
        }
    } else if dy > 105.0 {
        keys.push(LogicalKey::MoveBackward);
    }
    if keys.is_empty() {
        if dx.abs() >= dy.abs() {
            keys.push(if dx < 0.0 {
                LogicalKey::MoveLeft
            } else {
                LogicalKey::MoveRight
            });
        } else {
            keys.push(if dy <= 0.0 {
                LogicalKey::MoveForward
            } else {
                LogicalKey::MoveBackward
            });
        }
    }
    keys
}

/// Measure 1280×720 ground-plane distance from `player_xy` to the first water pixel along the ray
/// toward `target_xy`.
pub fn measure_shore_distance_px(
    target_xy: (f64, f64),
    water_mask: Option<&[u8]>,
    width: u32,
    height: u32,
    player_xy: (f64, f64),
) -> Option<f64> {
    let wm = water_mask?;
    let w = width as usize;
    let h = height as usize;
    if wm.len() != w * h || w == 0 || h == 0 {
        return None;
    }
    let (px, py) = player_xy;
    let (tx, ty) = target_xy;
    let total = (tx - px).hypot((ty - py) / GROUND_FORESHORTENING_Y);
    if total < 1.0 {
        return Some(0.0);
    }
    for i in 1..=32 {
        let t = f64::from(i) / 32.0;
        let rx = px + (tx - px) * t;
        let ry = py + (ty - py) * t;
        let ix = (rx * (w as f64) / f64::from(REF_WIDTH))
            .round()
            .clamp(0.0, (w - 1) as f64) as usize;
        let iy = (ry * (h as f64) / f64::from(REF_HEIGHT))
            .round()
            .clamp(0.0, (h - 1) as f64) as usize;
        if wm[iy * w + ix] > 0 {
            return Some(total * t);
        }
    }
    None
}

/// Measure 1280×720 ground-plane distance from `player_xy` to first water along `keys`.
pub fn measure_shore_distance_along_keys(
    keys: &[LogicalKey],
    water_mask: Option<&[u8]>,
    width: u32,
    height: u32,
    player_xy: (f64, f64),
    max_ray_px: f64,
) -> Option<f64> {
    let wm = water_mask?;
    let w = width as usize;
    let h = height as usize;
    if wm.len() != w * h || w == 0 || h == 0 {
        return None;
    }
    let (vx, vy) = walk_keys_unit_vector(keys);
    if vx == 0.0 && vy == 0.0 {
        return None;
    }
    let (px, py) = player_xy;
    for i in 1..=32 {
        let dist = max_ray_px * (f64::from(i) / 32.0);
        let rx = px + vx * dist;
        let ry = py + vy * dist * GROUND_FORESHORTENING_Y;
        if rx < 0.0 || rx >= f64::from(REF_WIDTH) || ry < 0.0 || ry >= f64::from(REF_HEIGHT) {
            break;
        }
        let ix = (rx * (w as f64) / f64::from(REF_WIDTH))
            .round()
            .clamp(0.0, (w - 1) as f64) as usize;
        let iy = (ry * (h as f64) / f64::from(REF_HEIGHT))
            .round()
            .clamp(0.0, (h - 1) as f64) as usize;
        if wm[iy * w + ix] > 0 {
            return Some(dist);
        }
    }
    None
}

/// Minimum distance to water considering both the ray toward `target_xy` and the walking keys.
pub fn effective_shore_distance_px(
    target_xy: (f64, f64),
    keys: &[LogicalKey],
    water_mask: Option<&[u8]>,
    width: u32,
    height: u32,
) -> Option<f64> {
    let player_xy = (
        f64::from(PLAYER_TILE_CENTER_XY.0),
        f64::from(PLAYER_TILE_CENTER_XY.1),
    );
    let ray_d = measure_shore_distance_px(target_xy, water_mask, width, height, player_xy);
    let dir_d =
        measure_shore_distance_along_keys(keys, water_mask, width, height, player_xy, 320.0);
    match (ray_d, dir_d) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

//! Coastal fish-shadow target filtering, `wooden_pier` mask exclusion, TTL-expiring Skip Zone
//! tracker (shifted on every patrol/sidestep/approach/return step), shore-approach key planning,
//! and cast-readiness / return-to-coastline checks.
//!
//! Pure geometry / state module (zero ONNX inference, zero OS input).

use crate::game::{LogicalKey, REF_HEIGHT, REF_WIDTH};
use crate::tasks::coastal::patrol::{
    coastal_walk_keys_unit_vector, ocean_band_coverage, CoastalContourPlan, OceanSide,
    COASTAL_MIN_OCEAN_COVERAGE,
};
use crate::tasks::fishing::ai::{
    CoastalSegResult, FishDetection, DEFAULT_PLAYER_XY, FISH_EXCLUDE_ELLIPSE_RX,
    FISH_EXCLUDE_ELLIPSE_RY,
};
use crate::tasks::fishing::guard::TargetFishQuality;
use crate::vision::ops::distance_transform_l2_3x3;
use serde::{Deserialize, Serialize};
use std::time::{Duration, Instant};

/// Default minimum detection confidence for coastal fish shadows.
pub const COASTAL_FISH_DEFAULT_MIN_CONF: f32 = 0.36;
/// Maximum Euclidean distance (720p px) from segmented ocean (`distance_transform_l2_3x3`).
pub const COASTAL_FISH_MAX_OCEAN_DIST_PX: f32 = 22.0;
/// Minimum ocean band coverage ratio required before trusting coastal fish detections.
pub const COASTAL_FISH_MIN_OCEAN_COVERAGE: f64 = COASTAL_MIN_OCEAN_COVERAGE;

/// Vertical screen bounds and maximum Euclidean distance from player for castable coastal fish.
pub const COASTAL_FISH_MIN_Y: f64 = 115.0;
pub const COASTAL_FISH_MAX_Y: f64 = 665.0;
pub const COASTAL_FISH_MAX_DIST_PX: f64 = 535.0;

/// Cast-ready envelopes (before vs after approaching the shore edge).
pub const COASTAL_READY_MIN_Y: f64 = 160.0;
pub const COASTAL_READY_MAX_Y: f64 = 615.0;
pub const COASTAL_READY_MAX_DIST_PX: f64 = 385.0;
pub const COASTAL_AT_SHORE_READY_MAX_DIST_PX: f64 = 465.0;
/// Shore distance (720p px) at or below which the character is already standing at the water edge.
pub const COASTAL_SHORE_ALREADY_AT_EDGE_PX: f64 = 95.0;

/// Default Skip Zone radius and TTL durations.
pub const COASTAL_SKIP_ZONE_RADIUS_PX: f64 = 110.0;
pub const COASTAL_SKIP_ZONE_TTL: Duration = Duration::from_secs(14);
pub const COASTAL_SKIP_ZONE_OUT_OF_RANGE_TTL: Duration = Duration::from_secs(8);

/// Reason a coastal fish region was temporarily added to [`CoastalSkipZoneTracker`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CoastalSkipZoneReason {
    OutOfRangeRed,
    AimCancelled,
    ApproachBlocked,
    EscapedOrTimedOut,
}

/// Circular temporary cooldown zone in `1280×720` screen coordinates.
#[derive(Debug, Clone, PartialEq)]
pub struct CoastalSkipZone {
    pub cx: f64,
    pub cy: f64,
    pub radius_px: f64,
    pub expires_at: Instant,
    pub reason: CoastalSkipZoneReason,
}

/// TTL-expiring Skip Zone tracker translated on every patrol, sidestep, approach, and return step
/// so an unreachable fish is not immediately re-selected after stepping back and forth.
#[derive(Debug, Clone, Default)]
pub struct CoastalSkipZoneTracker {
    zones: Vec<CoastalSkipZone>,
}

impl CoastalSkipZoneTracker {
    pub fn new() -> Self {
        Self { zones: Vec::new() }
    }

    pub fn active_count(&self, now: Instant) -> usize {
        self.zones.iter().filter(|z| z.expires_at > now).count()
    }

    pub fn zones(&self) -> &[CoastalSkipZone] {
        &self.zones
    }

    /// Remove all expired skip zones (`expires_at <= now`).
    pub fn prune_expired(&mut self, now: Instant) {
        self.zones.retain(|z| z.expires_at > now);
    }

    /// Record or refresh a skip zone at `(cx, cy)` with explicit `radius_px` and `ttl`.
    pub fn add(
        &mut self,
        cx: f64,
        cy: f64,
        radius_px: f64,
        now: Instant,
        ttl: Duration,
        reason: CoastalSkipZoneReason,
    ) {
        self.prune_expired(now);
        let expires_at = now + ttl;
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
        self.zones.push(CoastalSkipZone {
            cx,
            cy,
            radius_px,
            expires_at,
            reason,
        });
    }

    /// Record a skip zone using default radius and reason-appropriate TTL.
    pub fn record_target_failure(
        &mut self,
        cx: f64,
        cy: f64,
        now: Instant,
        reason: CoastalSkipZoneReason,
    ) {
        let ttl = match reason {
            CoastalSkipZoneReason::OutOfRangeRed => COASTAL_SKIP_ZONE_OUT_OF_RANGE_TTL,
            CoastalSkipZoneReason::AimCancelled
            | CoastalSkipZoneReason::ApproachBlocked
            | CoastalSkipZoneReason::EscapedOrTimedOut => COASTAL_SKIP_ZONE_TTL,
        };
        self.add(cx, cy, COASTAL_SKIP_ZONE_RADIUS_PX, now, ttl, reason);
    }

    /// Returns `true` if `(cx, cy)` falls inside any non-expired skip zone at `now`.
    pub fn is_skipped(&self, cx: f64, cy: f64, now: Instant) -> bool {
        self.zones
            .iter()
            .any(|z| z.expires_at > now && (cx - z.cx).hypot(cy - z.cy) <= z.radius_px)
    }

    /// Translate all active skip zones by measured visual frame shift `(dx, dy)` in `1280×720` px.
    pub fn shift(&mut self, dx: f64, dy: f64) {
        if !dx.is_finite() || !dy.is_finite() {
            return;
        }
        for z in &mut self.zones {
            z.cx += dx;
            z.cy += dy;
        }
    }
}

/// Returns `true` when `(cx, cy)` lies inside the canonical 3D player exclusion ellipse.
pub fn is_inside_coastal_player_exclusion(cx: f64, cy: f64, player_xy: (f64, f64)) -> bool {
    let nx = (cx - player_xy.0) / FISH_EXCLUDE_ELLIPSE_RX;
    let ny = (cy - player_xy.1) / FISH_EXCLUDE_ELLIPSE_RY;
    nx * nx + ny * ny <= 1.0
}

fn ref_xy_to_mask_index(cx: f64, cy: f64, width: u32, height: u32) -> Option<usize> {
    if !cx.is_finite() || !cy.is_finite() || width == 0 || height == 0 {
        return None;
    }
    let w = width as usize;
    let h = height as usize;
    let ix = (cx * (w as f64) / f64::from(REF_WIDTH)).round() as isize;
    let iy = (cy * (h as f64) / f64::from(REF_HEIGHT)).round() as isize;
    if ix < 0 || iy < 0 || ix >= w as isize || iy >= h as isize {
        return None;
    }
    Some((iy as usize) * w + (ix as usize))
}

/// Filter and rank castable coastal fish shadows:
/// - Enforces minimum ocean coverage guardrail (`>= COASTAL_FISH_MIN_OCEAN_COVERAGE`).
/// - Filters by [`TargetFishQuality`] (`All` / `GoldOnly` / `NormalOnly`).
/// - Enforces minimum confidence (default `0.36`).
/// - Rejects player-sprite ellipse, HUD mask pixels, and **any fish falling inside `wooden_pier`
///   (`seg.pier_mask`, class 2)**.
/// - Enforces ocean proximity `<= 22.0 px` computed via pure-Rust `distance_transform_l2_3x3`.
/// - Excludes active [`CoastalSkipZoneTracker`] zones at `now`.
/// - Ranks deterministically by nearest `dist_to_player`, then higher `confidence`.
#[allow(clippy::too_many_arguments)]
pub fn filter_castable_coastal_fishes(
    fishes: &[FishDetection],
    target_quality: TargetFishQuality,
    min_confidence: f32,
    skip_zones: &CoastalSkipZoneTracker,
    now: Instant,
    seg: &CoastalSegResult,
    hud_mask: Option<&[u8]>,
) -> Vec<FishDetection> {
    let plane_len = (seg.width as usize).saturating_mul(seg.height as usize);
    if seg.width == 0 || seg.height == 0 || seg.ocean_mask.len() != plane_len {
        return Vec::new();
    }
    if ocean_band_coverage(&seg.ocean_mask, seg.width, seg.height) < COASTAL_FISH_MIN_OCEAN_COVERAGE
    {
        return Vec::new();
    }
    if fishes.is_empty() {
        return Vec::new();
    }

    let inv_ocean: Vec<u8> = seg
        .ocean_mask
        .iter()
        .map(|&v| if v == 0 { 255 } else { 0 })
        .collect();
    let Ok(ocean_dist) = distance_transform_l2_3x3(&inv_ocean, seg.width, seg.height) else {
        return Vec::new();
    };
    let dist_scale_to_720 =
        (f64::from(REF_WIDTH) / f64::from(seg.width)).max(f64::from(REF_HEIGHT) / f64::from(seg.height)) as f32;
    let has_valid_pier = seg.pier_mask.len() == plane_len;
    let has_valid_hud = hud_mask.is_some_and(|h| h.len() == plane_len);

    let mut out: Vec<FishDetection> = fishes
        .iter()
        .filter(|fish| {
            if !fish.cx.is_finite()
                || !fish.cy.is_finite()
                || !fish.dist_to_player.is_finite()
                || !fish.confidence.is_finite()
            {
                return false;
            }
            if !target_quality.matches_detection(fish) {
                return false;
            }
            if fish.confidence < min_confidence {
                return false;
            }
            if fish.cy < COASTAL_FISH_MIN_Y || fish.cy > COASTAL_FISH_MAX_Y {
                return false;
            }
            if fish.dist_to_player > COASTAL_FISH_MAX_DIST_PX {
                return false;
            }
            if is_inside_coastal_player_exclusion(fish.cx, fish.cy, DEFAULT_PLAYER_XY) {
                return false;
            }
            let Some(flat) = ref_xy_to_mask_index(fish.cx, fish.cy, seg.width, seg.height) else {
                return false;
            };
            if has_valid_hud && hud_mask.is_some_and(|h| h[flat] > 0) {
                return false;
            }
            // PR-8a requirement: exclude uncastable fish shadows inside `wooden_pier` (class 2).
            if has_valid_pier && seg.pier_mask[flat] > 0 {
                return false;
            }
            if ocean_dist[flat] * dist_scale_to_720 > COASTAL_FISH_MAX_OCEAN_DIST_PX {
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
        a.dist_to_player
            .total_cmp(&b.dist_to_player)
            .then_with(|| b.confidence.total_cmp(&a.confidence))
            .then_with(|| a.cx.total_cmp(&b.cx))
            .then_with(|| a.cy.total_cmp(&b.cy))
    });
    out
}

/// Choose pure walk-only `WASD` keys to step closer to the shoreline toward `fish`.
pub fn choose_coastal_approach_keys(
    fish: &FishDetection,
    ocean_side: Option<OceanSide>,
) -> Vec<LogicalKey> {
    let dx = fish.cx - DEFAULT_PLAYER_XY.0;
    let dy = fish.cy - DEFAULT_PLAYER_XY.1;
    let norm = dx.hypot(dy);
    if !norm.is_finite() || norm < 1e-3 {
        return ocean_side
            .map(|s| vec![s.seaward_walk_key()])
            .unwrap_or_default();
    }
    let angle = dx.atan2(-dy).to_degrees();
    let abs_a = angle.abs();
    let mut keys = Vec::with_capacity(2);
    if abs_a <= 67.5 {
        keys.push(LogicalKey::MoveForward);
    } else if abs_a >= 112.5 {
        keys.push(LogicalKey::MoveBackward);
    }
    if (22.5..=157.5).contains(&abs_a) {
        if angle < 0.0 {
            keys.push(LogicalKey::MoveLeft);
        } else {
            keys.push(LogicalKey::MoveRight);
        }
    }
    keys
}

/// Ray-cast along the walk direction of `keys` from `DEFAULT_PLAYER_XY` into `seg.ocean_mask`
/// to measure distance (720p px) to the nearest ocean edge.
pub fn measure_coastal_shore_distance_px(
    seg: &CoastalSegResult,
    keys: &[LogicalKey],
) -> Option<f64> {
    let plane_len = (seg.width as usize).saturating_mul(seg.height as usize);
    if seg.width == 0 || seg.height == 0 || seg.ocean_mask.len() != plane_len {
        return None;
    }
    let (vx, vy) = coastal_walk_keys_unit_vector(keys);
    if vx == 0.0 && vy == 0.0 {
        return None;
    }
    let max_ray = 420.0;
    let step = 8.0;
    let mut d = 16.0;
    while d <= max_ray {
        let sx = DEFAULT_PLAYER_XY.0 + vx * d;
        let sy = DEFAULT_PLAYER_XY.1 + vy * d;
        if let Some(flat) = ref_xy_to_mask_index(sx, sy, seg.width, seg.height) {
            if seg.ocean_mask[flat] > 0 {
                return Some(d);
            }
        }
        d += step;
    }
    None
}

/// Unconditionally verify whether `fish` is ready to cast from the current coastal stance.
///
/// Re-checks ocean coverage guardrail, `wooden_pier` exclusion, finite coordinates, and reach
/// envelope (`COASTAL_READY_MAX_DIST_PX` or `COASTAL_AT_SHORE_READY_MAX_DIST_PX` when at shore).
pub fn is_ready_to_cast_coastal(
    fish: &FishDetection,
    seg: &CoastalSegResult,
    at_shore: bool,
) -> bool {
    let plane_len = (seg.width as usize).saturating_mul(seg.height as usize);
    if seg.width == 0 || seg.height == 0 || seg.ocean_mask.len() != plane_len {
        return false;
    }
    if ocean_band_coverage(&seg.ocean_mask, seg.width, seg.height) < COASTAL_FISH_MIN_OCEAN_COVERAGE
    {
        return false;
    }
    if !fish.cx.is_finite() || !fish.cy.is_finite() || !fish.dist_to_player.is_finite() {
        return false;
    }
    if is_inside_coastal_player_exclusion(fish.cx, fish.cy, DEFAULT_PLAYER_XY) {
        return false;
    }
    let Some(flat) = ref_xy_to_mask_index(fish.cx, fish.cy, seg.width, seg.height) else {
        return false;
    };
    if seg.pier_mask.len() == plane_len && seg.pier_mask[flat] > 0 {
        return false;
    }
    let max_dist = if at_shore {
        COASTAL_AT_SHORE_READY_MAX_DIST_PX
    } else {
        COASTAL_READY_MAX_DIST_PX
    };
    fish.cy >= COASTAL_READY_MIN_Y
        && fish.cy <= COASTAL_READY_MAX_Y
        && fish.dist_to_player <= max_dist
}

/// Returns `true` strictly when `plan` confirms the character has returned onto an attached
/// coastal contour route (NEVER accepting synthetic recovery turns or lost-coast plans).
pub fn is_plan_on_coastal_route(plan: &CoastalContourPlan, max_dist_px: f64) -> bool {
    plan.has_attached_route()
        && plan.ocean_ratio >= COASTAL_MIN_OCEAN_COVERAGE
        && plan.dist_to_lane_px <= max_dist_px
}

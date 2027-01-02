//! Pure-Rust Stage 2 inland pond patrol navigation:
//! - Tilled-soil white-line 2D geodesic Pure Pursuit (`Loop` + `Turnaround`)
//! - Shoreline `water_edge` land-strip fallback when white line is absent or `WaterEdge` is selected
//! - Pure walk-only `WASD` 8-direction control (User Decision Q6: strictly ZERO `LShift` / sprint)
//! - Pure-Rust Hann-windowed phase-correlation visual motion & stall detection

use crate::game::{LogicalKey, REF_HEIGHT, REF_WIDTH};
use crate::platform::HeldInputs;
use crate::tasks::fishing::ai::{build_player_sprite_mask, InlandSegResult, PLAYER_TILE_CENTER_XY};
use crate::tasks::pond::{PondPatrolMode, PondRouteMode};
use crate::vision::cv::{resize_bgr_area, BgrImage};
use crate::vision::ops::{
    connected_components_8, convex_hull_2d, distance_transform_l2_5x5, fill_convex_poly_u8,
    morph_close_u8, morph_ellipse_kernel, morph_open_u8, phase_correlate_hann, resize_mask_nearest,
};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

/// Downscale factor for fast quarter-resolution (`320×180`) geodesic planning.
const PLAN_DOWNSCALE: u32 = 4;
const PLAN_W: u32 = REF_WIDTH / PLAN_DOWNSCALE; // 320
const PLAN_H: u32 = REF_HEIGHT / PLAN_DOWNSCALE; // 180

/// Perspective foreshortening ratio on screen `Y` relative to ground-plane `X`.
pub const GROUND_FORESHORTENING_Y: f64 = 0.75;

/// White-line Pure Pursuit lookahead & preview distances (1280×720 px).
pub const WHITE_LINE_LOOKAHEAD_PX: f64 = 185.0;
pub const WHITE_LINE_PREVIEW_PX: f64 = 285.0;
pub const WHITE_LINE_MIN_MASK_PX: usize = 160;
pub const WHITE_LINE_MIN_FORWARD_REACH_PX: f64 = 52.0;
pub const WHITE_LINE_REAR_DEAD_END_MIN_PX: usize = 650;
pub const WHITE_LINE_MAX_ATTACH_DIST_PX: f64 = 380.0;

/// Water-edge shoreline standoff strip parameters (1280×720 px).
pub const WATER_EDGE_STANDOFF_PX: f64 = 50.0;
pub const WATER_EDGE_BAND_HALF_PX: f64 = 16.0;
pub const WATER_EDGE_LOOKAHEAD_PX: f64 = 80.0;
pub const WATER_EDGE_PREVIEW_PX: f64 = 160.0;
pub const WATER_EDGE_MIN_WATER_PX: usize = 3_000;
pub const WATER_EDGE_MAX_ATTACH_DIST_PX: f64 = 220.0;
pub const WATER_EDGE_MIN_FORWARD_REACH_PX: f64 = 60.0;

/// Steering / pivot / dead-end / stall thresholds.
pub const STEER_DEADBAND_DEG: f64 = 5.0;
pub const LATERAL_TRIM_DEADBAND_PX: f64 = 26.0;
pub const DIAGONAL_WALK_BEARING_DEG: f64 = 18.0;
pub const PIVOT_BEARING_DEG: f64 = 54.0;
pub const PIVOT_GAIN_PX_PER_DEG: f64 = 5.0;
pub const PIVOT_MAX_DX: i32 = 300;
pub const PIVOT_MIN_DX: i32 = 40;
pub const WALK_YAW_GAIN_PX_PER_DEG: f64 = 3.2;
pub const WALK_YAW_MAX_DX: i32 = 180;
/// Bounded incremental 180° turnaround constants (aligned with `line_contour.py::smooth_white_line_turnaround`).
pub const TURNAROUND_STEP_DX: i32 = 180;
pub const TURNAROUND_MIN_DX: i32 = 900;
pub const TURNAROUND_MAX_DX: i32 = 3_800;
pub const TURNAROUND_LOCK_BEARING_DEG: f64 = 24.0;
pub const TURNAROUND_LOCK_REACH_PX: f64 = 135.0;
pub const TURNAROUND_WATER_EDGE_LOCK_REACH_PX: f64 = 80.0;
pub const SEARCH_SWEEP_DX: i32 = 240;

/// Default visual stall threshold in 1280×720 px per walk tick.
pub const DEFAULT_STALL_SHIFT_PX: f64 = 9.0;

/// Sweep pattern (multipliers of `SEARCH_SWEEP_DX`) when the patrol ribbon is temporarily lost.
const MISSING_SECTOR_SWEEP_STEPS: [i32; 8] = [1, 1, -3, -1, 4, 1, -5, -1];

/// Active patrol tracking mode selected on the current frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActivePatrolMode {
    WhiteLine,
    WaterEdge,
    InnerBank,
}

/// Detected narrow land divider between two vertically adjacent ponds in quarter-resolution
/// (`320×180`, canonical water-on-left) coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BankDivider {
    pub top: usize,
    pub bottom: usize,
    pub upper_lip: usize,
    pub lower_lip: usize,
}

impl BankDivider {
    /// Linearly interpolate the inner lip X column at quarter-resolution `row`.
    pub fn edge_at_row(&self, row: usize) -> usize {
        if self.bottom <= self.top {
            return self.upper_lip;
        }
        let t = ((row as f64) - (self.top as f64)) / ((self.bottom - self.top) as f64);
        let t = t.clamp(0.0, 1.0);
        ((self.upper_lip as f64) + t * ((self.lower_lip as f64) - (self.upper_lip as f64)))
            .round()
            .max(0.0) as usize
    }

    /// Bridge the divider mouth in the steering-only water copy (never mutates the real water mask).
    pub fn bridge_steering_mask(&self, steering: &mut [u8], w: usize, h: usize) {
        const FEET_Y_SMALL: usize = 112;
        let lip_x = self.edge_at_row(FEET_Y_SMALL).min(w.saturating_sub(1));
        let y0 = self.top.saturating_sub(6);
        let y1 = (self.bottom + 7).min(h);
        for y in y0..y1 {
            let row = &mut steering[y * w..(y + 1) * w];
            row[..=lip_x].fill(255);
        }
    }
}

/// Maximum vertical gap (quarter-res pixels, `352 px` at 720p) between two adjacent ponds or
/// across a cove chord in `inner_bank` mode.
const INNER_BANK_MAX_DIVIDER_GAP: usize = 88;
const INNER_BANK_MIN_POOL_AREA: usize = 180;
const INNER_BANK_MIN_TOTAL_WATER: usize = 950;

/// Single-frame 2D geodesic Pure Pursuit plan shared by white-line and water-edge trackers.
#[derive(Debug, Clone, PartialEq)]
pub struct PatrolPlan {
    pub mode: ActivePatrolMode,
    pub found: bool,
    pub at_dead_end: bool,
    /// Ground-plane bearing to near lookahead point (`0°` = straight ahead, `< 0` left, `> 0` right).
    pub bearing_deg: f64,
    /// Ground-plane bearing to far preview point (anticipates bends/corners).
    pub preview_bearing_deg: f64,
    /// Signed lateral offset of the line/strip relative to the player (`< 0` left, `> 0` right).
    pub signed_lateral_px: f64,
    /// Distance from player feet to the nearest point on the tracked ribbon.
    pub dist_to_line_px: f64,
    /// Geodesic forward reach along the tracked ribbon in 1280×720 px.
    pub reach_px: f64,
    /// Near lookahead target point in 1280×720 px.
    pub target_xy: (f64, f64),
    /// Far preview target point in 1280×720 px.
    pub preview_xy: (f64, f64),
    /// Estimated ribbon pixels behind the player's feet.
    pub rear_px: usize,
    /// Total valid ribbon pixels in the cleaned mask.
    pub mask_px: usize,
    /// Side of forward heading where pond water lies (`-1` left, `+1` right, `0` unknown).
    pub water_side: i32,
    /// `true` when pond water directly blocks the forward walking corridor.
    pub water_ahead: bool,
    /// `true` when this plan is a pure in-place recovery/U-turn command without an attached
    /// forward route (must NEVER be treated as having returned onto the patrol strip).
    pub is_recovery_turn: bool,
}

impl PatrolPlan {
    /// Returns `true` only when a real forward route ribbon is attached (never for in-place
    /// locked-side search/U-turn recovery plans).
    pub fn has_attached_route(&self) -> bool {
        self.found && !self.is_recovery_turn && self.reach_px > 0.0
    }

    pub fn missing(mode: ActivePatrolMode, rear_px: usize, mask_px: usize) -> Self {
        Self {
            mode,
            found: false,
            at_dead_end: false,
            bearing_deg: 0.0,
            preview_bearing_deg: 0.0,
            signed_lateral_px: 0.0,
            dist_to_line_px: f64::INFINITY,
            reach_px: 0.0,
            target_xy: (
                f64::from(PLAYER_TILE_CENTER_XY.0),
                f64::from(PLAYER_TILE_CENTER_XY.1),
            ),
            preview_xy: (
                f64::from(PLAYER_TILE_CENTER_XY.0),
                f64::from(PLAYER_TILE_CENTER_XY.1),
            ),
            rear_px,
            mask_px,
            water_side: 0,
            water_ahead: false,
            is_recovery_turn: false,
        }
    }
}

/// Walk-only patrol control command emitted by [`PondPatrolController`].
///
/// Strictly enforces User Decision Q6 (Walk-Only): `Walk.keys` ONLY ever contains movement keys
/// from `{MoveForward, MoveBackward, MoveLeft, MoveRight}` — NEVER `LogicalKey::Sprint` (`LShift`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PatrolCommand {
    /// Walk using 8-direction `WASD` keys with optional relative yaw trim (`yaw_dx`, zero `MoveAbs`).
    Walk {
        keys: Vec<LogicalKey>,
        yaw_dx: i32,
        pulse_ms: u64,
    },
    /// Stop walking (release `WASD`) and rotate camera horizontally in place (`yaw_dx`, zero `MoveAbs`).
    Pivot {
        yaw_dx: i32,
        settle_ms: u64,
    },
    /// Bounded, interruptible incremental 180° turnaround at an open route end or persistent stall
    /// (`Turnaround` mode). Callers must confirm the reverse route visually before calling
    /// [`PondPatrolController::commit_turnaround`].
    Turnaround {
        turn_sign: i32,
        step_dx: i32,
        min_total_dx: i32,
        max_total_dx: i32,
        settle_ms: u64,
    },
    /// Rotate camera to reacquire a temporarily lost white-line or shoreline ribbon.
    SearchSweep {
        yaw_dx: i32,
        settle_ms: u64,
    },
    /// Bounded anti-loop circuit breaker tripped (persistent lost route, repeated failed
    /// turnarounds, or repeated `Loop`-mode wall stalls); caller must pure-release inputs and
    /// return `RuntimeError::SafetyStop`.
    SafetyStop {
        code: &'static str,
        message: String,
    },
}

/// Build a walk-only [`HeldInputs`] set from `keys`, silently stripping any non-WASD key so
/// `LogicalKey::Sprint` (`LShift`) or mouse buttons can NEVER be emitted by patrol movement.
pub fn walk_only_held_inputs(keys: &[LogicalKey]) -> HeldInputs {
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

/// Map a 2D screen/ground displacement `(dx, dy)` (where `dy < 0` is forward/up and `dx < 0` is
/// left) into 1–2 pure walk-only `WASD` keys (8 directions).
pub fn walk_keys_for_vector(dx: f64, dy: f64) -> Vec<LogicalKey> {
    let norm = dx.hypot(dy);
    if !norm.is_finite() || norm < 1e-6 {
        return Vec::new();
    }
    // Angle in degrees where 0° = straight ahead (0, -1), +90° = right (+1, 0), ±180° = backward.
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

/// Compute the opposite walk-only `WASD` key set for reversing a shore approach displacement.
pub fn invert_walk_keys(keys: &[LogicalKey]) -> Vec<LogicalKey> {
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

/// Convert a set of `WASD` keys into a unit ground-plane direction vector `(vx, vy)`
/// (`MoveForward` -> `(0, -1)`, `MoveLeft` -> `(-1, 0)`).
pub fn walk_keys_unit_vector(keys: &[LogicalKey]) -> (f64, f64) {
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

/// Compute walk-only `WASD` keys for forward patrol given bearing and signed lateral offset.
pub fn bearing_to_patrol_walk_keys(bearing_deg: f64, signed_lateral_px: f64) -> Vec<LogicalKey> {
    let mut keys = vec![LogicalKey::MoveForward];
    if bearing_deg <= -DIAGONAL_WALK_BEARING_DEG {
        keys.push(LogicalKey::MoveLeft);
    } else if bearing_deg >= DIAGONAL_WALK_BEARING_DEG {
        keys.push(LogicalKey::MoveRight);
    } else if signed_lateral_px <= -LATERAL_TRIM_DEADBAND_PX {
        keys.push(LogicalKey::MoveLeft);
    } else if signed_lateral_px >= LATERAL_TRIM_DEADBAND_PX {
        keys.push(LogicalKey::MoveRight);
    }
    keys
}

// ===========================================================================
// Mask Cleaning, Water Geometry & Geodesic BFS Helpers
// ===========================================================================

#[inline]
fn ground_bearing_deg(tx: f64, ty: f64, player_xy: (f64, f64)) -> f64 {
    let (px, py) = player_xy;
    (tx - px).atan2((py - ty) / GROUND_FORESHORTENING_Y).to_degrees()
}

fn mask_hud_corners_inplace(mask: &mut [u8], w: usize, h: usize) {
    let clear_rect = |m: &mut [u8], x0: usize, y0: usize, x1: usize, y1: usize| {
        for y in y0.min(h)..y1.min(h) {
            let row = &mut m[y * w..(y + 1) * w];
            row[x0.min(w)..x1.min(w)].fill(0);
        }
    };
    let wf = w as f64;
    let hf = h as f64;
    // Top-left minimap / controls
    clear_rect(
        mask,
        0,
        0,
        (wf * 190.0 / 1280.0).round() as usize,
        (hf * 115.0 / 720.0).round() as usize,
    );
    // Top-right HUD icons
    clear_rect(
        mask,
        (wf * 0.58).round() as usize,
        0,
        w,
        (hf * 110.0 / 720.0).round() as usize,
    );
    // Bottom-right tool / rod / UID HUD
    clear_rect(
        mask,
        (wf * 0.86).round() as usize,
        (hf * 0.72).round() as usize,
        w,
        h,
    );
    // Bottom-left HUD
    clear_rect(
        mask,
        0,
        (hf * 0.85).round() as usize,
        (wf * 0.17).round() as usize,
        h,
    );
}

fn mask_hud_and_player_inplace(mask: &mut [u8], w: u32, h: u32) {
    mask_hud_corners_inplace(mask, w as usize, h as usize);
    let sprite = build_player_sprite_mask(w, h);
    for (m, &sp) in mask.iter_mut().zip(sprite.iter()) {
        if sp != 0 {
            *m = 0;
        }
    }
}

fn water_fraction_at(water_mask: &[u8], w: usize, h: usize, x_ref: f64, y_ref: f64, win: isize) -> Option<f64> {
    if water_mask.len() != w * h || w == 0 || h == 0 {
        return None;
    }
    let ix = (x_ref * (w as f64) / f64::from(REF_WIDTH)).round() as isize;
    let iy = (y_ref * (h as f64) / f64::from(REF_HEIGHT)).round() as isize;
    if ix < win || iy < win || ix >= (w as isize) - win || iy >= (h as isize) - win {
        return None;
    }
    let mut hits = 0usize;
    let mut total = 0usize;
    for dy in -win..=win {
        let row = ((iy + dy) as usize) * w;
        for dx in -win..=win {
            total += 1;
            if water_mask[row + ((ix + dx) as usize)] > 0 {
                hits += 1;
            }
        }
    }
    if total == 0 {
        None
    } else {
        Some(hits as f64 / total as f64)
    }
}

/// Return `-1` when pond water lies to the left of `heading_xy`, `+1` right, `0` ambiguous.
pub fn detect_water_side(
    water_mask: &[u8],
    width: u32,
    height: u32,
    player_xy: (f64, f64),
    heading_xy: (f64, f64),
    standoff_px: f64,
) -> i32 {
    let w = width as usize;
    let h = height as usize;
    if water_mask.len() != w * h || w == 0 || h == 0 {
        return 0;
    }
    let (px, py) = player_xy;
    let (mut hx, mut hy) = heading_xy;
    let norm = hx.hypot(hy);
    if !norm.is_finite() || norm < 10.0 {
        hx = 0.0;
        hy = -1.0;
    } else {
        hx /= norm;
        hy /= norm;
    }
    // Right perpendicular of screen heading `(hx, hy)` (forward `(0, -1)` -> right `(+1, 0)`).
    let (rx, ry) = (-hy, hx);
    let alongs = [0.0, 45.0, 90.0];
    let lats = [standoff_px + 55.0, standoff_px + 100.0, standoff_px + 150.0];

    let side_score = |sign: f64| -> f64 {
        let mut sum = 0.0;
        let mut cnt = 0usize;
        for &d in &alongs {
            for &lat in &lats {
                let x = px + hx * d + sign * rx * lat;
                let y = py + hy * d + sign * ry * lat;
                if let Some(frac) = water_fraction_at(water_mask, w, h, x, y, 2) {
                    sum += frac;
                    cnt += 1;
                }
            }
        }
        if cnt > 0 {
            sum / (cnt as f64)
        } else {
            0.0
        }
    };

    let left = side_score(-1.0);
    let right = side_score(1.0);
    if left >= 0.25 && left >= right + 0.18 {
        -1
    } else if right >= 0.25 && right >= left + 0.18 {
        1
    } else {
        0
    }
}

/// Return `true` when pond water blocks the forward walking corridor straight ahead of `player_xy`.
pub fn detect_water_ahead(
    water_mask: &[u8],
    width: u32,
    height: u32,
    player_xy: (f64, f64),
) -> bool {
    let w = width as usize;
    let h = height as usize;
    if water_mask.len() != w * h || w == 0 || h == 0 {
        return false;
    }
    let (px, py) = player_xy;
    for d in [45.0, 80.0, 115.0, 150.0] {
        let mut hits = 0usize;
        for lat in [-22.0, 0.0, 22.0] {
            let ix = ((px + lat) * (w as f64) / f64::from(REF_WIDTH))
                .round()
                .clamp(0.0, (w - 1) as f64) as usize;
            let iy = ((py - d) * (h as f64) / f64::from(REF_HEIGHT))
                .round()
                .clamp(0.0, (h - 1) as f64) as usize;
            if water_mask[iy * w + ix] > 0 {
                hits += 1;
            }
        }
        if hits >= 2 {
            return true;
        }
    }
    false
}

fn segment_crosses_water(
    water_mask: &[u8],
    width: u32,
    height: u32,
    a_xy: (f64, f64),
    b_xy: (f64, f64),
) -> bool {
    let w = width as usize;
    let h = height as usize;
    if water_mask.len() != w * h || w == 0 || h == 0 {
        return false;
    }
    let dist = (b_xy.0 - a_xy.0).hypot(b_xy.1 - a_xy.1);
    if dist < 24.0 {
        return false;
    }
    let samples = 28usize;
    let mut hits = 0usize;
    let mut total = 0usize;
    for i in 0..=samples {
        let t = 0.16 + (0.86 - 0.16) * (i as f64 / samples as f64);
        let x = a_xy.0 + (b_xy.0 - a_xy.0) * t;
        let y = a_xy.1 + (b_xy.1 - a_xy.1) * t;
        if let Some(frac) = water_fraction_at(water_mask, w, h, x, y, 1) {
            total += 1;
            if frac >= 0.5 {
                hits += 1;
            }
        }
    }
    total >= 4 && (hits as f64 / total as f64) >= 0.32
}

fn geodesic_bfs(
    labels: &[u32],
    target_label: u32,
    sw: usize,
    sh: usize,
    sx: usize,
    sy: usize,
) -> (Vec<f32>, f32) {
    let mut dist = vec![-1.0f32; sw * sh];
    if sx >= sw || sy >= sh || labels[sy * sw + sx] != target_label {
        return (dist, 0.0);
    }
    let mut queue = VecDeque::with_capacity(256);
    dist[sy * sw + sx] = 0.0;
    queue.push_back((sx, sy));
    let nbrs: [(isize, isize, f32); 8] = [
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, 1.4142),
        (1, -1, 1.4142),
        (-1, 1, 1.4142),
        (1, 1, 1.4142),
    ];
    let mut max_d = 0.0f32;
    while let Some((cx, cy)) = queue.pop_front() {
        let cd = dist[cy * sw + cx];
        if cd > max_d {
            max_d = cd;
        }
        for (dx, dy, weight) in nbrs {
            let nx = cx as isize + dx;
            let ny = cy as isize + dy;
            if nx < 0 || ny < 0 || nx >= sw as isize || ny >= sh as isize {
                continue;
            }
            let nidx = (ny as usize) * sw + (nx as usize);
            if labels[nidx] != target_label {
                continue;
            }
            let nd = cd + weight;
            if dist[nidx] < 0.0 || nd < dist[nidx] {
                dist[nidx] = nd;
                queue.push_back((nx as usize, ny as usize));
            }
        }
    }
    (dist, max_d)
}

fn sample_frontier_point(
    dist_map: &[f32],
    sw: usize,
    sh: usize,
    max_d_cells: f32,
    arc_cells: f32,
    player_xy: (f64, f64),
    preferred_side_sign: i32,
) -> Option<(f64, f64, f64)> {
    let target = arc_cells.clamp(0.0, max_d_cells);
    let mut band = vec![0u8; sw * sh];
    let mut count = 0usize;
    for (i, &d) in dist_map.iter().enumerate() {
        if d >= 0.0 && d >= (target - 2.5).max(0.0) && d <= target + 2.5 {
            band[i] = 255;
            count += 1;
        }
    }
    if count == 0 {
        for (i, &d) in dist_map.iter().enumerate() {
            if d >= 0.0 && d >= (max_d_cells - 1.5).max(0.0) {
                band[i] = 255;
                count += 1;
            }
        }
    }
    if count == 0 {
        return None;
    }

    let cc = connected_components_8(&band, sw as u32, sh as u32).ok()?;
    let scale = f64::from(PLAN_DOWNSCALE);
    let mut best: Option<(f64, f64, f64, f64)> = None;
    for st in &cc.stats {
        let tx = st.cx * scale;
        let ty = st.cy * scale;
        let bearing = ground_bearing_deg(tx, ty, player_xy);
        if bearing.abs() > 110.0 {
            continue;
        }
        let mut score = bearing.abs();
        if preferred_side_sign != 0
            && bearing * f64::from(preferred_side_sign) < 0.0
            && bearing.abs() >= 42.0
        {
            score += 38.0;
        }
        if best.is_none_or(|b| score < b.3) {
            best = Some((tx, ty, bearing, score));
        }
    }
    best.map(|(x, y, b, _)| (x, y, b))
}

fn count_rear_ribbon_px(ribbon: &[u8], sw: usize, sh: usize, px_s: usize, py_s: usize) -> usize {
    let y0 = (py_s + 4).min(sh);
    let y1 = (py_s + 60).min(sh);
    let x0 = px_s.saturating_sub(50);
    let x1 = (px_s + 50).min(sw);
    let mut cnt = 0usize;
    for y in y0..y1 {
        let row = &ribbon[y * sw..(y + 1) * sw];
        for &v in &row[x0..x1] {
            if v > 0 {
                cnt += 1;
            }
        }
    }
    cnt * ((PLAN_DOWNSCALE * PLAN_DOWNSCALE) as usize)
}

/// Check for a horizontal 90° side arm beside/just behind the player's feet after slight overshoot.
fn check_overshot_side_arm(
    ribbon: &[u8],
    sw: usize,
    sh: usize,
    px_s: usize,
    py_s: usize,
    player_xy: (f64, f64),
    rear_px: usize,
    mask_px: usize,
    mode: ActivePatrolMode,
    preferred_side_sign: i32,
) -> Option<PatrolPlan> {
    let y0 = py_s.saturating_sub(6);
    let y1 = (py_s + 24).min(sh);
    if y1 <= y0 {
        return None;
    }
    let scale = PLAN_DOWNSCALE as usize;
    let side_arm_px = |x_start: usize, x_end: usize| -> usize {
        if x_end <= x_start {
            return 0;
        }
        let mut min_col = usize::MAX;
        let mut max_col = 0usize;
        let mut count = 0usize;
        for y in y0..y1 {
            let row = &ribbon[y * sw..(y + 1) * sw];
            for x in x_start..x_end {
                if row[x] > 0 {
                    count += 1;
                    if x < min_col {
                        min_col = x;
                    }
                    if x > max_col {
                        max_col = x;
                    }
                }
            }
        }
        if count == 0 || (max_col - min_col + 1) * scale < 96 {
            return 0;
        }
        count * scale * scale
    };

    let left_px = side_arm_px(px_s.saturating_sub(65), px_s.saturating_sub(18));
    let right_px = side_arm_px((px_s + 18).min(sw), (px_s + 65).min(sw));
    if left_px.max(right_px) < 420 {
        return None;
    }
    let sign = if preferred_side_sign < 0 && left_px >= 420 {
        -1.0
    } else if preferred_side_sign > 0 && right_px >= 420 {
        1.0
    } else if left_px >= right_px {
        -1.0
    } else {
        1.0
    };
    let (px, py) = player_xy;
    Some(PatrolPlan {
        mode,
        found: true,
        at_dead_end: false,
        bearing_deg: sign * 88.0,
        preview_bearing_deg: sign * 88.0,
        signed_lateral_px: sign * 120.0,
        dist_to_line_px: 0.0,
        reach_px: 140.0,
        target_xy: (px + sign * 180.0, py),
        preview_xy: (px + sign * 240.0, py),
        rear_px,
        mask_px,
        water_side: 0,
        water_ahead: false,
        // RR3: synthetic ~88° rear/side-arm recovery pivot; NOT a verified forward attached route.
        is_recovery_turn: true,
    })
}

// ===========================================================================
// 1. White-Line 2D Geodesic Pure Pursuit Planner
// ===========================================================================

/// Compute a 2D Pure Pursuit patrol plan along the tilled-soil white line from `seg`.
pub fn plan_white_line_patrol(
    seg: &InlandSegResult,
    player_xy: (f64, f64),
    preferred_side_sign: i32,
) -> PatrolPlan {
    let expected = (seg.width as usize).saturating_mul(seg.height as usize);
    if seg.white_line_mask.len() != expected || seg.width == 0 || seg.height == 0 {
        return PatrolPlan::missing(ActivePatrolMode::WhiteLine, 0, 0);
    }

    let mut clean = seg.white_line_mask.clone();
    mask_hud_and_player_inplace(&mut clean, seg.width, seg.height);
    let mask_px = clean.iter().filter(|&&v| v > 0).count();
    if mask_px < WHITE_LINE_MIN_MASK_PX {
        return PatrolPlan::missing(ActivePatrolMode::WhiteLine, 0, mask_px);
    }

    let Ok(small_raw) = resize_mask_nearest(&clean, seg.width, seg.height, PLAN_W, PLAN_H) else {
        return PatrolPlan::missing(ActivePatrolMode::WhiteLine, 0, mask_px);
    };
    let k5 = match morph_ellipse_kernel(5, 5) {
        Ok(k) => k,
        Err(_) => return PatrolPlan::missing(ActivePatrolMode::WhiteLine, 0, mask_px),
    };
    let ribbon = morph_close_u8(&small_raw, PLAN_W, PLAN_H, &k5).unwrap_or(small_raw);

    let sw = PLAN_W as usize;
    let sh = PLAN_H as usize;
    let scale = f64::from(PLAN_DOWNSCALE);
    let px_s = (player_xy.0 / scale).round().clamp(0.0, (sw - 1) as f64) as usize;
    let py_s = (player_xy.1 / scale).round().clamp(0.0, (sh - 1) as f64) as usize;
    let rear_px = count_rear_ribbon_px(&ribbon, sw, sh, px_s, py_s);

    // Block ribbon strictly behind player feet so Pure Pursuit advances monotonically forward.
    let mut fwd = ribbon.clone();
    let rear_y = (py_s + 6).min(sh);
    for y in rear_y..sh {
        fwd[y * sw..(y + 1) * sw].fill(0);
    }

    let Ok(cc) = connected_components_8(&fwd, PLAN_W, PLAN_H) else {
        return PatrolPlan::missing(ActivePatrolMode::WhiteLine, rear_px, mask_px);
    };

    let anchor_y_s = py_s.saturating_sub(6) as f64;
    let mut candidates: Vec<(f64, u32, usize, usize)> = Vec::new();
    for st in &cc.stats {
        let span = f64::from(st.width).hypot(f64::from(st.height)) * scale;
        if st.area < 4 || span < 24.0 {
            continue;
        }
        let mut best_d = f64::INFINITY;
        let mut best_pt = (0usize, 0usize);
        for y in (st.top as usize)..((st.top + st.height) as usize) {
            let row = &cc.labels[y * sw..(y + 1) * sw];
            for x in (st.left as usize)..((st.left + st.width) as usize) {
                if row[x] == st.label {
                    let d = ((x as f64) - (px_s as f64))
                        .hypot((y as f64) - anchor_y_s)
                        * scale;
                    if d < best_d {
                        best_d = d;
                        best_pt = (x, y);
                    }
                }
            }
        }
        if best_d <= WHITE_LINE_MAX_ATTACH_DIST_PX {
            candidates.push((best_d, st.label, best_pt.0, best_pt.1));
        }
    }
    candidates.sort_by(|a, b| a.0.total_cmp(&b.0));

    let water_side = detect_water_side(
        &seg.water_mask,
        seg.width,
        seg.height,
        player_xy,
        (0.0, -1.0),
        WATER_EDGE_STANDOFF_PX,
    );
    let water_ahead = detect_water_ahead(&seg.water_mask, seg.width, seg.height, player_xy);

    let mut chosen: Option<(f64, usize, usize, Vec<f32>, f32)> = None;
    for &(dmin, lbl, sx, sy) in candidates.iter().take(6) {
        let (dist_map, max_d) = geodesic_bfs(&cc.labels, lbl, sw, sh, sx, sy);
        let reach_px = f64::from(max_d) * scale;
        if reach_px >= WHITE_LINE_MIN_FORWARD_REACH_PX {
            chosen = Some((dmin, sx, sy, dist_map, max_d));
            break;
        }
    }

    let Some((dmin, sx, sy, dist_map, max_d)) = chosen else {
        if let Some(mut arm) = check_overshot_side_arm(
            &ribbon,
            sw,
            sh,
            px_s,
            py_s,
            player_xy,
            rear_px,
            mask_px,
            ActivePatrolMode::WhiteLine,
            preferred_side_sign,
        ) {
            arm.water_side = water_side;
            arm.water_ahead = water_ahead;
            return arm;
        }
        let mut dead = PatrolPlan::missing(ActivePatrolMode::WhiteLine, rear_px, mask_px);
        dead.at_dead_end = rear_px >= WHITE_LINE_REAR_DEAD_END_MIN_PX;
        dead.water_side = water_side;
        dead.water_ahead = water_ahead;
        return dead;
    };

    let reach_px = f64::from(max_d) * scale;
    let near_cells = (WHITE_LINE_LOOKAHEAD_PX / scale) as f32;
    let far_cells = (WHITE_LINE_PREVIEW_PX / scale) as f32;
    let near = sample_frontier_point(
        &dist_map,
        sw,
        sh,
        max_d,
        near_cells,
        player_xy,
        preferred_side_sign,
    )
    .unwrap_or((sx as f64 * scale, sy as f64 * scale, 0.0));
    let far = sample_frontier_point(
        &dist_map,
        sw,
        sh,
        max_d,
        far_cells,
        player_xy,
        preferred_side_sign,
    )
    .unwrap_or(near);

    let seed_x = sx as f64 * scale;
    let signed_lateral_px = seed_x - player_xy.0;
    let at_dead_end = reach_px < WHITE_LINE_MIN_FORWARD_REACH_PX
        && rear_px >= WHITE_LINE_REAR_DEAD_END_MIN_PX;

    PatrolPlan {
        mode: ActivePatrolMode::WhiteLine,
        found: true,
        at_dead_end,
        bearing_deg: near.2,
        preview_bearing_deg: far.2,
        signed_lateral_px,
        dist_to_line_px: dmin,
        reach_px,
        target_xy: (near.0, near.1),
        preview_xy: (far.0, far.1),
        rear_px,
        mask_px,
        water_side,
        water_ahead,
        is_recovery_turn: false,
    }
}

// ===========================================================================
// 2. Water-Edge Shoreline Strip Fallback Planner (`water_edge.py` port)
// ===========================================================================

/// Build a quarter-resolution (`320×180`) land-side shoreline ribbon at `standoff_px ± band_half_px`
/// from the `inland_water` boundary (pure Rust `distance_transform_l2_5x5` + morphology).
pub fn build_water_edge_ribbon_small(
    water_mask: &[u8],
    width: u32,
    height: u32,
    standoff_px: f64,
    band_half_px: f64,
) -> Option<Vec<u8>> {
    let expected = (width as usize).saturating_mul(height as usize);
    if water_mask.len() != expected || width == 0 || height == 0 {
        return None;
    }
    let water_px = water_mask.iter().filter(|&&v| v > 0).count();
    if water_px < WATER_EDGE_MIN_WATER_PX {
        return None;
    }

    let small_raw = resize_mask_nearest(water_mask, width, height, PLAN_W, PLAN_H).ok()?;
    let water_bin: Vec<u8> = small_raw
        .into_iter()
        .map(|v| if v > 0 { 255 } else { 0 })
        .collect();
    let k3 = morph_ellipse_kernel(3, 3).ok()?;
    let k5 = morph_ellipse_kernel(5, 5).ok()?;
    let water_open = morph_open_u8(&water_bin, PLAN_W, PLAN_H, &k3).ok()?;
    let water_clean = morph_close_u8(&water_open, PLAN_W, PLAN_H, &k5).ok()?;
    let clean_px = water_clean.iter().filter(|&&v| v > 0).count()
        * ((PLAN_DOWNSCALE * PLAN_DOWNSCALE) as usize);
    if clean_px < WATER_EDGE_MIN_WATER_PX {
        return None;
    }

    let land_u8: Vec<u8> = water_clean
        .iter()
        .map(|&v| if v == 0 { 255 } else { 0 })
        .collect();
    let dist = distance_transform_l2_5x5(&land_u8, PLAN_W, PLAN_H).ok()?;
    let lo = (standoff_px - band_half_px).max(0.0) as f32;
    let hi = (standoff_px + band_half_px) as f32;
    let scale_f = PLAN_DOWNSCALE as f32;

    let mut band = vec![0u8; (PLAN_W * PLAN_H) as usize];
    for i in 0..band.len() {
        let d_px = dist[i] * scale_f;
        if land_u8[i] > 0 && d_px >= lo && d_px <= hi {
            band[i] = 255;
        }
    }
    let band = morph_close_u8(&band, PLAN_W, PLAN_H, &k3).ok()?;
    let cc = connected_components_8(&band, PLAN_W, PLAN_H).ok()?;
    let mut keep = vec![0u8; band.len()];
    let mut kept_cells = 0usize;
    for st in &cc.stats {
        if st.area >= 8 {
            for y in (st.top as usize)..((st.top + st.height) as usize) {
                let row = y * (PLAN_W as usize);
                for x in (st.left as usize)..((st.left + st.width) as usize) {
                    if cc.labels[row + x] == st.label {
                        keep[row + x] = 255;
                        kept_cells += 1;
                    }
                }
            }
        }
    }
    if kept_cells < 8 {
        return None;
    }
    mask_hud_corners_inplace(&mut keep, PLAN_W as usize, PLAN_H as usize);
    Some(keep)
}

/// Compute a shoreline-hugging 2D Pure Pursuit plan along the land-side water-edge strip.
///
/// Honors `locked_water_side` (`-1` water on left / CW, `+1` water on right / CCW, `0` unlocked):
/// if the planned travel puts water on the opposite side, commands a loop-preserving U-turn.
pub fn plan_water_edge_patrol(
    seg: &InlandSegResult,
    player_xy: (f64, f64),
    preferred_side_sign: i32,
    locked_water_side: i32,
) -> PatrolPlan {
    let Some(ribbon) = build_water_edge_ribbon_small(
        &seg.water_mask,
        seg.width,
        seg.height,
        WATER_EDGE_STANDOFF_PX,
        WATER_EDGE_BAND_HALF_PX,
    ) else {
        return PatrolPlan::missing(ActivePatrolMode::WaterEdge, 0, 0);
    };

    plan_shoreline_ribbon_patrol(
        ActivePatrolMode::WaterEdge,
        seg,
        &ribbon,
        None,
        player_xy,
        preferred_side_sign,
        locked_water_side,
    )
}

/// Build the pure-Rust `inner_bank` smoothed steering water mask and optional [`BankDivider`]
/// in canonical water-on-left quarter-resolution (`w × h`, typically `320×180`).
///
/// Mirrors MaaPetit's `inner_bank.py::_inner_envelope` + `_divider` without OpenCV:
/// 1. Keeps significant water pools (`area >= 180`, total `>= 950`).
/// 2. Applies vertical directional closing (`3×65`) along the travel axis.
/// 3. Computes 2D convex hull (`convex_hull_2d` + `fill_convex_poly_u8`) and fills local cove
///    pockets (`hypot(w, h) <= 88`) plus narrow land spurs reaching the border (`dist > 1.5 * 44`).
/// 4. Detects narrow inter-pond land dividers (`gap ∈ [12, 88]`) between vertically overlapping
///    pools and bridges the navigation steering copy across the divider mouth.
pub fn build_inner_bank_envelope_small(
    water_small_left: &[u8],
    w: u32,
    h: u32,
) -> Option<(Vec<u8>, Option<BankDivider>)> {
    let wu = w as usize;
    let hu = h as usize;
    if water_small_left.len() != wu.saturating_mul(hu) || wu == 0 || hu == 0 {
        return None;
    }

    let cc0 = connected_components_8(water_small_left, w, h).ok()?;
    let mut keep = vec![false; cc0.stats.len() + 1];
    let mut kept_px = 0usize;
    for st in &cc0.stats {
        // In canonical water-on-left coordinates (player centered at x_s = 160), only keep pools
        // touching the active left bank (`st.left < 175`) so a separate pond visible across a
        // narrow grass island on the far right (`x >= 175`) never pulls the 2D convex hull across
        // the player's walkable grass island.
        if (st.area as usize) >= INNER_BANK_MIN_POOL_AREA && (st.left as usize) < 175 {
            keep[st.label as usize] = true;
            kept_px += st.area as usize;
        }
    }
    if kept_px < INNER_BANK_MIN_TOTAL_WATER {
        return None;
    }

    let mut steering = vec![0u8; wu * hu];
    for (idx, &lbl) in cc0.labels.iter().enumerate() {
        if lbl > 0 && keep[lbl as usize] {
            steering[idx] = 255;
        }
    }

    // 1. Separable O(W*H) vertical close (`3×65`) bridges short gaps along vertical travel axis.
    steering = crate::vision::ops::morph_close_rect_u8(&steering, w, h, 3, 65).unwrap_or(steering);

    // 2. Convex hull over perimeter pixels of `steering` -> fill local cove pockets.
    let mut boundary_pts: Vec<(i32, i32)> = Vec::new();
    for y in 0..hu {
        let row = y * wu;
        for x in 0..wu {
            if steering[row + x] == 0 {
                continue;
            }
            let on_edge = x == 0
                || y == 0
                || x + 1 == wu
                || y + 1 == hu
                || steering[row + x - 1] == 0
                || steering[row + x + 1] == 0
                || steering[(y - 1) * wu + x] == 0
                || steering[(y + 1) * wu + x] == 0;
            if on_edge {
                boundary_pts.push((x as i32, y as i32));
            }
        }
    }

    let hull = convex_hull_2d(&boundary_pts);
    let mut envelope = vec![0u8; wu * hu];
    if hull.len() >= 3 && fill_convex_poly_u8(&mut envelope, w, h, &hull, 255).is_ok() {
        let mut pockets = vec![0u8; wu * hu];
        for i in 0..(wu * hu) {
            if envelope[i] > 0 && steering[i] == 0 {
                pockets[i] = 255;
            }
        }
        if let Ok(pcc) = connected_components_8(&pockets, w, h) {
            let mut local_fill = vec![false; pcc.stats.len() + 1];
            let mut all_local = true;
            for st in &pcc.stats {
                if f64::from(st.width).hypot(f64::from(st.height))
                    <= (INNER_BANK_MAX_DIVIDER_GAP as f64)
                {
                    local_fill[st.label as usize] = true;
                } else {
                    all_local = false;
                }
            }
            for (i, &lbl) in pcc.labels.iter().enumerate() {
                if lbl > 0 && local_fill[lbl as usize] {
                    steering[i] = 255;
                }
            }

            // 3. Bypass narrow land spurs reaching the border (`radius = 44`, `dist > 1.5 * radius`).
            if !all_local {
                let radius = (INNER_BANK_MAX_DIVIDER_GAP / 2) as f32;
                let inv_steering: Vec<u8> = steering
                    .iter()
                    .map(|&v| if v == 0 { 255 } else { 0 })
                    .collect();
                if let Ok(dt_land) = distance_transform_l2_5x5(&inv_steering, w, h) {
                    let mut not_core = vec![255u8; wu * hu];
                    let mut has_core = false;
                    for i in 0..(wu * hu) {
                        if dt_land[i] > radius {
                            not_core[i] = 0;
                            has_core = true;
                        }
                    }
                    if has_core {
                        if let Ok(dist_from_core) = distance_transform_l2_5x5(&not_core, w, h) {
                            let mut removed = vec![0u8; wu * hu];
                            for i in 0..(wu * hu) {
                                if dist_from_core[i] > radius
                                    && envelope[i] > 0
                                    && steering[i] == 0
                                {
                                    removed[i] = 255;
                                }
                            }
                            if let Ok(rcc) = connected_components_8(&removed, w, h) {
                                let mut spur_labels = vec![false; rcc.stats.len() + 1];
                                for (i, &lbl) in rcc.labels.iter().enumerate() {
                                    if lbl > 0 && dist_from_core[i] > 1.5 * radius {
                                        spur_labels[lbl as usize] = true;
                                    }
                                }
                                for (i, &lbl) in rcc.labels.iter().enumerate() {
                                    if lbl > 0 && spur_labels[lbl as usize] {
                                        steering[i] = 255;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 4. Detect narrow land divider between vertically overlapping pond pools and bridge mouth.
    let divider = detect_bank_divider(&cc0, wu, hu);
    if let Some(div) = divider {
        if div.bottom >= 96 || div.bottom.saturating_sub(div.top) > 64 {
            div.bridge_steering_mask(&mut steering, wu, hu);
        }
    }

    Some((steering, divider))
}

fn detect_bank_divider(
    cc: &crate::vision::ops::ConnectedComponents,
    w: usize,
    h: usize,
) -> Option<BankDivider> {
    let pools: Vec<&crate::vision::ops::ComponentStats> = cc
        .stats
        .iter()
        .filter(|st| {
            let x = st.left as usize;
            let width = st.width as usize;
            let height = st.height as usize;
            x <= 205
                && x + width >= 86
                && width >= 24
                && height >= 8
                && (st.area as usize) >= INNER_BANK_MIN_POOL_AREA
        })
        .collect();

    let mut upper_row = vec![None::<usize>; w];
    let mut lower_row = vec![None::<usize>; w];

    for &top_pool in &pools {
        if top_pool.top > 90 || top_pool.area < 900 {
            continue;
        }
        upper_row.fill(None);
        let ty0 = top_pool.top as usize;
        let ty1 = (top_pool.top + top_pool.height) as usize;
        let tx0 = top_pool.left as usize;
        let tx1 = (top_pool.left + top_pool.width) as usize;
        for x in tx0..tx1.min(w) {
            for y in (ty0..ty1.min(h)).rev() {
                if cc.labels[y * w + x] == top_pool.label {
                    upper_row[x] = Some(y);
                    break;
                }
            }
        }

        for &bot_pool in &pools {
            if bot_pool.label == top_pool.label || (bot_pool.top + bot_pool.height) < 95 {
                continue;
            }
            lower_row.fill(None);
            let by0 = bot_pool.top as usize;
            let by1 = (bot_pool.top + bot_pool.height) as usize;
            let bx0 = bot_pool.left as usize;
            let bx1 = (bot_pool.left + bot_pool.width) as usize;
            for x in bx0..bx1.min(w) {
                for y in by0..by1.min(h) {
                    if cc.labels[y * w + x] == bot_pool.label {
                        lower_row[x] = Some(y);
                        break;
                    }
                }
            }

            let mut cols: Vec<(usize, usize, usize)> = Vec::new();
            for x in 0..w {
                if let (Some(u), Some(l)) = (upper_row[x], lower_row[x]) {
                    if l > u && u >= 22 && l >= 48 {
                        let gap = l - u;
                        if (12..=INNER_BANK_MAX_DIVIDER_GAP).contains(&gap) {
                            cols.push((x, u, l));
                        }
                    }
                }
            }
            if cols.len() < 18 || cols.last().is_none_or(|c| c.0 < 85) || cols[0].0 > 205 {
                continue;
            }

            let mut near = cols.clone();
            near.sort_by_key(|&(x, _, _)| x.abs_diff(160));
            near.truncate(40);
            let mut ups: Vec<usize> = near.iter().map(|&(_, u, _)| u).collect();
            let mut lows: Vec<usize> = near.iter().map(|&(_, _, l)| l).collect();
            ups.sort_unstable();
            lows.sort_unstable();
            let top = ups[ups.len() / 2];
            let bottom = lows[lows.len() / 2];
            if top > 138 || bottom <= top {
                continue;
            }

            let mut x1 = None::<usize>;
            for y in top.saturating_sub(30)..(top + 8).min(h) {
                for x in (0..w).rev() {
                    if cc.labels[y * w + x] == top_pool.label {
                        x1 = Some(x1.map_or(x, |cur| cur.max(x)));
                        break;
                    }
                }
            }
            let mut x2 = None::<usize>;
            for y in bottom.saturating_sub(8)..(bottom + 30).min(h) {
                for x in (0..w).rev() {
                    if cc.labels[y * w + x] == bot_pool.label {
                        x2 = Some(x2.map_or(x, |cur| cur.max(x)));
                        break;
                    }
                }
            }
            let (Some(mut lip1), Some(lip2)) = (x1, x2) else {
                continue;
            };
            if lip1 >= 315 && lip2 < 200 {
                lip1 = lip2.max(cols.last().map_or(lip2, |c| c.0));
            }
            if lip1.min(lip2) < 85 || lip1.abs_diff(lip2) > 80.min((bottom - top) + 20) {
                continue;
            }
            return Some(BankDivider {
                top,
                bottom,
                upper_lip: lip1,
                lower_lip: lip2,
            });
        }
    }
    None
}

fn mirror_mask_horizontal(src: &[u8], w: usize, h: usize) -> Vec<u8> {
    let mut dst = vec![0u8; w * h];
    for y in 0..h {
        let srow = &src[y * w..(y + 1) * w];
        let drow = &mut dst[y * w..(y + 1) * w];
        for x in 0..w {
            drow[w - 1 - x] = srow[x];
        }
    }
    dst
}

/// Compute a 2D Pure Pursuit patrol plan along an inner-bank grass island surrounded by multiple
/// ponds (`inner_bank` mode): smooths coves & narrow spurs via convex-hull chords and bridges
/// narrow inter-pond land dividers in the steering mask while checking actual water safety against
/// the unbridged `seg.water_mask`.
pub fn plan_inner_bank_patrol(
    seg: &InlandSegResult,
    player_xy: (f64, f64),
    preferred_side_sign: i32,
    locked_water_side: i32,
) -> PatrolPlan {
    let expected = (seg.width as usize).saturating_mul(seg.height as usize);
    if seg.water_mask.len() != expected
        || seg.water_px < WATER_EDGE_MIN_WATER_PX
        || seg.width == 0
        || seg.height == 0
    {
        return PatrolPlan::missing(ActivePatrolMode::InnerBank, 0, 0);
    }

    let Ok(mut small) = resize_mask_nearest(&seg.water_mask, seg.width, seg.height, PLAN_W, PLAN_H)
    else {
        return PatrolPlan::missing(ActivePatrolMode::InnerBank, 0, 0);
    };
    let sw = PLAN_W as usize;
    let sh = PLAN_H as usize;
    for y in 0..14.min(sh) {
        small[y * sw..(y + 1) * sw].fill(0);
    }
    for y in 0..26.min(sh) {
        let row = &mut small[y * sw..(y + 1) * sw];
        for x in 0..48.min(sw) {
            row[x] = 0;
        }
        for x in 188.min(sw)..sw {
            row[x] = 0;
        }
    }
    for y in 149.min(sh)..sh {
        let row = &mut small[y * sw..(y + 1) * sw];
        for x in 0..60.min(sw) {
            row[x] = 0;
        }
    }
    for y in 134.min(sh)..sh {
        let row = &mut small[y * sw..(y + 1) * sw];
        for x in 276.min(sw)..sw {
            row[x] = 0;
        }
    }

    let side = if locked_water_side == -1 || locked_water_side == 1 {
        locked_water_side
    } else {
        let mut left_cnt = 0usize;
        let mut right_cnt = 0usize;
        for y in 71..150.min(sh) {
            let row = &small[y * sw..(y + 1) * sw];
            for x in 67..156.min(sw) {
                if row[x] > 0 {
                    left_cnt += 1;
                }
            }
            for x in 164..253.min(sw) {
                if row[x] > 0 {
                    right_cnt += 1;
                }
            }
        }
        let max_c = left_cnt.max(right_cnt);
        if max_c >= 400 && (left_cnt.abs_diff(right_cnt) as f64) >= 0.15 * (max_c as f64) {
            if left_cnt >= right_cnt { -1 } else { 1 }
        } else {
            // When standing right beside a dry inter-pond divider (`y_s ∈ 71..150` has little
            // water), fall back to full-height left/right water balance so right-side (`+1`)
            // dividers are never mis-classified as left-side (`-1`).
            let mut full_left = 0usize;
            let mut full_right = 0usize;
            for y in 14..170.min(sh) {
                let row = &small[y * sw..(y + 1) * sw];
                for x in 0..156.min(sw) {
                    if row[x] > 0 {
                        full_left += 1;
                    }
                }
                for x in 164..sw {
                    if row[x] > 0 {
                        full_right += 1;
                    }
                }
            }
            let full_max = full_left.max(full_right);
            if full_max >= 400
                && (full_left.abs_diff(full_right) as f64) >= 0.10 * (full_max as f64)
            {
                if full_left >= full_right { -1 } else { 1 }
            } else {
                let det = detect_water_side(
                    &seg.water_mask,
                    seg.width,
                    seg.height,
                    player_xy,
                    (0.0, -1.0),
                    WATER_EDGE_STANDOFF_PX,
                );
                if det != 0 {
                    det
                } else if full_max > 0 {
                    if full_left >= full_right { -1 } else { 1 }
                } else {
                    return PatrolPlan::missing(ActivePatrolMode::InnerBank, 0, 0);
                }
            }
        }
    };

    let canonical = if side > 0 {
        mirror_mask_horizontal(&small, sw, sh)
    } else {
        small
    };
    let Some((steering_canon, _divider)) =
        build_inner_bank_envelope_small(&canonical, PLAN_W, PLAN_H)
    else {
        return PatrolPlan::missing(ActivePatrolMode::InnerBank, 0, 0);
    };
    let steering = if side > 0 {
        mirror_mask_horizontal(&steering_canon, sw, sh)
    } else {
        steering_canon
    };

    let land: Vec<u8> = steering
        .iter()
        .map(|&v| if v == 0 { 255 } else { 0 })
        .collect();
    let Ok(dist_s) = distance_transform_l2_5x5(&land, PLAN_W, PLAN_H) else {
        return PatrolPlan::missing(ActivePatrolMode::InnerBank, 0, 0);
    };
    let scale = f64::from(PLAN_DOWNSCALE);
    let lo = ((WATER_EDGE_STANDOFF_PX - WATER_EDGE_BAND_HALF_PX) / scale).max(1.0) as f32;
    let hi = ((WATER_EDGE_STANDOFF_PX + WATER_EDGE_BAND_HALF_PX) / scale) as f32;
    let mut ribbon = vec![0u8; sw * sh];
    for (i, &d) in dist_s.iter().enumerate() {
        if d >= lo && d <= hi {
            ribbon[i] = 255;
        }
    }
    let k3 = match morph_ellipse_kernel(3, 3) {
        Ok(k) => k,
        Err(_) => return PatrolPlan::missing(ActivePatrolMode::InnerBank, 0, 0),
    };
    let mut ribbon = morph_close_u8(&ribbon, PLAN_W, PLAN_H, &k3).unwrap_or(ribbon);
    mask_hud_corners_inplace(&mut ribbon, sw, sh);

    plan_shoreline_ribbon_patrol(
        ActivePatrolMode::InnerBank,
        seg,
        &ribbon,
        Some(&steering),
        player_xy,
        preferred_side_sign,
        locked_water_side,
    )
}

fn plan_shoreline_ribbon_patrol(
    mode: ActivePatrolMode,
    seg: &InlandSegResult,
    ribbon: &[u8],
    side_mask_small: Option<&[u8]>,
    player_xy: (f64, f64),
    preferred_side_sign: i32,
    locked_water_side: i32,
) -> PatrolPlan {
    let sw = PLAN_W as usize;
    let sh = PLAN_H as usize;
    let scale = f64::from(PLAN_DOWNSCALE);
    let mask_px =
        ribbon.iter().filter(|&&v| v > 0).count() * ((PLAN_DOWNSCALE * PLAN_DOWNSCALE) as usize);
    let px_s = (player_xy.0 / scale).round().clamp(0.0, (sw - 1) as f64) as usize;
    let py_s = (player_xy.1 / scale).round().clamp(0.0, (sh - 1) as f64) as usize;
    let rear_px = count_rear_ribbon_px(ribbon, sw, sh, px_s, py_s);

    let detect_side_for_heading = |heading: (f64, f64)| -> i32 {
        if let Some(sm) = side_mask_small {
            detect_water_side(
                sm,
                PLAN_W,
                PLAN_H,
                player_xy,
                heading,
                WATER_EDGE_STANDOFF_PX,
            )
        } else {
            detect_water_side(
                &seg.water_mask,
                seg.width,
                seg.height,
                player_xy,
                heading,
                WATER_EDGE_STANDOFF_PX,
            )
        }
    };

    let water_side = detect_side_for_heading((0.0, -1.0));
    let water_ahead = detect_water_ahead(&seg.water_mask, seg.width, seg.height, player_xy);

    let mut fwd = ribbon.to_vec();
    let rear_y = (py_s + 6).min(sh);
    for y in rear_y..sh {
        fwd[y * sw..(y + 1) * sw].fill(0);
    }
    let Ok(cc) = connected_components_8(&fwd, PLAN_W, PLAN_H) else {
        return PatrolPlan::missing(mode, rear_px, mask_px);
    };

    let anchor_y_s = py_s.saturating_sub(6) as f64;
    let mut candidates: Vec<(f64, f64, u32, usize, usize)> = Vec::new();
    for st in &cc.stats {
        let span = f64::from(st.width).hypot(f64::from(st.height)) * scale;
        if st.area < 6 || span < 36.0 {
            continue;
        }
        let mut best_d = f64::INFINITY;
        let mut best_pt = (0usize, 0usize);
        for y in (st.top as usize)..((st.top + st.height) as usize) {
            let row = &cc.labels[y * sw..(y + 1) * sw];
            for x in (st.left as usize)..((st.left + st.width) as usize) {
                if row[x] == st.label {
                    let d = ((x as f64) - (px_s as f64))
                        .hypot((y as f64) - anchor_y_s)
                        * scale;
                    if d < best_d {
                        best_d = d;
                        best_pt = (x, y);
                    }
                }
            }
        }
        if best_d > WATER_EDGE_MAX_ATTACH_DIST_PX {
            continue;
        }
        let seed_full = (best_pt.0 as f64 * scale, best_pt.1 as f64 * scale);
        // Never attach to the opposite bank across the real unbridged pond surface.
        if segment_crosses_water(&seg.water_mask, seg.width, seg.height, player_xy, seed_full) {
            continue;
        }
        let mut score = best_d + if span < 100.0 { 120.0 } else { 0.0 };
        if preferred_side_sign != 0 {
            let seed_dx = seed_full.0 - player_xy.0;
            let comp_dx = st.cx * scale - player_xy.0;
            if seed_dx * f64::from(preferred_side_sign) < -18.0
                && comp_dx * f64::from(preferred_side_sign) < -35.0
            {
                score += 95.0;
            }
        }
        candidates.push((score, best_d, st.label, best_pt.0, best_pt.1));
    }
    candidates.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));

    let mut chosen: Option<(f64, usize, usize, Vec<f32>, f32)> = None;
    for &(_score, dmin, lbl, sx, sy) in candidates.iter().take(6) {
        let (dist_map, max_d) = geodesic_bfs(&cc.labels, lbl, sw, sh, sx, sy);
        let reach_px = f64::from(max_d) * scale;
        if reach_px >= WATER_EDGE_MIN_FORWARD_REACH_PX {
            chosen = Some((dmin, sx, sy, dist_map, max_d));
            break;
        }
    }

    let Some((dmin, sx, sy, dist_map, max_d)) = chosen else {
        if locked_water_side == -1 || locked_water_side == 1 {
            let turn_sign = -f64::from(locked_water_side);
            return PatrolPlan {
                mode,
                found: true,
                at_dead_end: false,
                bearing_deg: turn_sign * 88.0,
                preview_bearing_deg: turn_sign * 88.0,
                signed_lateral_px: 0.0,
                dist_to_line_px: 0.0,
                reach_px: 0.0,
                target_xy: (player_xy.0 + turn_sign * 200.0, player_xy.1),
                preview_xy: (player_xy.0 + turn_sign * 240.0, player_xy.1),
                rear_px,
                mask_px,
                water_side,
                water_ahead,
                is_recovery_turn: true,
            };
        }
        if let Some(mut arm) = check_overshot_side_arm(
            ribbon,
            sw,
            sh,
            px_s,
            py_s,
            player_xy,
            rear_px,
            mask_px,
            mode,
            preferred_side_sign,
        ) {
            arm.water_side = water_side;
            arm.water_ahead = water_ahead;
            return arm;
        }
        let mut miss = PatrolPlan::missing(mode, rear_px, mask_px);
        miss.water_side = water_side;
        miss.water_ahead = water_ahead;
        return miss;
    };

    let reach_px = f64::from(max_d) * scale;
    let near_cells = (WATER_EDGE_LOOKAHEAD_PX / scale) as f32;
    let far_cells = (WATER_EDGE_PREVIEW_PX / scale) as f32;
    let near = sample_frontier_point(
        &dist_map,
        sw,
        sh,
        max_d,
        near_cells,
        player_xy,
        preferred_side_sign,
    )
    .unwrap_or((sx as f64 * scale, sy as f64 * scale, 0.0));
    let far = sample_frontier_point(
        &dist_map,
        sw,
        sh,
        max_d,
        far_cells,
        player_xy,
        preferred_side_sign,
    )
    .unwrap_or(near);

    if locked_water_side == -1 || locked_water_side == 1 {
        let planned_side = detect_side_for_heading((far.0 - player_xy.0, far.1 - player_xy.1));
        if planned_side == -locked_water_side {
            let turn_sign = -f64::from(locked_water_side);
            return PatrolPlan {
                mode,
                found: true,
                at_dead_end: false,
                bearing_deg: turn_sign * 176.0,
                preview_bearing_deg: turn_sign * 176.0,
                signed_lateral_px: (sx as f64 * scale) - player_xy.0,
                dist_to_line_px: (dmin - WATER_EDGE_BAND_HALF_PX).max(0.0),
                reach_px: 0.0,
                target_xy: (near.0, near.1),
                preview_xy: (far.0, far.1),
                rear_px,
                mask_px,
                water_side,
                water_ahead,
                is_recovery_turn: true,
            };
        }
    }

    PatrolPlan {
        mode,
        found: true,
        at_dead_end: false,
        bearing_deg: near.2,
        preview_bearing_deg: far.2,
        signed_lateral_px: (sx as f64 * scale) - player_xy.0,
        dist_to_line_px: (dmin - WATER_EDGE_BAND_HALF_PX).max(0.0),
        reach_px,
        target_xy: (near.0, near.1),
        preview_xy: (far.0, far.1),
        rear_px,
        mask_px,
        water_side,
        water_ahead,
        is_recovery_turn: false,
    }
}

// ===========================================================================
// 3. Pure-Rust Ground Visual Displacement Measurement (`phase_correlate_hann`)
// ===========================================================================

/// Measure signed world visual shift `(dx, dy)` in canonical `1280×720` pixels between two
/// consecutive frames using pure-Rust 2D Hann-windowed phase correlation (`vision::ops`),
/// masking out HUD borders and the central player sprite.
///
/// Returns `None` when correlation response is too weak (`< 0.05`) so night/blur frames are
/// never misread as standing still.
pub fn measure_ground_shift_px(prev: &BgrImage, cur: &BgrImage) -> Option<(f64, f64)> {
    if prev.width() != cur.width() || prev.height() != cur.height() || prev.width() < 64 || prev.height() < 64 {
        return None;
    }
    let w = prev.width();
    let h = prev.height();
    let x0 = ((f64::from(w) * 200.0 / f64::from(REF_WIDTH)).round() as u32).min(w - 1);
    let x1 = ((f64::from(w) * 1080.0 / f64::from(REF_WIDTH)).round() as u32).clamp(x0 + 1, w);
    let y0 = ((f64::from(h) * 120.0 / f64::from(REF_HEIGHT)).round() as u32).min(h - 1);
    let y1 = ((f64::from(h) * 600.0 / f64::from(REF_HEIGHT)).round() as u32).clamp(y0 + 1, h);
    let cw = x1 - x0;
    let ch = y1 - y0;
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
        // Mask central player sprite region so walk-in-place leg animation does not read as motion.
        let pw = PATCH_W as usize;
        for y in 34..74 {
            let row = &mut gray[y * pw..(y + 1) * pw];
            row[64..96].fill(mean);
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

// ===========================================================================
// 4. Stateful Patrol Controller (`Loop` + `Turnaround` + Auto Fallback)
// ===========================================================================

/// Configuration for [`PondPatrolController`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PatrolControllerConfig {
    pub patrol_mode: PondPatrolMode,
    pub route_mode: PondRouteMode,
    /// Duration of one walk pulse in milliseconds.
    pub walk_pulse_ms: u64,
    /// Settle duration after an in-place pivot or turnaround step.
    pub pivot_settle_ms: u64,
    /// Consecutive dead-end frames before triggering a turnaround (`Turnaround` mode).
    pub dead_end_confirm_ticks: usize,
    /// Consecutive low-motion walk ticks before triggering stall recovery / turnaround.
    pub stall_confirm_ticks: usize,
    /// Minimum visual shift (1280×720 px) counted as real walking progress.
    pub stall_min_shift_px: f64,
    /// Consecutive missing white-line ticks in `Auto` mode before falling back to `WaterEdge`.
    pub auto_fallback_missing_ticks: usize,
    /// Maximum consecutive `SearchSweep` commands emitted without reacquiring an attached route
    /// before tripping `SafetyStop("pond_route_lost")` (`0` = disabled, default `12`).
    pub max_consecutive_search_sweeps: usize,
    /// Maximum consecutive `Turnaround` attempts that exhaust yaw budget without locking the
    /// reverse route before tripping `SafetyStop("pond_turnaround_failed")` (`0` = disabled, default `3`).
    pub max_consecutive_failed_turnarounds: usize,
    /// Maximum consecutive `Loop`-mode stall pivot recoveries without real walking progress
    /// before tripping `SafetyStop("pond_loop_stalled")` (`0` = disabled, default `4`).
    pub max_loop_stall_recoveries: usize,
    /// Maximum consecutive non-walking recovery ticks across ANY mix of `Pivot`, `SearchSweep`,
    /// and unattached `is_recovery_turn` plans before escalating (`Turnaround`) or tripping
    /// `SafetyStop` (`Loop` / unattached route) (`0` = disabled, default `12`).
    pub max_consecutive_no_walk_ticks: usize,
}

impl Default for PatrolControllerConfig {
    fn default() -> Self {
        Self {
            patrol_mode: PondPatrolMode::Auto,
            route_mode: PondRouteMode::Loop,
            walk_pulse_ms: 160,
            pivot_settle_ms: 80,
            dead_end_confirm_ticks: 2,
            stall_confirm_ticks: 3,
            stall_min_shift_px: DEFAULT_STALL_SHIFT_PX,
            auto_fallback_missing_ticks: 1,
            max_consecutive_search_sweeps: 12,
            max_consecutive_failed_turnarounds: 3,
            max_loop_stall_recoveries: 4,
            max_consecutive_no_walk_ticks: 12,
        }
    }
}

/// Default camera yaw sensitivity prior (relative mouse mickeys per degree).
/// `7.5 mickeys/deg` aligns with `TURNAROUND_MIN_DX = 900` (`120°`), `TURNAROUND_STEP_DX = 180`
/// (`24°`), and `TURNAROUND_MAX_DX = 3800`; `min_total_dx` scales dynamically as `120° × cam_px_per_deg`
/// so high-sensitivity mice can smoothly contract down to `MIN_CAM_PX_PER_DEG = 1.8`.
const DEFAULT_CAM_PX_PER_DEG: f64 = 7.5;
const MIN_CAM_PX_PER_DEG: f64 = 1.8;
const MAX_CAM_PX_PER_DEG: f64 = 20.0;
const CAM_PX_PER_DEG_EMA_ALPHA: f64 = 0.35;

/// Stateful walk-only inland pond patrol controller handling white-line tracking, automatic
/// `water_edge` fallback, `Loop` vs `Turnaround` direction reversal, lost-line recovery,
/// visual stall detection, online camera yaw calibration, and bounded anti-loop circuit breakers.
#[derive(Debug, Clone)]
pub struct PondPatrolController {
    cfg: PatrolControllerConfig,
    active_mode: ActivePatrolMode,
    /// `+1` forward nominal direction, `-1` reversed after turnaround.
    direction_sign: i32,
    /// Locked water-edge side (`-1` water on left / CW, `+1` water on right / CCW, `0` unlocked).
    locked_water_side: i32,
    preferred_side_sign: i32,
    missing_white_line_streak: usize,
    missing_route_streak: usize,
    dead_end_streak: usize,
    stall_streak: usize,
    search_step_idx: usize,
    consecutive_search_sweeps: usize,
    failed_turnaround_streak: usize,
    loop_stall_recoveries: usize,
    no_walk_recovery_ticks: usize,
    /// Previous in-place `Pivot` yaw sign (`-1`/`+1`/`0`) and consecutive sign-flip count used
    /// for exponential oscillation damping (`0.5^flip_streak`, aligned with MaaPetit `patrol.py`).
    last_pivot_sign: i32,
    pivot_flip_streak: u32,
    /// Short 2-tick hysteresis after leaving `water_ahead` so narrow S-curves with land-side
    /// obstacles do not oscillate back toward water on the very next walk tick.
    water_ahead_hold_ticks: u8,
    turnaround_count: u32,
    /// Online EMA camera yaw sensitivity (`mickeys / deg`), updated on locked turnarounds.
    cam_px_per_deg: f64,
}

impl PondPatrolController {
    pub fn new(cfg: PatrolControllerConfig) -> Self {
        let initial_mode = match cfg.patrol_mode {
            PondPatrolMode::WaterEdge => ActivePatrolMode::WaterEdge,
            PondPatrolMode::InnerBank => ActivePatrolMode::InnerBank,
            PondPatrolMode::Auto | PondPatrolMode::WhiteLine => ActivePatrolMode::WhiteLine,
        };
        Self {
            cfg,
            active_mode: initial_mode,
            direction_sign: 1,
            locked_water_side: 0,
            preferred_side_sign: 0,
            missing_white_line_streak: 0,
            missing_route_streak: 0,
            dead_end_streak: 0,
            stall_streak: 0,
            search_step_idx: 0,
            consecutive_search_sweeps: 0,
            failed_turnaround_streak: 0,
            loop_stall_recoveries: 0,
            no_walk_recovery_ticks: 0,
            last_pivot_sign: 0,
            pivot_flip_streak: 0,
            water_ahead_hold_ticks: 0,
            turnaround_count: 0,
            cam_px_per_deg: DEFAULT_CAM_PX_PER_DEG,
        }
    }

    pub const fn cam_px_per_deg(&self) -> f64 {
        self.cam_px_per_deg
    }

    /// Update online `cam_px_per_deg` EMA from a visually locked 180° turnaround's total yaw `total_dx`.
    pub fn observe_turnaround_yaw(&mut self, total_dx: i32) {
        let obs = (f64::from(total_dx.abs())) / 180.0;
        if obs.is_finite() && (MIN_CAM_PX_PER_DEG..=MAX_CAM_PX_PER_DEG).contains(&obs) {
            self.cam_px_per_deg = ((1.0 - CAM_PX_PER_DEG_EMA_ALPHA) * self.cam_px_per_deg
                + CAM_PX_PER_DEG_EMA_ALPHA * obs)
                .clamp(MIN_CAM_PX_PER_DEG, MAX_CAM_PX_PER_DEG);
        }
    }

    /// Relative camera-yaw gain scale (`1.0` at `DEFAULT_CAM_PX_PER_DEG = 7.5`).
    fn yaw_scale(&self) -> f64 {
        (self.cam_px_per_deg / DEFAULT_CAM_PX_PER_DEG).clamp(0.24, 2.7)
    }

    pub const fn active_mode(&self) -> ActivePatrolMode {
        self.active_mode
    }

    pub const fn direction_sign(&self) -> i32 {
        self.direction_sign
    }

    pub const fn locked_water_side(&self) -> i32 {
        self.locked_water_side
    }

    pub const fn stall_streak(&self) -> usize {
        self.stall_streak
    }

    pub const fn turnaround_count(&self) -> u32 {
        self.turnaround_count
    }

    pub const fn consecutive_search_sweeps(&self) -> usize {
        self.consecutive_search_sweeps
    }

    pub const fn failed_turnaround_streak(&self) -> usize {
        self.failed_turnaround_streak
    }

    pub const fn loop_stall_recoveries(&self) -> usize {
        self.loop_stall_recoveries
    }

    pub const fn no_walk_recovery_ticks(&self) -> usize {
        self.no_walk_recovery_ticks
    }

    /// Returns `true` when consecutive unconfirmed turnarounds have reached the configured cap.
    pub const fn turnaround_failure_limit_reached(&self) -> bool {
        self.cfg.max_consecutive_failed_turnarounds > 0
            && self.failed_turnaround_streak >= self.cfg.max_consecutive_failed_turnarounds
    }

    /// Reset transient search/stall counters (e.g. after returning from a catch).
    pub fn reset_transient_streaks(&mut self) {
        self.missing_route_streak = 0;
        self.dead_end_streak = 0;
        self.stall_streak = 0;
        self.search_step_idx = 0;
        self.consecutive_search_sweeps = 0;
        self.failed_turnaround_streak = 0;
        self.loop_stall_recoveries = 0;
        self.no_walk_recovery_ticks = 0;
        self.last_pivot_sign = 0;
        self.pivot_flip_streak = 0;
        self.water_ahead_hold_ticks = 0;
    }

    /// Feed measured visual ground displacement after a walk step to update stall state.
    pub fn observe_walk_motion(&mut self, shift_px: Option<(f64, f64)>) {
        let Some((dx, dy)) = shift_px else {
            return;
        };
        if dx.hypot(dy) < self.cfg.stall_min_shift_px {
            self.stall_streak = self.stall_streak.saturating_add(1);
        } else {
            self.stall_streak = 0;
            self.loop_stall_recoveries = 0;
            self.failed_turnaround_streak = 0;
            self.no_walk_recovery_ticks = 0;
        }
    }

    /// Plan one frame according to `patrol_mode` (`Auto` tries white line first, then falls back
    /// to `WaterEdge` when white line is absent and sufficient pond water is segmented).
    pub fn plan_frame(&mut self, seg: &InlandSegResult) -> PatrolPlan {
        let player_xy = (
            f64::from(PLAYER_TILE_CENTER_XY.0),
            f64::from(PLAYER_TILE_CENTER_XY.1),
        );
        match self.cfg.patrol_mode {
            PondPatrolMode::WhiteLine => {
                self.active_mode = ActivePatrolMode::WhiteLine;
                plan_white_line_patrol(seg, player_xy, self.preferred_side_sign)
            }
            PondPatrolMode::WaterEdge => {
                self.active_mode = ActivePatrolMode::WaterEdge;
                let plan = plan_water_edge_patrol(
                    seg,
                    player_xy,
                    self.preferred_side_sign,
                    self.locked_water_side,
                );
                if self.locked_water_side == 0 && (plan.water_side == -1 || plan.water_side == 1) {
                    self.locked_water_side = plan.water_side;
                }
                plan
            }
            PondPatrolMode::InnerBank => {
                self.active_mode = ActivePatrolMode::InnerBank;
                let plan = plan_inner_bank_patrol(
                    seg,
                    player_xy,
                    self.preferred_side_sign,
                    self.locked_water_side,
                );
                if self.locked_water_side == 0 && (plan.water_side == -1 || plan.water_side == 1) {
                    self.locked_water_side = plan.water_side;
                }
                plan
            }
            PondPatrolMode::Auto => {
                let wl = plan_white_line_patrol(seg, player_xy, self.preferred_side_sign);
                if wl.found || wl.at_dead_end {
                    self.missing_white_line_streak = 0;
                    self.active_mode = ActivePatrolMode::WhiteLine;
                    return wl;
                }
                self.missing_white_line_streak = self.missing_white_line_streak.saturating_add(1);
                if self.missing_white_line_streak >= self.cfg.auto_fallback_missing_ticks
                    && seg.water_px >= WATER_EDGE_MIN_WATER_PX
                {
                    let we = plan_water_edge_patrol(
                        seg,
                        player_xy,
                        self.preferred_side_sign,
                        self.locked_water_side,
                    );
                    if we.found {
                        self.active_mode = ActivePatrolMode::WaterEdge;
                        if self.locked_water_side == 0 && (we.water_side == -1 || we.water_side == 1)
                        {
                            self.locked_water_side = we.water_side;
                        }
                        return we;
                    }
                }
                wl
            }
        }
    }

    /// Translate a single-frame [`PatrolPlan`] into a walk-only [`PatrolCommand`].
    pub fn decide_command(&mut self, plan: &PatrolPlan) -> PatrolCommand {
        // 0. Circuit breaker: consecutive unconfirmed turnarounds exhausted budget.
        if self.turnaround_failure_limit_reached() {
            return PatrolCommand::SafetyStop {
                code: "pond_turnaround_failed",
                message: format!(
                    "turnaround exhausted yaw budget without locking reverse route for {} consecutive attempt(s); stopping safely",
                    self.failed_turnaround_streak
                ),
            };
        }

        // 1. Persistent stall recovery (flip direction in `Turnaround`, or bounded pivot in `Loop`).
        if self.stall_streak >= self.cfg.stall_confirm_ticks.max(1) {
            self.stall_streak = 0;
            if self.cfg.route_mode == PondRouteMode::Turnaround {
                return self.trigger_turnaround(plan.water_side);
            }
            self.loop_stall_recoveries = self.loop_stall_recoveries.saturating_add(1);
            if self.cfg.max_loop_stall_recoveries > 0
                && self.loop_stall_recoveries >= self.cfg.max_loop_stall_recoveries
            {
                return PatrolCommand::SafetyStop {
                    code: "pond_loop_stalled",
                    message: format!(
                        "loop patrol remained obstructed after {} consecutive stall recovery pivot(s); stopping safely",
                        self.loop_stall_recoveries
                    ),
                };
            }
            let sign = if plan.water_side != 0 {
                -plan.water_side
            } else if plan.bearing_deg < 0.0 {
                -1
            } else {
                1
            };
            return self.emit_bounded_pivot(plan, sign * PIVOT_MAX_DX);
        }

        // 2. Confirmed white-line dead end.
        if plan.at_dead_end {
            self.dead_end_streak = self.dead_end_streak.saturating_add(1);
            if self.cfg.route_mode == PondRouteMode::Turnaround
                && self.dead_end_streak >= self.cfg.dead_end_confirm_ticks.max(1)
            {
                return self.trigger_turnaround(plan.water_side);
            }
            // In `Loop` mode or before dead-end confirmation, search/sweep to reacquire continuation.
            return self.next_search_sweep(plan.water_side);
        }
        self.dead_end_streak = 0;

        // 3. Lost ribbon recovery.
        if !plan.found {
            self.missing_route_streak = self.missing_route_streak.saturating_add(1);
            if self.cfg.route_mode == PondRouteMode::Turnaround
                && self.missing_route_streak >= self.cfg.dead_end_confirm_ticks.max(1) + 2
            {
                return self.trigger_turnaround(plan.water_side);
            }
            return self.next_search_sweep(plan.water_side);
        }

        self.missing_route_streak = 0;
        self.search_step_idx = 0;
        if plan.has_attached_route() {
            self.consecutive_search_sweeps = 0;
        }
        if plan.preview_bearing_deg.abs() >= 24.0 {
            self.preferred_side_sign = if plan.preview_bearing_deg < 0.0 { -1 } else { 1 };
        }

        // 4. Unattached synthetic recovery turn (`is_recovery_turn`) or sharp bearing
        //    (`|bearing_deg| >= 54°`) -> bounded in-place pivot (never spins infinitely!).
        //    R4 (aligned with MaaPetit `patrol.py:790-796`): when a route IS attached and
        //    `|bearing_deg| < 54°`, `plan.water_ahead` does NOT block walking or force an
        //    in-place pivot (which caused a 12-tick left/right ping-pong `pond_loop_stalled`
        //    on curved banks); instead it suppresses water-side lateral strafe during `Walk`.
        let yaw_scale = self.yaw_scale();
        if !plan.has_attached_route() || plan.bearing_deg.abs() >= PIVOT_BEARING_DEG {
            let yaw_dx = if plan.bearing_deg.abs() >= STEER_DEADBAND_DEG {
                let raw = (plan.bearing_deg * PIVOT_GAIN_PX_PER_DEG * yaw_scale).round() as i32;
                let mag = raw.abs().clamp(PIVOT_MIN_DX, PIVOT_MAX_DX);
                if raw < 0 {
                    -mag
                } else {
                    mag
                }
            } else {
                // Unattached recovery with straight bearing: turn away from pond side.
                let turn_sign = if plan.water_side != 0 {
                    -plan.water_side
                } else if self.locked_water_side != 0 {
                    -self.locked_water_side
                } else {
                    1
                };
                let base = ((f64::from(PIVOT_MAX_DX / 2)) * yaw_scale).round() as i32;
                turn_sign * base.clamp(PIVOT_MIN_DX, PIVOT_MAX_DX)
            };
            return self.emit_bounded_pivot(plan, yaw_dx);
        }

        // 5. Normal continuous walk-only Pure Pursuit (`WASD` + gentle relative yaw trim) on a
        //    verified attached route -> clears non-walking recovery streak & pivot oscillation.
        self.no_walk_recovery_ticks = 0;
        self.last_pivot_sign = 0;
        self.pivot_flip_streak = 0;
        if plan.water_ahead {
            self.water_ahead_hold_ticks = 2;
        } else {
            self.water_ahead_hold_ticks = self.water_ahead_hold_ticks.saturating_sub(1);
        }
        let guard_water_ahead = plan.water_ahead || self.water_ahead_hold_ticks > 0;
        let mut keys = bearing_to_patrol_walk_keys(plan.bearing_deg, plan.signed_lateral_px);
        let effective_water_side = if plan.water_side != 0 {
            plan.water_side
        } else if self.locked_water_side != 0 {
            self.locked_water_side
        } else {
            -self.preferred_side_sign
        };
        if guard_water_ahead && effective_water_side != 0 {
            let toward_water = if effective_water_side < 0 {
                LogicalKey::MoveLeft
            } else {
                LogicalKey::MoveRight
            };
            keys.retain(|&k| k != toward_water);
        }
        let mut yaw_dx = if plan.bearing_deg.abs() >= STEER_DEADBAND_DEG {
            ((plan.bearing_deg * WALK_YAW_GAIN_PX_PER_DEG * yaw_scale).round() as i32)
                .clamp(-WALK_YAW_MAX_DX, WALK_YAW_MAX_DX)
        } else {
            0
        };
        if guard_water_ahead && effective_water_side != 0 {
            // Gently trim away from water while walking along a curved bank without stopping
            // (with 2-tick hysteresis on exit to prevent S-curve head-wagging).
            let away_sign = -effective_water_side;
            if plan.water_ahead {
                if yaw_dx == 0 || yaw_dx.signum() == effective_water_side {
                    let trim = ((14.0 * yaw_scale).round() as i32).clamp(8, WALK_YAW_MAX_DX);
                    yaw_dx = away_sign * trim;
                }
            } else if yaw_dx.signum() == effective_water_side {
                yaw_dx = 0;
            }
        }
        PatrolCommand::Walk {
            keys,
            yaw_dx,
            pulse_ms: self.cfg.walk_pulse_ms,
        }
    }

    /// Plan a single frame while testing whether a reverse route has visually locked during a
    /// `Turnaround` sweep (uses the tentative flipped water side without mutating controller state).
    pub fn plan_frame_for_turnaround_check(&self, seg: &InlandSegResult) -> PatrolPlan {
        let player_xy = (
            f64::from(PLAYER_TILE_CENTER_XY.0),
            f64::from(PLAYER_TILE_CENTER_XY.1),
        );
        let flipped_pref = -self.preferred_side_sign;
        let flipped_water_side = -self.locked_water_side;
        match self.active_mode {
            ActivePatrolMode::WhiteLine => plan_white_line_patrol(seg, player_xy, flipped_pref),
            ActivePatrolMode::WaterEdge => {
                plan_water_edge_patrol(seg, player_xy, flipped_pref, flipped_water_side)
            }
            ActivePatrolMode::InnerBank => {
                plan_inner_bank_patrol(seg, player_xy, flipped_pref, flipped_water_side)
            }
        }
    }

    /// Returns `true` when `plan` visually confirms the reverse route is locked ahead after a
    /// turnaround rotation.
    pub fn is_turnaround_locked(&self, plan: &PatrolPlan) -> bool {
        let min_reach = match plan.mode {
            ActivePatrolMode::WhiteLine => TURNAROUND_LOCK_REACH_PX,
            ActivePatrolMode::WaterEdge | ActivePatrolMode::InnerBank => {
                TURNAROUND_WATER_EDGE_LOCK_REACH_PX
            }
        };
        plan.has_attached_route()
            && !plan.at_dead_end
            && plan.reach_px >= min_reach
            && plan.bearing_deg.abs() <= TURNAROUND_LOCK_BEARING_DEG
    }

    /// Commit or cancel a turnaround AFTER the runner finishes visual confirmation.
    ///
    /// Only when `confirmed == true` are `direction_sign`, `locked_water_side`, and
    /// `turnaround_count` updated; unconfirmed turnarounds increment `failed_turnaround_streak`.
    pub fn commit_turnaround(&mut self, confirmed: bool) {
        self.dead_end_streak = 0;
        self.missing_route_streak = 0;
        self.stall_streak = 0;
        self.search_step_idx = 0;
        self.no_walk_recovery_ticks = 0;
        self.last_pivot_sign = 0;
        self.pivot_flip_streak = 0;
        self.water_ahead_hold_ticks = 0;
        if confirmed {
            self.direction_sign = -self.direction_sign;
            if self.locked_water_side != 0 {
                self.locked_water_side = -self.locked_water_side;
            }
            self.preferred_side_sign = -self.preferred_side_sign;
            self.turnaround_count = self.turnaround_count.saturating_add(1);
            self.failed_turnaround_streak = 0;
            self.consecutive_search_sweeps = 0;
            self.loop_stall_recoveries = 0;
        } else {
            self.failed_turnaround_streak = self.failed_turnaround_streak.saturating_add(1);
        }
    }

    fn emit_bounded_pivot(&mut self, plan: &PatrolPlan, yaw_dx: i32) -> PatrolCommand {
        if self.cfg.max_consecutive_no_walk_ticks > 0
            && self.no_walk_recovery_ticks >= self.cfg.max_consecutive_no_walk_ticks
        {
            if self.cfg.route_mode == PondRouteMode::Turnaround {
                self.no_walk_recovery_ticks = 0;
                return self.trigger_turnaround(plan.water_side);
            }
            let (code, message) = if !plan.has_attached_route() {
                (
                    "pond_route_lost",
                    format!(
                        "patrol remained unattached after {} consecutive non-walking recovery tick(s); stopping safely",
                        self.no_walk_recovery_ticks
                    ),
                )
            } else {
                (
                    "pond_loop_stalled",
                    format!(
                        "loop patrol pivoted in place for {} consecutive non-walking tick(s) without walking progress; stopping safely",
                        self.no_walk_recovery_ticks
                    ),
                )
            };
            return PatrolCommand::SafetyStop { code, message };
        }
        self.no_walk_recovery_ticks = self.no_walk_recovery_ticks.saturating_add(1);
        let damped_yaw = if yaw_dx != 0 {
            let sign = yaw_dx.signum();
            if self.last_pivot_sign != 0 && sign == -self.last_pivot_sign {
                self.pivot_flip_streak = self.pivot_flip_streak.saturating_add(1).min(4);
            } else {
                self.pivot_flip_streak = 0;
            }
            self.last_pivot_sign = sign;
            if self.pivot_flip_streak > 0 {
                let damp = 0.5_f64.powi(self.pivot_flip_streak as i32);
                let mag = ((f64::from(yaw_dx.abs()) * damp).round() as i32).max(12);
                sign * mag
            } else {
                yaw_dx
            }
        } else {
            0
        };
        PatrolCommand::Pivot {
            yaw_dx: damped_yaw,
            settle_ms: self.cfg.pivot_settle_ms,
        }
    }

    fn trigger_turnaround(&mut self, water_side: i32) -> PatrolCommand {
        // Do NOT flip direction_sign or increment turnaround_count until the runner visually
        // confirms the reverse route via `commit_turnaround(true)`.
        self.no_walk_recovery_ticks = 0;
        self.last_pivot_sign = 0;
        self.pivot_flip_streak = 0;
        let turn_sign = if water_side != 0 {
            -water_side
        } else {
            -self.direction_sign
        };
        let scale = self.yaw_scale();
        // Dynamic turnaround geometry driven by online `cam_px_per_deg`:
        // At default `7.5 mickeys/deg`, reproduces `step_dx = 180`, `min_total_dx = 900` (120°),
        // `max_total_dx = 3800`. Because `min_total_dx = 120° × cam_px_per_deg` is 2/3 of the
        // estimated 180° yaw, higher-sensitivity mice smoothly contract down to `1.8 mickeys/deg`
        // (`min_total_dx = 216`) instead of being truncated at `>= 5.0`.
        let step_dx = ((f64::from(TURNAROUND_STEP_DX) * scale).round() as i32).clamp(60, 320);
        let min_total_dx = ((120.0 * self.cam_px_per_deg).round() as i32).clamp(216, 2_400);
        let max_total_dx =
            ((f64::from(TURNAROUND_MAX_DX) * scale).round() as i32).clamp(1_080, 6_400);
        PatrolCommand::Turnaround {
            turn_sign,
            step_dx,
            min_total_dx: min_total_dx.min(max_total_dx),
            max_total_dx,
            settle_ms: self.cfg.pivot_settle_ms,
        }
    }

    fn next_search_sweep(&mut self, water_side: i32) -> PatrolCommand {
        if self.cfg.max_consecutive_search_sweeps > 0
            && self.consecutive_search_sweeps >= self.cfg.max_consecutive_search_sweeps
        {
            return PatrolCommand::SafetyStop {
                code: "pond_route_lost",
                message: format!(
                    "patrol route lost after {} consecutive search sweep(s); stopping safely",
                    self.consecutive_search_sweeps
                ),
            };
        }
        if self.cfg.max_consecutive_no_walk_ticks > 0
            && self.no_walk_recovery_ticks >= self.cfg.max_consecutive_no_walk_ticks
        {
            if self.cfg.route_mode == PondRouteMode::Turnaround {
                self.no_walk_recovery_ticks = 0;
                return self.trigger_turnaround(water_side);
            }
            return PatrolCommand::SafetyStop {
                code: "pond_route_lost",
                message: format!(
                    "patrol exhausted {} consecutive non-walking search/pivot recovery tick(s); stopping safely",
                    self.no_walk_recovery_ticks
                ),
            };
        }
        self.consecutive_search_sweeps = self.consecutive_search_sweeps.saturating_add(1);
        self.no_walk_recovery_ticks = self.no_walk_recovery_ticks.saturating_add(1);
        self.last_pivot_sign = 0;
        self.pivot_flip_streak = 0;
        let step_mul = MISSING_SECTOR_SWEEP_STEPS[self.search_step_idx % MISSING_SECTOR_SWEEP_STEPS.len()];
        self.search_step_idx = self.search_step_idx.saturating_add(1);
        let base_sign = if self.preferred_side_sign != 0 {
            self.preferred_side_sign
        } else if water_side != 0 {
            -water_side
        } else {
            1
        };
        let sweep_step = ((f64::from(SEARCH_SWEEP_DX) * self.yaw_scale()).round() as i32)
            .clamp(PIVOT_MIN_DX, PIVOT_MAX_DX);
        let yaw_dx = (base_sign * step_mul * sweep_step).clamp(-PIVOT_MAX_DX, PIVOT_MAX_DX);
        PatrolCommand::SearchSweep {
            yaw_dx,
            settle_ms: self.cfg.pivot_settle_ms,
        }
    }
}

//! Patrol-phase fish velocity tracking, pure-Rust background camera translation compensation
//! (2-bank Hann phase correlation + deterministic multi-block translation consensus RANSAC;
//! strictly ZERO SIFT / ZERO OpenCV), and Patrol/Approach -> Aim motion handoff.
//!
//! Ported from MaaPetit's `pond_patrol.py` and `flick_calibration.py::PondMotion` without SIFT
//! scale fallback.

use crate::game::{REF_HEIGHT, REF_WIDTH};
use crate::tasks::fishing::ai::FishDetection;
use crate::tasks::pond::response::{PondResponseModel, DEFAULT_RESPONSE_DELAY_S};
use crate::vision::cv::{resize_bgr_area, BgrImage};
use crate::vision::ops::phase_correlate_hann;
use std::time::{Duration, Instant};

/// Half-resolution scene dimensions (`640×360`, aligned with `adaptive_flick.py::scene_sample`).
pub const SCENE_HALF_W: u32 = REF_WIDTH / 2;
pub const SCENE_HALF_H: u32 = REF_HEIGHT / 2;

/// Minimum fish swimming speed (`720p px/s`) treated as active swimming rather than resting.
pub const POND_MIN_SWIM_SPEED_PX_S: f64 = 25.0;
/// Maximum plausible fish swimming speed (`720p px/s`) used for cross-frame gating & jump filtering.
pub const POND_MAX_SWIM_SPEED_PX_S: f64 = 220.0;
/// Minimum inter-frame interval (`seconds`) accepted for velocity estimation.
pub const POND_MIN_OBSERVE_INTERVAL_S: f64 = 0.04;
/// Maximum inter-frame interval (`seconds`) before patrol tracks are considered stale.
pub const POND_MAX_OBSERVE_INTERVAL_S: f64 = 0.60;
/// Default maximum predictive lead vector magnitude (`720p px`).
pub const POND_DEFAULT_MAX_LEAD_PX: f64 = 55.0;

/// Maximum accepted background camera shift per step in canonical `1280×720` coordinates.
const MAX_CAMERA_SHIFT_X_PX: f64 = 180.0;
const MAX_CAMERA_SHIFT_Y_PX: f64 = 140.0;
const MIN_PATCH_STD: f64 = 3.5;
const MIN_BANK_RESPONSE: f64 = 0.08;
const MIN_BLOCK_RESPONSE: f64 = 0.10;
const TWO_BANK_AGREE_HALF_PX: f64 = 2.0;
const RANSAC_INLIER_HALF_PX: f64 = 2.0;

/// Prior ranges for fish swim legs (seconds) and pauses (seconds), aligned with `flick_calibration.py`.
const SWIM_DURATION_RANGES_S: [(f64, f64); 3] = [
    (0.8 / 0.50, 1.0 / 0.33),
    (0.8 / 0.40, 1.0 / 0.20),
    (2.0 / 0.30, 4.0 / 0.30),
];
const REST_DURATION_RANGES_S: [(f64, f64); 3] = [(2.0, 4.0), (3.0, 6.0), (2.0, 3.0)];

// ===========================================================================
// 1. Pure-Rust Half-Resolution Scene & Camera Translation Compensation (Zero SIFT)
// ===========================================================================

/// Compact `640×360` grayscale scene snapshot retained across consecutive patrol/aim frames.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HalfGrayScene {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

impl HalfGrayScene {
    /// Downsample a canonical `1280×720` (or arbitrary) BGR image to `640×360` BT.601 grayscale.
    pub fn from_bgr_720(img: &BgrImage) -> Self {
        let w = img.width();
        let h = img.height();
        let dst_w = SCENE_HALF_W as usize;
        let dst_h = SCENE_HALF_H as usize;
        let mut out = vec![0u8; dst_w * dst_h];

        if w == REF_WIDTH && h == REF_HEIGHT {
            let src = img.data();
            let stride = (w as usize) * 3;
            for y in 0..dst_h {
                let r0 = (y * 2) * stride;
                let r1 = (y * 2 + 1) * stride;
                let dst_row = &mut out[y * dst_w..(y + 1) * dst_w];
                for x in 0..dst_w {
                    let c0 = (x * 2) * 3;
                    let c1 = (x * 2 + 1) * 3;
                    let b = u32::from(src[r0 + c0])
                        + u32::from(src[r0 + c1])
                        + u32::from(src[r1 + c0])
                        + u32::from(src[r1 + c1]);
                    let g = u32::from(src[r0 + c0 + 1])
                        + u32::from(src[r0 + c1 + 1])
                        + u32::from(src[r1 + c0 + 1])
                        + u32::from(src[r1 + c1 + 1]);
                    let r = u32::from(src[r0 + c0 + 2])
                        + u32::from(src[r0 + c1 + 2])
                        + u32::from(src[r1 + c0 + 2])
                        + u32::from(src[r1 + c1 + 2]);
                    // Exact 2x2 area average + BT.601 luma
                    let y_val = (114 * b + 587 * g + 299 * r + 2000) / 4000;
                    dst_row[x] = y_val.min(255) as u8;
                }
            }
            return Self {
                width: SCENE_HALF_W,
                height: SCENE_HALF_H,
                data: out,
            };
        }

        if let Ok(small) = resize_bgr_area(img.data(), w, h, SCENE_HALF_W, SCENE_HALF_H) {
            for (dst, px) in out.iter_mut().zip(small.data().chunks_exact(3)) {
                let y_val =
                    (114 * u32::from(px[0]) + 587 * u32::from(px[1]) + 299 * u32::from(px[2]) + 500)
                        / 1000;
                *dst = y_val.min(255) as u8;
            }
        }
        Self {
            width: SCENE_HALF_W,
            height: SCENE_HALF_H,
            data: out,
        }
    }
}

#[inline]
fn is_excluded_half_px(x: usize, y: usize, patrol: bool, exclude_half: &[(f64, f64, f64)]) -> bool {
    // Player sprite + rod exclusion (`[257..383, 110..272]`).
    if (257..383).contains(&x) && (110..272).contains(&y) {
        return true;
    }
    if patrol {
        // Fixed HUD corners: quest list, bottom-left HUD, bottom-right action icons.
        if (x < 205 && y < 165) || (x < 130 && y >= 270) || (x >= 500 && y >= 265) {
            return true;
        }
    }
    let xf = x as f64;
    let yf = y as f64;
    for &(ex, ey, r_sq) in exclude_half {
        let dx = xf - ex;
        let dy = yf - ey;
        if dx * dx + dy * dy <= r_sq {
            return true;
        }
    }
    false
}

/// Extract a rectangular patch from `scene` with excluded pixels filled to the unmasked mean.
/// Returns `None` if fewer than 55% of pixels are unmasked or unmasked std is `< MIN_PATCH_STD`.
fn extract_masked_patch(
    scene: &HalfGrayScene,
    x0: usize,
    y0: usize,
    pw: usize,
    ph: usize,
    patrol: bool,
    exclude_half: &[(f64, f64, f64)],
) -> Option<Vec<f32>> {
    let sw = scene.width as usize;
    let sh = scene.height as usize;
    if x0 + pw > sw || y0 + ph > sh || pw < 16 || ph < 16 {
        return None;
    }

    let n = pw * ph;
    let mut mask = vec![false; n];
    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut valid = 0usize;

    for dy in 0..ph {
        let sy = y0 + dy;
        let srow = &scene.data[sy * sw..(sy + 1) * sw];
        let mrow = &mut mask[dy * pw..(dy + 1) * pw];
        for dx in 0..pw {
            let sx = x0 + dx;
            if !is_excluded_half_px(sx, sy, patrol, exclude_half) {
                let v = f64::from(srow[sx]);
                sum += v;
                sum_sq += v * v;
                valid += 1;
                mrow[dx] = true;
            }
        }
    }

    if valid * 100 < n * 55 {
        return None;
    }
    let mean = sum / (valid as f64);
    let var = (sum_sq / (valid as f64) - mean * mean).max(0.0);
    if var.sqrt() < MIN_PATCH_STD {
        return None;
    }

    let mean_f32 = mean as f32;
    let mut patch = vec![mean_f32; n];
    for dy in 0..ph {
        let sy = y0 + dy;
        let srow = &scene.data[sy * sw..(sy + 1) * sw];
        let mrow = &mask[dy * pw..(dy + 1) * pw];
        let prow = &mut patch[dy * pw..(dy + 1) * pw];
        for dx in 0..pw {
            if mrow[dx] {
                prow[dx] = f32::from(srow[x0 + dx]);
            }
        }
    }
    Some(patch)
}

fn correlate_patch_pair(
    before: &HalfGrayScene,
    after: &HalfGrayScene,
    x0: usize,
    y0: usize,
    pw: usize,
    ph: usize,
    patrol: bool,
    exclude_half: &[(f64, f64, f64)],
    min_response: f64,
) -> Option<(f64, f64)> {
    let p1 = extract_masked_patch(before, x0, y0, pw, ph, patrol, exclude_half)?;
    let p2 = extract_masked_patch(after, x0, y0, pw, ph, patrol, exclude_half)?;
    let res = phase_correlate_hann(&p1, &p2, pw as u32, ph as u32).ok()?;
    if !res.shift_x.is_finite() || !res.shift_y.is_finite() || res.response < min_response {
        return None;
    }
    Some((res.shift_x, res.shift_y))
}

fn median_sorted(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    let mid = values.len() / 2;
    if values.len() % 2 == 1 {
        values[mid]
    } else {
        0.5 * (values[mid - 1] + values[mid])
    }
}

/// Pure-Rust background camera translation estimator `(dx_720, dy_720)` in canonical `1280×720`
/// coordinates (ZERO SIFT, ZERO OpenCV).
///
/// Sign convention: a stationary world feature at `(x, y)` in `before` appears at
/// `(x + dx_720, y + dy_720)` in `after`.
///
/// Uses a two-tier pure-Rust consensus strategy:
/// 1. **2-Bank Independent Consensus**: Hann phase correlation on left `(64..256, 165..265)` and
///    right `(384..576, 165..265)` HUD-free, player-free banks, requiring agreement within
///    `<= 2.0` half-res px (`4.0` 720p px).
/// 2. **Deterministic Multi-Block Translation RANSAC**: evaluates a fixed grid of textured `96×80`
///    background blocks excluding player, HUD, and fish circles, and selects the largest
///    translation consensus with spatial spread `>= 96` half-res px horizontally or `>= 48`
///    vertically.
pub fn estimate_scene_translation_px(
    before: &HalfGrayScene,
    after: &HalfGrayScene,
    exclude_720: &[(f64, f64)],
    patrol: bool,
) -> Option<(f64, f64)> {
    if before.width != SCENE_HALF_W
        || before.height != SCENE_HALF_H
        || after.width != SCENE_HALF_W
        || after.height != SCENE_HALF_H
    {
        return None;
    }

    let exclude_r = if patrol { 28.0f64 } else { 44.0f64 };
    let exclude_r_sq = exclude_r * exclude_r;
    let exclude_half: Vec<(f64, f64, f64)> = exclude_720
        .iter()
        .filter(|&&(x, y)| x.is_finite() && y.is_finite())
        .map(|&(x, y)| (x * 0.5, y * 0.5, exclude_r_sq))
        .collect();

    // Tier 1: Two independent HUD-free, player-free background banks must agree.
    let left_bank = correlate_patch_pair(
        before,
        after,
        64,
        165,
        192,
        100,
        patrol,
        &exclude_half,
        MIN_BANK_RESPONSE,
    );
    let right_bank = correlate_patch_pair(
        before,
        after,
        384,
        165,
        192,
        100,
        patrol,
        &exclude_half,
        MIN_BANK_RESPONSE,
    );
    if let (Some((lx, ly)), Some((rx, ry))) = (left_bank, right_bank) {
        if (lx - rx).hypot(ly - ry) <= TWO_BANK_AGREE_HALF_PX {
            // Average of two half-res banks × 2.0 == sum of the two half-res shifts.
            let dx_720 = lx + rx;
            let dy_720 = ly + ry;
            if dx_720.abs() <= MAX_CAMERA_SHIFT_X_PX && dy_720.abs() <= MAX_CAMERA_SHIFT_Y_PX {
                return Some((dx_720, dy_720));
            }
        }
    }

    // Tier 2: Deterministic multi-block translation RANSAC over HUD-free/player-free tiles.
    const BLOCK_W: usize = 96;
    const BLOCK_H: usize = 80;
    const TILE_ORIGINS: [(usize, usize); 12] = [
        (64, 60),
        (160, 60),
        (384, 60),
        (480, 60),
        (64, 148),
        (160, 148),
        (384, 148),
        (480, 148),
        (64, 224),
        (160, 224),
        (384, 224),
        (480, 224),
    ];

    let mut samples: Vec<(f64, f64, f64, f64)> = Vec::with_capacity(TILE_ORIGINS.len());
    for (x0, y0) in TILE_ORIGINS {
        if let Some((sx, sy)) = correlate_patch_pair(
            before,
            after,
            x0,
            y0,
            BLOCK_W,
            BLOCK_H,
            patrol,
            &exclude_half,
            MIN_BLOCK_RESPONSE,
        ) {
            if sx.abs() * 2.0 <= MAX_CAMERA_SHIFT_X_PX && sy.abs() * 2.0 <= MAX_CAMERA_SHIFT_Y_PX {
                samples.push((
                    (x0 + BLOCK_W / 2) as f64,
                    (y0 + BLOCK_H / 2) as f64,
                    sx,
                    sy,
                ));
            }
        }
    }

    if samples.len() < 2 {
        return None;
    }

    let mut best_inliers: Vec<usize> = Vec::new();
    let mut best_err = f64::INFINITY;
    for (i, &(_, _, hx, hy)) in samples.iter().enumerate() {
        let mut inliers = Vec::new();
        let mut err_sum = 0.0f64;
        for (j, &(_, _, sx, sy)) in samples.iter().enumerate() {
            let d = (sx - hx).hypot(sy - hy);
            if d <= RANSAC_INLIER_HALF_PX {
                inliers.push(j);
                err_sum += d;
            }
        }
        let better = inliers.len() > best_inliers.len()
            || (inliers.len() == best_inliers.len() && err_sum < best_err);
        if better && !inliers.is_empty() {
            best_inliers = inliers;
            best_err = err_sum;
        }
        let _ = i;
    }

    if best_inliers.len() < 2 {
        return None;
    }
    let mut min_cx = f64::INFINITY;
    let mut max_cx = f64::NEG_INFINITY;
    let mut min_cy = f64::INFINITY;
    let mut max_cy = f64::NEG_INFINITY;
    let mut inlier_sx = Vec::with_capacity(best_inliers.len());
    let mut inlier_sy = Vec::with_capacity(best_inliers.len());
    for &idx in &best_inliers {
        let (cx, cy, sx, sy) = samples[idx];
        min_cx = min_cx.min(cx);
        max_cx = max_cx.max(cx);
        min_cy = min_cy.min(cy);
        max_cy = max_cy.max(cy);
        inlier_sx.push(sx);
        inlier_sy.push(sy);
    }
    let spread_x = max_cx - min_cx;
    let spread_y = max_cy - min_cy;
    let enough_support = if best_inliers.len() >= 3 {
        spread_x >= 96.0 || spread_y >= 48.0
    } else {
        spread_x >= 160.0
    };
    if !enough_support {
        return None;
    }

    let dx_720 = median_sorted(inlier_sx) * 2.0;
    let dy_720 = median_sorted(inlier_sy) * 2.0;
    if !dx_720.is_finite()
        || !dy_720.is_finite()
        || dx_720.abs() > MAX_CAMERA_SHIFT_X_PX
        || dy_720.abs() > MAX_CAMERA_SHIFT_Y_PX
    {
        return None;
    }
    Some((dx_720, dy_720))
}

// ===========================================================================
// 2. Survival-Prior Fish Motion Predictor (`flick_calibration.py::PondMotion`)
// ===========================================================================

fn remaining_fraction(ranges: &[(f64, f64); 3], elapsed: f64, horizon: f64, is_swim: bool) -> f64 {
    if !elapsed.is_finite() || !horizon.is_finite() || horizon <= 1e-6 {
        return 0.0;
    }
    let elapsed = elapsed.max(0.0);
    let mut mass = 0.0f64;
    let mut travel = 0.0f64;
    for &(low, high) in ranges {
        let start = low.max(elapsed);
        if start >= high {
            continue;
        }
        let span = high - low;
        let weight = (high - start) / span;
        mass += weight;
        let end = high.min(start.max(elapsed + horizon));
        travel += (high - end + (end - start) * (0.5 * (start + end) - elapsed) / horizon) / span;
    }
    if mass <= 1e-12 {
        return if is_swim { 1.0 } else { 0.0 };
    }
    (travel / mass).clamp(0.0, 1.0)
}

/// Per-cast predictive fish motion state fed by [`PondPatrolTracker`] handoff and live aim-loop
/// re-detections.
#[derive(Debug, Clone)]
pub struct PondMotionPredictor {
    pub velocity: Option<(f64, f64)>,
    pub ahead_px: (f64, f64),
    pub swimming_s: f64,
    pub resting_s: f64,
    pub sample_count: u32,
    pub confidence: f64,
    pub horizon_s: f64,
    pub pre_hold_velocity: Option<(f64, f64)>,
    pub last_fish_xy: Option<(f64, f64)>,
    pub last_observed_at: Option<Instant>,
    pub default_delay_s: f64,
}

impl Default for PondMotionPredictor {
    fn default() -> Self {
        Self::with_default_delay(DEFAULT_RESPONSE_DELAY_S)
    }
}

impl PondMotionPredictor {
    pub fn with_default_delay(default_delay_s: f64) -> Self {
        let delay = if default_delay_s.is_finite() && default_delay_s > 0.0 {
            default_delay_s
        } else {
            DEFAULT_RESPONSE_DELAY_S
        };
        Self {
            velocity: None,
            ahead_px: (0.0, 0.0),
            swimming_s: 0.0,
            resting_s: 0.0,
            sample_count: 0,
            confidence: 0.0,
            horizon_s: 0.0,
            pre_hold_velocity: None,
            last_fish_xy: None,
            last_observed_at: None,
            default_delay_s: delay,
        }
    }

    /// Clear all transient motion estimates while preserving `default_delay_s`.
    pub fn clear(&mut self) {
        self.velocity = None;
        self.ahead_px = (0.0, 0.0);
        self.swimming_s = 0.0;
        self.resting_s = 0.0;
        self.sample_count = 0;
        self.confidence = 0.0;
        self.horizon_s = 0.0;
        self.pre_hold_velocity = None;
    }

    pub fn forecast_time_s(
        &mut self,
        _dt: f64,
        speed: f64,
        response: &PondResponseModel,
        _opening: bool,
    ) -> f64 {
        let fallback = if self.default_delay_s.is_finite() && self.default_delay_s > 0.0 {
            self.default_delay_s
        } else {
            DEFAULT_RESPONSE_DELAY_S
        };
        let base = response.response_delay_s(fallback);
        let margin = if speed > 1e-6 {
            response.lock_margin_px()
        } else {
            0.0
        };
        let span = if speed > 1e-6 {
            base + base.min(margin / speed)
        } else {
            base
        };
        self.horizon_s =
            span * remaining_fraction(&SWIM_DURATION_RANGES_S, self.swimming_s, span, true);
        self.horizon_s
    }

    /// Seed predictor with a patrol-measured velocity for the opening push (before a live
    /// aim-frame displacement is observed).
    pub fn carry(
        &mut self,
        velocity: (f64, f64),
        swimming_s: f64,
        sample_count: u32,
        confidence: f64,
        dt: f64,
        max_lead_px: f64,
        response: &PondResponseModel,
    ) {
        self.swimming_s = (swimming_s + dt.max(0.0)).max(0.0);
        if !velocity.0.is_finite() || !velocity.1.is_finite() {
            self.ahead_px = (0.0, 0.0);
            return;
        }
        let speed = velocity.0.hypot(velocity.1);
        if speed < 1e-6 || speed > POND_MAX_SWIM_SPEED_PX_S {
            self.ahead_px = (0.0, 0.0);
            return;
        }
        self.velocity = Some(velocity);
        self.pre_hold_velocity = Some(velocity);
        self.sample_count = sample_count.max(1);
        self.confidence = confidence.clamp(0.0, 1.0);
        let horizon = self
            .forecast_time_s(dt, speed, response, true)
            .min(max_lead_px / speed);
        self.ahead_px = (velocity.0 * horizon, velocity.1 * horizon);
    }

    /// Update velocity and predictive lead vector from a background-compensated displacement
    /// `origin -> current` over elapsed time `dt` (seconds).
    #[allow(clippy::too_many_arguments)]
    pub fn advance(
        &mut self,
        origin: (f64, f64),
        current: (f64, f64),
        dt: f64,
        min_speed_px_s: f64,
        max_speed_px_s: f64,
        max_lead_px: f64,
        patrol_velocity: Option<(f64, f64)>,
        response: &PondResponseModel,
        opening: bool,
    ) {
        let mut old_v = self.velocity.take();
        if let Some(pv) = patrol_velocity {
            if pv.0.is_finite() && pv.1.is_finite() {
                old_v = Some(pv);
            }
        }
        self.ahead_px = (0.0, 0.0);
        if !origin.0.is_finite()
            || !origin.1.is_finite()
            || !current.0.is_finite()
            || !current.1.is_finite()
            || !dt.is_finite()
        {
            self.swimming_s = 0.0;
            self.resting_s = 0.0;
            self.sample_count = 0;
            self.confidence = 0.0;
            return;
        }
        let dx = current.0 - origin.0;
        let dy = current.1 - origin.1;
        let dist = dx.hypot(dy);
        let fallback_delay = if self.default_delay_s.is_finite() && self.default_delay_s > 0.0 {
            self.default_delay_s
        } else {
            DEFAULT_RESPONSE_DELAY_S
        };
        let limit = POND_MAX_OBSERVE_INTERVAL_S.max(2.0 * response.response_delay_s(fallback_delay));
        if !(POND_MIN_OBSERVE_INTERVAL_S..=limit).contains(&dt) || dist > max_speed_px_s * dt {
            self.swimming_s = 0.0;
            self.resting_s = 0.0;
            self.sample_count = 0;
            self.confidence = 0.0;
            return;
        }
        if dist < min_speed_px_s * dt {
            self.resting_s += dt;
            self.swimming_s = 0.0;
            self.sample_count = 0;
            self.confidence = 0.0;
            return;
        }

        let vx = dx / dt;
        let vy = dy / dt;
        let speed = vx.hypot(vy);
        if !speed.is_finite() || speed <= 1e-6 {
            return;
        }
        self.velocity = Some((vx, vy));

        let fraction = match old_v {
            None => 1.0 - 0.5 * remaining_fraction(&REST_DURATION_RANGES_S, self.resting_s, dt, false),
            Some((ox, oy)) => ((ox * vx + oy * vy) / (vx * vx + vy * vy)).clamp(0.0, 1.0),
        };
        if fraction > 0.0 {
            self.swimming_s += dt;
            self.sample_count = self.sample_count.saturating_add(1).max(1);
        } else {
            self.swimming_s = dt;
            self.sample_count = 1;
        }
        self.resting_s = 0.0;
        self.confidence = track_confidence(self.sample_count, speed, min_speed_px_s);

        let horizon = fraction * self.forecast_time_s(dt, speed, response, opening);
        let lx = vx * horizon;
        let ly = vy * horizon;
        let len = lx.hypot(ly);
        if len.is_finite() && len > 0.0 {
            let scale = (max_lead_px / len).min(1.0);
            self.ahead_px = (lx * scale, ly * scale);
        }
    }
}

fn track_confidence(sample_count: u32, speed: f64, min_speed: f64) -> f64 {
    if sample_count == 0 || !speed.is_finite() || speed < min_speed {
        return 0.0;
    }
    let base = match sample_count {
        1 => 0.45,
        2 => 0.75,
        _ => 0.92,
    };
    let speed_factor = ((speed - min_speed) / (min_speed.max(1.0) * 1.5))
        .clamp(0.0, 1.0)
        * 0.15
        + 0.85;
    (base * speed_factor).clamp(0.0, 1.0)
}

// ===========================================================================
// 3. Patrol Fish Track & Cross-Frame Tracker (`PondPatrolTracker`)
// ===========================================================================

/// Single tracked fish shadow maintained across patrol and approach frames.
#[derive(Debug, Clone, PartialEq)]
pub struct TrackedPondFish {
    pub xy: (f64, f64),
    pub is_gold: bool,
    /// Estimated velocity `(vx, vy)` in stable water coordinates (`720p px/s`).
    pub velocity: Option<(f64, f64)>,
    /// Number of consistent motion intervals backing `velocity`.
    pub sample_count: u32,
    /// Confidence in `[0.0, 1.0]`.
    pub confidence: f64,
    pub swimming_s: f64,
    pub resting_s: f64,
    /// Anchor coordinates prior to a `settled = true` confirmation update.
    pub source_xy: Option<(f64, f64)>,
    pub last_seen_at: Instant,
}

/// Outcome of handing off a patrol track to `PredictiveFlickAimStrategy`.
#[derive(Debug, Clone, PartialEq)]
pub struct PatrolHandoff {
    pub matched: bool,
    pub velocity: Option<(f64, f64)>,
    pub ahead_px: (f64, f64),
    pub swimming_s: f64,
    pub resting_s: f64,
    pub sample_count: u32,
    pub confidence: f64,
    pub camera_shift_px: Option<(f64, f64)>,
    pub reason: &'static str,
}

impl PatrolHandoff {
    fn none(reason: &'static str) -> Self {
        Self {
            matched: false,
            velocity: None,
            ahead_px: (0.0, 0.0),
            swimming_s: 0.0,
            resting_s: 0.0,
            sample_count: 0,
            confidence: 0.0,
            camera_shift_px: None,
            reason,
        }
    }
}

/// Patrol & approach cross-frame fish velocity tracker with pure-Rust background camera
/// translation compensation and session [`PondResponseModel`].
#[derive(Debug, Clone)]
pub struct PondPatrolTracker {
    min_speed_px_s: f64,
    max_speed_px_s: f64,
    max_interval_s: f64,
    default_response_delay_s: f64,
    scene: Option<HalfGrayScene>,
    observed_at: Option<Instant>,
    tracks: Vec<TrackedPondFish>,
    last_camera_shift_px: Option<(f64, f64)>,
    response: PondResponseModel,
}

impl Default for PondPatrolTracker {
    fn default() -> Self {
        Self::new(POND_MIN_SWIM_SPEED_PX_S)
    }
}

impl PondPatrolTracker {
    pub fn new(min_speed_px_s: f64) -> Self {
        Self::with_default_delay(min_speed_px_s, DEFAULT_RESPONSE_DELAY_S)
    }

    pub fn with_default_delay(min_speed_px_s: f64, default_response_delay_s: f64) -> Self {
        let min_s = if min_speed_px_s.is_finite() && min_speed_px_s > 0.0 {
            min_speed_px_s
        } else {
            POND_MIN_SWIM_SPEED_PX_S
        };
        let default_delay = if default_response_delay_s.is_finite() && default_response_delay_s > 0.0
        {
            default_response_delay_s
        } else {
            DEFAULT_RESPONSE_DELAY_S
        };
        Self {
            min_speed_px_s: min_s,
            max_speed_px_s: POND_MAX_SWIM_SPEED_PX_S,
            max_interval_s: POND_MAX_OBSERVE_INTERVAL_S,
            default_response_delay_s: default_delay,
            scene: None,
            observed_at: None,
            tracks: Vec::new(),
            last_camera_shift_px: None,
            response: PondResponseModel::new(),
        }
    }

    pub fn min_speed_px_s(&self) -> f64 {
        self.min_speed_px_s
    }

    pub fn tracks(&self) -> &[TrackedPondFish] {
        &self.tracks
    }

    pub fn last_camera_shift_px(&self) -> Option<(f64, f64)> {
        self.last_camera_shift_px
    }

    pub fn response(&self) -> &PondResponseModel {
        &self.response
    }

    pub fn response_mut(&mut self) -> &mut PondResponseModel {
        &mut self.response
    }

    /// Clear transient patrol tracks & scene while preserving the session [`PondResponseModel`].
    pub fn clear_tracks(&mut self) {
        self.scene = None;
        self.observed_at = None;
        self.tracks.clear();
        self.last_camera_shift_px = None;
    }

    /// Prune expired tracks whose last observation is older than `max_interval_s`.
    pub fn prune_stale(&mut self, now: Instant) {
        let ttl = Duration::from_secs_f64(self.max_interval_s);
        self.tracks
            .retain(|t| now.checked_duration_since(t.last_seen_at).is_some_and(|d| d <= ttl));
        if self.tracks.is_empty() {
            if self
                .observed_at
                .is_none_or(|at| now.checked_duration_since(at).is_none_or(|d| d > ttl))
            {
                self.scene = None;
                self.observed_at = None;
            }
        }
    }

    fn project_tracks(
        &self,
        new_scene: &HalfGrayScene,
        dt: f64,
        patrol: bool,
    ) -> Option<(Vec<TrackedPondFish>, (f64, f64))> {
        let prev_scene = self.scene.as_ref()?;
        if !(POND_MIN_OBSERVE_INTERVAL_S..=self.max_interval_s).contains(&dt) {
            return None;
        }
        let exclude: Vec<(f64, f64)> = self.tracks.iter().map(|t| t.xy).collect();
        let (dx, dy) = estimate_scene_translation_px(prev_scene, new_scene, &exclude, patrol)?;
        let projected = self
            .tracks
            .iter()
            .map(|t| TrackedPondFish {
                xy: (t.xy.0 + dx, t.xy.1 + dy),
                is_gold: t.is_gold,
                velocity: t.velocity,
                sample_count: t.sample_count,
                confidence: t.confidence,
                swimming_s: t.swimming_s,
                resting_s: t.resting_s,
                source_xy: Some(t.xy),
                last_seen_at: t.last_seen_at,
            })
            .collect();
        Some((projected, (dx, dy)))
    }

    /// Strict 1-to-1 gated nearest-neighbor association (`dist <= max_speed * dt`, same quality).
    fn match_unique<'a>(
        old: &'a [TrackedPondFish],
        fishes: &[&FishDetection],
        fish: &FishDetection,
        max_speed_px_s: f64,
        dt: f64,
    ) -> Option<&'a TrackedPondFish> {
        let radius = max_speed_px_s * dt;
        let mut matched: Option<&TrackedPondFish> = None;
        for t in old {
            if (t.xy.0 - fish.cx).hypot(t.xy.1 - fish.cy) <= radius {
                if matched.is_some() {
                    return None; // ambiguous: multiple old tracks in gate
                }
                matched = Some(t);
            }
        }
        let track = matched?;
        if track.is_gold != fish.is_gold {
            return None;
        }
        let reverse_matches = fishes
            .iter()
            .filter(|f| (track.xy.0 - f.cx).hypot(track.xy.1 - f.cy) <= radius)
            .count();
        if reverse_matches == 1 {
            Some(track)
        } else {
            None
        }
    }

    /// Ingest one patrol or approach frame with its fish detections.
    ///
    /// - Filters non-finite fish coordinates and implausible jumps (`> max_speed_px_s`).
    /// - Strips background camera translation via [`estimate_scene_translation_px`].
    /// - When `settled == true` (pre-hold confirmation frame), refuses to overwrite measured
    ///   patrol trajectories if background registration fails.
    pub fn observe(
        &mut self,
        bgr_720: &BgrImage,
        fishes: &[FishDetection],
        now: Instant,
        settled: bool,
    ) {
        let valid_fishes: Vec<&FishDetection> = fishes
            .iter()
            .filter(|f| f.cx.is_finite() && f.cy.is_finite())
            .collect();
        if valid_fishes.is_empty() {
            self.clear_tracks();
            return;
        }

        let scene = HalfGrayScene::from_bgr_720(bgr_720);

        // Skip duplicate re-scan of the exact same frame and fish observations.
        if self.scene.as_ref() == Some(&scene) && self.tracks.len() == valid_fishes.len() {
            let identical = self.tracks.iter().zip(valid_fishes.iter()).all(|(t, f)| {
                (t.xy.0 - f.cx).abs() < 1e-6
                    && (t.xy.1 - f.cy).abs() < 1e-6
                    && t.is_gold == f.is_gold
            });
            if identical {
                return;
            }
        }

        let dt = self
            .observed_at
            .and_then(|at| now.checked_duration_since(at))
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0);

        let proj_opt = self.project_tracks(&scene, dt, true);
        if settled && proj_opt.is_none() {
            return;
        }

        let (projected, cam_shift) = match proj_opt {
            Some((p, shift)) => (p, Some(shift)),
            None => (Vec::new(), None),
        };
        self.last_camera_shift_px = cam_shift;

        let mut next_tracks = Vec::with_capacity(valid_fishes.len());
        for &fish in &valid_fishes {
            let mut cur = TrackedPondFish {
                xy: (fish.cx, fish.cy),
                is_gold: fish.is_gold,
                velocity: None,
                sample_count: 0,
                confidence: 0.0,
                swimming_s: 0.0,
                resting_s: 0.0,
                source_xy: None,
                last_seen_at: now,
            };

            if let Some(prev) =
                Self::match_unique(&projected, &valid_fishes, fish, self.max_speed_px_s, dt)
            {
                if settled {
                    cur.source_xy = prev.source_xy;
                }
                let vx_raw = (fish.cx - prev.xy.0) / dt;
                let vy_raw = (fish.cy - prev.xy.1) / dt;
                let speed = vx_raw.hypot(vy_raw);
                if speed.is_finite() && speed <= self.max_speed_px_s {
                    if speed < self.min_speed_px_s {
                        cur.resting_s = prev.resting_s + dt;
                    } else {
                        let continuing = prev
                            .velocity
                            .is_some_and(|(ox, oy)| vx_raw * ox + vy_raw * oy > 0.0);
                        if !(settled && prev.velocity.is_some() && !continuing) {
                            let (vx, vy, swim_s, samples) =
                                if let (true, Some((ox, oy))) = (continuing, prev.velocity) {
                                    // Time-weighted average prevents short intervals from
                                    // amplifying 1-px centroid wobble.
                                    let weight = prev.swimming_s.min(self.max_interval_s);
                                    let denom = dt + weight;
                                    let avg_vx = (vx_raw * dt + ox * weight) / denom;
                                    let avg_vy = (vy_raw * dt + oy * weight) / denom;
                                    (
                                        avg_vx,
                                        avg_vy,
                                        prev.swimming_s + dt,
                                        prev.sample_count.saturating_add(1),
                                    )
                                } else {
                                    (vx_raw, vy_raw, dt, 1)
                                };
                            let final_speed = vx.hypot(vy);
                            if final_speed.is_finite() && final_speed <= self.max_speed_px_s {
                                cur.velocity = Some((vx, vy));
                                cur.swimming_s = swim_s;
                                cur.sample_count = samples;
                                cur.confidence =
                                    track_confidence(samples, final_speed, self.min_speed_px_s);
                            }
                        }
                    }
                }
            }
            next_tracks.push(cur);
        }

        self.scene = Some(scene);
        self.observed_at = Some(now);
        self.tracks = next_tracks;
    }

    /// Look up the best matching non-stale patrol track for `target` without requiring a new
    /// aiming frame (used for initial prediction before live aim re-detection arrives).
    pub fn handoff_for_target(
        &self,
        target: &FishDetection,
        now: Instant,
        max_lead_px: f64,
        predictor: &mut PondMotionPredictor,
    ) -> PatrolHandoff {
        let Some(at) = self.observed_at else {
            return PatrolHandoff::none("no_patrol_observation");
        };
        let Some(elapsed) = now.checked_duration_since(at) else {
            return PatrolHandoff::none("non_monotonic_timestamp");
        };
        let dt = elapsed.as_secs_f64();
        let max_dt = self
            .max_interval_s
            .max(self.response.response_delay_s(self.default_response_delay_s));
        if dt > max_dt {
            return PatrolHandoff::none("patrol_observation_expired");
        }
        let matching: Vec<&TrackedPondFish> = self
            .tracks
            .iter()
            .filter(|t| {
                let anchor = t.source_xy.unwrap_or(t.xy);
                t.is_gold == target.is_gold
                    && (anchor.0 - target.cx).hypot(anchor.1 - target.cy) <= 18.0
            })
            .collect();
        if matching.len() != 1 {
            return PatrolHandoff::none("target_track_not_unique");
        }
        let track = matching[0];
        let Some(vel) = track.velocity else {
            predictor.resting_s = track.resting_s;
            return PatrolHandoff {
                matched: true,
                velocity: None,
                ahead_px: (0.0, 0.0),
                swimming_s: 0.0,
                resting_s: track.resting_s,
                sample_count: 0,
                confidence: 0.0,
                camera_shift_px: self.last_camera_shift_px,
                reason: "target_resting",
            };
        };
        predictor.carry(
            vel,
            track.swimming_s,
            track.sample_count,
            track.confidence,
            dt.max(POND_MIN_OBSERVE_INTERVAL_S),
            max_lead_px,
            &self.response,
        );
        PatrolHandoff {
            matched: true,
            velocity: predictor.velocity,
            ahead_px: predictor.ahead_px,
            swimming_s: predictor.swimming_s,
            resting_s: predictor.resting_s,
            sample_count: predictor.sample_count,
            confidence: predictor.confidence,
            camera_shift_px: self.last_camera_shift_px,
            reason: "carried_patrol_velocity",
        }
    }

    /// Full Patrol/Approach -> first Aim frame handoff (aligned with `pond_patrol.py::handoff`).
    ///
    /// Computes pure-Rust background translation between the last patrol scene and `aim_frame`
    /// (zero SIFT), associates `initial` -> `live` strictly 1-to-1, and seeds `predictor`.
    /// When the rod-raise zoom makes background translation unobservable, transfers the measured
    /// patrol velocity only for a single unambiguous fish without fabricating speed from the raw
    /// camera jump.
    #[allow(clippy::too_many_arguments)]
    pub fn handoff(
        &self,
        aim_frame: &BgrImage,
        aim_fishes: &[FishDetection],
        initial: &FishDetection,
        live: &FishDetection,
        now: Instant,
        max_lead_px: f64,
        snap_radius_px: Option<f64>,
        predictor: &mut PondMotionPredictor,
    ) -> PatrolHandoff {
        let Some(at) = self.observed_at else {
            return PatrolHandoff::none("no_patrol_observation");
        };
        let Some(elapsed) = now.checked_duration_since(at) else {
            return PatrolHandoff::none("non_monotonic_timestamp");
        };
        let dt = elapsed.as_secs_f64();
        let max_dt = self
            .max_interval_s
            .max(self.response.response_delay_s(self.default_response_delay_s));
        if dt < POND_MIN_OBSERVE_INTERVAL_S {
            return PatrolHandoff::none("patrol_interval_too_short");
        }
        if dt > max_dt {
            return PatrolHandoff::none("patrol_observation_expired");
        }
        if live.is_gold != initial.is_gold {
            return PatrolHandoff::none("quality_mismatch");
        }

        let selected: Vec<(usize, &TrackedPondFish)> = self
            .tracks
            .iter()
            .enumerate()
            .filter(|(_, t)| {
                let anchor = t.source_xy.unwrap_or(t.xy);
                t.is_gold == initial.is_gold
                    && (anchor.0 - initial.cx).hypot(anchor.1 - initial.cy) <= 18.0
            })
            .collect();
        if selected.len() != 1 {
            return PatrolHandoff::none("initial_track_missing_or_ambiguous");
        }
        let (target_idx, target_track) = selected[0];

        let valid_fishes: Vec<&FishDetection> = aim_fishes
            .iter()
            .filter(|f| f.cx.is_finite() && f.cy.is_finite())
            .collect();

        let mut unique = self.tracks.len() == 1
            && valid_fishes.len() == 1
            && (valid_fishes[0].cx - live.cx).abs() < 1e-6
            && (valid_fishes[0].cy - live.cy).abs() < 1e-6;

        if target_track.source_xy.is_some() {
            if let Some(snap_r) = snap_radius_px {
                let cands: Vec<&&FishDetection> = valid_fishes
                    .iter()
                    .filter(|f| {
                        f.is_gold == target_track.is_gold
                            && (target_track.xy.0 - f.cx).hypot(target_track.xy.1 - f.cy) <= snap_r
                    })
                    .collect();
                let origins: Vec<&TrackedPondFish> = self
                    .tracks
                    .iter()
                    .filter(|t| {
                        t.is_gold == live.is_gold
                            && (t.xy.0 - live.cx).hypot(t.xy.1 - live.cy) <= snap_r
                    })
                    .collect();
                unique = cands.len() == 1
                    && origins.len() == 1
                    && (cands[0].cx - live.cx).abs() < 1e-6
                    && (cands[0].cy - live.cy).abs() < 1e-6
                    && std::ptr::eq(origins[0], target_track);
            }
        }

        if target_track.source_xy.is_some() && unique {
            let Some(vel) = target_track.velocity else {
                predictor.resting_s = target_track.resting_s;
                return PatrolHandoff {
                    matched: true,
                    velocity: None,
                    ahead_px: (0.0, 0.0),
                    swimming_s: 0.0,
                    resting_s: target_track.resting_s,
                    sample_count: 0,
                    confidence: 0.0,
                    camera_shift_px: self.last_camera_shift_px,
                    reason: "settled_resting_or_turned",
                };
            };
            predictor.carry(
                vel,
                target_track.swimming_s,
                target_track.sample_count,
                target_track.confidence,
                dt,
                max_lead_px,
                &self.response,
            );
            return PatrolHandoff {
                matched: true,
                velocity: predictor.velocity,
                ahead_px: predictor.ahead_px,
                swimming_s: predictor.swimming_s,
                resting_s: predictor.resting_s,
                sample_count: predictor.sample_count,
                confidence: predictor.confidence,
                camera_shift_px: self.last_camera_shift_px,
                reason: "settled_velocity_handoff",
            };
        }

        let aim_scene = HalfGrayScene::from_bgr_720(aim_frame);
        let Some((projected, cam_shift)) = self.project_tracks(&aim_scene, dt, false) else {
            // Pure-Rust translation unobservable (e.g. zoom transition): only carry an already
            // measured patrol velocity for a single unambiguous fish.
            if unique {
                if let Some(vel) = target_track.velocity {
                    predictor.carry(
                        vel,
                        target_track.swimming_s,
                        target_track.sample_count,
                        target_track.confidence,
                        dt,
                        max_lead_px,
                        &self.response,
                    );
                    return PatrolHandoff {
                        matched: true,
                        velocity: predictor.velocity,
                        ahead_px: predictor.ahead_px,
                        swimming_s: predictor.swimming_s,
                        resting_s: predictor.resting_s,
                        sample_count: predictor.sample_count,
                        confidence: predictor.confidence,
                        camera_shift_px: None,
                        reason: "carried_velocity_across_unregistered_zoom",
                    };
                }
            }
            return PatrolHandoff::none("camera_shift_unconfirmed");
        };

        let Some(prev) =
            Self::match_unique(&projected, &valid_fishes, live, self.max_speed_px_s, dt)
        else {
            return PatrolHandoff::none("live_match_not_unique");
        };
        if !std::ptr::eq(prev, &projected[target_idx]) {
            return PatrolHandoff::none("live_matched_different_fish");
        }

        predictor.swimming_s = prev.swimming_s;
        predictor.resting_s = prev.resting_s;
        predictor.sample_count = prev.sample_count;
        predictor.confidence = prev.confidence;
        if target_track.source_xy.is_some() {
            if let Some(vel) = prev.velocity {
                predictor.carry(
                    vel,
                    prev.swimming_s,
                    prev.sample_count,
                    prev.confidence,
                    dt,
                    max_lead_px,
                    &self.response,
                );
                return PatrolHandoff {
                    matched: true,
                    velocity: predictor.velocity,
                    ahead_px: predictor.ahead_px,
                    swimming_s: predictor.swimming_s,
                    resting_s: predictor.resting_s,
                    sample_count: predictor.sample_count,
                    confidence: predictor.confidence,
                    camera_shift_px: Some(cam_shift),
                    reason: "settled_velocity_and_cross_view_match",
                };
            }
        }

        predictor.advance(
            prev.xy,
            (live.cx, live.cy),
            dt,
            self.min_speed_px_s,
            self.max_speed_px_s,
            max_lead_px,
            prev.velocity,
            &self.response,
            true,
        );
        PatrolHandoff {
            matched: true,
            velocity: predictor.velocity,
            ahead_px: predictor.ahead_px,
            swimming_s: predictor.swimming_s,
            resting_s: predictor.resting_s,
            sample_count: predictor.sample_count,
            confidence: predictor.confidence,
            camera_shift_px: Some(cam_shift),
            reason: "cross_view_velocity_handoff",
        }
    }
}

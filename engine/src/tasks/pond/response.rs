//! Session-local response latency and stepped mouse-gain curve model (`PondResponseModel`),
//! ported from MaaPetit's `pond_response.py`.
//!
//! Pure in-memory session state (strictly zero disk I/O; cooperates with PR-6's
//! [`crate::tasks::fishing::calibration::AdaptiveFlickTracker`] and `CalibrationStore` while
//! honoring `ReadOnly` / `MemoryOnly` zero-write contracts).

use crate::tasks::fishing::calibration::{MAX_PX_PER_MICKEY, MIN_PX_PER_MICKEY};
use std::collections::VecDeque;

/// Default input-to-reticle response latency (seconds) before session observations arrive.
pub const DEFAULT_RESPONSE_DELAY_S: f64 = 0.14;
/// Minimum physically plausible input-to-reticle response delay (seconds).
pub const MIN_RESPONSE_DELAY_S: f64 = 0.03;
/// Maximum physically plausible input-to-reticle response delay (seconds).
pub const MAX_RESPONSE_DELAY_S: f64 = 0.65;

/// Minimum physically plausible mouse gain (mickeys per canonical 720p pixel).
pub const MIN_MICKEYS_PER_PX: f64 = 1.0 / MAX_PX_PER_MICKEY; // 0.5
/// Maximum physically plausible mouse gain (mickeys per canonical 720p pixel).
pub const MAX_MICKEYS_PER_PX: f64 = 1.0 / MIN_PX_PER_MICKEY; // 40.0

/// Minimum per-axis relative mouse command magnitude required before updating the gain curve.
pub const MIN_AXIS_OBSERVE_UNITS: i32 = 60;
/// Minimum observed canonical 720p pixel travel required before updating the gain curve.
pub const MIN_AXIS_OBSERVE_PIXELS: f64 = 12.0;
/// Maximum plausible per-packet vector magnitude accepted by [`PondResponseModel::observe_axis`].
pub const MAX_PACKET_MAGNITUDE: f64 = 1200.0;
/// Maximum plausible lock observation radius (720p px).
pub const MAX_LOCK_RADIUS_PX: f64 = 250.0;

const LATENCY_WINDOW: usize = 5;
const LOCK_WINDOW: usize = 16;
const AXIS_WINDOW: usize = 16;

/// Piecewise-linear stepped gain curve fitted to slow vs. fast per-event packet sizes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AxisGainCurve {
    /// Median packet size of the slower/shorter group.
    pub lo_packet: f64,
    /// Median packet size of the faster/longer group.
    pub hi_packet: f64,
    /// Median gain (`mickeys/px`) of the slower group.
    pub slow_gain: f64,
    /// Median gain (`mickeys/px`) of the faster group.
    pub fast_gain: f64,
}

impl AxisGainCurve {
    /// Evaluate gain (`mickeys/px`) at `packet_len`, clamped linearly between `(lo_packet, hi_packet)`.
    pub fn evaluate(&self, packet_len: f64) -> f64 {
        if !packet_len.is_finite() || (self.hi_packet - self.lo_packet).abs() <= 1e-9 {
            return self.slow_gain.clamp(MIN_MICKEYS_PER_PX, MAX_MICKEYS_PER_PX);
        }
        let weight = ((packet_len - self.lo_packet) / (self.hi_packet - self.lo_packet))
            .clamp(0.0, 1.0);
        (self.slow_gain + weight * (self.fast_gain - self.slow_gain))
            .clamp(MIN_MICKEYS_PER_PX, MAX_MICKEYS_PER_PX)
    }
}

fn median_f64(values: &mut [f64]) -> Option<f64> {
    if values.is_empty() || values.iter().any(|v| !v.is_finite()) {
        return None;
    }
    values.sort_by(f64::total_cmp);
    let mid = values.len() / 2;
    if values.len() % 2 == 1 {
        Some(values[mid])
    } else {
        Some(0.5 * (values[mid - 1] + values[mid]))
    }
}

/// Session-local input→reticle latency, lock-radius margin, and stepped mouse gain curve.
///
/// Learns strictly from ordinary live casts without issuing synthetic probes.
#[derive(Debug, Clone, Default)]
pub struct PondResponseModel {
    latencies_s: VecDeque<f64>,
    locks: VecDeque<(f64, bool)>,
    axes: [VecDeque<(f64, f64)>; 2],
}

impl PondResponseModel {
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of accepted response-latency samples in the sliding window.
    pub fn latency_sample_count(&self) -> usize {
        self.latencies_s.len()
    }

    /// Number of accepted `(packet, gain)` samples on `axis` (`0 = X`, `1 = Y`).
    pub fn axis_sample_count(&self, axis: usize) -> usize {
        self.axes.get(axis).map_or(0, VecDeque::len)
    }

    /// Number of recorded reticle lock/miss radius samples.
    pub fn lock_sample_count(&self) -> usize {
        self.locks.len()
    }

    /// Record an observed input→reticle feedback delay (seconds).
    ///
    /// Rejects non-finite values and physically implausible outliers outside
    /// `[MIN_RESPONSE_DELAY_S, MAX_RESPONSE_DELAY_S]`.
    pub fn observe_latency(&mut self, delay_s: f64) -> bool {
        if !delay_s.is_finite()
            || !(MIN_RESPONSE_DELAY_S..=MAX_RESPONSE_DELAY_S).contains(&delay_s)
        {
            return false;
        }
        if self.latencies_s.len() >= LATENCY_WINDOW {
            self.latencies_s.pop_front();
        }
        self.latencies_s.push_back(delay_s);
        true
    }

    /// Current median input→reticle response delay (seconds), or clamped `fallback_s`.
    pub fn response_delay_s(&self, fallback_s: f64) -> f64 {
        if !self.latencies_s.is_empty() {
            let mut buf: Vec<f64> = self.latencies_s.iter().copied().collect();
            if let Some(med) = median_f64(&mut buf) {
                return med.clamp(MIN_RESPONSE_DELAY_S, MAX_RESPONSE_DELAY_S);
            }
        }
        if fallback_s.is_finite() && fallback_s >= 0.0 {
            fallback_s.min(MAX_RESPONSE_DELAY_S)
        } else {
            DEFAULT_RESPONSE_DELAY_S
        }
    }

    /// Record whether a reticle observation at offset `(dx, dy)` from the real fish center
    /// achieved a solid lock (`hit == true`) or missed (`hit == false`).
    pub fn record_lock(&mut self, offset_dx: f64, offset_dy: f64, hit: bool) -> bool {
        if !offset_dx.is_finite() || !offset_dy.is_finite() {
            return false;
        }
        let radius = offset_dx.hypot(offset_dy);
        if !radius.is_finite() || radius > MAX_LOCK_RADIUS_PX {
            return false;
        }
        if self.locks.len() >= LOCK_WINDOW {
            self.locks.pop_front();
        }
        self.locks.push_back((radius, hit));
        true
    }

    /// Largest observed solid-hit radius strictly smaller than the closest observed miss radius.
    ///
    /// A miss inside an older hit radius automatically shrinks the trusted lock margin.
    pub fn lock_margin_px(&self) -> f64 {
        let closest_miss = self
            .locks
            .iter()
            .filter(|&&(_, hit)| !hit)
            .map(|&(r, _)| r)
            .fold(f64::INFINITY, f64::min);
        self.locks
            .iter()
            .filter(|&&(r, hit)| hit && r < closest_miss)
            .map(|&(r, _)| r)
            .fold(0.0f64, f64::max)
    }

    /// Observe one `(packet_len, units -> pixels)` motion sample on `axis` (`0 = X`, `1 = Y`).
    ///
    /// Rejects invalid axis indices, non-finite values, wrong-sign motion, below-floor inputs
    /// (`|units| < 60` or `|pixels| < 12`), and gains outside `[MIN_MICKEYS_PER_PX, MAX_MICKEYS_PER_PX]`.
    pub fn observe_axis(
        &mut self,
        axis: usize,
        packet_len: f64,
        units: i32,
        pixels: f64,
    ) -> bool {
        if axis >= 2
            || units.abs() < MIN_AXIS_OBSERVE_UNITS
            || !pixels.is_finite()
            || pixels.abs() < MIN_AXIS_OBSERVE_PIXELS
            || !packet_len.is_finite()
            || !(1.0..=MAX_PACKET_MAGNITUDE).contains(&packet_len)
        {
            return false;
        }
        let units_f = f64::from(units);
        if units_f * pixels <= 0.0 {
            return false;
        }
        let gain = units_f / pixels;
        if !gain.is_finite() || !(MIN_MICKEYS_PER_PX..=MAX_MICKEYS_PER_PX).contains(&gain) {
            return false;
        }
        let q = &mut self.axes[axis];
        if q.len() >= AXIS_WINDOW {
            q.pop_front();
        }
        q.push_back((packet_len, gain));
        true
    }

    /// Compute the stepped slow→fast mouse gain curve on `axis` when slow and fast packet bands
    /// show non-overlapping monotone separation (`min(slow_gain) > max(fast_gain)`).
    pub fn gain_curve(&self, axis: usize) -> Option<AxisGainCurve> {
        let q = self.axes.get(axis)?;
        if q.len() < 4 {
            return None;
        }
        let mut points: Vec<(f64, f64)> = q.iter().copied().collect();
        points.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
        let n = points.len();
        let best_cut = (2..n.saturating_sub(1))
            .filter(|&i| (points[i - 1].0 - points[i].0).abs() > 1e-6)
            .min_by_key(|&i| (i * 2).abs_diff(n))?;
        let slow = &points[..best_cut];
        let fast = &points[best_cut..];

        let slow_min = slow.iter().map(|&(_, g)| g).fold(f64::INFINITY, f64::min);
        let fast_max = fast.iter().map(|&(_, g)| g).fold(f64::NEG_INFINITY, f64::max);
        if !slow_min.is_finite() || !fast_max.is_finite() || slow_min <= fast_max {
            return None;
        }

        let mut slow_p: Vec<f64> = slow.iter().map(|&(p, _)| p).collect();
        let mut fast_p: Vec<f64> = fast.iter().map(|&(p, _)| p).collect();
        let mut slow_g: Vec<f64> = slow.iter().map(|&(_, g)| g).collect();
        let mut fast_g: Vec<f64> = fast.iter().map(|&(_, g)| g).collect();

        let lo_packet = median_f64(&mut slow_p)?;
        let hi_packet = median_f64(&mut fast_p)?;
        let slow_gain = median_f64(&mut slow_g)?;
        let fast_gain = median_f64(&mut fast_g)?;
        if hi_packet <= lo_packet {
            return None;
        }
        Some(AxisGainCurve {
            lo_packet,
            hi_packet,
            slow_gain: slow_gain.clamp(MIN_MICKEYS_PER_PX, MAX_MICKEYS_PER_PX),
            fast_gain: fast_gain.clamp(MIN_MICKEYS_PER_PX, MAX_MICKEYS_PER_PX),
        })
    }

    /// Compute the per-event packet vector length for a relative move `(dx, dy)` split across
    /// per-step limits `(max_dx, max_dy)`.
    pub fn packet_size(dx: i32, dy: i32, max_dx: i32, max_dy: i32) -> f64 {
        let lim_x = max_dx.abs().max(1) as f64;
        let lim_y = max_dy.abs().max(1) as f64;
        let count_x = (f64::from(dx).abs() / lim_x).ceil() as usize;
        let count_y = (f64::from(dy).abs() / lim_y).ceil() as usize;
        let count = count_x.max(count_y).max(1) as f64;
        (f64::from(dx) / count).hypot(f64::from(dy) / count)
    }

    /// Invert the stepped gain curve at the actual per-event packet magnitude across split counts
    /// `1..=max_splits`, returning `Some((total_dx, total_dy))` when at least one axis has an
    /// active stepped curve and a consistent split solution exists.
    ///
    /// Returns `None` when no axis has a proven stepped curve (callers fall back to PR-6's
    /// [`crate::tasks::fishing::calibration::AdaptiveFlickTracker::plan_move`]).
    #[allow(clippy::too_many_arguments)]
    pub fn plan_command(
        &self,
        err_x: f64,
        err_y: f64,
        default_gx: f64,
        default_gy: f64,
        max_splits: usize,
        max_dx: i32,
        max_dy: i32,
    ) -> Option<(i32, i32)> {
        if !err_x.is_finite()
            || !err_y.is_finite()
            || !default_gx.is_finite()
            || !default_gy.is_finite()
        {
            return None;
        }
        let curves = [self.gain_curve(0), self.gain_curve(1)];
        if curves[0].is_none() && curves[1].is_none() {
            return None;
        }
        let lim_x = max_dx.abs().max(1);
        let lim_y = max_dy.abs().max(1);
        let gx_def = default_gx.clamp(MIN_MICKEYS_PER_PX, MAX_MICKEYS_PER_PX);
        let gy_def = default_gy.clamp(MIN_MICKEYS_PER_PX, MAX_MICKEYS_PER_PX);
        let budget = max_splits.clamp(1, 6);

        let eval_gain = |axis: usize, packet: f64, fallback: f64| -> f64 {
            match curves[axis] {
                Some(curve) => curve.evaluate(packet),
                None => fallback,
            }
        };

        let packet_cap = f64::from(lim_x).hypot(f64::from(lim_y));
        for count in 1..=budget {
            let count_f = count as f64;
            let mut low = 0.0f64;
            let mut high = packet_cap;
            for _ in 0..48 {
                if (high - low) * count_f <= 0.25 {
                    break;
                }
                let mid = 0.5 * (low + high);
                let req_x = err_x * eval_gain(0, mid, gx_def);
                let req_y = err_y * eval_gain(1, mid, gy_def);
                if req_x.hypot(req_y) > mid * count_f {
                    low = mid;
                } else {
                    high = mid;
                }
            }
            let raw_dx = err_x * eval_gain(0, high, gx_def);
            let raw_dy = err_y * eval_gain(1, high, gy_def);
            if !raw_dx.is_finite() || !raw_dy.is_finite() {
                continue;
            }
            let max_total_x = i64::from(lim_x) * (budget as i64);
            let max_total_y = i64::from(lim_y) * (budget as i64);
            let dx = (raw_dx.round() as i64).clamp(-max_total_x, max_total_x) as i32;
            let dy = (raw_dy.round() as i64).clamp(-max_total_y, max_total_y) as i32;
            let req_splits_x = (f64::from(dx).abs() / f64::from(lim_x)).ceil() as usize;
            let req_splits_y = (f64::from(dy).abs() / f64::from(lim_y)).ceil() as usize;
            let actual_splits = req_splits_x.max(req_splits_y).max(1);
            if actual_splits == count {
                return Some((dx, dy));
            }
        }
        None
    }
}

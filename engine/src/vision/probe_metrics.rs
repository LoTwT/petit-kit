//! Pure cross-platform image telemetry metrics for Stage 0 physical probes.
//!
//! Replaces subjective visual inspection with objective, machine-readable measurements:
//! - Black-screen & edge-border luma statistics (Probes 1 & 2)
//! - Inter-frame pixel difference (detects frozen/duplicate frames in Probes 1 & 2)
//! - UID redaction zero-byte assertion (Probe 2)
//! - 1D horizontal band normalized cross-correlation (measures 3D camera turn linearity
//!   and return-to-origin residual pixel drift in Probe 3)

use crate::game::{uid_mask_rect, ClientRect};
use serde::{Deserialize, Serialize};

/// Objective frame luminance & edge statistics.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct FrameLumaStats {
    pub width: u32,
    pub height: u32,
    /// Fraction of sampled pixels with `max(B, G, R) >= 8`.
    pub non_black_ratio: f64,
    pub mean_luma: f64,
    pub top_edge_mean_luma: f64,
    pub bottom_edge_mean_luma: f64,
    pub left_edge_mean_luma: f64,
    pub right_edge_mean_luma: f64,
    pub is_black_screen: bool,
}

#[inline]
fn bgr_luma(b: u8, g: u8, r: u8) -> f64 {
    0.114 * f64::from(b) + 0.587 * f64::from(g) + 0.299 * f64::from(r)
}

/// Analyze overall luma, non-black pixel ratio, and 4-pixel-thick outer edges of a BGR24 frame.
pub fn analyze_frame_luma(bgr: &[u8], width: u32, height: u32) -> FrameLumaStats {
    let w = width as usize;
    let h = height as usize;
    let expected = w.saturating_mul(h).saturating_mul(3);
    if w == 0 || h == 0 || bgr.len() < expected {
        return FrameLumaStats {
            width,
            height,
            non_black_ratio: 0.0,
            mean_luma: 0.0,
            top_edge_mean_luma: 0.0,
            bottom_edge_mean_luma: 0.0,
            left_edge_mean_luma: 0.0,
            right_edge_mean_luma: 0.0,
            is_black_screen: true,
        };
    }

    let step = ((w * h) / 60_000).max(1);
    let stride_y = (step as f64).sqrt().floor().max(1.0) as usize;
    let stride_x = stride_y;

    let mut total_px = 0u64;
    let mut non_black = 0u64;
    let mut sum_luma = 0.0f64;

    for y in (0..h).step_by(stride_y) {
        let row = y * w * 3;
        for x in (0..w).step_by(stride_x) {
            let i = row + x * 3;
            let (b, g, r) = (bgr[i], bgr[i + 1], bgr[i + 2]);
            if b.max(g).max(r) >= 8 {
                non_black += 1;
            }
            sum_luma += bgr_luma(b, g, r);
            total_px += 1;
        }
    }

    let edge_band = 4usize.min(w).min(h);
    let edge_mean = |xs: std::ops::Range<usize>, ys: std::ops::Range<usize>| -> f64 {
        let mut s = 0.0f64;
        let mut c = 0u64;
        for y in ys {
            let row = y * w * 3;
            for x in xs.clone() {
                let i = row + x * 3;
                s += bgr_luma(bgr[i], bgr[i + 1], bgr[i + 2]);
                c += 1;
            }
        }
        if c == 0 { 0.0 } else { s / c as f64 }
    };

    let non_black_ratio = if total_px == 0 {
        0.0
    } else {
        non_black as f64 / total_px as f64
    };
    let mean_luma = if total_px == 0 {
        0.0
    } else {
        sum_luma / total_px as f64
    };

    FrameLumaStats {
        width,
        height,
        non_black_ratio,
        mean_luma,
        top_edge_mean_luma: edge_mean(0..w, 0..edge_band),
        bottom_edge_mean_luma: edge_mean(0..w, (h - edge_band)..h),
        left_edge_mean_luma: edge_mean(0..edge_band, 0..h),
        right_edge_mean_luma: edge_mean((w - edge_band)..w, 0..h),
        is_black_screen: non_black_ratio < 0.02 || mean_luma < 2.0,
    }
}

/// Fast sampled mean absolute pixel difference (`0.0..=255.0`) between two same-size BGR24 frames.
/// Returns `None` if frame lengths differ or are empty.
pub fn mean_abs_diff_bgr(a: &[u8], b: &[u8]) -> Option<f64> {
    if a.is_empty() || a.len() != b.len() {
        return None;
    }
    let total_px = a.len() / 3;
    let step_px = (total_px / 50_000).max(1);
    let mut sum = 0u64;
    let mut count = 0u64;
    let mut px = 0usize;
    while px < total_px {
        let i = px * 3;
        sum += u64::from(a[i].abs_diff(b[i]))
            + u64::from(a[i + 1].abs_diff(b[i + 1]))
            + u64::from(a[i + 2].abs_diff(b[i + 2]));
        count += 3;
        px += step_px;
    }
    Some(sum as f64 / count.max(1) as f64)
}

/// Verify that all bytes inside the canonical bottom-right UID mask rectangle are strictly `0`.
/// Returns `(uid_rect, non_zero_bytes)`.
pub fn verify_uid_mask_zeroed(bgr: &[u8], width: u32, height: u32) -> (ClientRect, usize) {
    let rect = uid_mask_rect(width, height);
    let stride = (width as usize).saturating_mul(3);
    if bgr.len() < stride.saturating_mul(height as usize) {
        return (rect, usize::MAX);
    }
    let mut non_zero = 0usize;
    for y in rect.y..(rect.y + rect.h).min(height) {
        let row_start = (y as usize) * stride;
        let x0 = (rect.x as usize) * 3;
        let x1 = ((rect.x + rect.w).min(width) as usize) * 3;
        for &byte in &bgr[row_start + x0..row_start + x1] {
            if byte != 0 {
                non_zero += 1;
            }
        }
    }
    (rect, non_zero)
}

/// Result of horizontal camera-pan shift estimation between two frames.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct HorizontalShiftEstimate {
    /// Estimated horizontal shift of scene content in full-resolution pixels.
    /// When the camera turns right, background scenery shifts left (negative `scene_shift_px`),
    /// so `camera_pan_px = -scene_shift_px` is positive for rightward camera rotation.
    pub camera_pan_px: i32,
    /// Normalized cross-correlation peak in `[-1.0, 1.0]` (`>= 0.7` indicates high-confidence lock).
    pub correlation: f64,
}

/// Estimate horizontal camera pan between `prev_bgr` and `next_bgr` using multi-strip 1D NCC
/// across the mid-upper horizon band (`y in [22%..52%]`, `x in [10%..90%]`) to avoid HUD and feet.
///
/// `max_shift_px` is in full-resolution pixels (automatically scaled if downsampled).
pub fn estimate_horizontal_camera_pan(
    prev_bgr: &[u8],
    next_bgr: &[u8],
    width: u32,
    height: u32,
    max_shift_px: i32,
) -> Option<HorizontalShiftEstimate> {
    let w = width as usize;
    let h = height as usize;
    let expected = w.checked_mul(h)?.checked_mul(3)?;
    if prev_bgr.len() < expected || next_bgr.len() < expected || w < 64 || h < 64 {
        return None;
    }

    // Downsample horizontally by 2 for 1280+ widths so correlation stays <1ms while keeping 2px precision.
    let ds = if w >= 960 { 2usize } else { 1usize };
    let sw = w / ds;
    let num_strips = 8usize;
    let y0 = (h * 22) / 100;
    let y1 = (h * 52) / 100;
    let band_h = y1.saturating_sub(y0).max(num_strips);

    let extract_strips = |buf: &[u8]| -> Vec<Vec<f64>> {
        let mut strips = vec![vec![0.0f64; sw]; num_strips];
        for s in 0..num_strips {
            let sy0 = y0 + (s * band_h) / num_strips;
            let sy1 = (y0 + ((s + 1) * band_h) / num_strips).max(sy0 + 1).min(h);
            let rows = (sy1 - sy0) as f64;
            for x in 0..sw {
                let mut acc = 0.0f64;
                for y in sy0..sy1 {
                    for dx in 0..ds {
                        let i = (y * w + x * ds + dx) * 3;
                        acc += bgr_luma(buf[i], buf[i + 1], buf[i + 2]);
                    }
                }
                strips[s][x] = acc / (rows * ds as f64);
            }
        }
        strips
    };

    let prev_s = extract_strips(prev_bgr);
    let next_s = extract_strips(next_bgr);

    let max_s = ((max_shift_px.max(1) as usize) / ds).min(sw / 3);
    let margin = (sw / 10).max(max_s);
    if sw <= margin * 2 + 8 {
        return None;
    }
    let x_start = margin;
    let x_end = sw - margin;
    let n_elem = (num_strips * (x_end - x_start)) as f64;

    // Precompute zero-mean template stats for `prev_s` in `[x_start..x_end]`.
    let mut mean_a = 0.0f64;
    for s in 0..num_strips {
        for x in x_start..x_end {
            mean_a += prev_s[s][x];
        }
    }
    mean_a /= n_elem;
    let mut norm_a = 0.0f64;
    for s in 0..num_strips {
        for x in x_start..x_end {
            let da = prev_s[s][x] - mean_a;
            norm_a += da * da;
        }
    }
    if norm_a < 1e-6 {
        return Some(HorizontalShiftEstimate {
            camera_pan_px: 0,
            correlation: 0.0,
        });
    }

    let mut best_pan_ds: i32 = 0;
    let mut best_corr = f64::NEG_INFINITY;

    // Test candidate camera pan `pan` (positive pan = camera rotated right, so `prev[x + pan]` matches `next[x]`).
    for pan in -(max_s as i32)..=(max_s as i32) {
        let mut mean_b = 0.0f64;
        for s in 0..num_strips {
            for x in x_start..x_end {
                let nx = (x as i32 - pan) as usize;
                mean_b += next_s[s][nx];
            }
        }
        mean_b /= n_elem;

        let mut num = 0.0f64;
        let mut norm_b = 0.0f64;
        for s in 0..num_strips {
            for x in x_start..x_end {
                let da = prev_s[s][x] - mean_a;
                let nx = (x as i32 - pan) as usize;
                let db = next_s[s][nx] - mean_b;
                num += da * db;
                norm_b += db * db;
            }
        }
        let denom = (norm_a * norm_b).sqrt();
        let corr = if denom > 1e-9 { num / denom } else { 0.0 };
        if corr > best_corr {
            best_corr = corr;
            best_pan_ds = pan;
        }
    }

    Some(HorizontalShiftEstimate {
        camera_pan_px: best_pan_ds * ds as i32,
        correlation: best_corr,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::mask_uid_bgr24;

    #[test]
    fn black_screen_and_non_black_detection() {
        let black = vec![0u8; 320 * 180 * 3];
        let stats = analyze_frame_luma(&black, 320, 180);
        assert!(stats.is_black_screen);
        assert_eq!(stats.non_black_ratio, 0.0);

        let lit = vec![120u8; 320 * 180 * 3];
        let stats2 = analyze_frame_luma(&lit, 320, 180);
        assert!(!stats2.is_black_screen);
        assert!((stats2.non_black_ratio - 1.0).abs() < 1e-6);
    }

    #[test]
    fn uid_mask_verification_catches_unmasked_and_passes_masked() {
        let mut buf = vec![99u8; 1280 * 720 * 3];
        let (_, before) = verify_uid_mask_zeroed(&buf, 1280, 720);
        assert!(before > 0);
        mask_uid_bgr24(&mut buf, 1280, 720);
        let (_, after) = verify_uid_mask_zeroed(&buf, 1280, 720);
        assert_eq!(after, 0);
    }

    #[test]
    fn horizontal_camera_pan_recovers_exact_synthetic_shift() {
        let (w, h) = (320u32, 180u32);
        let make_scene = |offset_x: i32| -> Vec<u8> {
            let mut buf = vec![0u8; (w * h * 3) as usize];
            for y in 0..h {
                for x in 0..w {
                    let sx = (x as i32 + offset_x) as f64;
                    let val = (128.0
                        + 60.0 * (sx * 0.09 + y as f64 * 0.03).sin()
                        + 40.0 * (sx * 0.23).cos())
                    .clamp(0.0, 255.0) as u8;
                    let i = ((y * w + x) * 3) as usize;
                    buf[i] = val;
                    buf[i + 1] = val;
                    buf[i + 2] = val;
                }
            }
            buf
        };

        let f0 = make_scene(0);
        // Camera pans right by +24px -> scene content at x in f1 corresponds to x+24 in f0.
        let f_right = make_scene(24);
        let est = estimate_horizontal_camera_pan(&f0, &f_right, w, h, 60).unwrap();
        assert_eq!(est.camera_pan_px, 24);
        assert!(est.correlation > 0.99);

        let f_left = make_scene(-18);
        let est_l = estimate_horizontal_camera_pan(&f0, &f_left, w, h, 60).unwrap();
        assert_eq!(est_l.camera_pan_px, -18);
        assert!(est_l.correlation > 0.99);
    }
}

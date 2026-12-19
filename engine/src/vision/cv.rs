//! Pure Rust stateless computer-vision primitives (zero OpenCV dependency).
//!
//! Provides:
//! - `BgrImage` strictly validated tightly-packed BGR24 image buffer
//! - Bilinear `resize_bgr`, canonical `1280×720` `Frame720`, and per-frame lazy `FrameView<'a>` cache
//! - Safe ROI cropping (`crop_roi`), OpenCV-compatible 8-bit HSV conversion (`bgr_to_hsv`:
//!   `H in 0..=179`, `S in 0..=255`, `V in 0..=255`), and hue wrap-around masking (`hsv_mask_ratio`)
//! - PNG template decoding (`load_template_bgr`) and ROI Zero-mean Normalized Cross-Correlation
//!   template matching (`match_template_ncc`)
//! - Bounds-clipped BGR24 rectangle drawing (`draw_rect_bgr`) and ONNX NCHW RGB `f32`
//!   preprocessing (`bgr_to_nchw_rgb_f32`)

use crate::game::{ClientRect, RefPoint, RefRect, REF_HEIGHT, REF_WIDTH};
use crate::platform::{decode_png_to_bgr24, Frame};
pub use crate::vision::VisionError;
use serde::{Deserialize, Serialize};
use std::ops::Deref;
use std::path::Path;
use std::sync::OnceLock;

fn checked_bgr_len(width: u32, height: u32) -> Result<usize, VisionError> {
    if width == 0 || height == 0 {
        return Err(VisionError::InvalidImage(format!(
            "image dimensions must be non-zero (got {width}x{height})"
        )));
    }
    (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| {
            VisionError::InvalidImage(format!("image dimensions {width}x{height} overflow usize"))
        })
}

/// Tightly-packed 8-bit `BGR24` image guaranteeing `data.len() == width * height * 3`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BgrImage {
    width: u32,
    height: u32,
    data: Vec<u8>,
}

impl BgrImage {
    /// Construct a `BgrImage` after strictly validating `width > 0`, `height > 0`,
    /// and `data.len() == width * height * 3`.
    pub fn new(width: u32, height: u32, data: Vec<u8>) -> Result<Self, VisionError> {
        let expected = checked_bgr_len(width, height)?;
        if data.len() != expected {
            return Err(VisionError::InvalidImage(format!(
                "BGR buffer length {} does not match {}x{}x3 ({expected})",
                data.len(),
                width,
                height
            )));
        }
        Ok(Self {
            width,
            height,
            data,
        })
    }

    /// Construct a solid-color `BgrImage` filled with `[b, g, r]`.
    pub fn filled(width: u32, height: u32, bgr: [u8; 3]) -> Result<Self, VisionError> {
        let expected = checked_bgr_len(width, height)?;
        let mut data = Vec::with_capacity(expected);
        for _ in 0..(expected / 3) {
            data.extend_from_slice(&bgr);
        }
        Ok(Self {
            width,
            height,
            data,
        })
    }

    /// Copy and validate a `BgrImage` from a captured `Frame`.
    pub fn from_frame(frame: &Frame) -> Result<Self, VisionError> {
        Self::new(frame.width, frame.height, frame.bgr.clone())
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn data(&self) -> &[u8] {
        &self.data
    }

    pub fn data_mut(&mut self) -> &mut [u8] {
        &mut self.data
    }

    pub fn into_data(self) -> Vec<u8> {
        self.data
    }

    /// Read `[b, g, r]` at pixel `(x, y)`, or `None` if out of bounds.
    pub fn pixel(&self, x: u32, y: u32) -> Option<[u8; 3]> {
        if x >= self.width || y >= self.height {
            return None;
        }
        let idx = ((y as usize) * (self.width as usize) + (x as usize)) * 3;
        Some([self.data[idx], self.data[idx + 1], self.data[idx + 2]])
    }

    /// Write `[b, g, r]` at pixel `(x, y)` if in bounds.
    pub fn set_pixel(&mut self, x: u32, y: u32, bgr: [u8; 3]) -> bool {
        if x >= self.width || y >= self.height {
            return false;
        }
        let idx = ((y as usize) * (self.width as usize) + (x as usize)) * 3;
        self.data[idx] = bgr[0];
        self.data[idx + 1] = bgr[1];
        self.data[idx + 2] = bgr[2];
        true
    }
}

/// Bilinear resize of a tightly-packed `BGR24` buffer using pixel-center coordinate mapping
/// (`((x + 0.5) * src / dst - 0.5)`), matching OpenCV `INTER_LINEAR`.
///
/// When `src_w == dst_w && src_h == dst_h`, performs a zero-interpolation direct copy.
pub fn resize_bgr(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> Result<BgrImage, VisionError> {
    let expected_src = checked_bgr_len(src_w, src_h)?;
    if src.len() != expected_src {
        return Err(VisionError::InvalidImage(format!(
            "source BGR length {} does not match {}x{}x3 ({expected_src})",
            src.len(),
            src_w,
            src_h
        )));
    }
    let expected_dst = checked_bgr_len(dst_w, dst_h)?;

    if src_w == dst_w && src_h == dst_h {
        return Ok(BgrImage {
            width: dst_w,
            height: dst_h,
            data: src.to_vec(),
        });
    }

    let sw = src_w as usize;
    let sh = src_h as usize;
    let dw = dst_w as usize;
    let dh = dst_h as usize;
    let src_stride = sw * 3;
    let scale_x = (src_w as f64) / (dst_w as f64);
    let scale_y = (src_h as f64) / (dst_h as f64);
    let max_sx = (src_w - 1) as f64;
    let max_sy = (src_h - 1) as f64;

    // Precompute horizontal sample offsets and weights once for all rows.
    let mut x_table: Vec<(usize, usize, f32)> = Vec::with_capacity(dw);
    for dx in 0..dw {
        let sx = ((dx as f64 + 0.5) * scale_x - 0.5).clamp(0.0, max_sx);
        let x0 = sx.floor() as usize;
        let x1 = (x0 + 1).min(sw - 1);
        let fx = (sx - x0 as f64) as f32;
        x_table.push((x0 * 3, x1 * 3, fx));
    }

    let mut dst = vec![0u8; expected_dst];
    for dy in 0..dh {
        let sy = ((dy as f64 + 0.5) * scale_y - 0.5).clamp(0.0, max_sy);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let fy = (sy - y0 as f64) as f32;
        let inv_fy = 1.0 - fy;

        let row0 = &src[y0 * src_stride..(y0 + 1) * src_stride];
        let row1 = &src[y1 * src_stride..(y1 + 1) * src_stride];
        let dst_row = &mut dst[dy * dw * 3..(dy + 1) * dw * 3];

        for (dx, &(ox0, ox1, fx)) in x_table.iter().enumerate() {
            let inv_fx = 1.0 - fx;
            let w00 = inv_fx * inv_fy;
            let w01 = fx * inv_fy;
            let w10 = inv_fx * fy;
            let w11 = fx * fy;
            let out = dx * 3;

            for c in 0..3 {
                let v = w00 * f32::from(row0[ox0 + c])
                    + w01 * f32::from(row0[ox1 + c])
                    + w10 * f32::from(row1[ox0 + c])
                    + w11 * f32::from(row1[ox1 + c]);
                dst_row[out + c] = (v + 0.5).clamp(0.0, 255.0) as u8;
            }
        }
    }

    Ok(BgrImage {
        width: dst_w,
        height: dst_h,
        data: dst,
    })
}

/// Canonical `1280×720` (`REF_WIDTH × REF_HEIGHT`) BGR24 image view.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Frame720(BgrImage);

impl Frame720 {
    /// Normalize a captured `Frame` to `1280×720`.
    /// If the source frame is already `1280×720`, copies directly without interpolation.
    pub fn from_frame(frame: &Frame) -> Result<Self, VisionError> {
        let expected = checked_bgr_len(frame.width, frame.height)?;
        if frame.bgr.len() != expected {
            return Err(VisionError::InvalidImage(format!(
                "frame seq={} BGR length {} does not match {}x{}x3 ({expected})",
                frame.seq,
                frame.bgr.len(),
                frame.width,
                frame.height
            )));
        }
        if frame.width == REF_WIDTH && frame.height == REF_HEIGHT {
            return Ok(Self(BgrImage {
                width: REF_WIDTH,
                height: REF_HEIGHT,
                data: frame.bgr.clone(),
            }));
        }
        resize_bgr(&frame.bgr, frame.width, frame.height, REF_WIDTH, REF_HEIGHT).map(Self)
    }

    /// Convert an existing `BgrImage` to `1280×720` (zero-copy if already `1280×720`).
    pub fn from_bgr(img: BgrImage) -> Result<Self, VisionError> {
        if img.width == REF_WIDTH && img.height == REF_HEIGHT {
            return Ok(Self(img));
        }
        resize_bgr(&img.data, img.width, img.height, REF_WIDTH, REF_HEIGHT).map(Self)
    }

    pub fn as_image(&self) -> &BgrImage {
        &self.0
    }

    pub fn into_image(self) -> BgrImage {
        self.0
    }
}

impl Deref for Frame720 {
    type Target = BgrImage;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl AsRef<BgrImage> for Frame720 {
    fn as_ref(&self) -> &BgrImage {
        &self.0
    }
}

/// Lightweight per-frame lazy cache sharing one `1280×720` normalized view across multiple
/// ROI, HSV, and template matching queries on the same `Frame`.
pub struct FrameView<'a> {
    frame: &'a Frame,
    cached_720: OnceLock<Frame720>,
}

impl<'a> FrameView<'a> {
    /// Validate `frame` dimensions and create a lazy `FrameView`.
    pub fn new(frame: &'a Frame) -> Result<Self, VisionError> {
        let expected = checked_bgr_len(frame.width, frame.height)?;
        if frame.bgr.len() != expected {
            return Err(VisionError::InvalidImage(format!(
                "frame seq={} BGR length {} does not match {}x{}x3 ({expected})",
                frame.seq,
                frame.bgr.len(),
                frame.width,
                frame.height
            )));
        }
        Ok(Self {
            frame,
            cached_720: OnceLock::new(),
        })
    }

    pub fn raw_frame(&self) -> &'a Frame {
        self.frame
    }

    pub fn is_native_720(&self) -> bool {
        self.frame.width == REF_WIDTH && self.frame.height == REF_HEIGHT
    }

    /// Returns `true` if the `Frame720` cache has already been populated.
    pub fn has_cached_720(&self) -> bool {
        self.cached_720.get().is_some()
    }

    /// Return the lazily initialized `1280×720` `Frame720` (computed at most once per `FrameView`).
    pub fn frame_720(&self) -> &Frame720 {
        self.cached_720.get_or_init(|| {
            Frame720::from_frame(self.frame)
                .expect("FrameView validated frame dimensions at construction")
        })
    }

    /// Borrow `1280×720` BGR24 bytes, avoiding allocation entirely when the source frame is already 720p.
    pub fn as_720_bytes(&self) -> &[u8] {
        if self.is_native_720() {
            &self.frame.bgr
        } else {
            self.frame_720().data()
        }
    }
}

fn clamp_roi(img_w: u32, img_h: u32, rect: RefRect) -> Option<(u32, u32, u32, u32)> {
    if rect.w == 0 || rect.h == 0 || rect.x >= img_w || rect.y >= img_h {
        return None;
    }
    let x0 = rect.x;
    let y0 = rect.y;
    let x1 = rect.x.saturating_add(rect.w).min(img_w);
    let y1 = rect.y.saturating_add(rect.h).min(img_h);
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    Some((x0, y0, x1 - x0, y1 - y0))
}

/// Crop a rectangular ROI (in `img`'s pixel coordinates, canonically `1280×720` for `Frame720`)
/// with safe bounds clamping. Returns `VisionError::InvalidRoi` if the clamped ROI is empty.
pub fn crop_roi(img: &BgrImage, rect: RefRect) -> Result<BgrImage, VisionError> {
    let Some((x0, y0, rw, rh)) = clamp_roi(img.width, img.height, rect) else {
        return Err(VisionError::InvalidRoi(format!(
            "rect ({}, {}, {}x{}) yields empty ROI inside {}x{}",
            rect.x, rect.y, rect.w, rect.h, img.width, img.height
        )));
    };
    let src_stride = (img.width as usize) * 3;
    let row_bytes = (rw as usize) * 3;
    let mut out = Vec::with_capacity((rh as usize) * row_bytes);
    for y in y0..(y0 + rh) {
        let start = (y as usize) * src_stride + (x0 as usize) * 3;
        out.extend_from_slice(&img.data[start..start + row_bytes]);
    }
    Ok(BgrImage {
        width: rw,
        height: rh,
        data: out,
    })
}

/// Convert a single 8-bit `BGR` pixel to OpenCV 8-bit `HSV`:
/// - `H` in `0..=179` (hue angle in degrees divided by 2)
/// - `S` in `0..=255`
/// - `V` in `0..=255`
///
/// Matches OpenCV `cv::cvtColor(..., COLOR_BGR2HSV)` range conventions so MaaPetit HSV
/// thresholds can be reused directly.
#[inline]
pub fn bgr_to_hsv(b: u8, g: u8, r: u8) -> (u8, u8, u8) {
    let max_c = r.max(g).max(b);
    let min_c = r.min(g).min(b);
    let delta = max_c - min_c;
    let v = max_c;

    if delta == 0 {
        return (0, 0, v);
    }

    let s = ((u32::from(delta) * 255 + u32::from(max_c) / 2) / u32::from(max_c)).min(255) as u8;

    let d = f64::from(delta);
    let mut h_deg = if max_c == r {
        60.0 * (f64::from(g) - f64::from(b)) / d
    } else if max_c == g {
        120.0 + 60.0 * (f64::from(b) - f64::from(r)) / d
    } else {
        240.0 + 60.0 * (f64::from(r) - f64::from(g)) / d
    };
    if h_deg < 0.0 {
        h_deg += 360.0;
    }

    let h = ((h_deg * 0.5).round() as i32).rem_euclid(180) as u8;
    (h, s, v)
}

/// Inclusive HSV threshold box using OpenCV 8-bit ranges (`H in 0..=179`, `S/V in 0..=255`).
///
/// Supports hue wrap-around across `0 / 179`: when `h_min > h_max` (for example `h_min = 170, h_max = 10`
/// for red), a pixel matches if `h >= h_min || h <= h_max`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct HsvRange {
    pub h_min: u8,
    pub h_max: u8,
    pub s_min: u8,
    pub s_max: u8,
    pub v_min: u8,
    pub v_max: u8,
}

impl HsvRange {
    pub const fn new(
        h_min: u8,
        h_max: u8,
        s_min: u8,
        s_max: u8,
        v_min: u8,
        v_max: u8,
    ) -> Self {
        Self {
            h_min,
            h_max,
            s_min,
            s_max,
            v_min,
            v_max,
        }
    }

    #[inline]
    pub fn contains(&self, h: u8, s: u8, v: u8) -> bool {
        if s < self.s_min || s > self.s_max || v < self.v_min || v > self.v_max {
            return false;
        }
        if self.h_min <= self.h_max {
            h >= self.h_min && h <= self.h_max
        } else {
            // Wrap-around across the OpenCV 0/179 red seam (e.g., [170..=179] U [0..=10]).
            h >= self.h_min || h <= self.h_max
        }
    }
}

/// Compute the fraction (`0.0..=1.0`) of pixels inside `roi` matching `range`.
/// Returns `0.0` if `roi` is empty after clamping to `img` bounds.
pub fn hsv_mask_ratio(img: &BgrImage, roi: RefRect, range: HsvRange) -> f64 {
    let Some((x0, y0, rw, rh)) = clamp_roi(img.width, img.height, roi) else {
        return 0.0;
    };
    let stride = (img.width as usize) * 3;
    let mut matched = 0u64;
    let total = u64::from(rw) * u64::from(rh);

    for y in y0..(y0 + rh) {
        let row_start = (y as usize) * stride;
        for x in x0..(x0 + rw) {
            let i = row_start + (x as usize) * 3;
            let (h, s, v) = bgr_to_hsv(img.data[i], img.data[i + 1], img.data[i + 2]);
            if range.contains(h, s, v) {
                matched += 1;
            }
        }
    }
    matched as f64 / total as f64
}

/// Decode a PNG template file (RGB, RGBA, Grayscale, or GrayscaleAlpha) into a compact `BgrImage`.
pub fn load_template_bgr(path: &Path) -> Result<BgrImage, VisionError> {
    let (width, height, bgr) = decode_png_to_bgr24(path).map_err(|e| VisionError::ImageDecode {
        path: path.to_path_buf(),
        message: e.to_string(),
    })?;
    BgrImage::new(width, height, bgr)
}

/// Best template match location in original haystack image coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TemplateMatch {
    /// Top-left X coordinate in the original haystack image.
    pub x: u32,
    /// Top-left Y coordinate in the original haystack image.
    pub y: u32,
    /// Template width in pixels.
    pub width: u32,
    /// Template height in pixels.
    pub height: u32,
    /// Zero-mean Normalized Cross-Correlation (ZNCC) score in `[-1.0, 1.0]`.
    pub score: f64,
}

impl TemplateMatch {
    /// Center point of the matched template rectangle in haystack image coordinates.
    pub fn center(&self) -> RefPoint {
        RefPoint::new(self.x + self.width / 2, self.y + self.height / 2)
    }
}

/// Compute multi-channel Zero-mean Normalized Cross-Correlation (ZNCC, matching OpenCV
/// `TM_CCOEFF_NORMED`) of `template` inside `roi` of `haystack`.
///
/// - Returned `(x, y)` is the top-left corner in `haystack`'s original coordinate system.
/// - Constant templates or constant haystack patches evaluate to `0.0` (never `NaN`).
/// - Returns `VisionError::InvalidRoi` if `roi` is empty after clamping, and
///   `VisionError::TemplateTooLarge` if `template` does not fit inside the clamped `roi`.
pub fn match_template_ncc(
    haystack: &BgrImage,
    roi: RefRect,
    template: &BgrImage,
) -> Result<TemplateMatch, VisionError> {
    let Some((rx, ry, rw, rh)) = clamp_roi(haystack.width, haystack.height, roi) else {
        return Err(VisionError::InvalidRoi(format!(
            "rect ({}, {}, {}x{}) yields empty ROI inside {}x{}",
            roi.x, roi.y, roi.w, roi.h, haystack.width, haystack.height
        )));
    };

    let tw = template.width;
    let th = template.height;
    if tw > rw || th > rh {
        return Err(VisionError::TemplateTooLarge {
            template_w: tw,
            template_h: th,
            roi_w: rw,
            roi_h: rh,
        });
    }

    let tw_u = tw as usize;
    let th_u = th as usize;
    let rw_u = rw as usize;
    let rh_u = rh as usize;
    let n_px = (tw_u * th_u) as f64;

    // 1. Precompute per-channel zero-mean template and total template variance.
    let mut t_sum = [0u64; 3];
    for px in template.data.chunks_exact(3) {
        t_sum[0] += u64::from(px[0]);
        t_sum[1] += u64::from(px[1]);
        t_sum[2] += u64::from(px[2]);
    }
    let t_mean = [
        t_sum[0] as f64 / n_px,
        t_sum[1] as f64 / n_px,
        t_sum[2] as f64 / n_px,
    ];

    let mut t_zero = Vec::with_capacity(template.data.len());
    let mut t_var_sum = 0.0f64;
    for px in template.data.chunks_exact(3) {
        for c in 0..3 {
            let d = f64::from(px[c]) - t_mean[c];
            t_zero.push(d);
            t_var_sum += d * d;
        }
    }

    if t_var_sum <= 1e-9 {
        return Ok(TemplateMatch {
            x: rx,
            y: ry,
            width: tw,
            height: th,
            score: 0.0,
        });
    }

    // 2. Build exact integer summed-area tables over the clamped ROI for O(1) patch variance.
    let sat_w = rw_u + 1;
    let sat_len = sat_w * (rh_u + 1);
    let mut sat_sum = [vec![0u64; sat_len], vec![0u64; sat_len], vec![0u64; sat_len]];
    let mut sat_sq = [vec![0u64; sat_len], vec![0u64; sat_len], vec![0u64; sat_len]];
    let h_stride = (haystack.width as usize) * 3;

    for y in 0..rh_u {
        let h_row = ((ry as usize) + y) * h_stride + (rx as usize) * 3;
        let prev_row = y * sat_w;
        let cur_row = (y + 1) * sat_w;
        let mut row_s = [0u64; 3];
        let mut row_sq = [0u64; 3];
        for x in 0..rw_u {
            let base = h_row + x * 3;
            for c in 0..3 {
                let v = u64::from(haystack.data[base + c]);
                row_s[c] += v;
                row_sq[c] += v * v;
                sat_sum[c][cur_row + x + 1] = sat_sum[c][prev_row + x + 1] + row_s[c];
                sat_sq[c][cur_row + x + 1] = sat_sq[c][prev_row + x + 1] + row_sq[c];
            }
        }
    }

    let rect_sum = |table: &[u64], x0: usize, y0: usize, w: usize, h: usize| -> u64 {
        let x1 = x0 + w;
        let y1 = y0 + h;
        table[y1 * sat_w + x1] + table[y0 * sat_w + x0]
            - table[y0 * sat_w + x1]
            - table[y1 * sat_w + x0]
    };

    // 3. Evaluate ZNCC across all valid offsets inside the ROI.
    // Because `t_zero` has zero mean per channel, `sum(t_zero * (I - mu_I)) == sum(t_zero * I)`.
    let max_ox = rw_u - tw_u;
    let max_oy = rh_u - th_u;
    let mut best_ox = 0usize;
    let mut best_oy = 0usize;
    let mut best_score = f64::NEG_INFINITY;

    for oy in 0..=max_oy {
        for ox in 0..=max_ox {
            let mut p_var_sum = 0.0f64;
            for c in 0..3 {
                let s = rect_sum(&sat_sum[c], ox, oy, tw_u, th_u) as f64;
                let s2 = rect_sum(&sat_sq[c], ox, oy, tw_u, th_u) as f64;
                let var = (s2 - (s * s) / n_px).max(0.0);
                p_var_sum += var;
            }

            let score = if p_var_sum <= 1e-9 {
                0.0
            } else {
                let mut num = 0.0f64;
                for ty in 0..th_u {
                    let h_off = ((ry as usize) + oy + ty) * h_stride
                        + ((rx as usize) + ox) * 3;
                    let t_off = ty * tw_u * 3;
                    let h_slice = &haystack.data[h_off..h_off + tw_u * 3];
                    let t_slice = &t_zero[t_off..t_off + tw_u * 3];
                    for k in 0..(tw_u * 3) {
                        num += t_slice[k] * f64::from(h_slice[k]);
                    }
                }
                let denom = (t_var_sum * p_var_sum).sqrt();
                if denom <= 1e-12 {
                    0.0
                } else {
                    (num / denom).clamp(-1.0, 1.0)
                }
            };

            if score > best_score {
                best_score = score;
                best_ox = ox;
                best_oy = oy;
            }
        }
    }

    Ok(TemplateMatch {
        x: rx + best_ox as u32,
        y: ry + best_oy as u32,
        width: tw,
        height: th,
        score: if best_score.is_finite() {
            best_score
        } else {
            0.0
        },
    })
}

/// Draw a hollow rectangle onto a tightly-packed `BGR24` buffer, safely clipping to frame bounds.
///
/// Never panics on out-of-bounds rectangles, zero dimensions, or short buffers.
/// When saving diagnostic PNGs, always draw overlays BEFORE masking the bottom-right UID
/// (`mask_uid_bgr24` / `save_uid_masked_png`).
pub fn draw_rect_bgr(
    bgr: &mut [u8],
    width: u32,
    height: u32,
    rect: ClientRect,
    color_bgr: [u8; 3],
    thickness: u32,
) {
    let Some(expected) = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(3))
    else {
        return;
    };
    if width == 0
        || height == 0
        || rect.w == 0
        || rect.h == 0
        || rect.x >= width
        || rect.y >= height
        || bgr.len() < expected
    {
        return;
    }

    let w = width as usize;
    let h = height as usize;
    let stride = w * 3;
    let x0 = rect.x as usize;
    let y0 = rect.y as usize;
    let x1 = (rect.x.saturating_add(rect.w) as usize).min(w);
    let y1 = (rect.y.saturating_add(rect.h) as usize).min(h);
    if x1 <= x0 || y1 <= y0 {
        return;
    }

    let t = (thickness.max(1) as usize).min((x1 - x0).min(y1 - y0));

    let mut set_px = |x: usize, y: usize| {
        let idx = y * stride + x * 3;
        bgr[idx] = color_bgr[0];
        bgr[idx + 1] = color_bgr[1];
        bgr[idx + 2] = color_bgr[2];
    };

    for dy in 0..t {
        for x in x0..x1 {
            set_px(x, y0 + dy);
            set_px(x, y1 - 1 - dy);
        }
    }
    for dx in 0..t {
        for y in y0..y1 {
            set_px(x0 + dx, y);
            set_px(x1 - 1 - dx, y);
        }
    }
}

/// Bilinear-resize a `BGR24` image to `(dst_w, dst_h)` and convert it into an ONNX-ready
/// `[1, 3, dst_h, dst_w]` NCHW `RGB` `f32` tensor normalized to `[0.0, 1.0]`.
///
/// Directly feeds `crate::vision::onnx_pool::LoadedModel::run_nchw_f32`
/// (`480×288` for `inland_seg`, `640×384` for `fish_det`, `96×96` for `reticle_cls`).
pub fn bgr_to_nchw_rgb_f32(
    bgr: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> Result<Vec<f32>, VisionError> {
    let resized = resize_bgr(bgr, src_w, src_h, dst_w, dst_h)?;
    let plane_len = (dst_w as usize) * (dst_h as usize);
    let mut tensor = vec![0.0f32; plane_len * 3];
    let inv_255 = 1.0f32 / 255.0f32;

    let (r_plane, rest) = tensor.split_at_mut(plane_len);
    let (g_plane, b_plane) = rest.split_at_mut(plane_len);

    for (idx, px) in resized.data.chunks_exact(3).enumerate() {
        b_plane[idx] = f32::from(px[0]) * inv_255;
        g_plane[idx] = f32::from(px[1]) * inv_255;
        r_plane[idx] = f32::from(px[2]) * inv_255;
    }

    Ok(tensor)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::UID_MASK_REF_RECT;
    use crate::runtime::save_uid_masked_png;
    use crate::vision::probe_metrics::verify_uid_mask_zeroed;
    use std::time::{Instant, SystemTime, UNIX_EPOCH};

    fn make_test_frame(w: u32, h: u32, bgr: Vec<u8>) -> Frame {
        Frame {
            seq: 1,
            captured_at: Instant::now(),
            captured_at_reliable: true,
            system_relative_time_100ns: None,
            geometry_epoch: 1,
            width: w,
            height: h,
            bgr,
        }
    }

    fn temp_png_path(tag: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        std::env::temp_dir().join(format!(
            "petit_cv_test_{tag}_{}_{nanos}.png",
            std::process::id()
        ))
    }

    #[test]
    fn resize_1080p_to_720p_preserves_dimensions_color_and_720p_passthrough() {
        // 1920x1080 two-quadrant image: left half [10, 80, 220], right half [210, 140, 30]
        let (sw, sh) = (1920u32, 1080u32);
        let mut src = vec![0u8; (sw * sh * 3) as usize];
        for y in 0..sh {
            for x in 0..sw {
                let i = ((y * sw + x) * 3) as usize;
                if x < sw / 2 {
                    src[i] = 10;
                    src[i + 1] = 80;
                    src[i + 2] = 220;
                } else {
                    src[i] = 210;
                    src[i + 1] = 140;
                    src[i + 2] = 30;
                }
            }
        }
        let frame_1080 = make_test_frame(sw, sh, src);
        let view = FrameView::new(&frame_1080).expect("valid 1080p frame");
        assert!(!view.is_native_720());
        assert!(!view.has_cached_720());

        let f720 = view.frame_720();
        assert!(view.has_cached_720());
        assert_eq!(f720.width(), REF_WIDTH);
        assert_eq!(f720.height(), REF_HEIGHT);
        assert_eq!(f720.data().len(), (REF_WIDTH * REF_HEIGHT * 3) as usize);
        // Interior pixels on each half preserve exact color.
        assert_eq!(f720.pixel(100, 360), Some([10, 80, 220]));
        assert_eq!(f720.pixel(1100, 360), Some([210, 140, 30]));
        // Subsequent call reuses the exact cached allocation.
        assert!(std::ptr::eq(
            f720.data().as_ptr(),
            view.frame_720().data().as_ptr()
        ));

        // Native 720p passthrough: exact byte-for-byte preservation and zero-copy byte borrow.
        let mut raw_720 = vec![0u8; (REF_WIDTH * REF_HEIGHT * 3) as usize];
        for (i, byte) in raw_720.iter_mut().enumerate() {
            *byte = (i % 251) as u8;
        }
        let frame_720 = make_test_frame(REF_WIDTH, REF_HEIGHT, raw_720.clone());
        let view_720 = FrameView::new(&frame_720).expect("valid 720p frame");
        assert!(view_720.is_native_720());
        assert!(std::ptr::eq(
            view_720.as_720_bytes().as_ptr(),
            frame_720.bgr.as_ptr()
        ));
        assert!(!view_720.has_cached_720());
        let passthrough = Frame720::from_frame(&frame_720).expect("720p passthrough");
        assert_eq!(passthrough.data(), raw_720.as_slice());
    }

    #[test]
    fn bgr_to_hsv_matches_opencv_ranges_and_hue_wraparound_mask() {
        // Pure primary and achromatic colors in OpenCV H: 0..=179, S/V: 0..=255
        assert_eq!(bgr_to_hsv(0, 0, 255), (0, 255, 255)); // pure red
        assert_eq!(bgr_to_hsv(0, 255, 0), (60, 255, 255)); // pure green
        assert_eq!(bgr_to_hsv(255, 0, 0), (120, 255, 255)); // pure blue
        assert_eq!(bgr_to_hsv(255, 255, 255), (0, 0, 255)); // white
        assert_eq!(bgr_to_hsv(0, 0, 0), (0, 0, 0)); // black
        assert_eq!(bgr_to_hsv(128, 128, 128), (0, 0, 128)); // neutral gray

        // Verify hue always stays within OpenCV 0..=179 across the perimeter.
        for step in (0..=255u8).step_by(17) {
            for &(b, g, r) in &[
                (0, step, 255),
                (step, 0, 255),
                (0, 255, step),
                (255, step, 0),
            ] {
                let (h, _, _) = bgr_to_hsv(b, g, r);
                assert!(h <= 179, "OpenCV hue {h} exceeded 179 for BGR({b},{g},{r})");
            }
        }

        // Red wrap-around: mix H near 0 (orange-red: BGR 0,25,255 -> H≈3),
        // H near 179 (magenta-red: BGR 25,0,255 -> H≈177), and pure green (H=60).
        let mut img = BgrImage::filled(10, 10, [0, 255, 0]).unwrap();
        // Top 3 rows = 30 pixels of H≈3; next 2 rows = 20 pixels of H≈177 -> 50% red total.
        for y in 0..3 {
            for x in 0..10 {
                img.set_pixel(x, y, [0, 25, 255]);
            }
        }
        for y in 3..5 {
            for x in 0..10 {
                img.set_pixel(x, y, [25, 0, 255]);
            }
        }
        let red_wrap = HsvRange::new(170, 10, 150, 255, 150, 255);
        let ratio = hsv_mask_ratio(&img, RefRect::new(0, 0, 10, 10), red_wrap);
        assert!(
            (ratio - 0.5).abs() < 1e-6,
            "expected 0.5 wrap-around red ratio, got {ratio}"
        );

        let crop = crop_roi(&img, RefRect::new(0, 0, 5, 5)).expect("valid ROI crop");
        assert_eq!((crop.width(), crop.height()), (5, 5));
        assert!(matches!(
            crop_roi(&img, RefRect::new(20, 0, 5, 5)),
            Err(VisionError::InvalidRoi(_))
        ));
    }

    #[test]
    fn match_template_ncc_finds_embedded_template_handles_constants_and_oversized_error() {
        // Textured synthetic 96x64 haystack with an embedded distinctive 16x12 template at (41, 27).
        let (hw, hh) = (96u32, 64u32);
        let mut hay_data = vec![0u8; (hw * hh * 3) as usize];
        for y in 0..hh {
            for x in 0..hw {
                let i = ((y * hw + x) * 3) as usize;
                hay_data[i] = ((x * 7 + y * 3) % 180) as u8;
                hay_data[i + 1] = ((x * 5 + y * 11) % 180) as u8;
                hay_data[i + 2] = ((x * 13 + y * 2) % 180) as u8;
            }
        }
        let mut haystack = BgrImage::new(hw, hh, hay_data).unwrap();

        let (tw, th) = (16u32, 12u32);
        let mut tmpl = BgrImage::filled(tw, th, [0, 0, 0]).unwrap();
        for y in 0..th {
            for x in 0..tw {
                let b = if (x + y) % 3 == 0 { 240 } else { 20 };
                let g = ((x * 16) % 256) as u8;
                let r = ((y * 21) % 256) as u8;
                tmpl.set_pixel(x, y, [b, g, r]);
                haystack.set_pixel(41 + x, 27 + y, [b, g, r]);
            }
        }

        let roi = RefRect::new(20, 15, 60, 40);
        let m = match_template_ncc(&haystack, roi, &tmpl).expect("match should succeed");
        assert_eq!((m.x, m.y), (41, 27));
        assert_eq!(m.center(), RefPoint::new(41 + tw / 2, 27 + th / 2));
        assert!(
            m.score > 0.99,
            "expected ZNCC score > 0.99 for exact embedded template, got {}",
            m.score
        );

        // Constant template and constant haystack must never produce NaN.
        let flat_tmpl = BgrImage::filled(8, 8, [120, 120, 120]).unwrap();
        let flat_match = match_template_ncc(&haystack, roi, &flat_tmpl).unwrap();
        assert!(flat_match.score.is_finite());
        assert_eq!(flat_match.score, 0.0);

        let flat_hay = BgrImage::filled(64, 64, [55, 55, 55]).unwrap();
        let flat_hay_match = match_template_ncc(&flat_hay, RefRect::new(0, 0, 64, 64), &tmpl).unwrap();
        assert!(flat_hay_match.score.is_finite());
        assert_eq!(flat_hay_match.score, 0.0);

        // Template larger than ROI must fail with TemplateTooLarge.
        let err = match_template_ncc(&haystack, RefRect::new(0, 0, 10, 10), &tmpl).unwrap_err();
        assert!(matches!(
            err,
            VisionError::TemplateTooLarge {
                template_w: 16,
                template_h: 12,
                roi_w: 10,
                roi_h: 10
            }
        ));
    }

    #[test]
    fn draw_rect_clips_safely_and_uid_mask_stays_zeroed_when_drawn_before_save() {
        let (w, h) = (1280u32, 720u32);
        let mut frame = make_test_frame(w, h, vec![100u8; (w * h * 3) as usize]);

        // Draw an out-of-bounds-extending box that overlaps the bottom-right UID corner.
        draw_rect_bgr(
            &mut frame.bgr,
            w,
            h,
            ClientRect {
                x: UID_MASK_REF_RECT.x.saturating_sub(10),
                y: UID_MASK_REF_RECT.y.saturating_sub(10),
                w: 500,
                h: 500,
            },
            [0, 255, 0],
            3,
        );
        // Completely off-screen rect must be a safe no-op without panic.
        draw_rect_bgr(
            &mut frame.bgr,
            w,
            h,
            ClientRect {
                x: w + 10,
                y: h + 10,
                w: 50,
                h: 50,
            },
            [255, 0, 0],
            2,
        );

        let path = temp_png_path("draw_uid_mask");
        let save_res = save_uid_masked_png(&path, &frame);
        assert!(save_res.is_ok(), "save_uid_masked_png failed: {save_res:?}");

        let reloaded = load_template_bgr(&path).expect("reload saved PNG via load_template_bgr");
        let _ = std::fs::remove_file(&path);

        assert_eq!((reloaded.width(), reloaded.height()), (w, h));
        // Overlay pixel strictly outside UID mask remains bright green [0, 255, 0].
        assert_eq!(
            reloaded.pixel(UID_MASK_REF_RECT.x - 10, UID_MASK_REF_RECT.y - 10),
            Some([0, 255, 0])
        );
        // Every single byte inside the UID mask region MUST be 0.
        let (_, non_zero) = verify_uid_mask_zeroed(reloaded.data(), w, h);
        assert_eq!(non_zero, 0, "UID mask must be 100% zeroed after save");

        // Also verify RGBA PNG decoding via `load_template_bgr` drops alpha and swaps RGB -> BGR.
        let rgba_path = temp_png_path("rgba_template");
        {
            let file = std::fs::File::create(&rgba_path).unwrap();
            let mut enc = png::Encoder::new(std::io::BufWriter::new(file), 2, 1);
            enc.set_color(png::ColorType::Rgba);
            enc.set_depth(png::BitDepth::Eight);
            let mut writer = enc.write_header().unwrap();
            // Pixel 0: R=10, G=20, B=30, A=255; Pixel 1: R=200, G=150, B=100, A=128
            writer.write_image_data(&[10, 20, 30, 255, 200, 150, 100, 128]).unwrap();
        }
        let rgba_tmpl = load_template_bgr(&rgba_path).expect("decode RGBA PNG template");
        let _ = std::fs::remove_file(&rgba_path);
        assert_eq!((rgba_tmpl.width(), rgba_tmpl.height()), (2, 1));
        assert_eq!(rgba_tmpl.pixel(0, 0), Some([30, 20, 10]));
        assert_eq!(rgba_tmpl.pixel(1, 0), Some([100, 150, 200]));
    }

    #[test]
    fn bgr_to_nchw_rgb_f32_outputs_expected_shapes_channel_order_and_range() {
        // Source 4x4 BGR image with constant B=51 (0.2), G=102 (0.4), R=255 (1.0).
        let src = BgrImage::filled(4, 4, [51, 102, 255]).unwrap();

        for &(dw, dh) in &[(480u32, 288u32), (640, 384), (96, 96)] {
            let tensor = bgr_to_nchw_rgb_f32(src.data(), 4, 4, dw, dh).unwrap();
            let plane = (dw * dh) as usize;
            assert_eq!(tensor.len(), 3 * plane);
            // Plane 0 = R (1.0), Plane 1 = G (0.4), Plane 2 = B (0.2)
            assert!((tensor[0] - 1.0).abs() < 1e-5);
            assert!((tensor[plane - 1] - 1.0).abs() < 1e-5);
            assert!((tensor[plane] - 0.4).abs() < 1e-5);
            assert!((tensor[2 * plane - 1] - 0.4).abs() < 1e-5);
            assert!((tensor[2 * plane] - 0.2).abs() < 1e-5);
            assert!((tensor[3 * plane - 1] - 0.2).abs() < 1e-5);
            assert!(tensor.iter().all(|&v| (0.0..=1.0).contains(&v)));
        }
    }
}

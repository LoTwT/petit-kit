//! Pure Rust stateless computer-vision primitives (zero OpenCV dependency).
//!
//! Provides:
//! - `BgrImage` (`BGR24`) and `GrayImage` (single-channel `u8` using OpenCV-aligned BT.601 fixed-point)
//! - Bilinear `resize_bgr`, OpenCV `INTER_AREA`-aligned box-area downsampling `resize_bgr_area`,
//!   canonical `1280×720` `Frame720`, and per-frame lazy `FrameView<'a>` cache (shared 720p BGR & Gray)
//! - Safe ROI cropping (`crop_roi`, `GrayImage::crop_roi`), OpenCV-compatible 8-bit HSV conversion
//!   (`bgr_to_hsv`: `H in 0..=179`, `S in 0..=255`, `V in 0..=255`), and hue wrap-around masking (`hsv_mask_ratio`)
//! - PNG template decoding from bytes or path (`load_template_{bgr,gray,rgba}[_bytes]`)
//! - High-performance integer-accelerated ZNCC & masked template matching
//!   (`match_template_ncc`, `match_template_gray_ncc`, `match_template_bgr_masked_ncc`,
//!   `match_template_gray_masked_ncc`, `eval_bgr_masked_sqdiff_normed_at`, `eval_gray_sqdiff_normed_at`)
//! - Bounds-clipped BGR24 rectangle drawing (`draw_rect_bgr`) and ONNX NCHW RGB `f32`
//!   preprocessing (`bgr_to_nchw_rgb_f32`)

use crate::game::{ClientRect, RefPoint, RefRect, REF_HEIGHT, REF_WIDTH, UID_MASK_REF_RECT};
use crate::platform::{decode_png_to_bgr24, Frame};
pub use crate::vision::VisionError;
use serde::{Deserialize, Serialize};
use std::io::Cursor;
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

fn checked_gray_len(width: u32, height: u32) -> Result<usize, VisionError> {
    if width == 0 || height == 0 {
        return Err(VisionError::InvalidImage(format!(
            "image dimensions must be non-zero (got {width}x{height})"
        )));
    }
    (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| {
            VisionError::InvalidImage(format!("image dimensions {width}x{height} overflow usize"))
        })
}

/// Convert a single 8-bit `BGR` pixel to 8-bit grayscale using OpenCV 4.10's exact 15-bit
/// BT.601 fixed-point integer formula (`(B*3735 + G*19235 + R*9798 + 16384) >> 15`).
///
/// Both live/replayed frames and decoded templates pass through this exact function so
/// grayscale intensity distributions stay bit-for-bit aligned with `cv::cvtColor(BGR2GRAY)`.
#[inline]
pub fn bgr_pixel_to_gray(b: u8, g: u8, r: u8) -> u8 {
    ((u32::from(b) * 3735 + u32::from(g) * 19235 + u32::from(r) * 9798 + 16384) >> 15) as u8
}

/// Tightly-packed 8-bit single-channel grayscale image guaranteeing `data.len() == width * height`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GrayImage {
    width: u32,
    height: u32,
    data: Vec<u8>,
}

impl GrayImage {
    /// Construct a `GrayImage` after validating `width > 0`, `height > 0`, and `data.len() == width * height`.
    pub fn new(width: u32, height: u32, data: Vec<u8>) -> Result<Self, VisionError> {
        let expected = checked_gray_len(width, height)?;
        if data.len() != expected {
            return Err(VisionError::InvalidImage(format!(
                "gray buffer length {} does not match {}x{} ({expected})",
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

    /// Construct a solid-intensity `GrayImage`.
    pub fn filled(width: u32, height: u32, value: u8) -> Result<Self, VisionError> {
        let expected = checked_gray_len(width, height)?;
        Ok(Self {
            width,
            height,
            data: vec![value; expected],
        })
    }

    /// Convert a tightly-packed `BGR24` buffer into a `GrayImage` using `bgr_pixel_to_gray`.
    pub fn from_bgr_bytes(width: u32, height: u32, bgr: &[u8]) -> Result<Self, VisionError> {
        let expected_bgr = checked_bgr_len(width, height)?;
        if bgr.len() != expected_bgr {
            return Err(VisionError::InvalidImage(format!(
                "BGR buffer length {} does not match {}x{}x3 ({expected_bgr})",
                bgr.len(),
                width,
                height
            )));
        }
        let pixels = (width as usize) * (height as usize);
        let mut data = vec![0u8; pixels];
        for (dst, px) in data.iter_mut().zip(bgr.chunks_exact(3)) {
            *dst = bgr_pixel_to_gray(px[0], px[1], px[2]);
        }
        Ok(Self {
            width,
            height,
            data,
        })
    }

    /// Convert a `BgrImage` into a `GrayImage` using `bgr_pixel_to_gray`.
    pub fn from_bgr(img: &BgrImage) -> Self {
        Self::from_bgr_bytes(img.width, img.height, &img.data)
            .expect("BgrImage guarantees valid width*height*3 dimensions")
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

    /// Read grayscale value at `(x, y)`, or `None` if out of bounds.
    #[inline]
    pub fn pixel(&self, x: u32, y: u32) -> Option<u8> {
        if x >= self.width || y >= self.height {
            return None;
        }
        Some(self.data[(y as usize) * (self.width as usize) + (x as usize)])
    }

    /// Write grayscale value at `(x, y)` if in bounds.
    #[inline]
    pub fn set_pixel(&mut self, x: u32, y: u32, value: u8) -> bool {
        if x >= self.width || y >= self.height {
            return false;
        }
        let idx = (y as usize) * (self.width as usize) + (x as usize);
        self.data[idx] = value;
        true
    }

    /// Crop a rectangular ROI with safe bounds clamping.
    pub fn crop_roi(&self, rect: RefRect) -> Result<GrayImage, VisionError> {
        let Some((x0, y0, rw, rh)) = clamp_roi(self.width, self.height, rect) else {
            return Err(VisionError::InvalidRoi(format!(
                "rect ({}, {}, {}x{}) yields empty ROI inside {}x{}",
                rect.x, rect.y, rect.w, rect.h, self.width, self.height
            )));
        };
        let src_stride = self.width as usize;
        let rw_u = rw as usize;
        let mut out = Vec::with_capacity((rh as usize) * rw_u);
        for y in y0..(y0 + rh) {
            let start = (y as usize) * src_stride + (x0 as usize);
            out.extend_from_slice(&self.data[start..start + rw_u]);
        }
        Ok(GrayImage {
            width: rw,
            height: rh,
            data: out,
        })
    }
}

/// Decoded RGBA template bundle carrying BGR24 pixels, OpenCV-aligned grayscale pixels,
/// and a binary opacity mask (`1` where `alpha > 0`, `0` where `alpha == 0`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbaTemplate {
    pub bgr: BgrImage,
    pub gray: GrayImage,
    pub mask: Vec<u8>,
}

impl RgbaTemplate {
    pub fn width(&self) -> u32 {
        self.bgr.width()
    }

    pub fn height(&self) -> u32 {
        self.bgr.height()
    }
}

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

/// Exact box-area downsampling of a tightly-packed `BGR24` buffer matching OpenCV `INTER_AREA`.
///
/// - When `src_w == dst_w && src_h == dst_h`, performs a zero-interpolation direct copy.
/// - When `dst_w < src_w && dst_h < src_h`, performs exact area averaging (with a zero-float
///   bit-exact 3:2 integer kernel for `1920×1080 -> 1280×720` and general separable box-area
///   averaging for all other downsampling ratios).
/// - When either axis upscales (`dst_w > src_w || dst_h > src_h`), falls back to bilinear `resize_bgr`.
pub fn resize_bgr_area(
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

    if dst_w >= src_w || dst_h >= src_h {
        return resize_bgr(src, src_w, src_h, dst_w, dst_h);
    }

    let sw = src_w as usize;
    let sh = src_h as usize;
    let dw = dst_w as usize;
    let dh = dst_h as usize;

    // Exact 3:2 integer box-area fast path (e.g. 1920x1080 -> 1280x720):
    // Each 3x3 source block maps to a 2x2 destination block with rational weights over 9:
    //   (0,0): (4, 2, 2, 1) / 9,  (1,0): (2, 4, 1, 2) / 9
    //   (0,1): (2, 1, 4, 2) / 9,  (1,1): (1, 2, 2, 4) / 9
    // Adding 4 before integer division by 9 performs exact nearest-integer rounding.
    if sw * 2 == dw * 3 && sh * 2 == dh * 3 && sw % 3 == 0 && sh % 3 == 0 {
        let mut dst = vec![0u8; expected_dst];
        let src_stride = sw * 3;
        let dst_stride = dw * 3;
        let bx_count = sw / 3;
        let by_count = sh / 3;

        for by in 0..by_count {
            let sy = by * 3;
            let dy = by * 2;
            let srow0 = &src[sy * src_stride..(sy + 1) * src_stride];
            let srow1 = &src[(sy + 1) * src_stride..(sy + 2) * src_stride];
            let srow2 = &src[(sy + 2) * src_stride..(sy + 3) * src_stride];
            let (dst_before, dst_rest) = dst.split_at_mut((dy + 1) * dst_stride);
            let drow0 = &mut dst_before[dy * dst_stride..];
            let drow1 = &mut dst_rest[..dst_stride];

            for bx in 0..bx_count {
                let sx0 = bx * 9;
                let sx1 = sx0 + 3;
                let sx2 = sx0 + 6;
                let dx0 = bx * 6;
                let dx1 = dx0 + 3;

                for c in 0..3 {
                    let p00 = u32::from(srow0[sx0 + c]);
                    let p01 = u32::from(srow0[sx1 + c]);
                    let p02 = u32::from(srow0[sx2 + c]);
                    let p10 = u32::from(srow1[sx0 + c]);
                    let p11 = u32::from(srow1[sx1 + c]);
                    let p12 = u32::from(srow1[sx2 + c]);
                    let p20 = u32::from(srow2[sx0 + c]);
                    let p21 = u32::from(srow2[sx1 + c]);
                    let p22 = u32::from(srow2[sx2 + c]);

                    drow0[dx0 + c] = ((4 * p00 + 2 * p01 + 2 * p10 + p11 + 4) / 9) as u8;
                    drow0[dx1 + c] = ((2 * p01 + 4 * p02 + p11 + 2 * p12 + 4) / 9) as u8;
                    drow1[dx0 + c] = ((2 * p10 + p11 + 4 * p20 + 2 * p21 + 4) / 9) as u8;
                    drow1[dx1 + c] = ((p11 + 2 * p12 + 2 * p21 + 4 * p22 + 4) / 9) as u8;
                }
            }
        }

        return Ok(BgrImage {
            width: dst_w,
            height: dst_h,
            data: dst,
        });
    }

    // General separable exact box-area downsampling for arbitrary downscale factors.
    let build_spans = |src_n: usize, dst_n: usize| -> Vec<(usize, Vec<f32>)> {
        let scale = (src_n as f64) / (dst_n as f64);
        let inv_scale = 1.0 / scale;
        let mut spans = Vec::with_capacity(dst_n);
        for d in 0..dst_n {
            let f0 = (d as f64) * scale;
            let f1 = ((d + 1) as f64) * scale;
            let i0 = (f0.floor() as usize).min(src_n - 1);
            let i1 = (f1.ceil() as usize).min(src_n);
            let mut weights = Vec::with_capacity(i1.saturating_sub(i0).max(1));
            for s in i0..i1 {
                let lo = (s as f64).max(f0);
                let hi = ((s + 1) as f64).min(f1);
                let overlap = (hi - lo).max(0.0);
                weights.push((overlap * inv_scale) as f32);
            }
            spans.push((i0, weights));
        }
        spans
    };

    let x_spans = build_spans(sw, dw);
    let y_spans = build_spans(sh, dh);
    let src_stride = sw * 3;
    let tmp_stride = dw * 3;
    let mut tmp = vec![0.0f32; sh * tmp_stride];

    for sy in 0..sh {
        let srow = &src[sy * src_stride..(sy + 1) * src_stride];
        let trow = &mut tmp[sy * tmp_stride..(sy + 1) * tmp_stride];
        for (dx, (sx0, weights)) in x_spans.iter().enumerate() {
            let mut acc = [0.0f32; 3];
            for (k, &w) in weights.iter().enumerate() {
                let off = (*sx0 + k) * 3;
                acc[0] += f32::from(srow[off]) * w;
                acc[1] += f32::from(srow[off + 1]) * w;
                acc[2] += f32::from(srow[off + 2]) * w;
            }
            let out = dx * 3;
            trow[out] = acc[0];
            trow[out + 1] = acc[1];
            trow[out + 2] = acc[2];
        }
    }

    let mut dst = vec![0u8; expected_dst];
    for (dy, (sy0, weights)) in y_spans.iter().enumerate() {
        let drow = &mut dst[dy * tmp_stride..(dy + 1) * tmp_stride];
        for dx in 0..dw {
            let out = dx * 3;
            let mut acc = [0.0f32; 3];
            for (k, &w) in weights.iter().enumerate() {
                let off = (*sy0 + k) * tmp_stride + out;
                acc[0] += tmp[off] * w;
                acc[1] += tmp[off + 1] * w;
                acc[2] += tmp[off + 2] * w;
            }
            drow[out] = (acc[0] + 0.5).clamp(0.0, 255.0) as u8;
            drow[out + 1] = (acc[1] + 0.5).clamp(0.0, 255.0) as u8;
            drow[out + 2] = (acc[2] + 0.5).clamp(0.0, 255.0) as u8;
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
    /// - If already `1280×720`, copies directly without interpolation.
    /// - When downsampling (e.g. `1920×1080 -> 1280×720`), uses exact box-area interpolation (`INTER_AREA`).
    /// - When upscaling, falls back to bilinear interpolation (`INTER_LINEAR`).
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
        resize_bgr_area(&frame.bgr, frame.width, frame.height, REF_WIDTH, REF_HEIGHT).map(Self)
    }

    /// Convert an existing `BgrImage` to `1280×720` (zero-copy if already `1280×720`).
    pub fn from_bgr(img: BgrImage) -> Result<Self, VisionError> {
        if img.width == REF_WIDTH && img.height == REF_HEIGHT {
            return Ok(Self(img));
        }
        resize_bgr_area(&img.data, img.width, img.height, REF_WIDTH, REF_HEIGHT).map(Self)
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

/// Lightweight per-frame lazy cache sharing one `1280×720` normalized BGR & Gray view across
/// multiple ROI, HSV, and template matching queries on the same `Frame`.
pub struct FrameView<'a> {
    frame: &'a Frame,
    cached_720: OnceLock<Frame720>,
    cached_720_gray: OnceLock<GrayImage>,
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
            cached_720_gray: OnceLock::new(),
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

    /// Returns `true` if the `1280×720` grayscale cache has already been populated.
    pub fn has_cached_720_gray(&self) -> bool {
        self.cached_720_gray.get().is_some()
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

    /// Return the lazily initialized `1280×720` `GrayImage` (computed at most once per `FrameView`
    /// using `bgr_pixel_to_gray` over `as_720_bytes()`).
    pub fn as_720_gray(&self) -> Result<&GrayImage, VisionError> {
        let gray = self.cached_720_gray.get_or_init(|| {
            GrayImage::from_bgr_bytes(REF_WIDTH, REF_HEIGHT, self.as_720_bytes())
                .expect("FrameView guarantees valid 1280x720 BGR buffer")
        });
        Ok(gray)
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

fn decode_png_bytes_with_alpha(
    bytes: &[u8],
    source_label: &Path,
) -> Result<(u32, u32, Vec<u8>, Vec<u8>), VisionError> {
    let mut decoder = png::Decoder::new(Cursor::new(bytes));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info().map_err(|e| VisionError::ImageDecode {
        path: source_label.to_path_buf(),
        message: format!("decode header: {e}"),
    })?;
    let mut buf = vec![0u8; reader.output_buffer_size()];
    let info = reader
        .next_frame(&mut buf)
        .map_err(|e| VisionError::ImageDecode {
            path: source_label.to_path_buf(),
            message: format!("decode pixels: {e}"),
        })?;
    let raw = &buf[..info.buffer_size()];
    let width = info.width;
    let height = info.height;
    let pixels = checked_gray_len(width, height)?;
    let mut bgr = Vec::with_capacity(pixels * 3);
    let mut mask = Vec::with_capacity(pixels);

    match info.color_type {
        png::ColorType::Rgb => {
            for px in raw.chunks_exact(3).take(pixels) {
                bgr.push(px[2]);
                bgr.push(px[1]);
                bgr.push(px[0]);
                mask.push(1);
            }
        }
        png::ColorType::Rgba => {
            for px in raw.chunks_exact(4).take(pixels) {
                bgr.push(px[2]);
                bgr.push(px[1]);
                bgr.push(px[0]);
                mask.push(u8::from(px[3] > 0));
            }
        }
        png::ColorType::Grayscale => {
            for &g in raw.iter().take(pixels) {
                bgr.push(g);
                bgr.push(g);
                bgr.push(g);
                mask.push(1);
            }
        }
        png::ColorType::GrayscaleAlpha => {
            for px in raw.chunks_exact(2).take(pixels) {
                bgr.push(px[0]);
                bgr.push(px[0]);
                bgr.push(px[0]);
                mask.push(u8::from(px[1] > 0));
            }
        }
        other => {
            return Err(VisionError::ImageDecode {
                path: source_label.to_path_buf(),
                message: format!("unsupported PNG color type {other:?}"),
            });
        }
    }

    if bgr.len() != pixels * 3 || mask.len() != pixels {
        return Err(VisionError::ImageDecode {
            path: source_label.to_path_buf(),
            message: format!(
                "short PNG buffer (got {} BGR bytes, expected {})",
                bgr.len(),
                pixels * 3
            ),
        });
    }

    Ok((width, height, bgr, mask))
}

/// Decode in-memory PNG bytes (RGB, RGBA, Grayscale, or GrayscaleAlpha) into a `BgrImage`.
pub fn load_template_bgr_bytes(bytes: &[u8]) -> Result<BgrImage, VisionError> {
    let (width, height, bgr, _) =
        decode_png_bytes_with_alpha(bytes, Path::new("<embedded-png>"))?;
    BgrImage::new(width, height, bgr)
}

/// Decode in-memory PNG bytes into a `GrayImage` using `bgr_pixel_to_gray`.
pub fn load_template_gray_bytes(bytes: &[u8]) -> Result<GrayImage, VisionError> {
    let bgr = load_template_bgr_bytes(bytes)?;
    Ok(GrayImage::from_bgr(&bgr))
}

/// Decode in-memory PNG bytes into `(BgrImage, GrayImage, binary_mask)` (`1` where `alpha > 0`).
pub fn load_template_rgba_bytes(bytes: &[u8]) -> Result<RgbaTemplate, VisionError> {
    let (width, height, bgr_raw, mask) =
        decode_png_bytes_with_alpha(bytes, Path::new("<embedded-png>"))?;
    let bgr = BgrImage::new(width, height, bgr_raw)?;
    let gray = GrayImage::from_bgr(&bgr);
    Ok(RgbaTemplate { bgr, gray, mask })
}

/// Decode a PNG template file (RGB, RGBA, Grayscale, or GrayscaleAlpha) into a compact `BgrImage`.
pub fn load_template_bgr(path: &Path) -> Result<BgrImage, VisionError> {
    let (width, height, bgr) = decode_png_to_bgr24(path).map_err(|e| VisionError::ImageDecode {
        path: path.to_path_buf(),
        message: e.to_string(),
    })?;
    BgrImage::new(width, height, bgr)
}

/// Decode a PNG template file into a `GrayImage` using `bgr_pixel_to_gray`.
pub fn load_template_gray(path: &Path) -> Result<GrayImage, VisionError> {
    let bgr = load_template_bgr(path)?;
    Ok(GrayImage::from_bgr(&bgr))
}

/// Decode a PNG template file into `(BgrImage, GrayImage, binary_mask)` (`1` where `alpha > 0`).
pub fn load_template_rgba(path: &Path) -> Result<RgbaTemplate, VisionError> {
    let bytes = std::fs::read(path).map_err(|source| VisionError::Io {
        path: PathBuf::from(path),
        source,
    })?;
    let (width, height, bgr_raw, mask) = decode_png_bytes_with_alpha(&bytes, path)?;
    let bgr = BgrImage::new(width, height, bgr_raw)?;
    let gray = GrayImage::from_bgr(&bgr);
    Ok(RgbaTemplate { bgr, gray, mask })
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
    let n_u64 = (tw_u * th_u) as u64;

    // 1. Precompute per-channel integer template sums & exact scaled variance (`n*ΣT² - (ΣT)²`).
    let mut t_sum = [0u64; 3];
    let mut t_sq = [0u64; 3];
    for px in template.data.chunks_exact(3) {
        for c in 0..3 {
            let v = u64::from(px[c]);
            t_sum[c] += v;
            t_sq[c] += v * v;
        }
    }
    let mut t_nvar_sum = 0u128;
    for c in 0..3 {
        t_nvar_sum += exact_scaled_var_u128(n_u64, t_sum[c], t_sq[c]);
    }
    if t_nvar_sum == 0 {
        return Ok(TemplateMatch {
            x: rx,
            y: ry,
            width: tw,
            height: th,
            score: 0.0,
        });
    }
    let t_nvar_f = t_nvar_sum as f64;

    // 2. Build exact integer summed-area tables over the clamped ROI for O(1) patch sum & variance.
    let sat_w = rw_u + 1;
    let sat_len = sat_w * (rh_u + 1);
    let mut sat_sum = [vec![0u64; sat_len], vec![0u64; sat_len], vec![0u64; sat_len]];
    let mut sat_sq = [vec![0u64; sat_len], vec![0u64; sat_len], vec![0u64; sat_len]];
    let h_stride = (haystack.width as usize) * 3;
    let t_stride = tw_u * 3;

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

    // 3. Evaluate ZNCC across all valid offsets inside the ROI using exact integer variance & dot products.
    let max_ox = rw_u - tw_u;
    let max_oy = rh_u - th_u;
    let mut best_ox = 0usize;
    let mut best_oy = 0usize;
    let mut best_score = f64::NEG_INFINITY;
    let fast_u64 = n_u64 <= MAX_FAST_U64_PIXELS_3CH;

    for oy in 0..=max_oy {
        for ox in 0..=max_ox {
            let mut p_sum = [0u64; 3];
            let mut p_sq = [0u64; 3];
            for c in 0..3 {
                p_sum[c] = rect_sum(&sat_sum[c], ox, oy, tw_u, th_u);
                p_sq[c] = rect_sum(&sat_sq[c], ox, oy, tw_u, th_u);
            }

            let score = if fast_u64 {
                let p_nvar_sum = exact_scaled_var_u64(n_u64, p_sum[0], p_sq[0])
                    + exact_scaled_var_u64(n_u64, p_sum[1], p_sq[1])
                    + exact_scaled_var_u64(n_u64, p_sum[2], p_sq[2]);
                if p_nvar_sum == 0 {
                    0.0
                } else {
                    let mut sum_ti = 0u64;
                    for ty in 0..th_u {
                        let h_off = ((ry as usize) + oy + ty) * h_stride + ((rx as usize) + ox) * 3;
                        let t_off = ty * t_stride;
                        let h_slice = &haystack.data[h_off..h_off + t_stride];
                        let t_slice = &template.data[t_off..t_off + t_stride];
                        sum_ti += dot_u8_slice_u64(t_slice, h_slice);
                    }
                    let cross_sum =
                        t_sum[0] * p_sum[0] + t_sum[1] * p_sum[1] + t_sum[2] * p_sum[2];
                    let num_scaled = (n_u64 * sum_ti) as i64 - cross_sum as i64;
                    let denom = (t_nvar_f * (p_nvar_sum as f64)).sqrt();
                    if denom <= 0.0 || !denom.is_finite() {
                        0.0
                    } else {
                        ((num_scaled as f64) / denom).clamp(-1.0, 1.0)
                    }
                }
            } else {
                let p_nvar_sum = exact_scaled_var_u128(n_u64, p_sum[0], p_sq[0])
                    + exact_scaled_var_u128(n_u64, p_sum[1], p_sq[1])
                    + exact_scaled_var_u128(n_u64, p_sum[2], p_sq[2]);
                if p_nvar_sum == 0 {
                    0.0
                } else {
                    let mut sum_ti = 0u64;
                    for ty in 0..th_u {
                        let h_off = ((ry as usize) + oy + ty) * h_stride + ((rx as usize) + ox) * 3;
                        let t_off = ty * t_stride;
                        let h_slice = &haystack.data[h_off..h_off + t_stride];
                        let t_slice = &template.data[t_off..t_off + t_stride];
                        sum_ti += dot_u8_slice_u64(t_slice, h_slice);
                    }
                    let cross_sum = i128::from(t_sum[0]) * i128::from(p_sum[0])
                        + i128::from(t_sum[1]) * i128::from(p_sum[1])
                        + i128::from(t_sum[2]) * i128::from(p_sum[2]);
                    let num_scaled = i128::from(n_u64) * i128::from(sum_ti) - cross_sum;
                    let denom = (t_nvar_f * (p_nvar_sum as f64)).sqrt();
                    if denom <= 0.0 || !denom.is_finite() {
                        0.0
                    } else {
                        ((num_scaled as f64) / denom).clamp(-1.0, 1.0)
                    }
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

/// Maximum pixel count where `n * Σx²`, `(Σx)²`, and `n * Σ(T·I) - ΣT·ΣI` (single-channel)
/// are guaranteed to fit without overflow in signed 64-bit `i64` / unsigned `u64`
/// (`65_025 * n^2 <= i64::MAX` => `n <= 11_909_000`).
const MAX_FAST_U64_PIXELS_1CH: u64 = 11_000_000;
/// Maximum pixel count where the 3-channel summed `n * Σx²`, `(Σx)²`, and `n * Σ(T·I) - ΣT·ΣI`
/// fit without overflow in `i64` / `u64` (`3 * 65_025 * n^2 <= i64::MAX` => `n <= 6_875_000`).
const MAX_FAST_U64_PIXELS_3CH: u64 = 3_600_000;

/// Exact non-negative scaled variance `n * Σx² - (Σx)²` in native `u64` (caller guarantees
/// `n <= MAX_FAST_U64_PIXELS_1CH`).
#[inline]
fn exact_scaled_var_u64(n: u64, sum: u64, sum_sq: u64) -> u64 {
    (n * sum_sq).saturating_sub(sum * sum)
}

/// Exact non-negative scaled variance `n * Σx² - (Σx)²` in `u128`.
///
/// By Cauchy-Schwarz this equals `0` if and only if all `n` integer samples are identical,
/// eliminating floating-point cancellation residuals (e.g. `167×6` all-255 templates).
#[inline]
fn exact_scaled_var_u128(n: u64, sum: u64, sum_sq: u64) -> u128 {
    let lhs = u128::from(n) * u128::from(sum_sq);
    let rhs = u128::from(sum) * u128::from(sum);
    lhs.saturating_sub(rhs)
}

/// Accumulate `Σ(a[i] * b[i])` into an 8-lane `[u32; 8]` SIMD accumulator without resetting or
/// horizontally reducing per row.
///
/// Loads 16 bytes per iteration into 8 `u32` lanes (2 SIMD vector registers, zero register spills)
/// using exact `u8×u8 -> u16` products (`255*255 = 65_025 <= u16::MAX`).
/// Caller guarantees total accumulated elements across calls <= `65_535`.
#[inline]
fn dot_u8_accum_u32(a: &[u8], b: &[u8], acc: &mut [u32; 8], rem_acc: &mut u32) {
    let a_chunks = a.chunks_exact(8);
    let b_chunks = b.chunks_exact(8);
    let a_rem = a_chunks.remainder();
    let b_rem = b_chunks.remainder();
    for (ac, bc) in a_chunks.zip(b_chunks) {
        for k in 0..8 {
            acc[k] += u32::from(u16::from(ac[k]) * u16::from(bc[k]));
        }
    }
    for (&x, &y) in a_rem.iter().zip(b_rem.iter()) {
        *rem_acc += u32::from(u16::from(x) * u16::from(y));
    }
}

/// SIMD-friendly exact integer dot product of two equal-length `u8` slices (`len <= 65_535`).
#[inline]
fn dot_u8_slice(a: &[u8], b: &[u8]) -> u32 {
    let mut acc = [0u32; 8];
    let mut rem = 0u32;
    dot_u8_accum_u32(a, b, &mut acc, &mut rem);
    acc[0] + acc[1] + acc[2] + acc[3] + acc[4] + acc[5] + acc[6] + acc[7] + rem
}

/// Overflow-safe exact integer dot product of two equal-length `u8` slices of arbitrary length.
/// Dispatches directly to `dot_u8_slice` for normal rows (`<= 65_535` bytes) and chunks wider
/// spans to guarantee zero `u32` wraparound.
#[inline]
fn dot_u8_slice_u64(a: &[u8], b: &[u8]) -> u64 {
    const MAX_U32_CHUNK: usize = 65_535;
    if a.len() <= MAX_U32_CHUNK {
        return u64::from(dot_u8_slice(a, b));
    }
    let mut total = 0u64;
    let mut offset = 0usize;
    while offset < a.len() {
        let end = (offset + MAX_U32_CHUNK).min(a.len());
        total += u64::from(dot_u8_slice(&a[offset..end], &b[offset..end]));
        offset = end;
    }
    total
}

/// High-performance single-channel grayscale Zero-mean Normalized Cross-Correlation (ZNCC,
/// matching OpenCV `TM_CCOEFF_NORMED`) using integral images (`ΣI`, `ΣI²`) and integer inner
/// dot-product accumulation `Σ(T·I)`.
///
/// Constant templates or constant patches safely evaluate to `0.0` (never `NaN`/`inf`).
pub fn match_template_gray_ncc(
    haystack: &GrayImage,
    roi: RefRect,
    template: &GrayImage,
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
    let n_u64 = (tw_u * th_u) as u64;

    let mut t_sum = 0u64;
    let mut t_sq = 0u64;
    for &v in &template.data {
        let u = u64::from(v);
        t_sum += u;
        t_sq += u * u;
    }
    let t_nvar = exact_scaled_var_u128(n_u64, t_sum, t_sq);
    if t_nvar == 0 {
        return Ok(TemplateMatch {
            x: rx,
            y: ry,
            width: tw,
            height: th,
            score: 0.0,
        });
    }
    let t_nvar_f = t_nvar as f64;

    // Pack ROI into a contiguous L1-cache-friendly buffer and build a single interleaved `(ΣI, ΣI²)`
    // summed-area table so both corner lookups hit the same cache line.
    let sat_w = rw_u + 1;
    let sat_len = sat_w * (rh_u + 1);
    let mut roi_buf = Vec::with_capacity(rw_u * rh_u);
    let mut sat = vec![(0u64, 0u64); sat_len];
    let h_stride = haystack.width as usize;
    let rx_u = rx as usize;
    let ry_u = ry as usize;

    for y in 0..rh_u {
        let h_row = &haystack.data[(ry_u + y) * h_stride + rx_u..][..rw_u];
        roi_buf.extend_from_slice(h_row);
        let prev_row = y * sat_w;
        let cur_row = (y + 1) * sat_w;
        let mut row_s = 0u64;
        let mut row_sq = 0u64;
        for (x, &px) in h_row.iter().enumerate() {
            let v = u64::from(px);
            row_s += v;
            row_sq += v * v;
            let (ps, psq) = sat[prev_row + x + 1];
            sat[cur_row + x + 1] = (ps + row_s, psq + row_sq);
        }
    }

    let max_ox = rw_u - tw_u;
    let max_oy = rh_u - th_u;
    let mut best_ox = 0usize;
    let mut best_oy = 0usize;
    let mut best_score = f64::NEG_INFINITY;
    let fast_u32_patch = n_u64 <= 65_535;
    let fast_u64 = n_u64 <= MAX_FAST_U64_PIXELS_1CH;

    for oy in 0..=max_oy {
        let y0 = oy * sat_w;
        let y1 = (oy + th_u) * sat_w;
        for ox in 0..=max_ox {
            let x0 = ox;
            let x1 = ox + tw_u;
            let (s11, q11) = sat[y1 + x1];
            let (s00, q00) = sat[y0 + x0];
            let (s01, q01) = sat[y0 + x1];
            let (s10, q10) = sat[y1 + x0];
            let p_sum = s11 + s00 - s01 - s10;
            let p_sq = q11 + q00 - q01 - q10;

            let score = if fast_u64 {
                let p_nvar = exact_scaled_var_u64(n_u64, p_sum, p_sq);
                if p_nvar == 0 {
                    0.0
                } else {
                    let sum_ti = if fast_u32_patch {
                        let mut acc = [0u32; 8];
                        let mut rem = 0u32;
                        for ty in 0..th_u {
                            let h_slice = &roi_buf[(oy + ty) * rw_u + ox..][..tw_u];
                            let t_slice = &template.data[ty * tw_u..][..tw_u];
                            dot_u8_accum_u32(t_slice, h_slice, &mut acc, &mut rem);
                        }
                        u64::from(
                            acc[0]
                                + acc[1]
                                + acc[2]
                                + acc[3]
                                + acc[4]
                                + acc[5]
                                + acc[6]
                                + acc[7]
                                + rem,
                        )
                    } else {
                        let mut total = 0u64;
                        for ty in 0..th_u {
                            let h_slice = &roi_buf[(oy + ty) * rw_u + ox..][..tw_u];
                            let t_slice = &template.data[ty * tw_u..][..tw_u];
                            total += dot_u8_slice_u64(t_slice, h_slice);
                        }
                        total
                    };
                    let num_scaled = (n_u64 * sum_ti) as i64 - (t_sum * p_sum) as i64;
                    let denom = (t_nvar_f * (p_nvar as f64)).sqrt();
                    if denom <= 0.0 || !denom.is_finite() {
                        0.0
                    } else {
                        ((num_scaled as f64) / denom).clamp(-1.0, 1.0)
                    }
                }
            } else {
                let p_nvar = exact_scaled_var_u128(n_u64, p_sum, p_sq);
                if p_nvar == 0 {
                    0.0
                } else {
                    let mut sum_ti = 0u64;
                    for ty in 0..th_u {
                        let h_slice = &roi_buf[(oy + ty) * rw_u + ox..][..tw_u];
                        let t_slice = &template.data[ty * tw_u..][..tw_u];
                        sum_ti += dot_u8_slice_u64(t_slice, h_slice);
                    }
                    let num_scaled = i128::from(n_u64) * i128::from(sum_ti)
                        - i128::from(t_sum) * i128::from(p_sum);
                    let denom = (t_nvar_f * (p_nvar as f64)).sqrt();
                    if denom <= 0.0 || !denom.is_finite() {
                        0.0
                    } else {
                        ((num_scaled as f64) / denom).clamp(-1.0, 1.0)
                    }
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

/// Precomputed contiguous ROI buffer and interleaved `(ΣI, ΣI²)` summed-area table for
/// zero-reallocation multi-scale grayscale ZNCC (`TM_CCOEFF_NORMED`) matching.
///
/// Building one `GrayTemplateSat` per frame/crop avoids re-allocating and recomputing the
/// integral image across every template scale, cutting multi-scale matching latency by 5–10×.
pub struct GrayTemplateSat {
    rx: u32,
    ry: u32,
    rw: usize,
    rh: usize,
    roi_buf: Vec<u8>,
    sat: Vec<(u64, u64)>,
}

impl GrayTemplateSat {
    pub fn new(haystack: &GrayImage, roi: RefRect) -> Result<Self, VisionError> {
        let Some((rx, ry, rw, rh)) = clamp_roi(haystack.width, haystack.height, roi) else {
            return Err(VisionError::InvalidRoi(format!(
                "rect ({}, {}, {}x{}) yields empty ROI inside {}x{}",
                roi.x, roi.y, roi.w, roi.h, haystack.width, haystack.height
            )));
        };
        let rw_u = rw as usize;
        let rh_u = rh as usize;
        let sat_w = rw_u + 1;
        let sat_len = sat_w * (rh_u + 1);
        let mut roi_buf = Vec::with_capacity(rw_u * rh_u);
        let mut sat = vec![(0u64, 0u64); sat_len];
        let h_stride = haystack.width as usize;
        let rx_u = rx as usize;
        let ry_u = ry as usize;

        for y in 0..rh_u {
            let h_row = &haystack.data[(ry_u + y) * h_stride + rx_u..][..rw_u];
            roi_buf.extend_from_slice(h_row);
            let prev_row = y * sat_w;
            let cur_row = (y + 1) * sat_w;
            let mut row_s = 0u64;
            let mut row_sq = 0u64;
            for (x, &px) in h_row.iter().enumerate() {
                let v = u64::from(px);
                row_s += v;
                row_sq += v * v;
                let (ps, psq) = sat[prev_row + x + 1];
                sat[cur_row + x + 1] = (ps + row_s, psq + row_sq);
            }
        }

        Ok(Self {
            rx,
            ry,
            rw: rw_u,
            rh: rh_u,
            roi_buf,
            sat,
        })
    }

    #[inline]
    pub const fn roi_width(&self) -> u32 {
        self.rw as u32
    }

    #[inline]
    pub const fn roi_height(&self) -> u32 {
        self.rh as u32
    }

    /// Find the single highest-scoring ZNCC match for `template` within this precomputed ROI.
    ///
    /// When `prune_flat_hp` is `true`, skips strictly near-zero/flat high-pass windows
    /// (`mean < 1.0` or `std < sqrt(2) ≈ 1.41`), preserving faint bright-water bobbers
    /// (`mean ≈ 3.0..3.5`, `std ≈ 8..10`) while skipping 70–85% of empty background windows.
    pub fn match_best(
        &self,
        template: &GrayImage,
        prune_flat_hp: bool,
    ) -> Result<TemplateMatch, VisionError> {
        let tw = template.width;
        let th = template.height;
        let tw_u = tw as usize;
        let th_u = th as usize;
        if tw_u > self.rw || th_u > self.rh {
            return Err(VisionError::TemplateTooLarge {
                template_w: tw,
                template_h: th,
                roi_w: self.rw as u32,
                roi_h: self.rh as u32,
            });
        }

        let n_u64 = (tw_u * th_u) as u64;
        let mut t_sum = 0u64;
        let mut t_sq = 0u64;
        for &v in &template.data {
            let u = u64::from(v);
            t_sum += u;
            t_sq += u * u;
        }
        let t_nvar = exact_scaled_var_u128(n_u64, t_sum, t_sq);
        if t_nvar == 0 {
            return Ok(TemplateMatch {
                x: self.rx,
                y: self.ry,
                width: tw,
                height: th,
                score: 0.0,
            });
        }
        let t_nvar_f = t_nvar as f64;
        let min_p_nvar_u64 = n_u64.saturating_mul(n_u64).saturating_mul(2);
        let min_p_nvar_u128 = u128::from(n_u64) * u128::from(n_u64) * 2;
        let sat_w = self.rw + 1;
        let max_ox = self.rw - tw_u;
        let max_oy = self.rh - th_u;
        let fast_u32_patch = n_u64 <= 65_535;
        let fast_u64 = n_u64 <= MAX_FAST_U64_PIXELS_1CH;

        let mut best_ox = 0usize;
        let mut best_oy = 0usize;
        let mut best_score = f64::NEG_INFINITY;

        for oy in 0..=max_oy {
            let y0 = oy * sat_w;
            let y1 = (oy + th_u) * sat_w;
            for ox in 0..=max_ox {
                let x0 = ox;
                let x1 = ox + tw_u;
                let (s11, q11) = self.sat[y1 + x1];
                let (s00, q00) = self.sat[y0 + x0];
                let (s01, q01) = self.sat[y0 + x1];
                let (s10, q10) = self.sat[y1 + x0];
                let p_sum = s11 + s00 - s01 - s10;
                if prune_flat_hp && p_sum < n_u64 {
                    continue;
                }
                let p_sq = q11 + q00 - q01 - q10;

                let score = if fast_u64 {
                    let p_nvar = exact_scaled_var_u64(n_u64, p_sum, p_sq);
                    if p_nvar == 0 || (prune_flat_hp && p_nvar < min_p_nvar_u64) {
                        continue;
                    }
                    let sum_ti = if fast_u32_patch {
                        let mut acc = [0u32; 8];
                        let mut rem = 0u32;
                        for ty in 0..th_u {
                            let h_slice = &self.roi_buf[(oy + ty) * self.rw + ox..][..tw_u];
                            let t_slice = &template.data[ty * tw_u..][..tw_u];
                            dot_u8_accum_u32(t_slice, h_slice, &mut acc, &mut rem);
                        }
                        u64::from(
                            acc[0]
                                + acc[1]
                                + acc[2]
                                + acc[3]
                                + acc[4]
                                + acc[5]
                                + acc[6]
                                + acc[7]
                                + rem,
                        )
                    } else {
                        let mut total = 0u64;
                        for ty in 0..th_u {
                            let h_slice = &self.roi_buf[(oy + ty) * self.rw + ox..][..tw_u];
                            let t_slice = &template.data[ty * tw_u..][..tw_u];
                            total += dot_u8_slice_u64(t_slice, h_slice);
                        }
                        total
                    };
                    let num_scaled = (n_u64 * sum_ti) as i64 - (t_sum * p_sum) as i64;
                    if best_score > 0.0 && num_scaled <= 0 {
                        continue;
                    }
                    let denom_sq = t_nvar_f * (p_nvar as f64);
                    if best_score > 0.0 {
                        let nf = num_scaled as f64;
                        if nf * nf <= best_score * best_score * denom_sq {
                            continue;
                        }
                    }
                    let denom = denom_sq.sqrt();
                    if denom <= 0.0 || !denom.is_finite() {
                        0.0
                    } else {
                        ((num_scaled as f64) / denom).clamp(-1.0, 1.0)
                    }
                } else {
                    let p_nvar = exact_scaled_var_u128(n_u64, p_sum, p_sq);
                    if p_nvar == 0 || (prune_flat_hp && p_nvar < min_p_nvar_u128) {
                        continue;
                    }
                    let mut sum_ti = 0u64;
                    for ty in 0..th_u {
                        let h_slice = &self.roi_buf[(oy + ty) * self.rw + ox..][..tw_u];
                        let t_slice = &template.data[ty * tw_u..][..tw_u];
                        sum_ti += dot_u8_slice_u64(t_slice, h_slice);
                    }
                    let num_scaled = i128::from(n_u64) * i128::from(sum_ti)
                        - i128::from(t_sum) * i128::from(p_sum);
                    if best_score > 0.0 && num_scaled <= 0 {
                        continue;
                    }
                    let denom = (t_nvar_f * (p_nvar as f64)).sqrt();
                    if denom <= 0.0 || !denom.is_finite() {
                        0.0
                    } else {
                        ((num_scaled as f64) / denom).clamp(-1.0, 1.0)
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
            x: self.rx + best_ox as u32,
            y: self.ry + best_oy as u32,
            width: tw,
            height: th,
            score: if best_score.is_finite() {
                best_score
            } else {
                0.0
            },
        })
    }

    /// Find up to `max_peaks` spatially separated (`max(|dx|, |dy|) >= min_sep_px`) ZNCC peaks
    /// with `score >= min_score` inside this precomputed ROI, sorted descending by score.
    pub fn match_top_k(
        &self,
        template: &GrayImage,
        min_score: f64,
        max_peaks: usize,
        min_sep_px: u32,
        prune_flat_hp: bool,
    ) -> Result<Vec<TemplateMatch>, VisionError> {
        let tw = template.width;
        let th = template.height;
        let tw_u = tw as usize;
        let th_u = th as usize;
        if tw_u > self.rw || th_u > self.rh {
            return Err(VisionError::TemplateTooLarge {
                template_w: tw,
                template_h: th,
                roi_w: self.rw as u32,
                roi_h: self.rh as u32,
            });
        }

        let cap = max_peaks.clamp(1, 16);
        let n_u64 = (tw_u * th_u) as u64;
        let mut t_sum = 0u64;
        let mut t_sq = 0u64;
        for &v in &template.data {
            let u = u64::from(v);
            t_sum += u;
            t_sq += u * u;
        }
        let t_nvar = exact_scaled_var_u128(n_u64, t_sum, t_sq);
        if t_nvar == 0 {
            return Ok(Vec::new());
        }
        let t_nvar_f = t_nvar as f64;
        let min_p_nvar_u64 = n_u64.saturating_mul(n_u64).saturating_mul(2);
        let min_p_nvar_u128 = u128::from(n_u64) * u128::from(n_u64) * 2;
        let positive_floor = min_score > 0.0;
        let min_score_sq = if positive_floor {
            min_score * min_score
        } else {
            0.0
        };
        let sat_w = self.rw + 1;
        let max_ox = self.rw - tw_u;
        let max_oy = self.rh - th_u;
        let fast_u32_patch = n_u64 <= 65_535;
        let fast_u64 = n_u64 <= MAX_FAST_U64_PIXELS_1CH;
        let mut peaks: Vec<TemplateMatch> = Vec::with_capacity(cap + 1);

        for oy in 0..=max_oy {
            let y0 = oy * sat_w;
            let y1 = (oy + th_u) * sat_w;
            for ox in 0..=max_ox {
                let x0 = ox;
                let x1 = ox + tw_u;
                let (s11, q11) = self.sat[y1 + x1];
                let (s00, q00) = self.sat[y0 + x0];
                let (s01, q01) = self.sat[y0 + x1];
                let (s10, q10) = self.sat[y1 + x0];
                let p_sum = s11 + s00 - s01 - s10;
                if prune_flat_hp && p_sum < n_u64 {
                    continue;
                }
                let p_sq = q11 + q00 - q01 - q10;

                let score = if fast_u64 {
                    let p_nvar = exact_scaled_var_u64(n_u64, p_sum, p_sq);
                    if p_nvar == 0 || (prune_flat_hp && p_nvar < min_p_nvar_u64) {
                        continue;
                    }
                    let sum_ti = if fast_u32_patch {
                        let mut acc = [0u32; 8];
                        let mut rem = 0u32;
                        for ty in 0..th_u {
                            let h_slice = &self.roi_buf[(oy + ty) * self.rw + ox..][..tw_u];
                            let t_slice = &template.data[ty * tw_u..][..tw_u];
                            dot_u8_accum_u32(t_slice, h_slice, &mut acc, &mut rem);
                        }
                        u64::from(
                            acc[0]
                                + acc[1]
                                + acc[2]
                                + acc[3]
                                + acc[4]
                                + acc[5]
                                + acc[6]
                                + acc[7]
                                + rem,
                        )
                    } else {
                        let mut total = 0u64;
                        for ty in 0..th_u {
                            let h_slice = &self.roi_buf[(oy + ty) * self.rw + ox..][..tw_u];
                            let t_slice = &template.data[ty * tw_u..][..tw_u];
                            total += dot_u8_slice_u64(t_slice, h_slice);
                        }
                        total
                    };
                    let num_scaled = (n_u64 * sum_ti) as i64 - (t_sum * p_sum) as i64;
                    if positive_floor && num_scaled <= 0 {
                        continue;
                    }
                    let denom_sq = t_nvar_f * (p_nvar as f64);
                    if positive_floor {
                        let nf = num_scaled as f64;
                        if nf * nf < min_score_sq * denom_sq {
                            continue;
                        }
                    }
                    let denom = denom_sq.sqrt();
                    if denom <= 0.0 || !denom.is_finite() {
                        continue;
                    }
                    ((num_scaled as f64) / denom).clamp(-1.0, 1.0)
                } else {
                    let p_nvar = exact_scaled_var_u128(n_u64, p_sum, p_sq);
                    if p_nvar == 0 || (prune_flat_hp && p_nvar < min_p_nvar_u128) {
                        continue;
                    }
                    let mut sum_ti = 0u64;
                    for ty in 0..th_u {
                        let h_slice = &self.roi_buf[(oy + ty) * self.rw + ox..][..tw_u];
                        let t_slice = &template.data[ty * tw_u..][..tw_u];
                        sum_ti += dot_u8_slice_u64(t_slice, h_slice);
                    }
                    let num_scaled = i128::from(n_u64) * i128::from(sum_ti)
                        - i128::from(t_sum) * i128::from(p_sum);
                    if positive_floor && num_scaled <= 0 {
                        continue;
                    }
                    let denom_sq = t_nvar_f * (p_nvar as f64);
                    if positive_floor {
                        let nf = num_scaled as f64;
                        if nf * nf < min_score_sq * denom_sq {
                            continue;
                        }
                    }
                    let denom = denom_sq.sqrt();
                    if denom <= 0.0 || !denom.is_finite() {
                        continue;
                    }
                    ((num_scaled as f64) / denom).clamp(-1.0, 1.0)
                };

                if !score.is_finite() || score < min_score {
                    continue;
                }
                let cx = self.rx + ox as u32;
                let cy = self.ry + oy as u32;
                if peaks.iter().any(|p| {
                    p.x.abs_diff(cx) < min_sep_px
                        && p.y.abs_diff(cy) < min_sep_px
                        && p.score >= score
                }) {
                    continue;
                }
                peaks.retain(|p| {
                    !(p.x.abs_diff(cx) < min_sep_px
                        && p.y.abs_diff(cy) < min_sep_px
                        && p.score < score)
                });
                let cand = TemplateMatch {
                    x: cx,
                    y: cy,
                    width: tw,
                    height: th,
                    score,
                };
                if peaks.len() < cap {
                    peaks.push(cand);
                } else if let Some((min_idx, min_p)) = peaks
                    .iter()
                    .enumerate()
                    .min_by(|a, b| a.1.score.total_cmp(&b.1.score))
                {
                    if score > min_p.score {
                        peaks[min_idx] = cand;
                    }
                }
            }
        }

        peaks.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.y.cmp(&b.y))
                .then_with(|| a.x.cmp(&b.x))
        });
        Ok(peaks)
    }
}

/// Find up to `max_peaks` spatially separated (`max(|dx|, |dy|) >= min_sep_px`) grayscale ZNCC
/// peaks with `score >= min_score` in a single integral-image scan over `roi`, sorted descending
/// by score. Prevents a single bright distractor (e.g. water glare or character ornament) from
/// shadowing the true target peak across all scales.
pub fn match_template_gray_ncc_top_k(
    haystack: &GrayImage,
    roi: RefRect,
    template: &GrayImage,
    min_score: f64,
    max_peaks: usize,
    min_sep_px: u32,
) -> Result<Vec<TemplateMatch>, VisionError> {
    let sat = GrayTemplateSat::new(haystack, roi)?;
    sat.match_top_k(template, min_score, max_peaks, min_sep_px, false)
}

/// 3-channel `BGR24` binary-masked Zero-mean Normalized Cross-Correlation matching OpenCV 4.10
/// `cv::matchTemplate(crop_bgr, tmpl_bgr, TM_CCOEFF_NORMED, mask=mask3)`.
///
/// Each channel is demeaned exclusively over masked pixels (`mask[i] != 0`) and normalized jointly
/// across all 3 channels. Degenerate (empty mask or zero variance) cases return `0.0` safely.
pub fn match_template_bgr_masked_ncc(
    haystack: &BgrImage,
    roi: RefRect,
    template: &BgrImage,
    mask: &[u8],
) -> Result<TemplateMatch, VisionError> {
    let Some((rx, ry, rw, rh)) = clamp_roi(haystack.width, haystack.height, roi) else {
        return Err(VisionError::InvalidRoi(format!(
            "rect ({}, {}, {}x{}) yields empty ROI inside {}x{}",
            roi.x, roi.y, roi.w, roi.h, haystack.width, haystack.height
        )));
    };

    let tw = template.width;
    let th = template.height;
    let expected_mask = (tw as usize) * (th as usize);
    if mask.len() != expected_mask {
        return Err(VisionError::InvalidImage(format!(
            "mask length {} does not match template {}x{} ({expected_mask})",
            mask.len(),
            tw,
            th
        )));
    }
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
    let h_stride = (haystack.width as usize) * 3;
    let rx_u = rx as usize;
    let ry_u = ry as usize;

    // Pack ROI tightly in interleaved BGR24 (for a single contiguous cross-channel dot product)
    // and build a single packed `[u64; 6]` 1D row prefix table (`[sb, sg, sr, sqb, sqg, sqr]`)
    // so each run endpoint touches 1 cache line instead of 6 while remaining overflow-free at
    // arbitrary ROI widths.
    let row_pf_w = rw_u + 1;
    let roi_stride = rw_u * 3;
    let t_stride = tw_u * 3;
    let mut roi_bgr = Vec::with_capacity(rh_u * roi_stride);
    let mut pf = vec![[0u64; 6]; rh_u * row_pf_w];

    for y in 0..rh_u {
        let row = &haystack.data[(ry_u + y) * h_stride + rx_u * 3..][..roi_stride];
        roi_bgr.extend_from_slice(row);
        let pf_base = y * row_pf_w;
        let mut acc = [0u64; 6];
        for (x, px) in row.chunks_exact(3).enumerate() {
            let (ub, ug, ur) = (u64::from(px[0]), u64::from(px[1]), u64::from(px[2]));
            acc[0] += ub;
            acc[1] += ug;
            acc[2] += ur;
            acc[3] += ub * ub;
            acc[4] += ug * ug;
            acc[5] += ur * ur;
            pf[pf_base + x + 1] = acc;
        }
    }

    // Build zero-masked interleaved template (`T_masked[i] = 0` where `mask[i] == 0`) so that
    // `Σ_{c, m!=0} T_c · I_c` is computed as a single contiguous interleaved BGR dot product
    // without per-channel de-interleaving, while exact horizontal runs query `ΣI` and `ΣI²`.
    #[derive(Clone, Copy)]
    struct Run {
        ty: usize,
        tx0: usize,
        len: usize,
    }
    let mut runs: Vec<Run> = Vec::new();
    let mut t_masked_bgr = vec![0u8; th_u * t_stride];
    let mut active_count = 0u64;
    let mut t_sum = [0u64; 3];
    let mut t_sq = [0u64; 3];

    for ty in 0..th_u {
        let mut tx = 0usize;
        while tx < tw_u {
            while tx < tw_u && mask[ty * tw_u + tx] == 0 {
                tx += 1;
            }
            if tx >= tw_u {
                break;
            }
            let tx0 = tx;
            while tx < tw_u && mask[ty * tw_u + tx] != 0 {
                let off = (ty * tw_u + tx) * 3;
                let b = template.data[off];
                let g = template.data[off + 1];
                let r = template.data[off + 2];
                t_masked_bgr[off] = b;
                t_masked_bgr[off + 1] = g;
                t_masked_bgr[off + 2] = r;
                t_sum[0] += u64::from(b);
                t_sum[1] += u64::from(g);
                t_sum[2] += u64::from(r);
                t_sq[0] += u64::from(b) * u64::from(b);
                t_sq[1] += u64::from(g) * u64::from(g);
                t_sq[2] += u64::from(r) * u64::from(r);
                active_count += 1;
                tx += 1;
            }
            runs.push(Run {
                ty,
                tx0,
                len: tx - tx0,
            });
        }
    }

    if active_count == 0 {
        return Ok(TemplateMatch {
            x: rx,
            y: ry,
            width: tw,
            height: th,
            score: 0.0,
        });
    }

    let mut t_nvar_sum = 0u128;
    for c in 0..3 {
        t_nvar_sum += exact_scaled_var_u128(active_count, t_sum[c], t_sq[c]);
    }
    if t_nvar_sum == 0 {
        return Ok(TemplateMatch {
            x: rx,
            y: ry,
            width: tw,
            height: th,
            score: 0.0,
        });
    }
    let t_nvar_f = t_nvar_sum as f64;

    let max_ox = rw_u - tw_u;
    let max_oy = rh_u - th_u;
    let mut best_ox = 0usize;
    let mut best_oy = 0usize;
    let mut best_score = f64::NEG_INFINITY;
    let total_template_bytes = th_u.saturating_mul(t_stride);
    let fast_u32_patch = total_template_bytes <= 65_535;
    let fast_u64 = active_count <= MAX_FAST_U64_PIXELS_3CH;

    for oy in 0..=max_oy {
        for ox in 0..=max_ox {
            let mut p_sum = [0u64; 3];
            let mut p_sq = [0u64; 3];
            for run in &runs {
                let pf_row = (oy + run.ty) * row_pf_w;
                let x0 = ox + run.tx0;
                let x1 = x0 + run.len;
                let a = pf[pf_row + x1];
                let b = pf[pf_row + x0];
                p_sum[0] += a[0] - b[0];
                p_sum[1] += a[1] - b[1];
                p_sum[2] += a[2] - b[2];
                p_sq[0] += a[3] - b[3];
                p_sq[1] += a[4] - b[4];
                p_sq[2] += a[5] - b[5];
            }

            let score = if fast_u64 {
                let p_nvar_sum = exact_scaled_var_u64(active_count, p_sum[0], p_sq[0])
                    + exact_scaled_var_u64(active_count, p_sum[1], p_sq[1])
                    + exact_scaled_var_u64(active_count, p_sum[2], p_sq[2]);
                if p_nvar_sum == 0 {
                    0.0
                } else {
                    let sum_ti_total = if fast_u32_patch {
                        let mut acc = [0u32; 8];
                        let mut rem = 0u32;
                        for ty in 0..th_u {
                            let h_slice = &roi_bgr[(oy + ty) * roi_stride + ox * 3..][..t_stride];
                            let t_slice = &t_masked_bgr[ty * t_stride..][..t_stride];
                            dot_u8_accum_u32(t_slice, h_slice, &mut acc, &mut rem);
                        }
                        u64::from(
                            acc[0]
                                + acc[1]
                                + acc[2]
                                + acc[3]
                                + acc[4]
                                + acc[5]
                                + acc[6]
                                + acc[7]
                                + rem,
                        )
                    } else {
                        let mut total = 0u64;
                        for ty in 0..th_u {
                            let h_slice = &roi_bgr[(oy + ty) * roi_stride + ox * 3..][..t_stride];
                            let t_slice = &t_masked_bgr[ty * t_stride..][..t_stride];
                            total += dot_u8_slice_u64(t_slice, h_slice);
                        }
                        total
                    };
                    let cross_sum =
                        t_sum[0] * p_sum[0] + t_sum[1] * p_sum[1] + t_sum[2] * p_sum[2];
                    let num_scaled = (active_count * sum_ti_total) as i64 - cross_sum as i64;
                    let denom = (t_nvar_f * (p_nvar_sum as f64)).sqrt();
                    if denom <= 0.0 || !denom.is_finite() {
                        0.0
                    } else {
                        ((num_scaled as f64) / denom).clamp(-1.0, 1.0)
                    }
                }
            } else {
                let p_nvar_sum = exact_scaled_var_u128(active_count, p_sum[0], p_sq[0])
                    + exact_scaled_var_u128(active_count, p_sum[1], p_sq[1])
                    + exact_scaled_var_u128(active_count, p_sum[2], p_sq[2]);
                if p_nvar_sum == 0 {
                    0.0
                } else {
                    let mut sum_ti_total = 0u64;
                    for ty in 0..th_u {
                        let h_slice = &roi_bgr[(oy + ty) * roi_stride + ox * 3..][..t_stride];
                        let t_slice = &t_masked_bgr[ty * t_stride..][..t_stride];
                        sum_ti_total += dot_u8_slice_u64(t_slice, h_slice);
                    }
                    let cross_sum = i128::from(t_sum[0]) * i128::from(p_sum[0])
                        + i128::from(t_sum[1]) * i128::from(p_sum[1])
                        + i128::from(t_sum[2]) * i128::from(p_sum[2]);
                    let num_scaled =
                        i128::from(active_count) * i128::from(sum_ti_total) - cross_sum;
                    let denom = (t_nvar_f * (p_nvar_sum as f64)).sqrt();
                    if denom <= 0.0 || !denom.is_finite() {
                        0.0
                    } else {
                        ((num_scaled as f64) / denom).clamp(-1.0, 1.0)
                    }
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

/// Evaluate 3-channel `BGR24` binary-masked `1.0 - TM_SQDIFF_NORMED` (WITHOUT demeaning) at exact
/// top-left location `(x, y)` in `haystack`, matching OpenCV 4.10:
/// `1.0 - matchTemplate(patch, template, TM_SQDIFF_NORMED, mask=mask3)[0, 0]`.
///
/// Returns `0.0` safely when the mask is empty or template/patch energy is near zero.
pub fn eval_bgr_masked_sqdiff_normed_at(
    haystack: &BgrImage,
    x: u32,
    y: u32,
    template: &BgrImage,
    mask: &[u8],
) -> Result<f64, VisionError> {
    let tw = template.width;
    let th = template.height;
    let expected_mask = (tw as usize) * (th as usize);
    if mask.len() != expected_mask {
        return Err(VisionError::InvalidImage(format!(
            "mask length {} does not match template {}x{} ({expected_mask})",
            mask.len(),
            tw,
            th
        )));
    }
    if x.saturating_add(tw) > haystack.width || y.saturating_add(th) > haystack.height {
        return Err(VisionError::InvalidRoi(format!(
            "patch ({x}, {y}, {tw}x{th}) exceeds haystack {}x{}",
            haystack.width, haystack.height
        )));
    }

    let tw_u = tw as usize;
    let th_u = th as usize;
    let h_stride = (haystack.width as usize) * 3;
    let x_u = x as usize;
    let y_u = y as usize;

    let mut sqdiff = 0u64;
    let mut t_energy = 0u64;
    let mut i_energy = 0u64;
    let mut active = 0usize;

    for ty in 0..th_u {
        let h_row = (y_u + ty) * h_stride + x_u * 3;
        for tx in 0..tw_u {
            let m_idx = ty * tw_u + tx;
            if mask[m_idx] != 0 {
                active += 1;
                let h_off = h_row + tx * 3;
                let t_off = m_idx * 3;
                for c in 0..3 {
                    let iv = i64::from(haystack.data[h_off + c]);
                    let tv = i64::from(template.data[t_off + c]);
                    let d = iv - tv;
                    sqdiff += (d * d) as u64;
                    t_energy += (tv * tv) as u64;
                    i_energy += (iv * iv) as u64;
                }
            }
        }
    }

    if active == 0 || t_energy == 0 || i_energy == 0 {
        return Ok(0.0);
    }
    let denom = ((t_energy as f64) * (i_energy as f64)).sqrt();
    if denom <= 1e-12 || !denom.is_finite() {
        return Ok(0.0);
    }
    let sim = 1.0 - (sqdiff as f64) / denom;
    Ok(if sim.is_finite() { sim } else { 0.0 })
}

/// Evaluate single-channel grayscale `TM_SQDIFF_NORMED` error (WITHOUT demeaning) at exact
/// top-left location `(x, y)` in `haystack`, matching OpenCV 4.10
/// `matchTemplate(patch, template, TM_SQDIFF_NORMED)[0, 0]`.
///
/// Lower is better (`0.0` = identical); returns `1.0` when energy is degenerate.
pub fn eval_gray_sqdiff_normed_at(
    haystack: &GrayImage,
    x: u32,
    y: u32,
    template: &GrayImage,
) -> Result<f64, VisionError> {
    let tw = template.width;
    let th = template.height;
    if x.saturating_add(tw) > haystack.width || y.saturating_add(th) > haystack.height {
        return Err(VisionError::InvalidRoi(format!(
            "patch ({x}, {y}, {tw}x{th}) exceeds haystack {}x{}",
            haystack.width, haystack.height
        )));
    }

    let tw_u = tw as usize;
    let th_u = th as usize;
    let h_stride = haystack.width as usize;
    let x_u = x as usize;
    let y_u = y as usize;

    let mut sqdiff = 0u64;
    let mut t_energy = 0u64;
    let mut i_energy = 0u64;

    for ty in 0..th_u {
        let h_slice = &haystack.data[(y_u + ty) * h_stride + x_u..][..tw_u];
        let t_slice = &template.data[ty * tw_u..][..tw_u];
        for k in 0..tw_u {
            let iv = i64::from(h_slice[k]);
            let tv = i64::from(t_slice[k]);
            let d = iv - tv;
            sqdiff += (d * d) as u64;
            t_energy += (tv * tv) as u64;
            i_energy += (iv * iv) as u64;
        }
    }

    if t_energy == 0 || i_energy == 0 {
        return Ok(1.0);
    }
    let denom = ((t_energy as f64) * (i_energy as f64)).sqrt();
    if denom <= 1e-12 || !denom.is_finite() {
        return Ok(1.0);
    }
    let err = (sqdiff as f64) / denom;
    Ok(if err.is_finite() { err } else { 1.0 })
}

/// Single-channel grayscale binary-masked Zero-mean Normalized Cross-Correlation matching
/// OpenCV 4.10 `cv::matchTemplate(crop_gray, tmpl_gray, TM_CCOEFF_NORMED, mask=alpha)`.
///
/// Degenerate (empty mask or zero variance) cases return `0.0` safely.
pub fn match_template_gray_masked_ncc(
    haystack: &GrayImage,
    roi: RefRect,
    template: &GrayImage,
    mask: &[u8],
) -> Result<TemplateMatch, VisionError> {
    let Some((rx, ry, rw, rh)) = clamp_roi(haystack.width, haystack.height, roi) else {
        return Err(VisionError::InvalidRoi(format!(
            "rect ({}, {}, {}x{}) yields empty ROI inside {}x{}",
            roi.x, roi.y, roi.w, roi.h, haystack.width, haystack.height
        )));
    };

    let tw = template.width;
    let th = template.height;
    let expected_mask = (tw as usize) * (th as usize);
    if mask.len() != expected_mask {
        return Err(VisionError::InvalidImage(format!(
            "mask length {} does not match template {}x{} ({expected_mask})",
            mask.len(),
            tw,
            th
        )));
    }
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
    let h_stride = haystack.width as usize;
    let rx_u = rx as usize;
    let ry_u = ry as usize;

    let mut active: Vec<(usize, u8)> = Vec::with_capacity(expected_mask);
    let mut t_sum = 0u64;
    let mut t_sq = 0u64;

    for ty in 0..th_u {
        for tx in 0..tw_u {
            let m_idx = ty * tw_u + tx;
            if mask[m_idx] != 0 {
                let tv = template.data[m_idx];
                active.push((ty * h_stride + tx, tv));
                let u = u64::from(tv);
                t_sum += u;
                t_sq += u * u;
            }
        }
    }

    let active_count = active.len() as u64;
    if active_count == 0 {
        return Ok(TemplateMatch {
            x: rx,
            y: ry,
            width: tw,
            height: th,
            score: 0.0,
        });
    }

    let t_nvar = exact_scaled_var_u128(active_count, t_sum, t_sq);
    if t_nvar == 0 {
        return Ok(TemplateMatch {
            x: rx,
            y: ry,
            width: tw,
            height: th,
            score: 0.0,
        });
    }
    let t_nvar_f = t_nvar as f64;

    let max_ox = rw_u - tw_u;
    let max_oy = rh_u - th_u;
    let mut best_ox = 0usize;
    let mut best_oy = 0usize;
    let mut best_score = f64::NEG_INFINITY;
    let fast_u64 = active_count <= MAX_FAST_U64_PIXELS_1CH;

    for oy in 0..=max_oy {
        let row_base = (ry_u + oy) * h_stride;
        for ox in 0..=max_ox {
            let base = row_base + rx_u + ox;
            let mut p_sum = 0u64;
            let mut p_sq = 0u64;
            let mut sum_ti = 0u64;

            for &(rel_off, tv) in &active {
                let iv = u64::from(haystack.data[base + rel_off]);
                p_sum += iv;
                p_sq += iv * iv;
                sum_ti += u64::from(tv) * iv;
            }

            let score = if fast_u64 {
                let p_nvar = exact_scaled_var_u64(active_count, p_sum, p_sq);
                if p_nvar == 0 {
                    0.0
                } else {
                    let num_scaled =
                        (active_count * sum_ti) as i64 - (t_sum * p_sum) as i64;
                    let denom = (t_nvar_f * (p_nvar as f64)).sqrt();
                    if denom <= 0.0 || !denom.is_finite() {
                        0.0
                    } else {
                        ((num_scaled as f64) / denom).clamp(-1.0, 1.0)
                    }
                }
            } else {
                let p_nvar = exact_scaled_var_u128(active_count, p_sum, p_sq);
                if p_nvar == 0 {
                    0.0
                } else {
                    let num_scaled = i128::from(active_count) * i128::from(sum_ti)
                        - i128::from(t_sum) * i128::from(p_sum);
                    let denom = (t_nvar_f * (p_nvar as f64)).sqrt();
                    if denom <= 0.0 || !denom.is_finite() {
                        0.0
                    } else {
                        ((num_scaled as f64) / denom).clamp(-1.0, 1.0)
                    }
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

/// Zero out pixels falling inside canonical `UID_MASK_REF_RECT` (`1120, 692, 160×28`) on a
/// `1280×720` working-copy `BgrImage`.
///
/// Ensures live WGC frames (where the player UID is visible) and UID-masked replay recordings
/// score identically on HUD ROIs that overlap the bottom-right UID corner (`ROD_ACTION_ROI`,
/// `ROD_ACTION_ACTIVE_ROI`, `SPRINT_GLOW_ROI`).
pub fn mask_uid_in_720_bgr(img: &mut BgrImage) {
    let full = RefRect::new(0, 0, img.width(), img.height());
    mask_uid_in_720_crop(img, full);
}

/// Zero out pixels in a `1280×720` ROI crop whose canonical 720p coordinates intersect
/// `UID_MASK_REF_RECT` (`1120, 692, 160×28`).
///
/// `roi.x`/`roi.y` specify the top-left origin of `crop` in `1280×720` coordinates; bounds are
/// clamped against `crop.width()` and `crop.height()` so out-of-range ROIs never panic.
pub fn mask_uid_in_720_crop(crop: &mut BgrImage, roi: RefRect) {
    let uid = UID_MASK_REF_RECT;
    let uid_x0 = uid.x;
    let uid_y0 = uid.y;
    let uid_x1 = uid.x.saturating_add(uid.w);
    let uid_y1 = uid.y.saturating_add(uid.h);

    let crop_x0 = roi.x;
    let crop_y0 = roi.y;
    let crop_x1 = roi.x.saturating_add(crop.width());
    let crop_y1 = roi.y.saturating_add(crop.height());

    let ix0 = crop_x0.max(uid_x0);
    let iy0 = crop_y0.max(uid_y0);
    let ix1 = crop_x1.min(uid_x1);
    let iy1 = crop_y1.min(uid_y1);

    if ix1 <= ix0 || iy1 <= iy0 {
        return;
    }

    let local_x0 = (ix0 - crop_x0) as usize;
    let local_y0 = (iy0 - crop_y0) as usize;
    let local_x1 = (ix1 - crop_x0) as usize;
    let local_y1 = (iy1 - crop_y0) as usize;
    let stride = (crop.width() as usize) * 3;
    let data = crop.data_mut();

    for y in local_y0..local_y1 {
        let row_start = y * stride;
        data[row_start + local_x0 * 3..row_start + local_x1 * 3].fill(0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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

    #[test]
    fn gray_image_bt601_and_frame_view_lazy_gray_cache() {
        // Pure primary colors & achromatic check against OpenCV BT.601 15-bit coefficients.
        assert_eq!(bgr_pixel_to_gray(0, 0, 0), 0);
        assert_eq!(bgr_pixel_to_gray(255, 255, 255), 255);
        assert_eq!(bgr_pixel_to_gray(128, 128, 128), 128);
        assert_eq!(bgr_pixel_to_gray(255, 0, 0), 29); // 0.114 * 255 = 29.07
        assert_eq!(bgr_pixel_to_gray(0, 255, 0), 150); // 0.587 * 255 = 149.685
        assert_eq!(bgr_pixel_to_gray(0, 0, 255), 76); // 0.299 * 255 = 76.245

        let mut frame = make_test_frame(REF_WIDTH, REF_HEIGHT, vec![0u8; (REF_WIDTH * REF_HEIGHT * 3) as usize]);
        for px in frame.bgr.chunks_exact_mut(3) {
            px[0] = 40;
            px[1] = 150;
            px[2] = 220;
        }
        let expected_g = bgr_pixel_to_gray(40, 150, 220);

        let view = FrameView::new(&frame).unwrap();
        assert!(!view.has_cached_720());
        assert!(!view.has_cached_720_gray());

        let g1 = view.as_720_gray().unwrap();
        assert!(view.has_cached_720_gray());
        // Native 720p gray computation should not allocate a redundant Frame720 BGR copy.
        assert!(!view.has_cached_720());
        assert_eq!((g1.width(), g1.height()), (REF_WIDTH, REF_HEIGHT));
        assert_eq!(g1.pixel(640, 360), Some(expected_g));

        let g2 = view.as_720_gray().unwrap();
        assert!(std::ptr::eq(g1.data().as_ptr(), g2.data().as_ptr()));

        let crop = g1.crop_roi(RefRect::new(10, 20, 32, 16)).unwrap();
        assert_eq!((crop.width(), crop.height()), (32, 16));
        assert_eq!(crop.pixel(0, 0), Some(expected_g));
        assert!(matches!(
            g1.crop_roi(RefRect::new(2000, 0, 10, 10)),
            Err(VisionError::InvalidRoi(_))
        ));
    }

    #[test]
    fn resize_bgr_area_handles_exact_3_to_2_general_downscale_and_upscale_fallback() {
        // 1. Exact 3:2 block test (3x3 -> 2x2): checkerboard where box-area averages strictly.
        let mut blk = vec![0u8; 3 * 3 * 3];
        // Set center pixel (1,1) to [90, 180, 225]; all others 0.
        // Expected 2x2 outputs: each corner gets weight 1/9 -> [10, 20, 25].
        let c_idx = (1 * 3 + 1) * 3;
        blk[c_idx] = 90;
        blk[c_idx + 1] = 180;
        blk[c_idx + 2] = 225;
        let out_3_2 = resize_bgr_area(&blk, 3, 3, 2, 2).unwrap();
        assert_eq!((out_3_2.width(), out_3_2.height()), (2, 2));
        for y in 0..2 {
            for x in 0..2 {
                assert_eq!(out_3_2.pixel(x, y), Some([10, 20, 25]));
            }
        }

        // 2. General 2:1 downscale (4x4 -> 2x2)
        let mut src_4 = vec![0u8; 4 * 4 * 3];
        for y in 0..4 {
            for x in 0..4 {
                let i = (y * 4 + x) * 3;
                let v = if x < 2 { 40 } else { 200 };
                src_4[i] = v;
                src_4[i + 1] = v;
                src_4[i + 2] = v;
            }
        }
        let out_2_1 = resize_bgr_area(&src_4, 4, 4, 2, 2).unwrap();
        assert_eq!(out_2_1.pixel(0, 0), Some([40, 40, 40]));
        assert_eq!(out_2_1.pixel(1, 0), Some([200, 200, 200]));

        // 3. Upscale falls back cleanly to bilinear resize_bgr.
        let up = resize_bgr_area(out_2_1.data(), 2, 2, 4, 4).unwrap();
        let bil = resize_bgr(out_2_1.data(), 2, 2, 4, 4).unwrap();
        assert_eq!(up, bil);
    }

    #[test]
    fn gray_and_masked_template_matchers_find_exact_target_and_stay_finite() {
        // Textured 80x60 BGR haystack + corresponding Gray haystack.
        let (hw, hh) = (80u32, 60u32);
        let mut hay_bgr = BgrImage::filled(hw, hh, [0, 0, 0]).unwrap();
        for y in 0..hh {
            for x in 0..hw {
                hay_bgr.set_pixel(
                    x,
                    y,
                    [
                        ((x * 11 + y * 5) % 190) as u8,
                        ((x * 7 + y * 13) % 190) as u8,
                        ((x * 3 + y * 17) % 190) as u8,
                    ],
                );
            }
        }

        // Build a 14x10 RGBA-like template with a cross-shaped binary mask.
        let (tw, th) = (14u32, 10u32);
        let mut tmpl_bgr = BgrImage::filled(tw, th, [0, 0, 0]).unwrap();
        let mut mask = vec![0u8; (tw * th) as usize];
        for y in 0..th {
            for x in 0..tw {
                let inside = (x >= 2 && x < tw - 2) && (y >= 1 && y < th - 1);
                let px = [
                    ((x * 19 + y * 31) % 240 + 10) as u8,
                    ((x * 23 + y * 17) % 240 + 10) as u8,
                    ((x * 29 + y * 11) % 240 + 10) as u8,
                ];
                tmpl_bgr.set_pixel(x, y, px);
                if inside {
                    mask[(y * tw + x) as usize] = 1;
                    // Paste ONLY masked pixels into haystack at (33, 22); outside stays background.
                    hay_bgr.set_pixel(33 + x, 22 + y, px);
                }
            }
        }
        let hay_gray = GrayImage::from_bgr(&hay_bgr);
        let tmpl_gray = GrayImage::from_bgr(&tmpl_bgr);
        let roi = RefRect::new(10, 10, 60, 40);

        let bgr_m = match_template_bgr_masked_ncc(&hay_bgr, roi, &tmpl_bgr, &mask).unwrap();
        assert_eq!((bgr_m.x, bgr_m.y), (33, 22));
        assert!(bgr_m.score > 0.999, "got {}", bgr_m.score);

        let sq_sim = eval_bgr_masked_sqdiff_normed_at(&hay_bgr, 33, 22, &tmpl_bgr, &mask).unwrap();
        assert!(sq_sim > 0.999, "got {sq_sim}");

        let gray_m = match_template_gray_masked_ncc(&hay_gray, roi, &tmpl_gray, &mask).unwrap();
        assert_eq!((gray_m.x, gray_m.y), (33, 22));
        assert!(gray_m.score > 0.999, "got {}", gray_m.score);

        // Full unmasked gray match when pasting full rectangle at (15, 14).
        let mut hay_full = hay_gray.clone();
        for y in 0..th {
            for x in 0..tw {
                hay_full.set_pixel(15 + x, 14 + y, tmpl_gray.pixel(x, y).unwrap());
            }
        }
        let full_m = match_template_gray_ncc(&hay_full, roi, &tmpl_gray).unwrap();
        assert_eq!((full_m.x, full_m.y), (15, 14));
        assert!(full_m.score > 0.999, "got {}", full_m.score);
        let sq_err = eval_gray_sqdiff_normed_at(&hay_full, 15, 14, &tmpl_gray).unwrap();
        assert!(sq_err < 1e-9, "got {sq_err}");

        // Degenerate zero mask and flat images never produce NaN/inf.
        let zero_mask = vec![0u8; (tw * th) as usize];
        assert_eq!(
            match_template_bgr_masked_ncc(&hay_bgr, roi, &tmpl_bgr, &zero_mask)
                .unwrap()
                .score,
            0.0
        );
        assert_eq!(
            eval_bgr_masked_sqdiff_normed_at(&hay_bgr, 33, 22, &tmpl_bgr, &zero_mask).unwrap(),
            0.0
        );
        assert_eq!(
            match_template_gray_masked_ncc(&hay_gray, roi, &tmpl_gray, &zero_mask)
                .unwrap()
                .score,
            0.0
        );
        let flat_gray = GrayImage::filled(hw, hh, 88).unwrap();
        assert_eq!(
            match_template_gray_ncc(&flat_gray, roi, &tmpl_gray)
                .unwrap()
                .score,
            0.0
        );

        // In-memory RGBA PNG bytes decoding preserves binary alpha mask and swaps RGB->BGR.
        let mut png_bytes = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut png_bytes, 2, 1);
            enc.set_color(png::ColorType::Rgba);
            enc.set_depth(png::BitDepth::Eight);
            let mut w = enc.write_header().unwrap();
            w.write_image_data(&[10, 20, 30, 0, 200, 150, 100, 255]).unwrap();
        }
        let decoded = load_template_rgba_bytes(&png_bytes).unwrap();
        assert_eq!((decoded.width(), decoded.height()), (2, 1));
        assert_eq!(decoded.mask, vec![0, 1]);
        assert_eq!(decoded.bgr.pixel(0, 0), Some([30, 20, 10]));
        assert_eq!(decoded.bgr.pixel(1, 0), Some([100, 150, 200]));
        assert_eq!(decoded.gray.pixel(1, 0), Some(bgr_pixel_to_gray(100, 150, 200)));
    }

    #[test]
    fn bgr_masked_ncc_wide_single_row_and_wide_template_no_overflow() {
        // R4 regression: single-row ROI wider than 66,052 all-white pixels would overflow `u32`
        // prefix sums of squares (`66_052 * 255^2 > u32::MAX`) and exceed `dot_u8_slice`'s 65,535
        // byte limit.
        let hay_w = 68_000u32;
        let tmpl_w = 66_500u32;
        let embed_x = 777u32;

        let mut hay = BgrImage::filled(hay_w, 1, [255, 255, 255]).unwrap();
        let mut tmpl = BgrImage::filled(tmpl_w, 1, [255, 255, 255]).unwrap();
        for x in 0..tmpl_w {
            if x % 3 == 0 {
                let px = [80, 140, 210];
                tmpl.set_pixel(x, 0, px);
                hay.set_pixel(embed_x + x, 0, px);
            } else {
                hay.set_pixel(embed_x + x, 0, [255, 255, 255]);
            }
        }
        // Keep a single contiguous active run of length 66,500 (> 65,535).
        let mask = vec![1u8; tmpl_w as usize];
        let m = match_template_bgr_masked_ncc(&hay, RefRect::new(0, 0, hay_w, 1), &tmpl, &mask)
            .expect("wide single-row masked match must not overflow");
        assert_eq!((m.x, m.y), (embed_x, 0));
        assert!(m.score > 0.999, "expected ~1.0 score, got {}", m.score);
    }

    #[test]
    fn constant_167x6_all_white_template_and_patch_return_exact_zero() {
        // R5 regression: 167*6 = 1,002 all-255 pixels produce floating-point variance residual
        // ~7.45e-9 under `sum_sq - sum^2 * inv_n`; exact integer check must return strictly 0.0.
        let (tw, th) = (167u32, 6u32);
        let const_gray = GrayImage::filled(tw, th, 255).unwrap();
        let const_bgr = BgrImage::filled(tw, th, [255, 255, 255]).unwrap();
        let hay_const_gray = GrayImage::filled(200, 12, 255).unwrap();
        let hay_const_bgr = BgrImage::filled(200, 12, [255, 255, 255]).unwrap();

        let mut non_const_gray = const_gray.clone();
        non_const_gray.set_pixel(0, 0, 100);
        let mut non_const_bgr = const_bgr.clone();
        non_const_bgr.set_pixel(0, 0, [100, 100, 100]);

        let full_mask = vec![1u8; (tw * th) as usize];
        let roi = RefRect::new(0, 0, 200, 12);

        // Constant template against constant haystack -> 0.0 across all 4 NCC matchers.
        assert_eq!(
            match_template_gray_ncc(&hay_const_gray, roi, &const_gray)
                .unwrap()
                .score,
            0.0
        );
        assert_eq!(
            match_template_ncc(&hay_const_bgr, roi, &const_bgr)
                .unwrap()
                .score,
            0.0
        );
        assert_eq!(
            match_template_gray_masked_ncc(&hay_const_gray, roi, &const_gray, &full_mask)
                .unwrap()
                .score,
            0.0
        );
        assert_eq!(
            match_template_bgr_masked_ncc(&hay_const_bgr, roi, &const_bgr, &full_mask)
                .unwrap()
                .score,
            0.0
        );

        // Non-constant template against constant all-255 haystack -> 0.0 across all 4 NCC matchers.
        assert_eq!(
            match_template_gray_ncc(&hay_const_gray, roi, &non_const_gray)
                .unwrap()
                .score,
            0.0
        );
        assert_eq!(
            match_template_ncc(&hay_const_bgr, roi, &non_const_bgr)
                .unwrap()
                .score,
            0.0
        );
        assert_eq!(
            match_template_gray_masked_ncc(&hay_const_gray, roi, &non_const_gray, &full_mask)
                .unwrap()
                .score,
            0.0
        );
        assert_eq!(
            match_template_bgr_masked_ncc(&hay_const_bgr, roi, &non_const_bgr, &full_mask)
                .unwrap()
                .score,
            0.0
        );

        // Partial mask selecting exactly 1,002 all-255 pixels inside a larger 200x8 template.
        let mut padded_gray = GrayImage::filled(200, 8, 12).unwrap();
        let mut padded_bgr = BgrImage::filled(200, 8, [12, 34, 56]).unwrap();
        let mut partial_mask = vec![0u8; 200 * 8];
        for y in 0..th {
            for x in 0..tw {
                padded_gray.set_pixel(x, y, 255);
                padded_bgr.set_pixel(x, y, [255, 255, 255]);
                partial_mask[(y * 200 + x) as usize] = 1;
            }
        }
        assert_eq!(
            match_template_gray_masked_ncc(&hay_const_gray, roi, &padded_gray, &partial_mask)
                .unwrap()
                .score,
            0.0
        );
        assert_eq!(
            match_template_bgr_masked_ncc(&hay_const_bgr, roi, &padded_bgr, &partial_mask)
                .unwrap()
                .score,
            0.0
        );
    }

    #[test]
    fn mask_uid_in_720_bgr_and_crop_cover_full_partial_and_disjoint_rois() {
        let count_zero_pixels = |img: &BgrImage| -> usize {
            img.data()
                .chunks_exact(3)
                .filter(|px| px == &[0, 0, 0])
                .count()
        };

        // 1. Full 1280x720 working copy: masks exact 160x28 = 4480 UID pixels only.
        let mut full = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [111, 122, 133]).unwrap();
        mask_uid_in_720_bgr(&mut full);
        assert_eq!(
            count_zero_pixels(&full),
            (UID_MASK_REF_RECT.w * UID_MASK_REF_RECT.h) as usize
        );
        assert_eq!(full.pixel(1119, 692), Some([111, 122, 133]));
        assert_eq!(full.pixel(1120, 691), Some([111, 122, 133]));
        assert_eq!(full.pixel(1120, 692), Some([0, 0, 0]));
        assert_eq!(full.pixel(1279, 719), Some([0, 0, 0]));

        // 2. Full overlap (ROI completely inside UID_MASK_REF_RECT).
        let full_overlap_roi = RefRect::new(1140, 695, 100, 20);
        let mut full_overlap_crop = BgrImage::filled(100, 20, [90, 100, 110]).unwrap();
        mask_uid_in_720_crop(&mut full_overlap_crop, full_overlap_roi);
        assert_eq!(count_zero_pixels(&full_overlap_crop), 100 * 20);

        // 3. Partial overlap with real fishing HUD ROIs:
        //    - ROD_ACTION_ROI = (1104, 598, 108, 114) -> overlaps [1120..1212) x [692..712) = 92x20
        //    - ROD_ACTION_ACTIVE_ROI = (1176, 598, 90, 114) -> overlaps [1176..1266) x [692..712) = 90x20
        //    - SPRINT_GLOW_ROI = (1205, 655, 43, 40) -> overlaps [1205..1248) x [692..695) = 43x3
        let rod_action_roi = RefRect::new(1104, 598, 108, 114);
        let rod_active_roi = RefRect::new(1176, 598, 90, 114);
        let sprint_glow_roi = RefRect::new(1205, 655, 43, 40);

        for (roi, expected_zeroed) in [
            (rod_action_roi, 92 * 20),
            (rod_active_roi, 90 * 20),
            (sprint_glow_roi, 43 * 3),
        ] {
            let mut crop = BgrImage::filled(roi.w, roi.h, [111, 122, 133]).unwrap();
            mask_uid_in_720_crop(&mut crop, roi);
            assert_eq!(count_zero_pixels(&crop), expected_zeroed);

            // Must be bit-for-bit identical to cropping the already-masked 720p full frame.
            let from_full = crop_roi(&full, roi).unwrap();
            assert_eq!(crop, from_full);
        }

        // Verify exact boundary pixel on ROD_ACTION_ROI (local x=16 -> global 1120, local y=94 -> global 692).
        let mut rod_crop = BgrImage::filled(108, 114, [77, 88, 99]).unwrap();
        mask_uid_in_720_crop(&mut rod_crop, rod_action_roi);
        assert_eq!(rod_crop.pixel(15, 94), Some([77, 88, 99]));
        assert_eq!(rod_crop.pixel(16, 93), Some([77, 88, 99]));
        assert_eq!(rod_crop.pixel(16, 94), Some([0, 0, 0]));
        assert_eq!(rod_crop.pixel(107, 113), Some([0, 0, 0]));

        // 4. Disjoint ROI: zero pixels modified.
        let disjoint_roi = RefRect::new(100, 100, 120, 80);
        let mut disjoint_crop = BgrImage::filled(120, 80, [42, 43, 44]).unwrap();
        mask_uid_in_720_crop(&mut disjoint_crop, disjoint_roi);
        assert_eq!(count_zero_pixels(&disjoint_crop), 0);
    }

    #[test]
    fn gray_template_sat_matches_exact_and_preserves_faint_bright_water_bobber() {
        // Synthetic faint white bobber ring on bright-water high-pass (background = 0, ring = 14
        // over ~16% of a 24x24 patch -> mean ~= 2.24, std ~= 5.1): must NOT be pruned by
        // `prune_flat_hp = true`, and must match exact `match_template_gray_ncc` score/location.
        let mut tpl_data = vec![0u8; 24 * 24];
        for y in 0..24 {
            for x in 0..24 {
                let dx = x as f64 - 11.5;
                let dy = y as f64 - 11.5;
                let r = (dx * dx + dy * dy).sqrt();
                if (7.5..=9.2).contains(&r) {
                    tpl_data[y * 24 + x] = 200;
                }
            }
        }
        let tpl = GrayImage::new(24, 24, tpl_data.clone()).unwrap();

        let mut hay_data = vec![0u8; 160 * 120];
        for y in 0..24 {
            for x in 0..24 {
                // Very faint bright-water signal (0 or 14, mean ~ 2.24)
                hay_data[(40 + y) * 160 + (60 + x)] = if tpl_data[y * 24 + x] > 0 { 14 } else { 0 };
            }
        }
        let hay = GrayImage::new(160, 120, hay_data).unwrap();
        let roi = RefRect::new(0, 0, 160, 120);

        let exact = match_template_gray_ncc(&hay, roi, &tpl).unwrap();
        let sat = GrayTemplateSat::new(&hay, roi).unwrap();
        let fast_best = sat.match_best(&tpl, true).unwrap();
        let fast_topk = sat.match_top_k(&tpl, 0.50, 4, 16, true).unwrap();

        assert_eq!((fast_best.x, fast_best.y), (60, 40));
        assert_eq!((fast_best.x, fast_best.y), (exact.x, exact.y));
        assert!(
            (fast_best.score - exact.score).abs() < 1e-6 && fast_best.score > 0.99,
            "faint bright-water bobber must not be pruned: fast={fast_best:?}, exact={exact:?}"
        );
        assert_eq!(fast_topk.len(), 1);
        assert_eq!((fast_topk[0].x, fast_topk[0].y), (60, 40));
    }
}

//! Pure Rust Stage 2 computer-vision operators aligned with OpenCV 4.10.
//!
//! Zero OpenCV / C / C++ bindings. The only external numerical crate used here is
//! pure-Rust `rustfft` (for 2D phase correlation).
//!
//! Provides 9 operator groups:
//! 1. Exact OpenCV `INTER_NEAREST` scaling (`resize_mask_nearest`, `resize_bgr_nearest`)
//! 2. 8U CIELAB conversion (`bgr_pixel_to_lab_u8`, `bgr_to_lab_u8`)
//! 3. Exact OpenCV elliptical/rectangular structuring elements & binary/grayscale morphology
//!    (`morph_ellipse_kernel`, `erode_u8`, `dilate_u8`, `morph_open_u8`, `morph_close_u8`,
//!    `morph_tophat_u8`, `morph_open_rect_u8`, `morph_tophat_rect_u8`)
//! 4. Exact OpenCV Chamfer L2 distance transforms (`distance_transform_l2_3x3`,
//!    `distance_transform_l2_5x5`)
//! 5. Deterministic 8-connected component labeling & statistics (`connected_components_8`)
//! 6. `rustfft`-backed 2D Hann-windowed phase correlation (`create_hanning_window`,
//!    `phase_correlate_hann`)
//! 7. Deterministic Hough + collinear pixel-walking line segment extraction
//!    (`detect_line_segments`)
//! 8. Class-agnostic bounding box NMS (`nms_boxes`)
//! 9. Integral-image `BORDER_REFLECT_101` box blur (`box_blur_u8`) and numerically stable
//!    softmax / argmax (`softmax_1d`, `softmax_chw`, `softmax_chw_class`, `argmax_chw`)

use crate::vision::cv::BgrImage;
use crate::vision::VisionError;
use rustfft::{num_complex::Complex, FftPlanner};
use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::HashMap;
use std::f64::consts::PI;
use std::sync::OnceLock;

// ---------------------------------------------------------------------------
// Internal validation & allocation-budget helpers
// ---------------------------------------------------------------------------

/// Upper bound (256 MiB) for any single allocated image, kernel, or scratch buffer.
/// Guaranteed `<= isize::MAX` on both 32-bit and 64-bit targets to prevent OOM/capacity panics.
const MAX_ALLOC_BYTES: usize = 256 * 1024 * 1024;
const MAX_KERNEL_ELEMS: usize = 16 * 1024 * 1024;
const MAX_HOUGH_THETA_STEPS: usize = 4096;
/// Capped so worst-case `candidates: Vec<(u32, usize, usize)>` (24 B/entry on 64-bit) stays
/// well below `MAX_ALLOC_BYTES` (`4M * 24 B = 96 MiB`), while still covering 1280x720 at
/// sub-degree resolution by >7x.
const MAX_HOUGH_ACCUM_CELLS: usize = 4_000_000;
const MAX_HOUGH_HALF_BAND: i32 = 64;

fn checked_alloc_len(count: usize, elem_size: usize, label: &str) -> Result<usize, VisionError> {
    let bytes = count.checked_mul(elem_size).ok_or_else(|| {
        VisionError::InvalidImage(format!("{label} allocation size overflows usize"))
    })?;
    if bytes > MAX_ALLOC_BYTES || bytes > (isize::MAX as usize) {
        return Err(VisionError::InvalidImage(format!(
            "{label} allocation ({bytes} bytes) exceeds maximum limit ({MAX_ALLOC_BYTES} bytes)"
        )));
    }
    Ok(count)
}

fn checked_plane_len_for<T>(width: u32, height: u32) -> Result<usize, VisionError> {
    if width == 0 || height == 0 {
        return Err(VisionError::InvalidImage(format!(
            "image dimensions must be non-zero (got {width}x{height})"
        )));
    }
    let pixels = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| {
            VisionError::InvalidImage(format!("image dimensions {width}x{height} overflow usize"))
        })?;
    checked_alloc_len(pixels, std::mem::size_of::<T>(), "image plane")
}

fn checked_kernel_len(width: u32, height: u32) -> Result<usize, VisionError> {
    if width == 0 || height == 0 {
        return Err(VisionError::InvalidParameter(format!(
            "kernel dimensions must be non-zero (got {width}x{height})"
        )));
    }
    let elems = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| {
            VisionError::InvalidParameter(format!(
                "kernel dimensions {width}x{height} overflow usize"
            ))
        })?;
    if elems > MAX_KERNEL_ELEMS || elems > (isize::MAX as usize) {
        return Err(VisionError::InvalidParameter(format!(
            "kernel {width}x{height} ({elems} elements) exceeds limit ({MAX_KERNEL_ELEMS})"
        )));
    }
    Ok(elems)
}

fn validate_u8_plane(data: &[u8], width: u32, height: u32) -> Result<usize, VisionError> {
    let expected = checked_plane_len_for::<u8>(width, height)?;
    if data.len() != expected {
        return Err(VisionError::InvalidImage(format!(
            "plane buffer length {} does not match {}x{} ({expected})",
            data.len(),
            width,
            height
        )));
    }
    Ok(expected)
}

fn validate_f32_plane(data: &[f32], width: u32, height: u32) -> Result<usize, VisionError> {
    let expected = checked_plane_len_for::<f32>(width, height)?;
    if data.len() != expected {
        return Err(VisionError::InvalidImage(format!(
            "f32 plane buffer length {} does not match {}x{} ({expected})",
            data.len(),
            width,
            height
        )));
    }
    Ok(expected)
}

// ===========================================================================
// 1. OpenCV Exact INTER_NEAREST Resizing
// ===========================================================================

/// Resize a single-channel `u8` mask using OpenCV 4.10's exact `INTER_NEAREST` coordinate
/// mapping `floor(dst_coord * src_len / dst_len)` (not pixel-center mapping).
pub fn resize_mask_nearest(
    mask: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> Result<Vec<u8>, VisionError> {
    validate_u8_plane(mask, src_w, src_h)?;
    let dst_len = checked_plane_len_for::<u8>(dst_w, dst_h)?;
    checked_alloc_len(dst_w as usize, std::mem::size_of::<usize>(), "resize x_map")?;
    if src_w == dst_w && src_h == dst_h {
        return Ok(mask.to_vec());
    }

    let sw = src_w as u64;
    let sh = src_h as u64;
    let dw = dst_w as u64;
    let dh = dst_h as u64;
    let sw_usize = src_w as usize;
    let dw_usize = dst_w as usize;

    let mut x_map = Vec::with_capacity(dw_usize);
    for x in 0..dw {
        x_map.push(((x * sw) / dw) as usize);
    }

    let mut out = vec![0u8; dst_len];
    for y in 0..dh {
        let sy = ((y * sh) / dh) as usize;
        let src_row = &mask[sy * sw_usize..(sy + 1) * sw_usize];
        let dst_row = &mut out[(y as usize) * dw_usize..(y as usize + 1) * dw_usize];
        for (dst_px, &sx) in dst_row.iter_mut().zip(x_map.iter()) {
            *dst_px = src_row[sx];
        }
    }
    Ok(out)
}

/// Resize a `BgrImage` using OpenCV 4.10's exact `INTER_NEAREST` coordinate mapping
/// `floor(dst_coord * src_len / dst_len)`.
pub fn resize_bgr_nearest(
    src: &BgrImage,
    dst_w: u32,
    dst_h: u32,
) -> Result<BgrImage, VisionError> {
    let dst_pixels = checked_plane_len_for::<[u8; 3]>(dst_w, dst_h)?;
    checked_alloc_len(
        dst_w as usize,
        std::mem::size_of::<usize>(),
        "resize_bgr x_map",
    )?;
    let dst_bytes = dst_pixels * 3;
    if src.width() == dst_w && src.height() == dst_h {
        return Ok(src.clone());
    }

    let sw = src.width() as u64;
    let sh = src.height() as u64;
    let dw = dst_w as u64;
    let dh = dst_h as u64;
    let src_stride = (src.width() as usize) * 3;
    let dst_stride = (dst_w as usize) * 3;

    let mut x_byte_map = Vec::with_capacity(dst_w as usize);
    for x in 0..dw {
        x_byte_map.push((((x * sw) / dw) as usize) * 3);
    }

    let src_data = src.data();
    let mut out = vec![0u8; dst_bytes];
    for y in 0..dh {
        let sy = ((y * sh) / dh) as usize;
        let src_row = &src_data[sy * src_stride..(sy + 1) * src_stride];
        let dst_row = &mut out[(y as usize) * dst_stride..(y as usize + 1) * dst_stride];
        for (dst_px, &sx_off) in dst_row.chunks_exact_mut(3).zip(x_byte_map.iter()) {
            dst_px[0] = src_row[sx_off];
            dst_px[1] = src_row[sx_off + 1];
            dst_px[2] = src_row[sx_off + 2];
        }
    }
    BgrImage::new(dst_w, dst_h, out)
}

// ===========================================================================
// 2. 8U CIELAB Conversion (OpenCV COLOR_BGR2LAB Aligned)
// ===========================================================================

const LAB_GAMMA_SCALE: usize = 2040; // 255 << 3, matching OpenCV RGB2Lab_b quantization
const LAB_CBRT_SHIFT: u32 = 15;
const LAB_CBRT_SCALE: i32 = 1 << LAB_CBRT_SHIFT; // 32768

struct LabLuts {
    srgb_gamma: [u16; 256],
    cbrt: [u16; LAB_GAMMA_SCALE + 1],
}

static LAB_LUTS: OnceLock<LabLuts> = OnceLock::new();

#[inline]
fn lab_luts() -> &'static LabLuts {
    LAB_LUTS.get_or_init(|| {
        let mut srgb_gamma = [0u16; 256];
        for (i, slot) in srgb_gamma.iter_mut().enumerate() {
            let x = (i as f64) / 255.0;
            let lin = if x <= 0.04045 {
                x / 12.92
            } else {
                ((x + 0.055) / 1.055).powf(2.4)
            };
            *slot = (lin * (LAB_GAMMA_SCALE as f64)).round_ties_even() as u16;
        }

        let mut cbrt = [0u16; LAB_GAMMA_SCALE + 1];
        for (i, slot) in cbrt.iter_mut().enumerate() {
            let t = (i as f64) / (LAB_GAMMA_SCALE as f64);
            let f = if t > 0.008856 {
                t.cbrt()
            } else {
                7.787 * t + 16.0 / 116.0
            };
            *slot = (f * (LAB_CBRT_SCALE as f64))
                .round_ties_even()
                .clamp(0.0, LAB_CBRT_SCALE as f64) as u16;
        }
        LabLuts { srgb_gamma, cbrt }
    })
}

/// Convert a single 8-bit `BGR` pixel to 8-bit OpenCV `CIELAB` (`[L, a, b]`, each in `0..=255`).
///
/// Uses OpenCV 4.10's D65 sRGB-to-XYZ matrix (`Xn = 0.950456`, `Yn = 1.0`, `Zn = 1.088754`)
/// with fixed-point sRGB linearization and cube-root LUTs, achieving `<= 1` max channel
/// error (87%+ exact match) against `cv::cvtColor(..., cv::COLOR_BGR2LAB)`.
#[inline]
pub fn bgr_pixel_to_lab_u8(b: u8, g: u8, r: u8) -> [u8; 3] {
    let luts = lab_luts();
    bgr_pixel_to_lab_u8_with_luts(b, g, r, luts)
}

#[inline]
fn bgr_pixel_to_lab_u8_with_luts(b: u8, g: u8, r: u8, luts: &LabLuts) -> [u8; 3] {
    let rl = luts.srgb_gamma[r as usize] as i32;
    let gl = luts.srgb_gamma[g as usize] as i32;
    let bl = luts.srgb_gamma[b as usize] as i32;

    // D65 sRGB->XYZ normalized by (Xn=0.950456, Yn=1.0, Zn=1.088754) and scaled by 2^12 = 4096.
    // Every row sums to exactly 4096 so white (2040, 2040, 2040) maps to (2040, 2040, 2040).
    let x = ((1777 * rl + 1541 * gl + 778 * bl + 2048) >> 12).clamp(0, LAB_GAMMA_SCALE as i32)
        as usize;
    let y = ((871 * rl + 2929 * gl + 296 * bl + 2048) >> 12).clamp(0, LAB_GAMMA_SCALE as i32)
        as usize;
    let z = ((73 * rl + 448 * gl + 3575 * bl + 2048) >> 12).clamp(0, LAB_GAMMA_SCALE as i32)
        as usize;

    let fx = luts.cbrt[x] as i32;
    let fy = luts.cbrt[y] as i32;
    let fz = luts.cbrt[z] as i32;

    // L_u8 = round((116 * f(Y) - 16) * 255 / 100) = round((1479 * fy - 204 * 32768) / (5 * 32768))
    let l_num = (1479 * fy - 204 * LAB_CBRT_SCALE + (5 * LAB_CBRT_SCALE) / 2).max(0);
    let l_u8 = (l_num / (5 * LAB_CBRT_SCALE)).clamp(0, 255) as u8;

    // a_u8 = round(500 * (fx - fy) / 32768 + 128)
    let a_u8 =
        ((500 * (fx - fy) + (128 << LAB_CBRT_SHIFT) + (LAB_CBRT_SCALE >> 1)) >> LAB_CBRT_SHIFT)
            .clamp(0, 255) as u8;

    // b_u8 = round(200 * (fy - fz) / 32768 + 128)
    let b_u8 =
        ((200 * (fy - fz) + (128 << LAB_CBRT_SHIFT) + (LAB_CBRT_SCALE >> 1)) >> LAB_CBRT_SHIFT)
            .clamp(0, 255) as u8;

    [l_u8, a_u8, b_u8]
}

/// Convert a `BgrImage` into tightly-packed 8-bit `CIELAB` (`[L, a, b, ...]`, length `W * H * 3`).
pub fn bgr_to_lab_u8(src: &BgrImage) -> Vec<u8> {
    let luts = lab_luts();
    let src_data = src.data();
    let mut out = vec![0u8; src_data.len()];
    for (dst_px, src_px) in out.chunks_exact_mut(3).zip(src_data.chunks_exact(3)) {
        let lab = bgr_pixel_to_lab_u8_with_luts(src_px[0], src_px[1], src_px[2], luts);
        dst_px[0] = lab[0];
        dst_px[1] = lab[1];
        dst_px[2] = lab[2];
    }
    out
}

// ===========================================================================
// 3. Exact OpenCV Structuring Elements & Binary / Grayscale Morphology
// ===========================================================================

/// Binary morphological structuring element with OpenCV default anchor `(width / 2, height / 2)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MorphKernel {
    width: u32,
    height: u32,
    anchor_x: u32,
    anchor_y: u32,
    data: Vec<u8>,
    /// Compact horizontal runs `(dy, dx_start, dx_end_inclusive)` relative to anchor.
    row_runs: Vec<(i32, i32, i32)>,
    active_count: usize,
    is_full_rect: bool,
}

impl MorphKernel {
    /// Build a structuring element from a `width x height` mask (`0` = inactive, non-zero = active).
    pub fn from_mask(width: u32, height: u32, raw_mask: Vec<u8>) -> Result<Self, VisionError> {
        let expected = checked_kernel_len(width, height)?;
        if raw_mask.len() != expected {
            return Err(VisionError::InvalidParameter(format!(
                "kernel mask length {} does not match {}x{} ({expected})",
                raw_mask.len(),
                width,
                height
            )));
        }
        let anchor_x = width / 2;
        let anchor_y = height / 2;
        let w = width as usize;
        let h = height as usize;

        let mut data = vec![0u8; expected];
        let mut row_runs = Vec::with_capacity(h);
        let mut active_count = 0usize;

        for y in 0..h {
            let dy = (y as i32) - (anchor_y as i32);
            let mut x = 0usize;
            while x < w {
                if raw_mask[y * w + x] != 0 {
                    let start = x;
                    while x < w && raw_mask[y * w + x] != 0 {
                        data[y * w + x] = 1;
                        active_count += 1;
                        x += 1;
                    }
                    let dx0 = (start as i32) - (anchor_x as i32);
                    let dx1 = ((x - 1) as i32) - (anchor_x as i32);
                    row_runs.push((dy, dx0, dx1));
                } else {
                    x += 1;
                }
            }
        }

        if active_count == 0 {
            return Err(VisionError::InvalidParameter(
                "morphological kernel must contain at least one non-zero element".to_string(),
            ));
        }

        Ok(Self {
            width,
            height,
            anchor_x,
            anchor_y,
            data,
            row_runs,
            active_count,
            is_full_rect: active_count == expected,
        })
    }

    /// Build a solid rectangular kernel of size `width x height`.
    pub fn rect(width: u32, height: u32) -> Result<Self, VisionError> {
        let len = checked_kernel_len(width, height)?;
        Self::from_mask(width, height, vec![1u8; len])
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn anchor_x(&self) -> u32 {
        self.anchor_x
    }

    pub fn anchor_y(&self) -> u32 {
        self.anchor_y
    }

    /// Tightly-packed row-major `0`/`1` structuring element data (`width * height`).
    pub fn data(&self) -> &[u8] {
        &self.data
    }

    pub fn active_count(&self) -> usize {
        self.active_count
    }
}

/// Construct an elliptical morphological kernel strictly matching OpenCV 4.10's
/// `cv::getStructuringElement(cv::MORPH_ELLIPSE, Size(w, h))`.
pub fn morph_ellipse_kernel(w: u32, h: u32) -> Result<MorphKernel, VisionError> {
    let len = checked_kernel_len(w, h)?;
    let r = (h / 2) as i64;
    let c = (w / 2) as i64;
    let inv_r2 = if r > 0 { 1.0 / ((r * r) as f64) } else { 0.0 };

    let mut mask = vec![0u8; len];
    let wu = w as usize;
    for i in 0..(h as i64) {
        let dy = i - r;
        if dy.abs() <= r {
            // When h == 1 (r == 0), OpenCV's inv_r2 = 0 yields dx = 0 (single center pixel at c).
            let dx = if r > 0 {
                ((c as f64) * ((((r * r - dy * dy) as f64) * inv_r2).sqrt())).round_ties_even()
                    as i64
            } else {
                0
            };
            let j1 = (c - dx).max(0) as usize;
            let j2 = (c + dx + 1).min(w as i64) as usize;
            let row_off = (i as usize) * wu;
            for j in j1..j2 {
                mask[row_off + j] = 1;
            }
        }
    }
    MorphKernel::from_mask(w, h, mask)
}

/// 1D horizontal Van Herk / Gil-Werman min (erode) or max (dilate) filter in `O(W)` time.
///
/// Computes `op_{dx in dx0..=dx1} row[x + dx]` with `BORDER_CONSTANT` identity (`255` for min,
/// `0` for max).
fn van_herk_1d_row<const IS_DILATE: bool>(
    row: &[u8],
    dx0: isize,
    dx1: isize,
    padded: &mut Vec<u8>,
    prefix: &mut Vec<u8>,
    suffix: &mut Vec<u8>,
    dst: &mut [u8],
) {
    let n = row.len();
    let k = (dx1 - dx0 + 1) as usize;
    let id: u8 = if IS_DILATE { 0 } else { 255 };

    if k == 1 {
        let shift = dx0;
        for (x, out) in dst.iter_mut().enumerate() {
            let sx = (x as isize) + shift;
            *out = if sx >= 0 && (sx as usize) < n {
                row[sx as usize]
            } else {
                id
            };
        }
        return;
    }

    // Window for output x covers source indices [x + dx0 ..= x + dx1].
    // Map source index s into padded index p = s - dx0, so x=0 starts at p=0 and ends at p=k-1,
    // and x=n-1 ends at p=(n-1) + (k-1) = n + k - 2.
    let pad_len = n + k - 1;
    padded.resize(pad_len, id);
    padded.fill(id);

    // Valid source indices s in [0, n) land at p = s - dx0 in [0, pad_len).
    let s_start = dx0.max(0) as usize;
    let s_end = ((pad_len as isize) + dx0).min(n as isize).max(0) as usize;
    if s_start < s_end {
        let p_start = ((s_start as isize) - dx0) as usize;
        let count = s_end - s_start;
        padded[p_start..p_start + count].copy_from_slice(&row[s_start..s_end]);
    }

    prefix.resize(pad_len, id);
    suffix.resize(pad_len, id);

    // Block-wise prefix scan
    let mut acc = id;
    for i in 0..pad_len {
        let v = padded[i];
        acc = if i % k == 0 {
            v
        } else if IS_DILATE {
            acc.max(v)
        } else {
            acc.min(v)
        };
        prefix[i] = acc;
    }

    // Block-wise suffix scan
    let mut acc = id;
    for i in (0..pad_len).rev() {
        let v = padded[i];
        acc = if i + 1 == pad_len || (i + 1) % k == 0 {
            v
        } else if IS_DILATE {
            acc.max(v)
        } else {
            acc.min(v)
        };
        suffix[i] = acc;
    }

    // Combine O(1) per pixel
    let km1 = k - 1;
    if IS_DILATE {
        for x in 0..n {
            dst[x] = suffix[x].max(prefix[x + km1]);
        }
    } else {
        for x in 0..n {
            dst[x] = suffix[x].min(prefix[x + km1]);
        }
    }
}

/// Validate that the three `eff_kh * width` block scratch buffers of [`van_herk_vertical`]
/// stay within `MAX_ALLOC_BYTES` (and `isize::MAX`). Fast full-column folding does not allocate
/// block scratch buffers and is always permitted once the image plane itself fits in budget.
fn validate_van_herk_vertical_budget(
    width: usize,
    height: usize,
    top_reach: usize,
    bot_reach: usize,
) -> Result<(), VisionError> {
    let kh = top_reach
        .checked_add(bot_reach)
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| {
            VisionError::InvalidParameter("van_herk_vertical kernel height overflow".to_string())
        })?;
    if kh <= 1 || height <= 1 {
        return Ok(());
    }
    let max_y = height - 1;
    if top_reach >= max_y && bot_reach >= max_y {
        return Ok(());
    }
    let block_bytes = kh.checked_mul(width).ok_or_else(|| {
        VisionError::InvalidParameter("van_herk_vertical block buffer size overflow".to_string())
    })?;
    let total_scratch = block_bytes.checked_mul(3).ok_or_else(|| {
        VisionError::InvalidParameter("van_herk_vertical scratch size overflow".to_string())
    })?;
    if total_scratch > MAX_ALLOC_BYTES || total_scratch > (isize::MAX as usize) {
        return Err(VisionError::InvalidParameter(format!(
            "van_herk_vertical scratch ({total_scratch} bytes for {width}x{height}, eff_kh={kh}) exceeds limit ({MAX_ALLOC_BYTES} bytes)"
        )));
    }
    Ok(())
}

/// 1D vertical Van Herk / Gil-Werman filter over row-major `width x height` buffer in `O(W * H)`
/// with fully contiguous inner row loops for SIMD auto-vectorization.
///
/// `top_reach` (`anchor_y`) and `bot_reach` are pre-clamped to `height - 1` by the caller so
/// `eff_kh = top_reach + bot_reach + 1 <= 2 * height - 1` and buffer memory is always `O(W * H)`
/// regardless of how large the nominal kernel height is.
fn van_herk_vertical<const IS_DILATE: bool>(
    src: &[u8],
    width: usize,
    height: usize,
    top_reach: usize,
    bot_reach: usize,
) -> Vec<u8> {
    let kh = top_reach + bot_reach + 1;
    if kh <= 1 || height <= 1 {
        return src.to_vec();
    }
    let id: u8 = if IS_DILATE { 0 } else { 255 };

    // When both vertical reaches cover the entire image height, every output row sees all rows.
    let max_y = height - 1;
    if top_reach >= max_y && bot_reach >= max_y {
        let mut col_ext = vec![id; width];
        for y in 0..height {
            let row = &src[y * width..(y + 1) * width];
            if IS_DILATE {
                for (d, &s) in col_ext.iter_mut().zip(row.iter()) {
                    if s > *d {
                        *d = s;
                    }
                }
            } else {
                for (d, &s) in col_ext.iter_mut().zip(row.iter()) {
                    if s < *d {
                        *d = s;
                    }
                }
            }
        }
        let mut out = vec![0u8; width * height];
        for y in 0..height {
            out[y * width..(y + 1) * width].copy_from_slice(&col_ext);
        }
        return out;
    }

    let anchor_y = top_reach;
    let pad_h = height + kh - 1;

    // Helper returning padded row slice (either a real src row or a constant border row).
    let border_row = vec![id; width];
    let get_row = |p: usize| -> &[u8] {
        if p >= anchor_y && p < anchor_y + height {
            let sy = p - anchor_y;
            &src[sy * width..(sy + 1) * width]
        } else {
            &border_row
        }
    };

    let mut out = vec![0u8; width * height];
    let mut suffix_block = vec![id; kh * width];
    let mut prefix_block = vec![id; kh * width];

    // Process pad_h in vertical blocks of kh rows.
    // For output row y (covering padded rows [y ..= y + kh - 1]):
    //   y belongs to block b = y / kh, offset r = y % kh.
    //   If r == 0: out[y] = suffix_block[b][0].
    //   If r > 0:  out[y] = op(suffix_block[b][r], prefix_block[b + 1][r - 1]).
    let num_blocks = pad_h.div_ceil(kh);
    let mut prev_suffix_block = vec![id; kh * width];

    for b in 0..num_blocks {
        let block_start = b * kh;
        let block_len = (pad_h - block_start).min(kh);

        // Compute prefix for block b (needed to finalize outputs from block b-1 with r > 0).
        if b > 0 {
            prefix_block[0..width].copy_from_slice(get_row(block_start));
            for j in 1..block_len {
                let row = get_row(block_start + j);
                let (prev_slice, cur_slice) = prefix_block.split_at_mut(j * width);
                let prev_row = &prev_slice[(j - 1) * width..j * width];
                let dst_row = &mut cur_slice[0..width];
                if IS_DILATE {
                    for x in 0..width {
                        dst_row[x] = prev_row[x].max(row[x]);
                    }
                } else {
                    for x in 0..width {
                        dst_row[x] = prev_row[x].min(row[x]);
                    }
                }
            }

            // Finalize output rows y in [(b-1)*kh + 1 .. min(b*kh, height)]
            let prev_start = (b - 1) * kh;
            for r in 1..kh {
                let y = prev_start + r;
                if y >= height {
                    break;
                }
                let s_row = &prev_suffix_block[r * width..(r + 1) * width];
                let p_row = &prefix_block[(r - 1) * width..r * width];
                let dst_row = &mut out[y * width..(y + 1) * width];
                if IS_DILATE {
                    for x in 0..width {
                        dst_row[x] = s_row[x].max(p_row[x]);
                    }
                } else {
                    for x in 0..width {
                        dst_row[x] = s_row[x].min(p_row[x]);
                    }
                }
            }
        }

        // Compute suffix for block b
        let last = block_len - 1;
        suffix_block[last * width..(last + 1) * width]
            .copy_from_slice(get_row(block_start + last));
        for j in (0..last).rev() {
            let row = get_row(block_start + j);
            let (cur_part, next_part) = suffix_block.split_at_mut((j + 1) * width);
            let dst_row = &mut cur_part[j * width..(j + 1) * width];
            let next_row = &next_part[0..width];
            if IS_DILATE {
                for x in 0..width {
                    dst_row[x] = row[x].max(next_row[x]);
                }
            } else {
                for x in 0..width {
                    dst_row[x] = row[x].min(next_row[x]);
                }
            }
        }

        // Output row at block_start (r == 0) is complete immediately if it fits within height
        // and block_len == kh (which holds for every y < height since y + kh - 1 < pad_h).
        if block_start < height {
            out[block_start * width..(block_start + 1) * width]
                .copy_from_slice(&suffix_block[0..width]);
        }

        std::mem::swap(&mut prev_suffix_block, &mut suffix_block);
    }

    out
}

fn morph_rect_u8<const IS_DILATE: bool>(
    src: &[u8],
    width: u32,
    height: u32,
    kw: u32,
    kh: u32,
) -> Result<Vec<u8>, VisionError> {
    validate_u8_plane(src, width, height)?;
    if kw == 0 || kh == 0 {
        return Err(VisionError::InvalidParameter(format!(
            "rectangular kernel dimensions must be non-zero (got {kw}x{kh})"
        )));
    }
    let w = width as usize;
    let h = height as usize;
    if kw == 1 && kh == 1 {
        return Ok(src.to_vec());
    }

    // Clamp left/right/top/bottom reaches to image span - 1: because BORDER_CONSTANT pads with
    // the identity element (255 for erode, 0 for dilate), any reach beyond span - 1 produces
    // identical output while avoiding huge allocations and signed arithmetic overflow.
    let max_x = (w as u64).saturating_sub(1);
    let left_reach = ((kw as u64) / 2).min(max_x) as usize;
    let right_reach = ((kw as u64) - 1 - ((kw as u64) / 2)).min(max_x) as usize;

    let max_y = (h as u64).saturating_sub(1);
    let top_reach = ((kh as u64) / 2).min(max_y) as usize;
    let bot_reach = ((kh as u64) - 1 - ((kh as u64) / 2)).min(max_y) as usize;

    validate_van_herk_vertical_budget(w, h, top_reach, bot_reach)?;

    let id: u8 = if IS_DILATE { 0 } else { 255 };

    // Horizontal pass (O(W*H))
    let horiz = if w > 1 && (left_reach > 0 || right_reach > 0) {
        let mut tmp = vec![0u8; w * h];
        if left_reach >= (w - 1) && right_reach >= (w - 1) {
            // Every pixel sees the entire row.
            for y in 0..h {
                let s_row = &src[y * w..(y + 1) * w];
                let row_ext = if IS_DILATE {
                    s_row.iter().copied().fold(id, u8::max)
                } else {
                    s_row.iter().copied().fold(id, u8::min)
                };
                tmp[y * w..(y + 1) * w].fill(row_ext);
            }
        } else {
            let eff_kw = left_reach + right_reach + 1;
            let dx0 = -(left_reach as isize);
            let dx1 = right_reach as isize;
            let mut padded = Vec::with_capacity(w + eff_kw);
            let mut prefix = Vec::with_capacity(w + eff_kw);
            let mut suffix = Vec::with_capacity(w + eff_kw);
            for y in 0..h {
                let s_row = &src[y * w..(y + 1) * w];
                let d_row = &mut tmp[y * w..(y + 1) * w];
                van_herk_1d_row::<IS_DILATE>(
                    s_row,
                    dx0,
                    dx1,
                    &mut padded,
                    &mut prefix,
                    &mut suffix,
                    d_row,
                );
            }
        }
        tmp
    } else {
        src.to_vec()
    };

    // Vertical pass (O(W*H))
    Ok(van_herk_vertical::<IS_DILATE>(
        &horiz, w, h, top_reach, bot_reach,
    ))
}

fn morph_general_u8<const IS_DILATE: bool>(
    src: &[u8],
    width: u32,
    height: u32,
    kernel: &MorphKernel,
) -> Result<Vec<u8>, VisionError> {
    let total = validate_u8_plane(src, width, height)?;
    if kernel.is_full_rect {
        return morph_rect_u8::<IS_DILATE>(src, width, height, kernel.width, kernel.height);
    }

    let w = width as usize;
    let h = height as usize;
    let id: u8 = if IS_DILATE { 0 } else { 255 };

    // Fast direct row-run path for small kernels (e.g. 3x3 ellipse = 5 active px)
    if kernel.active_count <= 9 {
        let mut out = vec![id; total];
        for y in 0..h {
            let dst_row = &mut out[y * w..(y + 1) * w];
            for &(dy, dx0, dx1) in &kernel.row_runs {
                let sy = (y as i32) + dy;
                if sy < 0 || (sy as usize) >= h {
                    continue;
                }
                let src_row = &src[(sy as usize) * w..((sy as usize) + 1) * w];
                for dx in dx0..=dx1 {
                    let x_start = (-dx).max(0) as usize;
                    let x_end = ((w as i32) - dx).min(w as i32).max(0) as usize;
                    if x_start >= x_end {
                        continue;
                    }
                    let src_start = ((x_start as i32) + dx) as usize;
                    let count = x_end - x_start;
                    let d_slice = &mut dst_row[x_start..x_end];
                    let s_slice = &src_row[src_start..src_start + count];
                    if IS_DILATE {
                        for (d, &s) in d_slice.iter_mut().zip(s_slice.iter()) {
                            if s > *d {
                                *d = s;
                            }
                        }
                    } else {
                        for (d, &s) in d_slice.iter_mut().zip(s_slice.iter()) {
                            if s < *d {
                                *d = s;
                            }
                        }
                    }
                }
            }
        }
        return Ok(out);
    }

    // For larger non-rectangular kernels (5x5, 11x11, 23x23, 49x49 ellipses, or arbitrary
    // custom kernels): group runs by distinct clamped (dx0, dx1) span and reuse a SINGLE
    // w*h working plane, computing each span once and immediately merging all matching `dy`
    // rows into `out`. This keeps peak intermediate memory strictly O(W*H) even for kernels
    // with thousands of distinct spans.
    let w_isize = w as isize;
    let max_reach_x = w_isize - 1;
    let mut span_groups: Vec<((isize, isize), Vec<i32>)> = Vec::new();
    let mut span_index: HashMap<(isize, isize), usize> = HashMap::new();
    for &(dy, dx0_raw, dx1_raw) in &kernel.row_runs {
        let dx0_i = dx0_raw as isize;
        let dx1_i = dx1_raw as isize;
        // Skip runs whose window lies strictly outside [0, w) for every pixel in the row.
        if dx0_i >= w_isize || dx1_i < -max_reach_x {
            continue;
        }
        let eff_dx0 = dx0_i.max(-max_reach_x);
        let eff_dx1 = dx1_i.min(max_reach_x);
        let idx = *span_index.entry((eff_dx0, eff_dx1)).or_insert_with(|| {
            let next = span_groups.len();
            span_groups.push(((eff_dx0, eff_dx1), Vec::new()));
            next
        });
        span_groups[idx].1.push(dy);
    }

    let mut out = vec![id; total];
    let mut work_plane = vec![0u8; total];
    let mut padded = Vec::new();
    let mut prefix = Vec::new();
    let mut suffix = Vec::new();

    for ((dx0, dx1), dys) in span_groups {
        for y in 0..h {
            let s_row = &src[y * w..(y + 1) * w];
            let d_row = &mut work_plane[y * w..(y + 1) * w];
            van_herk_1d_row::<IS_DILATE>(
                s_row,
                dx0,
                dx1,
                &mut padded,
                &mut prefix,
                &mut suffix,
                d_row,
            );
        }

        for y in 0..h {
            let dst_row = &mut out[y * w..(y + 1) * w];
            for &dy in &dys {
                let sy = (y as i32) + dy;
                if sy < 0 || (sy as usize) >= h {
                    continue;
                }
                let src_row = &work_plane[(sy as usize) * w..((sy as usize) + 1) * w];
                if IS_DILATE {
                    for (d, &s) in dst_row.iter_mut().zip(src_row.iter()) {
                        if s > *d {
                            *d = s;
                        }
                    }
                } else {
                    for (d, &s) in dst_row.iter_mut().zip(src_row.iter()) {
                        if s < *d {
                            *d = s;
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Morphological erosion (`u8` binary or grayscale) with OpenCV default `BORDER_CONSTANT` (`255`).
pub fn erode_u8(
    src: &[u8],
    width: u32,
    height: u32,
    kernel: &MorphKernel,
) -> Result<Vec<u8>, VisionError> {
    morph_general_u8::<false>(src, width, height, kernel)
}

/// Morphological dilation (`u8` binary or grayscale) with OpenCV default `BORDER_CONSTANT` (`0`).
pub fn dilate_u8(
    src: &[u8],
    width: u32,
    height: u32,
    kernel: &MorphKernel,
) -> Result<Vec<u8>, VisionError> {
    morph_general_u8::<true>(src, width, height, kernel)
}

/// Morphological opening (`dilate(erode(src, kernel), kernel)`).
pub fn morph_open_u8(
    src: &[u8],
    width: u32,
    height: u32,
    kernel: &MorphKernel,
) -> Result<Vec<u8>, VisionError> {
    let eroded = erode_u8(src, width, height, kernel)?;
    dilate_u8(&eroded, width, height, kernel)
}

/// Morphological closing (`erode(dilate(src, kernel), kernel)`).
pub fn morph_close_u8(
    src: &[u8],
    width: u32,
    height: u32,
    kernel: &MorphKernel,
) -> Result<Vec<u8>, VisionError> {
    let dilated = dilate_u8(src, width, height, kernel)?;
    erode_u8(&dilated, width, height, kernel)
}

/// Morphological top-hat (`src - open(src, kernel)`, saturating).
pub fn morph_tophat_u8(
    src: &[u8],
    width: u32,
    height: u32,
    kernel: &MorphKernel,
) -> Result<Vec<u8>, VisionError> {
    let opened = morph_open_u8(src, width, height, kernel)?;
    Ok(src
        .iter()
        .zip(opened.iter())
        .map(|(&s, &o)| s.saturating_sub(o))
        .collect())
}

/// Separable linear-time `O(W * H)` rectangular morphological opening (`kw x kh`).
pub fn morph_open_rect_u8(
    src: &[u8],
    width: u32,
    height: u32,
    kw: u32,
    kh: u32,
) -> Result<Vec<u8>, VisionError> {
    let eroded = morph_rect_u8::<false>(src, width, height, kw, kh)?;
    morph_rect_u8::<true>(&eroded, width, height, kw, kh)
}

/// Separable linear-time `O(W * H)` rectangular morphological closing (`kw x kh`).
pub fn morph_close_rect_u8(
    src: &[u8],
    width: u32,
    height: u32,
    kw: u32,
    kh: u32,
) -> Result<Vec<u8>, VisionError> {
    let dilated = morph_rect_u8::<true>(src, width, height, kw, kh)?;
    morph_rect_u8::<false>(&dilated, width, height, kw, kh)
}

/// Separable linear-time `O(W * H)` rectangular morphological top-hat (`kw x kh`).
pub fn morph_tophat_rect_u8(
    src: &[u8],
    width: u32,
    height: u32,
    kw: u32,
    kh: u32,
) -> Result<Vec<u8>, VisionError> {
    let opened = morph_open_rect_u8(src, width, height, kw, kh)?;
    Ok(src
        .iter()
        .zip(opened.iter())
        .map(|(&s, &o)| s.saturating_sub(o))
        .collect())
}

// ===========================================================================
// 4. OpenCV Exact Chamfer L2 Distance Transform (3x3 & 5x5) — Sunna M7
// ===========================================================================

// Exact OpenCV 4.10 `distransform.cpp` fixed-point (DIST_SHIFT = 16) chamfer weights:
// - 3x3: a = round(0.955 * 65536) = 62587, b = round(1.3693 * 65536) = 89738
// - 5x5: a = round(1.0 * 65536)   = 65536, b = round(1.4 * 65536)    = 91750,
//        c = round(2.1969 * 65536) = 143976
const CHAMFER_3X3_A: u32 = 62_587;
const CHAMFER_3X3_B: u32 = 89_738;
const CHAMFER_5X5_A: u32 = 65_536;
const CHAMFER_5X5_B: u32 = 91_750;
const CHAMFER_5X5_C: u32 = 143_976;
const CHAMFER_INV_SCALE: f32 = 1.0_f32 / 65_536.0_f32;

/// Two-pass Chamfer L2 distance transform strictly matching OpenCV 4.10's
/// `cv::distanceTransform(mask, cv::DIST_L2, 3)`.
///
/// Non-zero pixels compute approximate L2 distance to the nearest zero pixel; out-of-image
/// borders are initialized to OpenCV's maximum sentinel (not zero).
pub fn distance_transform_l2_3x3(
    mask: &[u8],
    width: u32,
    height: u32,
) -> Result<Vec<f32>, VisionError> {
    let total = validate_u8_plane(mask, width, height)?;
    let w = width as usize;
    let h = height as usize;
    let stride = w
        .checked_add(2)
        .ok_or_else(|| VisionError::InvalidImage(format!("width {width} overflows stride")))?;
    let buf_h = h
        .checked_add(2)
        .ok_or_else(|| VisionError::InvalidImage(format!("height {height} overflows buffer")))?;
    let buf_len = buf_h
        .checked_mul(stride)
        .ok_or_else(|| VisionError::InvalidImage("distance_transform buffer overflow".to_string()))?;
    checked_alloc_len(buf_len, std::mem::size_of::<u32>(), "distance_transform_3x3 buf")?;
    let init = u32::MAX - CHAMFER_3X3_B;
    let mut buf = vec![init; buf_len];

    // Forward pass (top-left -> bottom-right)
    for y in 0..h {
        let src_row = &mask[y * w..(y + 1) * w];
        let row_off = (y + 1) * stride;
        let prev_off = y * stride;
        for x in 0..w {
            let bx = x + 1;
            if src_row[x] == 0 {
                buf[row_off + bx] = 0;
            } else {
                let mut t = init;
                t = t.min(buf[prev_off + bx].saturating_add(CHAMFER_3X3_A));
                t = t.min(buf[prev_off + bx - 1].saturating_add(CHAMFER_3X3_B));
                t = t.min(buf[prev_off + bx + 1].saturating_add(CHAMFER_3X3_B));
                t = t.min(buf[row_off + bx - 1].saturating_add(CHAMFER_3X3_A));
                buf[row_off + bx] = t;
            }
        }
    }

    // Backward pass (bottom-right -> top-left) + f32 conversion
    let mut out = vec![0.0_f32; total];
    for y in (0..h).rev() {
        let dst_row = &mut out[y * w..(y + 1) * w];
        let row_off = (y + 1) * stride;
        let next_off = (y + 2) * stride;
        for x in (0..w).rev() {
            let bx = x + 1;
            let mut t = buf[row_off + bx];
            if t > CHAMFER_3X3_A {
                t = t.min(buf[row_off + bx + 1].saturating_add(CHAMFER_3X3_A));
                t = t.min(buf[next_off + bx - 1].saturating_add(CHAMFER_3X3_B));
                t = t.min(buf[next_off + bx].saturating_add(CHAMFER_3X3_A));
                t = t.min(buf[next_off + bx + 1].saturating_add(CHAMFER_3X3_B));
                buf[row_off + bx] = t;
            }
            dst_row[x] = (t as f32) * CHAMFER_INV_SCALE;
        }
    }
    Ok(out)
}

/// Two-pass Chamfer L2 distance transform strictly matching OpenCV 4.10's
/// `cv::distanceTransform(mask, cv::DIST_L2, 5)`.
///
/// Non-zero pixels compute approximate L2 distance to the nearest zero pixel; out-of-image
/// borders are initialized to OpenCV's maximum sentinel (not zero).
pub fn distance_transform_l2_5x5(
    mask: &[u8],
    width: u32,
    height: u32,
) -> Result<Vec<f32>, VisionError> {
    let total = validate_u8_plane(mask, width, height)?;
    let w = width as usize;
    let h = height as usize;
    let stride = w
        .checked_add(4)
        .ok_or_else(|| VisionError::InvalidImage(format!("width {width} overflows stride")))?;
    let buf_h = h
        .checked_add(4)
        .ok_or_else(|| VisionError::InvalidImage(format!("height {height} overflows buffer")))?;
    let buf_len = buf_h
        .checked_mul(stride)
        .ok_or_else(|| VisionError::InvalidImage("distance_transform buffer overflow".to_string()))?;
    checked_alloc_len(buf_len, std::mem::size_of::<u32>(), "distance_transform_5x5 buf")?;
    let init = u32::MAX - CHAMFER_5X5_C;
    let mut buf = vec![init; buf_len];

    // Forward pass (top-left -> bottom-right)
    for y in 0..h {
        let src_row = &mask[y * w..(y + 1) * w];
        let row_off = (y + 2) * stride;
        let prev1_off = (y + 1) * stride;
        let prev2_off = y * stride;
        for x in 0..w {
            let bx = x + 2;
            if src_row[x] == 0 {
                buf[row_off + bx] = 0;
            } else {
                let mut t = init;
                t = t.min(buf[prev1_off + bx].saturating_add(CHAMFER_5X5_A));
                t = t.min(buf[row_off + bx - 1].saturating_add(CHAMFER_5X5_A));
                t = t.min(buf[prev1_off + bx - 1].saturating_add(CHAMFER_5X5_B));
                t = t.min(buf[prev1_off + bx + 1].saturating_add(CHAMFER_5X5_B));
                t = t.min(buf[prev2_off + bx - 1].saturating_add(CHAMFER_5X5_C));
                t = t.min(buf[prev2_off + bx + 1].saturating_add(CHAMFER_5X5_C));
                t = t.min(buf[prev1_off + bx - 2].saturating_add(CHAMFER_5X5_C));
                t = t.min(buf[prev1_off + bx + 2].saturating_add(CHAMFER_5X5_C));
                buf[row_off + bx] = t;
            }
        }
    }

    // Backward pass (bottom-right -> top-left) + f32 conversion
    let mut out = vec![0.0_f32; total];
    for y in (0..h).rev() {
        let dst_row = &mut out[y * w..(y + 1) * w];
        let row_off = (y + 2) * stride;
        let next1_off = (y + 3) * stride;
        let next2_off = (y + 4) * stride;
        for x in (0..w).rev() {
            let bx = x + 2;
            let mut t = buf[row_off + bx];
            if t > CHAMFER_5X5_A {
                t = t.min(buf[row_off + bx + 1].saturating_add(CHAMFER_5X5_A));
                t = t.min(buf[next1_off + bx].saturating_add(CHAMFER_5X5_A));
                t = t.min(buf[next1_off + bx - 1].saturating_add(CHAMFER_5X5_B));
                t = t.min(buf[next1_off + bx + 1].saturating_add(CHAMFER_5X5_B));
                t = t.min(buf[next1_off + bx - 2].saturating_add(CHAMFER_5X5_C));
                t = t.min(buf[next1_off + bx + 2].saturating_add(CHAMFER_5X5_C));
                t = t.min(buf[next2_off + bx - 1].saturating_add(CHAMFER_5X5_C));
                t = t.min(buf[next2_off + bx + 1].saturating_add(CHAMFER_5X5_C));
                buf[row_off + bx] = t;
            }
            dst_row[x] = (t as f32) * CHAMFER_INV_SCALE;
        }
    }
    Ok(out)
}

// ===========================================================================
// 5. General 8-Connected Components with Stats
// ===========================================================================

/// Bounding box, area, and centroid statistics for a single foreground connected component.
#[derive(Debug, Clone, PartialEq)]
pub struct ComponentStats {
    pub label: u32,
    pub left: u32,
    pub top: u32,
    pub width: u32,
    pub height: u32,
    pub area: u32,
    pub cx: f64,
    pub cy: f64,
}

/// Output of 8-connected component labeling.
///
/// `labels` stores `0` for background pixels and deterministic scan-order labels `1..=N`
/// for foreground components. `stats` holds the `N` foreground components (`stats[i].label == i + 1`).
#[derive(Debug, Clone, PartialEq)]
pub struct ConnectedComponents {
    pub width: u32,
    pub height: u32,
    pub labels: Vec<u32>,
    pub stats: Vec<ComponentStats>,
}

#[inline]
fn uf_find(parent: &mut [u32], mut x: u32) -> u32 {
    while parent[x as usize] != x {
        let p = parent[x as usize];
        parent[x as usize] = parent[p as usize];
        x = p;
    }
    x
}

#[inline]
fn uf_union(parent: &mut [u32], a: u32, b: u32) -> u32 {
    let ra = uf_find(parent, a);
    let rb = uf_find(parent, b);
    if ra == rb {
        return ra;
    }
    if ra < rb {
        parent[rb as usize] = ra;
        ra
    } else {
        parent[ra as usize] = rb;
        rb
    }
}

struct CcAcc {
    left: u32,
    top: u32,
    right: u32,
    bottom: u32,
    area: u32,
    sum_x: u64,
    sum_y: u64,
}

fn validate_connected_components_dims(width: u32, height: u32) -> Result<usize, VisionError> {
    if width == 0 || height == 0 {
        return Err(VisionError::InvalidImage(format!(
            "image dimensions must be non-zero (got {width}x{height})"
        )));
    }
    let total_u64 = (width as u64) * (height as u64);
    // Labels (with 0 reserved for background) and component areas are stored as u32, so total
    // pixels must stay strictly within u32::MAX (and within the allocation budget).
    if total_u64 >= (u32::MAX as u64) {
        return Err(VisionError::InvalidImage(format!(
            "connected_components_8 dimensions {width}x{height} ({total_u64} px) exceed u32 label/area limit"
        )));
    }
    let total = usize::try_from(total_u64).map_err(|_| {
        VisionError::InvalidImage(format!("image dimensions {width}x{height} overflow usize"))
    })?;
    checked_alloc_len(
        total,
        std::mem::size_of::<u32>(),
        "connected_components_8 labels",
    )?;

    // Under 8-connectivity, every 2x2 block can initiate at most 1 provisional label / component,
    // so worst-case checkerboard component count is ceil(w/2) * ceil(h/2). Verify `parent`,
    // `remap`, `CcAcc`, `ComponentStats`, and combined worst-case working memory stay within
    // `MAX_ALLOC_BYTES`.
    let max_comps_u64 = (width as u64).div_ceil(2) * (height as u64).div_ceil(2);
    let max_comps = usize::try_from(max_comps_u64).map_err(|_| {
        VisionError::InvalidImage(format!(
            "connected_components_8 max components for {width}x{height} overflow usize"
        ))
    })?;
    let max_parent = max_comps.checked_add(1).ok_or_else(|| {
        VisionError::InvalidImage("connected_components_8 parent count overflow".to_string())
    })?;
    checked_alloc_len(
        max_parent,
        std::mem::size_of::<u32>(),
        "connected_components_8 parent/remap",
    )?;
    checked_alloc_len(
        max_comps,
        std::mem::size_of::<CcAcc>(),
        "connected_components_8 accumulators",
    )?;
    checked_alloc_len(
        max_comps,
        std::mem::size_of::<ComponentStats>(),
        "connected_components_8 stats",
    )?;

    let labels_bytes = total * std::mem::size_of::<u32>();
    let parent_remap_bytes = max_parent
        .checked_mul(std::mem::size_of::<u32>() * 2)
        .ok_or_else(|| {
            VisionError::InvalidImage("connected_components_8 parent/remap bytes overflow".to_string())
        })?;
    let acc_bytes = max_comps * std::mem::size_of::<CcAcc>();
    let combined = labels_bytes
        .checked_add(parent_remap_bytes)
        .and_then(|v| v.checked_add(acc_bytes))
        .ok_or_else(|| {
            VisionError::InvalidImage("connected_components_8 working memory overflow".to_string())
        })?;
    if combined > MAX_ALLOC_BYTES || combined > (isize::MAX as usize) {
        return Err(VisionError::InvalidImage(format!(
            "connected_components_8 worst-case working memory ({combined} bytes for {width}x{height}) exceeds limit ({MAX_ALLOC_BYTES} bytes)"
        )));
    }
    Ok(total)
}

/// Perform 8-connected component labeling on any non-zero `u8` mask, producing deterministic
/// row-major labels `1..=N` and statistics aligned with OpenCV `connectedComponentsWithStats`.
pub fn connected_components_8(
    mask: &[u8],
    width: u32,
    height: u32,
) -> Result<ConnectedComponents, VisionError> {
    let total = validate_connected_components_dims(width, height)?;
    if mask.len() != total {
        return Err(VisionError::InvalidImage(format!(
            "plane buffer length {} does not match {}x{} ({total})",
            mask.len(),
            width,
            height
        )));
    }
    let w = width as usize;
    let h = height as usize;

    let mut labels = vec![0u32; total];
    let mut parent: Vec<u32> = Vec::with_capacity((total / 8).clamp(16, 65_536));
    parent.push(0); // label 0 = background

    // Pass 1: provisional labels + union-find merges over 4 causal 8-neighbors
    // (top-left, top, top-right, left).
    for y in 0..h {
        let row_off = y * w;
        let prev_off = if y > 0 { (y - 1) * w } else { 0 };
        for x in 0..w {
            if mask[row_off + x] == 0 {
                continue;
            }
            let mut neighbors = [0u32; 4];
            let mut n_cnt = 0usize;

            if y > 0 {
                if x > 0 {
                    let l = labels[prev_off + x - 1];
                    if l != 0 {
                        neighbors[n_cnt] = l;
                        n_cnt += 1;
                    }
                }
                let l = labels[prev_off + x];
                if l != 0 {
                    neighbors[n_cnt] = l;
                    n_cnt += 1;
                }
                if x + 1 < w {
                    let l = labels[prev_off + x + 1];
                    if l != 0 {
                        neighbors[n_cnt] = l;
                        n_cnt += 1;
                    }
                }
            }
            if x > 0 {
                let l = labels[row_off + x - 1];
                if l != 0 {
                    neighbors[n_cnt] = l;
                    n_cnt += 1;
                }
            }

            if n_cnt == 0 {
                let next_lbl = parent.len() as u32;
                parent.push(next_lbl);
                labels[row_off + x] = next_lbl;
            } else {
                let mut min_lbl = uf_find(&mut parent, neighbors[0]);
                for &nb in &neighbors[1..n_cnt] {
                    min_lbl = uf_union(&mut parent, min_lbl, nb);
                }
                labels[row_off + x] = min_lbl;
            }
        }
    }

    if parent.len() == 1 {
        return Ok(ConnectedComponents {
            width,
            height,
            labels,
            stats: Vec::new(),
        });
    }

    // Flatten roots & assign deterministic sequential labels 1..=N in scanline first-encounter order.
    let mut remap = vec![0u32; parent.len()];
    let mut next_final = 0u32;

    let mut accs: Vec<CcAcc> = Vec::new();

    for y in 0..h {
        let row_off = y * w;
        let yu = y as u32;
        for x in 0..w {
            let raw = labels[row_off + x];
            if raw == 0 {
                continue;
            }
            let root = uf_find(&mut parent, raw);
            let final_lbl = if remap[root as usize] == 0 {
                next_final += 1;
                remap[root as usize] = next_final;
                accs.push(CcAcc {
                    left: x as u32,
                    top: yu,
                    right: x as u32,
                    bottom: yu,
                    area: 0,
                    sum_x: 0,
                    sum_y: 0,
                });
                next_final
            } else {
                remap[root as usize]
            };
            labels[row_off + x] = final_lbl;

            let xu = x as u32;
            let a = &mut accs[(final_lbl - 1) as usize];
            if xu < a.left {
                a.left = xu;
            }
            if xu > a.right {
                a.right = xu;
            }
            if yu < a.top {
                a.top = yu;
            }
            if yu > a.bottom {
                a.bottom = yu;
            }
            a.area += 1;
            a.sum_x += xu as u64;
            a.sum_y += yu as u64;
        }
    }

    let stats = accs
        .into_iter()
        .enumerate()
        .map(|(i, a)| ComponentStats {
            label: (i + 1) as u32,
            left: a.left,
            top: a.top,
            width: a.right - a.left + 1,
            height: a.bottom - a.top + 1,
            area: a.area,
            cx: (a.sum_x as f64) / (a.area as f64),
            cy: (a.sum_y as f64) / (a.area as f64),
        })
        .collect();

    Ok(ConnectedComponents {
        width,
        height,
        labels,
        stats,
    })
}

// ===========================================================================
// 6. rustfft-backed 2D Phase Correlation with Hann Window — Sunna Q4
// ===========================================================================

/// Subpixel translation `(shift_x, shift_y)` and correlation confidence `response`
/// returned by [`phase_correlate_hann`].
///
/// Matches OpenCV `cv::phaseCorrelate(src, dst, hann)`: a positive `(shift_x, shift_y)`
/// means `dst` is shifted right / down relative to `src`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PhaseCorrelateResult {
    pub shift_x: f64,
    pub shift_y: f64,
    pub response: f64,
}

impl PhaseCorrelateResult {
    pub const ZERO: Self = Self {
        shift_x: 0.0,
        shift_y: 0.0,
        response: 0.0,
    };

    pub fn as_tuple(self) -> (f64, f64, f64) {
        (self.shift_x, self.shift_y, self.response)
    }
}

/// Construct a 2D Hann window matching OpenCV 4.10's `cv::createHanningWindow((w, h), CV_32F)`:
/// `hann[y, x] = sqrt(0.5 * (1 - cos(2*pi*y/(h-1))) * 0.5 * (1 - cos(2*pi*x/(w-1))))`.
pub fn create_hanning_window(width: u32, height: u32) -> Result<Vec<f32>, VisionError> {
    if width < 2 || height < 2 {
        return Err(VisionError::InvalidParameter(format!(
            "Hann window dimensions must be >= 2 (got {width}x{height})"
        )));
    }
    let total = checked_plane_len_for::<f32>(width, height)?;
    checked_alloc_len(width as usize, std::mem::size_of::<f64>(), "hann wc")?;
    checked_alloc_len(height as usize, std::mem::size_of::<f64>(), "hann wr")?;
    let w = width as usize;
    let h = height as usize;
    let mut wc = Vec::with_capacity(w);
    let denom_x = (w - 1) as f64;
    for x in 0..w {
        wc.push(0.5 * (1.0 - (2.0 * PI * (x as f64) / denom_x).cos()));
    }
    let mut wr = Vec::with_capacity(h);
    let denom_y = (h - 1) as f64;
    for y in 0..h {
        wr.push(0.5 * (1.0 - (2.0 * PI * (y as f64) / denom_y).cos()));
    }

    let mut out = vec![0.0_f32; total];
    for y in 0..h {
        let r_val = wr[y];
        let row = &mut out[y * w..(y + 1) * w];
        for (dst, &c_val) in row.iter_mut().zip(wc.iter()) {
            *dst = (r_val * c_val).sqrt() as f32;
        }
    }
    Ok(out)
}

/// Smallest 5-smooth number (`2^a * 3^b * 5^c`) `>= n`, matching OpenCV's `getOptimalDFTSize`.
fn optimal_dft_size(n: usize) -> usize {
    if n <= 1 {
        return 1;
    }
    let mut best = usize::MAX;
    let mut p5 = 1usize;
    while p5 < best {
        let mut p35 = p5;
        while p35 < best {
            let mut val = p35;
            while val < n {
                val = match val.checked_mul(2) {
                    Some(v) => v,
                    None => break,
                };
            }
            if val >= n && val < best {
                best = val;
            }
            p35 = match p35.checked_mul(3) {
                Some(v) if v < best => v,
                _ => break,
            };
        }
        p5 = match p5.checked_mul(5) {
            Some(v) if v < best => v,
            _ => break,
        };
    }
    best
}

/// Cache-friendly 16x16 tiled matrix transpose (`rows x cols` -> `cols x rows`).
fn transpose_complex(src: &[Complex<f32>], dst: &mut [Complex<f32>], rows: usize, cols: usize) {
    const TILE: usize = 16;
    let mut r0 = 0;
    while r0 < rows {
        let r1 = (r0 + TILE).min(rows);
        let mut c0 = 0;
        while c0 < cols {
            let c1 = (c0 + TILE).min(cols);
            for r in r0..r1 {
                let s_off = r * cols;
                for c in c0..c1 {
                    dst[c * rows + r] = src[s_off + c];
                }
            }
            c0 += TILE;
        }
        r0 += TILE;
    }
}

thread_local! {
    static FFT_PLANNER_F32: RefCell<FftPlanner<f32>> = RefCell::new(FftPlanner::new());
}

fn is_flat_or_non_finite(data: &[f32]) -> bool {
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    for &v in data {
        if !v.is_finite() {
            return true;
        }
        if v < min_v {
            min_v = v;
        }
        if v > max_v {
            max_v = v;
        }
    }
    (max_v - min_v) <= 1e-6
}

/// Estimate 2D subpixel translation between `src` and `dst` (`f32` grayscale planes of size
/// `width x height`) using Hann-windowed 2D FFT phase correlation powered by `rustfft`.
///
/// - Applies OpenCV-aligned 2D Hann window and 5-smooth DFT zero-padding (`optimal_dft_size`).
/// - Uses single-FFT dual-real packing (`z = src_w + i * dst_w`) to halve forward FFT work.
/// - Refines the integer correlation peak via wrap-around 5x5 weighted centroid.
/// - Safely returns [`PhaseCorrelateResult::ZERO`] (`(0.0, 0.0, 0.0)`) on flat, all-zero,
///   tiny (`< 2`), or non-finite inputs without leaking `NaN`/`inf`.
pub fn phase_correlate_hann(
    src: &[f32],
    dst: &[f32],
    width: u32,
    height: u32,
) -> Result<PhaseCorrelateResult, VisionError> {
    validate_f32_plane(src, width, height)?;
    validate_f32_plane(dst, width, height)?;

    if width < 2 || height < 2 {
        return Ok(PhaseCorrelateResult::ZERO);
    }
    if is_flat_or_non_finite(src) || is_flat_or_non_finite(dst) {
        return Ok(PhaseCorrelateResult::ZERO);
    }

    let w = width as usize;
    let h = height as usize;
    let hann = create_hanning_window(width, height)?;

    let fft_w = optimal_dft_size(w);
    let fft_h = optimal_dft_size(h);
    let fft_len = fft_w
        .checked_mul(fft_h)
        .ok_or_else(|| VisionError::InvalidImage("FFT dimensions overflow usize".to_string()))?;
    checked_alloc_len(
        fft_len,
        std::mem::size_of::<Complex<f32>>(),
        "phase_correlate FFT buffer",
    )?;

    // Pack both real windowed images into one complex buffer: z = src_w + i * dst_w
    let mut buf = vec![Complex::new(0.0_f32, 0.0_f32); fft_len];
    for y in 0..h {
        let s_row = &src[y * w..(y + 1) * w];
        let d_row = &dst[y * w..(y + 1) * w];
        let h_row = &hann[y * w..(y + 1) * w];
        let b_row = &mut buf[y * fft_w..y * fft_w + w];
        for x in 0..w {
            let hw = h_row[x];
            b_row[x] = Complex::new(s_row[x] * hw, d_row[x] * hw);
        }
    }

    let (fft_row_fwd, fft_col_fwd, fft_row_inv, fft_col_inv) = FFT_PLANNER_F32.with(|planner| {
        let mut p = planner.borrow_mut();
        (
            p.plan_fft_forward(fft_w),
            p.plan_fft_forward(fft_h),
            p.plan_fft_inverse(fft_w),
            p.plan_fft_inverse(fft_h),
        )
    });

    let scratch_len = fft_row_fwd
        .get_inplace_scratch_len()
        .max(fft_col_fwd.get_inplace_scratch_len())
        .max(fft_row_inv.get_inplace_scratch_len())
        .max(fft_col_inv.get_inplace_scratch_len());
    let mut scratch = vec![Complex::new(0.0_f32, 0.0_f32); scratch_len];
    let mut transposed = vec![Complex::new(0.0_f32, 0.0_f32); fft_len];

    // Forward 2D FFT of packed (src_w + i * dst_w)
    for row in buf.chunks_exact_mut(fft_w) {
        fft_row_fwd.process_with_scratch(row, &mut scratch);
    }
    transpose_complex(&buf, &mut transposed, fft_h, fft_w);
    for col in transposed.chunks_exact_mut(fft_h) {
        fft_col_fwd.process_with_scratch(col, &mut scratch);
    }
    transpose_complex(&transposed, &mut buf, fft_w, fft_h);

    // Unpack F1 (src) and F2 (dst) via Hermitian symmetry and compute normalized cross-power
    // spectrum P = F2 * conj(F1) / (|F2 * conj(F1)| + eps).
    // F1(u, v) = 0.5 * (Z(u, v) + conj(Z(-u, -v)))
    // F2(u, v) = -0.5i * (Z(u, v) - conj(Z(-u, -v)))
    let mut cps = vec![Complex::new(0.0_f32, 0.0_f32); fft_len];
    let eps = f32::EPSILON;
    for v in 0..fft_h {
        let nv = if v == 0 { 0 } else { fft_h - v };
        let row_v = v * fft_w;
        let row_nv = nv * fft_w;
        for u in 0..fft_w {
            let nu = if u == 0 { 0 } else { fft_w - u };
            let z = buf[row_v + u];
            let zn = buf[row_nv + nu].conj();

            let f1 = Complex::new(0.5 * (z.re + zn.re), 0.5 * (z.im + zn.im));
            let f2 = Complex::new(0.5 * (z.im - zn.im), -0.5 * (z.re - zn.re));

            // P = F2 * conj(F1)
            let p_re = f2.re * f1.re + f2.im * f1.im;
            let p_im = f2.im * f1.re - f2.re * f1.im;
            let mag = (p_re * p_re + p_im * p_im).sqrt();
            if mag.is_finite() && mag > 0.0 {
                let denom = mag + eps;
                cps[row_v + u] = Complex::new(p_re / denom, p_im / denom);
            }
        }
    }

    // Inverse 2D FFT -> real correlation surface
    for row in cps.chunks_exact_mut(fft_w) {
        fft_row_inv.process_with_scratch(row, &mut scratch);
    }
    transpose_complex(&cps, &mut transposed, fft_h, fft_w);
    for col in transposed.chunks_exact_mut(fft_h) {
        fft_col_inv.process_with_scratch(col, &mut scratch);
    }
    transpose_complex(&transposed, &mut cps, fft_w, fft_h);

    let inv_area = 1.0_f64 / (fft_len as f64);

    // Find global peak in real correlation surface
    let mut peak_val = f64::NEG_INFINITY;
    let mut peak_x = 0usize;
    let mut peak_y = 0usize;
    for y in 0..fft_h {
        let row_off = y * fft_w;
        for x in 0..fft_w {
            let v = (cps[row_off + x].re as f64) * inv_area;
            if v.is_finite() && v > peak_val {
                peak_val = v;
                peak_x = x;
                peak_y = y;
            }
        }
    }

    if !peak_val.is_finite() || peak_val <= 1e-12 {
        return Ok(PhaseCorrelateResult::ZERO);
    }

    // Wrap-around 5x5 weighted centroid refinement around (peak_x, peak_y)
    let mut resp_sum = 0.0_f64;
    let mut sum_dx = 0.0_f64;
    let mut sum_dy = 0.0_f64;
    for dy in -2..=2_isize {
        let yy = (peak_y as isize + dy).rem_euclid(fft_h as isize) as usize;
        let row_off = yy * fft_w;
        for dx in -2..=2_isize {
            let xx = (peak_x as isize + dx).rem_euclid(fft_w as isize) as usize;
            let val = (cps[row_off + xx].re as f64) * inv_area;
            if val.is_finite() {
                resp_sum += val;
                sum_dx += val * (dx as f64);
                sum_dy += val * (dy as f64);
            }
        }
    }

    if !resp_sum.is_finite() || resp_sum.abs() <= 1e-12 {
        return Ok(PhaseCorrelateResult::ZERO);
    }

    let off_x = sum_dx / resp_sum;
    let off_y = sum_dy / resp_sum;

    // Map unshifted peak index to signed shift matching OpenCV fftShift convention:
    // shifted_idx = (idx + N/2) % N; shift = shifted_idx - N/2.
    let half_w = fft_w / 2;
    let half_h = fft_h / 2;
    let base_x = ((peak_x + half_w) % fft_w) as f64 - (half_w as f64);
    let base_y = ((peak_y + half_h) % fft_h) as f64 - (half_h as f64);
    let shift_x = base_x + off_x;
    let shift_y = base_y + off_y;

    if !shift_x.is_finite() || !shift_y.is_finite() || !resp_sum.is_finite() {
        return Ok(PhaseCorrelateResult::ZERO);
    }

    Ok(PhaseCorrelateResult {
        shift_x,
        shift_y,
        response: resp_sum,
    })
}

// ===========================================================================
// 7. Deterministic Line Segment Detection (Hough + Collinear Pixel Walking)
// ===========================================================================

/// Configuration for deterministic [`detect_line_segments`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LineDetectConfig {
    pub rho_step: f64,
    pub theta_steps: usize,
    pub vote_threshold: usize,
    pub min_line_length: f64,
    pub max_line_gap: f64,
}

impl Default for LineDetectConfig {
    fn default() -> Self {
        Self {
            rho_step: 1.0,
            theta_steps: 180,
            vote_threshold: 20,
            min_line_length: 30.0,
            max_line_gap: 10.0,
        }
    }
}

/// Detected 2D line segment with canonical endpoints (`(x1, y1) <= (x2, y2)`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LineSegment {
    pub x1: i32,
    pub y1: i32,
    pub x2: i32,
    pub y2: i32,
    pub length: f64,
}

/// Clip the parametric line `p(s) = (p0x + s * dx, p0y + s * dy)` to the rectangle
/// `[0, w - 1] x [0, h - 1]`, returning `(s_min, s_max)` if it intersects the box.
fn clip_line_to_rect(
    p0x: f64,
    p0y: f64,
    dx: f64,
    dy: f64,
    max_x: f64,
    max_y: f64,
) -> Option<(f64, f64)> {
    let mut t_min = f64::NEG_INFINITY;
    let mut t_max = f64::INFINITY;

    let clip_axis = |p0: f64, d: f64, lo: f64, hi: f64, t_min: &mut f64, t_max: &mut f64| -> bool {
        if d.abs() < 1e-12 {
            p0 >= lo - 1e-9 && p0 <= hi + 1e-9
        } else {
            let mut t1 = (lo - p0) / d;
            let mut t2 = (hi - p0) / d;
            if t1 > t2 {
                std::mem::swap(&mut t1, &mut t2);
            }
            *t_min = t_min.max(t1);
            *t_max = t_max.min(t2);
            *t_min <= *t_max + 1e-9
        }
    };

    if !clip_axis(p0x, dx, 0.0, max_x, &mut t_min, &mut t_max) {
        return None;
    }
    if !clip_axis(p0y, dy, 0.0, max_y, &mut t_min, &mut t_max) {
        return None;
    }
    if !t_min.is_finite() || !t_max.is_finite() || t_min > t_max {
        return None;
    }
    Some((t_min, t_max))
}

#[derive(Debug, Clone, Copy)]
struct HoughBufferPlan {
    total_pixels: usize,
    theta_steps: usize,
    num_rho: usize,
    rho_offset: isize,
    acc_cells: usize,
    inv_rho: f64,
    half_band: i32,
}

/// Pure parameter and working-memory budget validation for [`detect_line_segments`].
///
/// Validates `remaining` (`W*H`), Hough accumulator (`acc`), worst-case `candidates`
/// (`(u32, usize, usize)`), and per-line `run_pixels` (`(usize, usize)`) so every individual
/// buffer AND their combined worst-case footprint strictly obey `MAX_ALLOC_BYTES` without
/// allocating a full-image foreground point list.
fn validate_hough_buffers_budget(
    width: u32,
    height: u32,
    config: LineDetectConfig,
) -> Result<HoughBufferPlan, VisionError> {
    let total_pixels = checked_plane_len_for::<u8>(width, height)?;
    if !config.rho_step.is_finite() || config.rho_step <= 0.0 {
        return Err(VisionError::InvalidParameter(format!(
            "rho_step must be finite and > 0 (got {})",
            config.rho_step
        )));
    }
    let half_band_f = config.rho_step.ceil().max(1.0);
    if !half_band_f.is_finite() || half_band_f > (MAX_HOUGH_HALF_BAND as f64) {
        return Err(VisionError::InvalidParameter(format!(
            "rho_step {} exceeds maximum scan half-band ({MAX_HOUGH_HALF_BAND})",
            config.rho_step
        )));
    }
    let half_band = half_band_f as i32;

    if config.theta_steps == 0 || config.theta_steps > MAX_HOUGH_THETA_STEPS {
        return Err(VisionError::InvalidParameter(format!(
            "theta_steps must be in 1..={MAX_HOUGH_THETA_STEPS} (got {})",
            config.theta_steps
        )));
    }
    if config.vote_threshold == 0 {
        return Err(VisionError::InvalidParameter(
            "vote_threshold must be > 0".to_string(),
        ));
    }
    if !config.min_line_length.is_finite() || config.min_line_length <= 0.0 {
        return Err(VisionError::InvalidParameter(format!(
            "min_line_length must be finite and > 0 (got {})",
            config.min_line_length
        )));
    }
    if !config.max_line_gap.is_finite() || config.max_line_gap < 0.0 {
        return Err(VisionError::InvalidParameter(format!(
            "max_line_gap must be finite and >= 0 (got {})",
            config.max_line_gap
        )));
    }

    let w = width as usize;
    let h = height as usize;
    let theta_steps = config.theta_steps;

    let inv_rho = 1.0 / config.rho_step;
    let diag = (w as f64).hypot(h as f64);
    let max_rho = diag + config.rho_step;
    let raw_half_bins_f = (max_rho / config.rho_step).ceil();
    if !inv_rho.is_finite()
        || !max_rho.is_finite()
        || !raw_half_bins_f.is_finite()
        || raw_half_bins_f < 0.0
        || raw_half_bins_f > (MAX_HOUGH_ACCUM_CELLS as f64)
    {
        return Err(VisionError::InvalidParameter(format!(
            "rho_step {} produces out-of-range Hough rho bins for {}x{}",
            config.rho_step, width, height
        )));
    }
    let half_bins = (raw_half_bins_f as usize)
        .checked_add(2)
        .ok_or_else(|| VisionError::InvalidParameter("Hough half_bins overflow".to_string()))?;
    let num_rho = half_bins
        .checked_mul(2)
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| VisionError::InvalidParameter("Hough num_rho overflow".to_string()))?;
    let rho_offset = isize::try_from(half_bins)
        .map_err(|_| VisionError::InvalidParameter("Hough rho_offset overflow".to_string()))?;
    let acc_cells = theta_steps.checked_mul(num_rho).ok_or_else(|| {
        VisionError::InvalidParameter("Hough accumulator cell count overflow".to_string())
    })?;
    if acc_cells > MAX_HOUGH_ACCUM_CELLS {
        return Err(VisionError::InvalidParameter(format!(
            "Hough accumulator ({theta_steps} x {num_rho} = {acc_cells} cells) exceeds limit ({MAX_HOUGH_ACCUM_CELLS})"
        )));
    }

    // Check accumulator, worst-case candidates, and worst-case per-line `run_pixels` budgets.
    checked_alloc_len(acc_cells, std::mem::size_of::<u32>(), "Hough accumulator")
        .map_err(|e| VisionError::InvalidParameter(e.to_string()))?;
    checked_alloc_len(
        acc_cells,
        std::mem::size_of::<(u32, usize, usize)>(),
        "Hough candidates",
    )
    .map_err(|e| VisionError::InvalidParameter(e.to_string()))?;

    let max_line_steps = (diag.ceil() as usize).checked_add(2).ok_or_else(|| {
        VisionError::InvalidParameter("Hough line step count overflow".to_string())
    })?;
    let band_width = (half_band as usize)
        .checked_mul(2)
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| VisionError::InvalidParameter("Hough band width overflow".to_string()))?;
    let max_run_pixels = max_line_steps.checked_mul(band_width).ok_or_else(|| {
        VisionError::InvalidParameter("Hough run_pixels capacity overflow".to_string())
    })?;
    checked_alloc_len(
        max_run_pixels,
        std::mem::size_of::<(usize, usize)>(),
        "Hough run_pixels",
    )
    .map_err(|e| VisionError::InvalidParameter(e.to_string()))?;

    let acc_bytes = acc_cells * std::mem::size_of::<u32>();
    let cand_bytes = acc_cells * std::mem::size_of::<(u32, usize, usize)>();
    let run_bytes = max_run_pixels * std::mem::size_of::<(usize, usize)>();
    let combined = total_pixels
        .checked_add(acc_bytes)
        .and_then(|v| v.checked_add(cand_bytes))
        .and_then(|v| v.checked_add(run_bytes))
        .ok_or_else(|| VisionError::InvalidParameter("Hough total budget overflow".to_string()))?;
    if combined > MAX_ALLOC_BYTES || combined > (isize::MAX as usize) {
        return Err(VisionError::InvalidParameter(format!(
            "Hough worst-case working memory ({combined} bytes for {width}x{height}) exceeds limit ({MAX_ALLOC_BYTES} bytes)"
        )));
    }

    Ok(HoughBufferPlan {
        total_pixels,
        theta_steps,
        num_rho,
        rho_offset,
        acc_cells,
        inv_rho,
        half_band,
    })
}

/// Deterministic pure-Rust standard Hough transform + collinear pixel-walking line segment
/// detector (zero RNG, replacing probabilistic `cv::HoughLinesP`).
///
/// Output segments have canonicalized endpoints `(x1, y1) <= (x2, y2)` and are deterministically
/// sorted by descending `length`, then lexicographical `(x1, y1, x2, y2)`.
pub fn detect_line_segments(
    mask: &[u8],
    width: u32,
    height: u32,
    config: LineDetectConfig,
) -> Result<Vec<LineSegment>, VisionError> {
    let plan = validate_hough_buffers_budget(width, height, config)?;
    if mask.len() != plan.total_pixels {
        return Err(VisionError::InvalidImage(format!(
            "plane buffer length {} does not match {}x{} ({})",
            mask.len(),
            width,
            height,
            plan.total_pixels
        )));
    }

    let w = width as usize;
    let h = height as usize;
    let theta_steps = plan.theta_steps;
    let num_rho = plan.num_rho;
    let rho_offset = plan.rho_offset;
    let inv_rho = plan.inv_rho;
    let half_band = plan.half_band;

    // Build working binary mask and count foreground pixels without allocating a full-image
    // coordinate list (`fg_points`).
    let mut remaining = vec![0u8; plan.total_pixels];
    let mut fg_count = 0usize;
    for (dst, &src) in remaining.iter_mut().zip(mask.iter()) {
        if src != 0 {
            *dst = 1;
            fg_count += 1;
        }
    }

    if fg_count < config.vote_threshold {
        return Ok(Vec::new());
    }

    // Build trigonometric lookup table for theta in [0, PI).
    let mut cos_tab = Vec::with_capacity(theta_steps);
    let mut sin_tab = Vec::with_capacity(theta_steps);
    for t in 0..theta_steps {
        let theta = (t as f64) * PI / (theta_steps as f64);
        cos_tab.push(theta.cos());
        sin_tab.push(theta.sin());
    }

    // Accumulate votes by streaming foreground pixels row-by-row from `remaining`.
    let mut acc = vec![0u32; plan.acc_cells];
    for y in 0..h {
        let row = &remaining[y * w..(y + 1) * w];
        let yf = y as f64;
        for (x, &v) in row.iter().enumerate() {
            if v == 0 {
                continue;
            }
            let xf = x as f64;
            for t in 0..theta_steps {
                let scaled = (xf * cos_tab[t] + yf * sin_tab[t]) * inv_rho;
                if !scaled.is_finite() {
                    continue;
                }
                let r_idx = (scaled.round() as isize).checked_add(rho_offset);
                if let Some(idx) = r_idx {
                    if idx >= 0 && (idx as usize) < num_rho {
                        acc[t * num_rho + (idx as usize)] += 1;
                    }
                }
            }
        }
    }

    // Gather all bins meeting vote_threshold, sorted deterministically by (votes desc, t asc, r asc).
    let vote_thr_u32 = config.vote_threshold.min(u32::MAX as usize) as u32;
    let mut candidates: Vec<(u32, usize, usize)> = Vec::new();
    for t in 0..theta_steps {
        let base = t * num_rho;
        for r in 0..num_rho {
            let v = acc[base + r];
            if v >= vote_thr_u32 {
                candidates.push((v, t, r));
            }
        }
    }
    candidates.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)).then_with(|| a.2.cmp(&b.2)));

    let max_xf = (w - 1) as f64;
    let max_yf = (h - 1) as f64;
    let mut segments: Vec<LineSegment> = Vec::new();

    // Reusable per-line pixel buffer
    let mut run_pixels: Vec<(usize, usize)> = Vec::new();

    for &(_init_votes, t, r) in &candidates {
        let cos_t = cos_tab[t];
        let sin_t = sin_tab[t];
        let rho = ((r as isize - rho_offset) as f64) * config.rho_step;

        // Point on line closest to origin + unit direction along line
        let p0x = rho * cos_t;
        let p0y = rho * sin_t;
        let dx = -sin_t;
        let dy = cos_t;

        let Some((s_min, s_max)) = clip_line_to_rect(p0x, p0y, dx, dy, max_xf, max_yf) else {
            continue;
        };

        // Step by 1.0 pixel along the line direction (since (dx, dy) is unit-length).
        let num_steps = ((s_max - s_min).floor() as isize).max(0) as usize + 1;

        // First quick pass: verify enough unconsumed pixels remain near this line.
        // We check the perpendicular corridor [-half_band..=half_band] around each step.
        let mut live_steps = 0usize;
        for step in 0..num_steps {
            let s = s_min + (step as f64);
            let px = p0x + s * dx;
            let py = p0y + s * dy;
            let mut hit = false;
            for perp in -half_band..=half_band {
                let qx = (px + (perp as f64) * cos_t).round() as i32;
                let qy = (py + (perp as f64) * sin_t).round() as i32;
                if qx >= 0 && (qx as usize) < w && qy >= 0 && (qy as usize) < h {
                    if remaining[(qy as usize) * w + (qx as usize)] != 0 {
                        hit = true;
                        break;
                    }
                }
            }
            if hit {
                live_steps += 1;
            }
        }
        if live_steps < config.vote_threshold {
            continue;
        }

        // Second pass: walk collinearly along the clipped line, bridging gaps <= max_line_gap.
        let mut seg_start: Option<(i32, i32)> = None;
        let mut seg_end: (i32, i32) = (0, 0);
        let mut seg_hit_steps = 0usize;
        let mut gap = 0.0_f64;
        run_pixels.clear();

        let flush_segment = |seg_start: &mut Option<(i32, i32)>,
                             seg_end: (i32, i32),
                             seg_hit_steps: &mut usize,
                             run_pixels: &mut Vec<(usize, usize)>,
                             remaining: &mut [u8],
                             segments: &mut Vec<LineSegment>| {
            if let Some(start) = seg_start.take() {
                let len = ((seg_end.0 - start.0) as f64).hypot((seg_end.1 - start.1) as f64);
                let min_hits = config
                    .vote_threshold
                    .min((config.min_line_length.ceil() as usize).max(2))
                    .max(2);
                if len >= config.min_line_length && *seg_hit_steps >= min_hits {
                    let (p1, p2) = if (start.0, start.1) <= (seg_end.0, seg_end.1) {
                        (start, seg_end)
                    } else {
                        (seg_end, start)
                    };
                    segments.push(LineSegment {
                        x1: p1.0,
                        y1: p1.1,
                        x2: p2.0,
                        y2: p2.1,
                        length: len,
                    });
                    for &(rx, ry) in run_pixels.iter() {
                        remaining[ry * w + rx] = 0;
                    }
                }
            }
            *seg_hit_steps = 0;
            run_pixels.clear();
        };

        for step in 0..num_steps {
            let s = s_min + (step as f64);
            let px = p0x + s * dx;
            let py = p0y + s * dy;

            let mut best_pt: Option<(i32, i32, f64)> = None;
            let step_start_len = run_pixels.len();

            for perp in -half_band..=half_band {
                let qx = (px + (perp as f64) * cos_t).round() as i32;
                let qy = (py + (perp as f64) * sin_t).round() as i32;
                if qx >= 0 && (qx as usize) < w && qy >= 0 && (qy as usize) < h {
                    let ux = qx as usize;
                    let uy = qy as usize;
                    if remaining[uy * w + ux] != 0 {
                        run_pixels.push((ux, uy));
                        let dist_err = ((qx as f64) * cos_t + (qy as f64) * sin_t - rho).abs();
                        if best_pt.is_none_or(|b| dist_err < b.2) {
                            best_pt = Some((qx, qy, dist_err));
                        }
                    }
                }
            }

            if let Some((hx, hy, _)) = best_pt {
                if seg_start.is_none() {
                    seg_start = Some((hx, hy));
                }
                seg_end = (hx, hy);
                seg_hit_steps += 1;
                gap = 0.0;
            } else {
                // Ensure no partial pixels left if no hit
                run_pixels.truncate(step_start_len);
                if seg_start.is_some() {
                    gap += 1.0;
                    if gap > config.max_line_gap {
                        flush_segment(
                            &mut seg_start,
                            seg_end,
                            &mut seg_hit_steps,
                            &mut run_pixels,
                            &mut remaining,
                            &mut segments,
                        );
                        gap = 0.0;
                    }
                }
            }
        }

        flush_segment(
            &mut seg_start,
            seg_end,
            &mut seg_hit_steps,
            &mut run_pixels,
            &mut remaining,
            &mut segments,
        );
    }

    segments.sort_by(|a, b| {
        b.length
            .total_cmp(&a.length)
            .then_with(|| (a.x1, a.y1, a.x2, a.y2).cmp(&(b.x1, b.y1, b.x2, b.y2)))
    });

    Ok(segments)
}

// ===========================================================================
// 8. Class-Agnostic Bounding Box NMS
// ===========================================================================

/// Axis-aligned bounding box in `(x, y, width, height)` format matching OpenCV `cv::dnn::NMSBoxes`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoundingBox {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl BoundingBox {
    pub const fn new(x: f32, y: f32, w: f32, h: f32) -> Self {
        Self { x, y, w, h }
    }

    #[inline]
    fn is_valid(&self) -> bool {
        self.x.is_finite()
            && self.y.is_finite()
            && self.w.is_finite()
            && self.h.is_finite()
            && self.w > 0.0
            && self.h > 0.0
    }
}

#[inline]
fn box_iou(a: &BoundingBox, b: &BoundingBox) -> f64 {
    let aw = (a.w as f64).max(0.0);
    let ah = (a.h as f64).max(0.0);
    let bw = (b.w as f64).max(0.0);
    let bh = (b.h as f64).max(0.0);

    let ax1 = a.x as f64;
    let ay1 = a.y as f64;
    let ax2 = ax1 + aw;
    let ay2 = ay1 + ah;

    let bx1 = b.x as f64;
    let by1 = b.y as f64;
    let bx2 = bx1 + bw;
    let by2 = by1 + bh;

    let ix1 = ax1.max(bx1);
    let iy1 = ay1.max(by1);
    let ix2 = ax2.min(bx2);
    let iy2 = ay2.min(by2);
    let iw = (ix2 - ix1).max(0.0);
    let ih = (iy2 - iy1).max(0.0);
    let inter = iw * ih;
    if inter <= 0.0 {
        return 0.0;
    }
    let union = aw * ah + bw * bh - inter;
    if union <= 0.0 {
        0.0
    } else {
        inter / union
    }
}

/// Class-agnostic greedy non-maximum suppression aligned with OpenCV `cv::dnn::NMSBoxes`.
///
/// - Filters finite scores with `score >= score_thr` and finite positive-area boxes
///   (`w > 0.0 && h > 0.0`, ignoring `NaN` / non-finite / negative or zero-area boxes).
/// - Sorts candidates deterministically by descending score, breaking ties by ascending index.
/// - Retains a candidate if its IoU against every already-kept box is `<= iou_thr`.
pub fn nms_boxes(
    boxes: &[BoundingBox],
    scores: &[f32],
    score_thr: f32,
    iou_thr: f32,
) -> Vec<usize> {
    if score_thr.is_nan() || iou_thr.is_nan() {
        return Vec::new();
    }
    let n = boxes.len().min(scores.len());
    if n == 0 {
        return Vec::new();
    }

    let mut order: Vec<(usize, f32)> = Vec::with_capacity(n);
    for i in 0..n {
        let s = scores[i];
        if s.is_finite() && s >= score_thr && boxes[i].is_valid() {
            order.push((i, s));
        }
    }

    order.sort_by(|a, b| match b.1.total_cmp(&a.1) {
        Ordering::Equal => a.0.cmp(&b.0),
        other => other,
    });

    let iou_thr_f64 = iou_thr as f64;
    let mut kept: Vec<usize> = Vec::with_capacity(order.len());
    for (idx, _) in order {
        let cand = &boxes[idx];
        let mut keep = true;
        for &kept_idx in &kept {
            if box_iou(cand, &boxes[kept_idx]) > iou_thr_f64 {
                keep = false;
                break;
            }
        }
        if keep {
            kept.push(idx);
        }
    }
    kept
}

// ===========================================================================
// 9. Integral-Image Box Blur & Numerically Stable Softmax / Argmax
// ===========================================================================

/// Reflect index `idx` into `[0, len)` in `O(1)` time matching OpenCV `BORDER_REFLECT_101`
/// (`gfedcb|abcdefgh|gfedcba`).
#[inline]
fn reflect_101(idx: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let last = (len - 1) as i128;
    let period = 2 * last;
    let m = (idx as i128).rem_euclid(period);
    let reflected = if m <= last { m } else { period - m };
    reflected as usize
}

/// Exact integer division with IEEE 754 round-half-to-even (matching OpenCV `cv::blur` `cvRound`).
#[inline]
fn div_round_ties_even_u64(sum: u64, area: u64) -> u8 {
    let q = sum / area;
    let r = sum % area;
    let twice_r = r * 2;
    let rounded = if twice_r > area || (twice_r == area && (q & 1) == 1) {
        q + 1
    } else {
        q
    };
    rounded.min(255) as u8
}

/// Mean box blur on a single-channel `u8` image using a `u64` integral image with exact
/// OpenCV `BORDER_REFLECT_101` boundary handling and ties-to-even rounding (`cv::blur`).
pub fn box_blur_u8(
    src: &[u8],
    width: u32,
    height: u32,
    kw: u32,
    kh: u32,
) -> Result<Vec<u8>, VisionError> {
    let total = validate_u8_plane(src, width, height)?;
    if kw == 0 || kh == 0 {
        return Err(VisionError::InvalidParameter(format!(
            "blur kernel dimensions must be non-zero (got {kw}x{kh})"
        )));
    }
    if kw == 1 && kh == 1 {
        return Ok(src.to_vec());
    }

    let w = width as usize;
    let h = height as usize;
    let kw_u = kw as usize;
    let kh_u = kh as usize;
    let ax = kw_u / 2;
    let ay = kh_u / 2;

    let pad_w = w
        .checked_add(kw_u - 1)
        .ok_or_else(|| VisionError::InvalidParameter("box_blur padded width overflow".to_string()))?;
    let pad_h = h
        .checked_add(kh_u - 1)
        .ok_or_else(|| VisionError::InvalidParameter("box_blur padded height overflow".to_string()))?;
    let ii_stride = pad_w
        .checked_add(1)
        .ok_or_else(|| VisionError::InvalidParameter("box_blur integral width overflow".to_string()))?;
    let ii_rows = pad_h
        .checked_add(1)
        .ok_or_else(|| VisionError::InvalidParameter("box_blur integral height overflow".to_string()))?;
    let ii_elems = ii_rows
        .checked_mul(ii_stride)
        .ok_or_else(|| VisionError::InvalidParameter("box_blur integral size overflow".to_string()))?;
    checked_alloc_len(pad_w, std::mem::size_of::<usize>(), "box_blur x_map")
        .map_err(|e| VisionError::InvalidParameter(e.to_string()))?;
    checked_alloc_len(ii_elems, std::mem::size_of::<u64>(), "box_blur integral image")
        .map_err(|e| VisionError::InvalidParameter(e.to_string()))?;

    // Precompute x reflection map for padded columns
    let mut x_map = Vec::with_capacity(pad_w);
    for px in 0..pad_w {
        x_map.push(reflect_101((px as isize) - (ax as isize), w));
    }

    // Build (pad_h + 1) x (pad_w + 1) u64 integral image
    let mut ii = vec![0u64; ii_elems];
    for py in 0..pad_h {
        let sy = reflect_101((py as isize) - (ay as isize), h);
        let src_row = &src[sy * w..(sy + 1) * w];
        let prev_ii = py * ii_stride;
        let cur_ii = (py + 1) * ii_stride;
        let mut row_sum = 0u64;
        for px in 0..pad_w {
            row_sum += src_row[x_map[px]] as u64;
            ii[cur_ii + px + 1] = ii[prev_ii + px + 1] + row_sum;
        }
    }

    let area = (kw_u as u64) * (kh_u as u64);
    let mut out = vec![0u8; total];
    for y in 0..h {
        let top_off = y * ii_stride;
        let bot_off = (y + kh_u) * ii_stride;
        let dst_row = &mut out[y * w..(y + 1) * w];
        for x in 0..w {
            let sum = ii[bot_off + x + kw_u] + ii[top_off + x]
                - ii[top_off + x + kw_u]
                - ii[bot_off + x];
            dst_row[x] = div_round_ties_even_u64(sum, area);
        }
    }
    Ok(out)
}

/// Numerically stable 1D softmax with max-subtraction and `NaN` / `±inf` guards.
///
/// - Empty input returns empty `Vec`.
/// - Any `NaN` input yields an all-zero vector (never leaks `NaN`).
/// - Positive infinities split probability mass uniformly among `+inf` entries.
/// - All `-inf` yields uniform `1 / n`.
pub fn softmax_1d(logits: &[f32]) -> Vec<f32> {
    let n = logits.len();
    if n == 0 {
        return Vec::new();
    }

    let mut max_v = f32::NEG_INFINITY;
    let mut pos_inf_count = 0usize;
    for &v in logits {
        if v.is_nan() {
            return vec![0.0_f32; n];
        }
        if v == f32::INFINITY {
            pos_inf_count += 1;
        } else if v > max_v {
            max_v = v;
        }
    }

    if pos_inf_count > 0 {
        let w = (1.0_f64 / (pos_inf_count as f64)) as f32;
        return logits
            .iter()
            .map(|&v| if v == f32::INFINITY { w } else { 0.0_f32 })
            .collect();
    }

    if max_v == f32::NEG_INFINITY {
        let uniform = (1.0_f64 / (n as f64)) as f32;
        return vec![uniform; n];
    }

    let max_f64 = max_v as f64;
    let mut exps = Vec::with_capacity(n);
    let mut sum = 0.0_f64;
    for &v in logits {
        let e = ((v as f64) - max_f64).exp();
        exps.push(e);
        sum += e;
    }

    if !sum.is_finite() || sum <= 0.0 {
        return vec![0.0_f32; n];
    }
    let inv_sum = 1.0_f64 / sum;
    exps.into_iter().map(|e| (e * inv_sum) as f32).collect()
}

fn validate_chw_shape(
    logits: &[f32],
    channels: usize,
    height: usize,
    width: usize,
) -> Result<usize, VisionError> {
    if channels == 0 || height == 0 || width == 0 {
        return Err(VisionError::InvalidImage(format!(
            "CHW tensor dimensions must be non-zero (got {channels}x{height}x{width})"
        )));
    }
    let hw = height.checked_mul(width).ok_or_else(|| {
        VisionError::InvalidImage(format!("tensor HxW {height}x{width} overflows usize"))
    })?;
    let expected = channels.checked_mul(hw).ok_or_else(|| {
        VisionError::InvalidImage(format!(
            "tensor CxHxW {channels}x{height}x{width} overflows usize"
        ))
    })?;
    if logits.len() != expected {
        return Err(VisionError::InvalidImage(format!(
            "CHW tensor length {} does not match {}x{}x{} ({expected})",
            logits.len(),
            channels,
            height,
            width
        )));
    }
    Ok(hw)
}

/// Channel-wise numerically stable softmax over a tightly-packed `[C, H, W]` `f32` tensor.
pub fn softmax_chw(
    logits: &[f32],
    channels: usize,
    height: usize,
    width: usize,
) -> Result<Vec<f32>, VisionError> {
    let hw = validate_chw_shape(logits, channels, height, width)?;
    let mut out = vec![0.0_f32; channels * hw];
    let mut col = vec![0.0_f32; channels];

    for p in 0..hw {
        for c in 0..channels {
            col[c] = logits[c * hw + p];
        }
        let probs = softmax_1d(&col);
        for c in 0..channels {
            out[c * hw + p] = probs[c];
        }
    }
    Ok(out)
}

/// Channel-wise numerically stable softmax returning only the `[H, W]` probability plane for
/// `target_class` without allocating a full `[C, H, W]` output tensor.
pub fn softmax_chw_class(
    logits: &[f32],
    channels: usize,
    height: usize,
    width: usize,
    target_class: usize,
) -> Result<Vec<f32>, VisionError> {
    let hw = validate_chw_shape(logits, channels, height, width)?;
    if target_class >= channels {
        return Err(VisionError::InvalidParameter(format!(
            "target_class {target_class} out of range for channels={channels}"
        )));
    }

    let mut out = vec![0.0_f32; hw];
    for p in 0..hw {
        let mut max_v = f32::NEG_INFINITY;
        let mut has_nan = false;
        let mut pos_inf_count = 0usize;
        for c in 0..channels {
            let v = logits[c * hw + p];
            if v.is_nan() {
                has_nan = true;
                break;
            }
            if v == f32::INFINITY {
                pos_inf_count += 1;
            } else if v > max_v {
                max_v = v;
            }
        }
        if has_nan {
            out[p] = 0.0;
            continue;
        }
        let target_v = logits[target_class * hw + p];
        if pos_inf_count > 0 {
            out[p] = if target_v == f32::INFINITY {
                (1.0_f64 / (pos_inf_count as f64)) as f32
            } else {
                0.0
            };
            continue;
        }
        if max_v == f32::NEG_INFINITY {
            out[p] = (1.0_f64 / (channels as f64)) as f32;
            continue;
        }
        let max_f64 = max_v as f64;
        let mut sum = 0.0_f64;
        for c in 0..channels {
            sum += ((logits[c * hw + p] as f64) - max_f64).exp();
        }
        if sum.is_finite() && sum > 0.0 {
            out[p] = (((target_v as f64) - max_f64).exp() / sum) as f32;
        }
    }
    Ok(out)
}

/// Deterministic channel-wise `argmax` over a `[C, H, W]` `f32` tensor (`C <= 256`),
/// returning an `[H, W]` `u8` class map (ties break toward the lowest channel index; `NaN`s
/// are skipped).
pub fn argmax_chw(
    logits: &[f32],
    channels: usize,
    height: usize,
    width: usize,
) -> Result<Vec<u8>, VisionError> {
    let hw = validate_chw_shape(logits, channels, height, width)?;
    if channels > 256 {
        return Err(VisionError::InvalidParameter(format!(
            "argmax_chw supports at most 256 channels (got {channels})"
        )));
    }
    let mut out = vec![0u8; hw];
    for p in 0..hw {
        let mut best_c = 0u8;
        let mut best_v = f32::NEG_INFINITY;
        let mut found = false;
        for c in 0..channels {
            let v = logits[c * hw + p];
            if v.is_nan() {
                continue;
            }
            if !found || v > best_v {
                best_v = v;
                best_c = c as u8;
                found = true;
            }
        }
        out[p] = best_c;
    }
    Ok(out)
}

// ===========================================================================
// 10. Pure-Rust 2D Convex Hull (Andrew Monotone Chain) & Convex Polygon Fill
// ===========================================================================

/// Compute the 2D convex hull of `points` in counter-clockwise order using Andrew's monotone
/// chain algorithm (`O(n log n)`, strictly deterministic, zero OpenCV).
///
/// Deduplicates identical coordinates and omits collinear interior points along hull edges.
/// Returns fewer than 3 vertices when the input has `< 3` unique non-collinear points.
pub fn convex_hull_2d(points: &[(i32, i32)]) -> Vec<(i32, i32)> {
    if points.is_empty() {
        return Vec::new();
    }
    let mut pts = points.to_vec();
    pts.sort_unstable();
    pts.dedup();
    if pts.len() <= 2 {
        return pts;
    }

    #[inline]
    fn cross(o: (i32, i32), a: (i32, i32), b: (i32, i32)) -> i128 {
        let ax = i128::from(a.0) - i128::from(o.0);
        let ay = i128::from(a.1) - i128::from(o.1);
        let bx = i128::from(b.0) - i128::from(o.0);
        let by = i128::from(b.1) - i128::from(o.1);
        ax * by - ay * bx
    }

    let mut lower: Vec<(i32, i32)> = Vec::with_capacity(pts.len());
    for &p in &pts {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0 {
            lower.pop();
        }
        lower.push(p);
    }

    let mut upper: Vec<(i32, i32)> = Vec::with_capacity(pts.len());
    for &p in pts.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0 {
            upper.pop();
        }
        upper.push(p);
    }

    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

/// Rasterize a convex polygon (`hull`, ordered cyclically) into a `width × height` `u8` mask
/// using deterministic integer scanline filling, writing `value` to all interior & boundary pixels.
pub fn fill_convex_poly_u8(
    mask: &mut [u8],
    width: u32,
    height: u32,
    hull: &[(i32, i32)],
    value: u8,
) -> Result<(), VisionError> {
    let expected = checked_plane_len_for::<u8>(width, height)?;
    if mask.len() != expected {
        return Err(VisionError::InvalidImage(format!(
            "mask buffer length {} does not match {}x{} ({expected})",
            mask.len(),
            width,
            height
        )));
    }
    if hull.is_empty() {
        return Ok(());
    }
    let w_i = width as i32;
    let h_i = height as i32;
    let w_u = width as usize;

    if hull.len() == 1 {
        let (x, y) = hull[0];
        if x >= 0 && x < w_i && y >= 0 && y < h_i {
            mask[(y as usize) * w_u + (x as usize)] = value;
        }
        return Ok(());
    }

    let raw_min_y = hull.iter().map(|&(_, y)| y).min().unwrap_or(0);
    let raw_max_y = hull.iter().map(|&(_, y)| y).max().unwrap_or(0);
    if raw_max_y < 0 || raw_min_y >= h_i {
        return Ok(());
    }
    let min_y = raw_min_y.max(0);
    let max_y = raw_max_y.min(h_i.saturating_sub(1));
    let n = hull.len();
    let max_x_f = f64::from(w_i.saturating_sub(1));

    for y in min_y..=max_y {
        let mut x_lo = f64::INFINITY;
        let mut x_hi = f64::NEG_INFINITY;
        let yf = f64::from(y);
        for i in 0..n {
            let (x0, y0) = hull[i];
            let (x1, y1) = hull[(i + 1) % n];
            if y0 == y1 {
                if y == y0 {
                    x_lo = x_lo.min(f64::from(x0.min(x1)));
                    x_hi = x_hi.max(f64::from(x0.max(x1)));
                }
                continue;
            }
            let (ya, yb) = if y0 < y1 { (y0, y1) } else { (y1, y0) };
            if y >= ya && y <= yb {
                let dy = f64::from(y1) - f64::from(y0);
                let dx = f64::from(x1) - f64::from(x0);
                let t = (yf - f64::from(y0)) / dy;
                let x_int = f64::from(x0) + t * dx;
                x_lo = x_lo.min(x_int);
                x_hi = x_hi.max(x_int);
            }
        }
        // Clip scanline interval against `[0, width - 1]` BEFORE clamping so off-canvas segments
        // never paint bogus pixels on column `0` or `width - 1`.
        if x_lo <= x_hi && x_hi >= 0.0 && x_lo <= max_x_f {
            let clipped_lo = x_lo.max(0.0);
            let clipped_hi = x_hi.min(max_x_f);
            let ix0 = (clipped_lo.ceil() as i32).clamp(0, w_i.saturating_sub(1));
            let ix1 = (clipped_hi.floor() as i32).clamp(0, w_i.saturating_sub(1));
            let (sx0, sx1) = if ix0 <= ix1 {
                (ix0, ix1)
            } else {
                let mid = ((0.5 * (clipped_lo + clipped_hi)).round() as i32)
                    .clamp(0, w_i.saturating_sub(1));
                (mid, mid)
            };
            let row_off = (y as usize) * w_u;
            for x in sx0..=sx1 {
                mask[row_off + (x as usize)] = value;
            }
        }
    }
    Ok(())
}

// ===========================================================================
// Unit Tests: OpenCV 4.10 Offline Goldens, Edge Cases & Release Perf Budget
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn fnv1a_u8(data: &[u8]) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325_u64;
        for &b in data {
            h ^= b as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        h
    }

    fn fnv1a_u32_le(data: &[u32]) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325_u64;
        for &v in data {
            for b in v.to_le_bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
        }
        h
    }

    fn lcg_bytes(n: usize, seed: u64) -> Vec<u8> {
        let mut state = seed;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            out.push((state >> 56) as u8);
        }
        out
    }

    // -----------------------------------------------------------------------
    // 1. INTER_NEAREST vs OpenCV 4.10 (0 pixel diff across full buffers)
    // -----------------------------------------------------------------------

    #[test]
    fn inter_nearest_matches_opencv_410_zero_diff() {
        let cases: &[(u32, u32, u32, u32, u64, u64)] = &[
            (480, 288, 1280, 720, 101, 0xd926_5ca6_9ef4_9d1c),
            (320, 192, 1280, 720, 102, 0xd3c8_b832_2283_1891),
            (320, 180, 1280, 720, 103, 0x88ce_13d6_9fa2_de75),
            (17, 13, 41, 29, 104, 0x1282_6f27_757e_041b),
            (41, 29, 17, 13, 105, 0xa172_c29a_6cb4_6146),
        ];
        for &(sw, sh, dw, dh, seed, expected_hash) in cases {
            let src = lcg_bytes((sw * sh) as usize, seed);
            let dst = resize_mask_nearest(&src, sw, sh, dw, dh).unwrap();
            assert_eq!(dst.len(), (dw * dh) as usize);
            assert_eq!(
                fnv1a_u8(&dst),
                expected_hash,
                "INTER_NEAREST mask hash mismatch for {sw}x{sh}->{dw}x{dh}"
            );
        }

        let bgr_src = BgrImage::new(19, 13, lcg_bytes(19 * 13 * 3, 201)).unwrap();
        let bgr_dst = resize_bgr_nearest(&bgr_src, 53, 37).unwrap();
        assert_eq!(bgr_dst.width(), 53);
        assert_eq!(bgr_dst.height(), 37);
        assert_eq!(fnv1a_u8(bgr_dst.data()), 0x6fad_4f7a_32c6_658f);

        // Error safety
        assert!(resize_mask_nearest(&[], 0, 10, 10, 10).is_err());
        assert!(resize_mask_nearest(&[0u8; 4], 2, 2, 0, 2).is_err());
        assert!(resize_mask_nearest(&[0u8; 3], 2, 2, 4, 4).is_err());
        assert!(resize_bgr_nearest(&bgr_src, 0, 10).is_err());
    }

    // -----------------------------------------------------------------------
    // 2. BGR2LAB 8U vs OpenCV 4.10 (max abs diff <= 1 across 350-color grid)
    // -----------------------------------------------------------------------

    const GOLDEN_LAB_GRID_VALS: [u8; 7] = [0, 1, 12, 64, 128, 192, 255];
    const GOLDEN_LAB_EXTRA_BGR: [[u8; 3]; 7] = [
        [10, 20, 30],
        [200, 150, 50],
        [5, 250, 120],
        [250, 5, 120],
        [40, 40, 240],
        [230, 210, 180],
        [15, 180, 245],
    ];
    #[rustfmt::skip]
    const GOLDEN_LAB_EXPECTED: &[[u8; 3]] = &[
        [0,128,128], [0,128,128], [2,130,130], [25,159,143], [65,176,166], [102,192,182], [136,208,195], [1,126,129],
        [1,128,129], [2,132,130], [26,157,144], [65,176,166], [102,193,182], [136,208,195], [7,122,132], [7,122,132],
        [8,126,133], [30,153,146], [67,174,166], [103,191,182], [137,207,195], [58,97,159], [58,97,158], [58,98,158],
        [66,120,163], [88,152,173], [116,177,185], [146,197,197], [118,76,178], [118,76,178], [118,77,178], [122,88,180],
        [132,115,185], [150,145,193], [171,171,202], [173,58,195], [173,58,195], [173,59,195], [175,66,196], [181,84,199],
        [192,111,204], [207,138,211], [224,42,211], [224,42,211], [224,42,211], [225,47,212], [229,60,214], [237,82,217],
        [248,106,223], [0,128,127], [0,130,127], [2,132,129], [25,159,142], [65,176,165], [102,193,182], [136,208,195],
        [1,128,128], [1,128,128], [2,132,129], [26,157,143], [65,176,165], [102,193,182], [136,208,195], [7,122,131],
        [7,124,131], [8,128,132], [30,153,145], [67,174,166], [103,192,182], [137,207,195], [58,97,158], [58,97,158],
        [58,98,158], [66,120,162], [88,152,172], [116,177,184], [146,197,196], [118,76,178], [118,76,178], [118,77,178],
        [122,88,179], [132,115,184], [150,145,192], [171,171,202], [173,58,195], [173,58,195], [173,59,195], [175,66,196],
        [181,85,199], [192,111,204], [207,138,211], [224,42,211], [224,42,211], [224,42,211], [225,47,212], [229,60,214],
        [237,82,217], [248,106,222], [1,130,123], [1,130,123], [2,134,124], [26,158,138], [65,176,161], [102,193,178],
        [136,208,192], [1,130,123], [2,128,124], [3,132,125], [27,157,139], [66,176,161], [102,193,178], [136,208,192],
        [7,126,126], [8,124,127], [9,128,128], [31,152,141], [68,174,161], [103,191,178], [137,207,192], [58,97,153],
        [58,97,153], [58,99,153], [67,121,158], [88,152,168], [116,177,181], [146,197,194], [118,77,175], [118,77,175],
        [118,78,176], [122,89,177], [132,115,182], [150,145,191], [171,171,200], [173,59,194], [173,59,194], [173,59,194],
        [175,66,195], [181,85,198], [192,111,203], [207,138,210], [224,42,210], [224,42,210], [224,42,210], [225,47,211],
        [229,60,213], [237,82,217], [248,107,222], [9,151,91], [9,151,91], [10,154,91], [32,164,105], [68,179,128],
        [103,194,150], [137,209,169], [9,151,91], [10,151,91], [11,154,92], [33,163,106], [68,179,128], [104,194,150],
        [137,209,169], [15,146,94], [16,144,95], [17,147,96], [36,160,108], [70,177,130], [105,193,150], [138,208,169],
        [61,110,123], [61,110,123], [61,112,123], [69,128,128], [90,155,141], [117,179,157], [146,199,173], [119,82,154],
        [119,83,154], [119,83,154], [123,93,156], [133,118,162], [151,147,172], [172,172,183], [174,62,179], [174,62,179],
        [174,63,179], [176,69,180], [182,87,184], [193,112,190], [208,139,197], [224,44,200], [224,44,200], [224,45,200],
        [226,49,201], [230,62,203], [237,83,207], [248,108,212], [33,175,63], [33,175,63], [34,176,64], [47,178,73],
        [76,187,91], [108,199,112], [140,212,132], [34,174,64], [34,174,64], [35,175,64], [48,178,73], [76,187,92],
        [108,199,112], [140,212,132], [38,170,66], [38,170,66], [38,171,67], [51,174,75], [78,185,93], [109,198,113],
        [141,212,133], [70,137,87], [70,137,87], [71,138,88], [77,147,92], [96,165,104], [121,185,120], [149,202,137],
        [123,99,119], [123,99,120], [123,100,120], [127,108,122], [137,128,128], [153,153,138], [174,176,151], [176,72,149],
        [176,72,149], [176,73,149], [178,78,150], [184,95,154], [195,118,160], [210,143,169], [226,51,175], [226,51,175],
        [226,52,175], [227,56,175], [231,68,178], [239,88,182], [249,111,188], [59,192,41], [59,192,41], [59,192,41],
        [68,193,47], [89,198,61], [116,207,79], [146,218,98], [59,192,41], [59,191,41], [60,192,42], [68,193,47],
        [89,198,61], [117,207,79], [146,218,98], [61,189,42], [61,189,43], [62,189,43], [70,191,48], [90,197,62],
        [117,206,80], [147,218,98], [84,163,57], [84,163,57], [84,164,58], [90,168,61], [105,180,71], [128,194,86],
        [155,208,103], [130,122,86], [130,122,87], [130,123,87], [133,128,89], [143,143,95], [158,163,105], [178,183,117],
        [180,89,117], [180,89,117], [180,90,117], [182,94,118], [188,108,121], [198,128,128], [213,151,137], [228,64,144],
        [229,64,144], [229,64,144], [230,67,145], [234,79,147], [241,97,152], [252,118,158], [82,207,20], [83,207,20],
        [83,207,20], [88,208,24], [104,211,35], [128,217,50], [154,226,67], [83,207,20], [83,207,20], [83,207,21],
        [88,208,24], [105,211,35], [128,217,50], [154,226,67], [84,205,21], [84,205,21], [85,205,22], [90,206,25],
        [106,210,36], [129,216,51], [155,226,68], [101,186,32], [101,186,32], [101,186,32], [105,188,35], [118,195,44],
        [138,205,57], [162,217,72], [140,147,57], [140,147,57], [140,147,57], [142,151,59], [151,161,65], [166,176,74],
        [184,193,86], [186,110,86], [186,110,86], [186,110,86], [188,114,87], [193,124,91], [203,141,97], [217,161,106],
        [233,80,114], [233,80,114], [233,80,114], [234,83,115], [238,93,117], [245,108,122], [255,128,128], [18,132,135],
        [150,116,94], [225,60,212], [101,209,35], [133,200,179], [211,122,115], [197,140,206],
    ];

    #[test]
    fn bgr_to_lab_u8_matches_opencv_410_within_1() {
        let mut bgr_bytes = Vec::with_capacity(GOLDEN_LAB_EXPECTED.len() * 3);
        for &b in &GOLDEN_LAB_GRID_VALS {
            for &g in &GOLDEN_LAB_GRID_VALS {
                for &r in &GOLDEN_LAB_GRID_VALS {
                    bgr_bytes.extend_from_slice(&[b, g, r]);
                }
            }
        }
        for &px in &GOLDEN_LAB_EXTRA_BGR {
            bgr_bytes.extend_from_slice(&px);
        }
        assert_eq!(bgr_bytes.len(), GOLDEN_LAB_EXPECTED.len() * 3);

        let img = BgrImage::new(GOLDEN_LAB_EXPECTED.len() as u32, 1, bgr_bytes).unwrap();
        let lab = bgr_to_lab_u8(&img);

        let mut max_diff = 0i32;
        let mut exact = 0usize;
        for (i, (got, exp)) in lab.chunks_exact(3).zip(GOLDEN_LAB_EXPECTED.iter()).enumerate() {
            let dl = (got[0] as i32 - exp[0] as i32).abs();
            let da = (got[1] as i32 - exp[1] as i32).abs();
            let db = (got[2] as i32 - exp[2] as i32).abs();
            let d = dl.max(da).max(db);
            max_diff = max_diff.max(d);
            if d == 0 {
                exact += 1;
            }
            assert!(
                d <= 1,
                "BGR2LAB mismatch at sample #{i}: got={got:?}, expected={exp:?}, diff=({dl},{da},{db})"
            );
        }
        assert!(max_diff <= 1);
        assert!(exact >= 280, "expected >=80% exact match, got {exact}/350");

        // Exact endpoints
        assert_eq!(bgr_pixel_to_lab_u8(0, 0, 0), [0, 128, 128]);
        assert_eq!(bgr_pixel_to_lab_u8(255, 255, 255), [255, 128, 128]);
    }

    // -----------------------------------------------------------------------
    // 3. Elliptical Kernels & Morphology vs OpenCV 4.10 (0 pixel diff)
    // -----------------------------------------------------------------------

    #[test]
    fn morph_ellipse_kernels_match_opencv_410_zero_diff() {
        let cases: &[(u32, u32, usize, u64)] = &[
            (3, 3, 5, 0x36e8_8241_e076_14dc),
            (5, 5, 17, 0x01ed_bf69_8bc1_368c),
            (7, 7, 33, 0x5c2e_8242_980a_0b54),
            (9, 9, 57, 0x0e38_06cc_a058_730c),
            (11, 11, 89, 0x3611_d331_9010_ebec),
            (13, 13, 121, 0x9aad_b7db_d358_8fcc),
            (15, 15, 169, 0x17cd_a49e_7a98_b004),
            (23, 23, 401, 0xef72_779d_8fb1_a334),
            (29, 29, 641, 0x7b05_1b79_a986_97ec),
            (33, 33, 833, 0x6a0a_a1e3_129c_03e4),
            (49, 49, 1857, 0xa935_2690_0942_553c),
            (7, 5, 23, 0x1b42_d3ab_405e_5412),
            (4, 6, 19, 0xd8b3_5f95_b43a_7738),
        ];
        for &(w, h, exp_sum, exp_hash) in cases {
            let k = morph_ellipse_kernel(w, h).unwrap();
            assert_eq!(k.width(), w);
            assert_eq!(k.height(), h);
            assert_eq!(k.active_count(), exp_sum, "ellipse {w}x{h} active count");
            assert_eq!(fnv1a_u8(k.data()), exp_hash, "ellipse {w}x{h} hash");
        }
        assert!(morph_ellipse_kernel(0, 5).is_err());
        assert!(morph_ellipse_kernel(5, 0).is_err());
    }

    #[test]
    fn morphology_gray_and_binary_match_opencv_410_zero_diff() {
        let gray = lcg_bytes(64 * 48, 301);
        let gray_cases: &[(u32, u64, u64, u64, u64, u64)] = &[
            (
                3,
                0xb4e4_d0e7_517a_24a4,
                0x47ee_56f5_2fd0_ff71,
                0x08bd_2e16_d8b6_30a2,
                0xd966_925e_eec5_bc6a,
                0xf675_740d_e42f_ef45,
            ),
            (
                5,
                0x75bb_22f2_773a_03c3,
                0x24aa_c79e_bf28_30d4,
                0x13bc_baf0_7472_ca18,
                0x4b96_fbc6_05a1_d043,
                0x6864_ab55_51a1_cd31,
            ),
            (
                11,
                0xa5f1_4650_a4d9_2803,
                0x6a69_e254_6f56_7733,
                0xb7b5_199a_bcf1_ce24,
                0x8fc8_a835_04a9_7345,
                0xf5ec_370b_bbe2_fb31,
            ),
        ];
        for &(sz, h_er, h_di, h_op, h_cl, h_th) in gray_cases {
            let k = morph_ellipse_kernel(sz, sz).unwrap();
            assert_eq!(fnv1a_u8(&erode_u8(&gray, 64, 48, &k).unwrap()), h_er);
            assert_eq!(fnv1a_u8(&dilate_u8(&gray, 64, 48, &k).unwrap()), h_di);
            assert_eq!(fnv1a_u8(&morph_open_u8(&gray, 64, 48, &k).unwrap()), h_op);
            assert_eq!(fnv1a_u8(&morph_close_u8(&gray, 64, 48, &k).unwrap()), h_cl);
            assert_eq!(fnv1a_u8(&morph_tophat_u8(&gray, 64, 48, &k).unwrap()), h_th);
        }

        // Even non-square ellipse 4x6 (verifies anchor & non-reflection)
        let k46 = morph_ellipse_kernel(4, 6).unwrap();
        assert_eq!(
            fnv1a_u8(&erode_u8(&gray, 64, 48, &k46).unwrap()),
            0xa326_6c34_2129_0de7
        );
        assert_eq!(
            fnv1a_u8(&dilate_u8(&gray, 64, 48, &k46).unwrap()),
            0x633a_a798_1d3a_8fad
        );

        // Rectangular separable Van Herk kernels (19x19, 7x3, 4x6)
        let rect_cases: &[(u32, u32, u64, u64, u64, u64)] = &[
            (
                19,
                19,
                0xcc63_6152_46d6_c24c,
                0xd8b0_0eb0_1352_962f,
                0xe14e_7789_7683_630e,
                0x80a4_5432_a86d_e7a7,
            ),
            (
                7,
                3,
                0xe51c_f323_923f_2bf5,
                0x02c4_433f_69fb_b111,
                0xa0ed_83f7_e8de_5a82,
                0xc5f1_02f2_d6ea_8327,
            ),
            (
                4,
                6,
                0x19d0_5d37_07a3_256f,
                0x775e_8ed8_4c05_5421,
                0xa32b_c3f3_a0da_3425,
                0x931b_aa91_4562_3217,
            ),
        ];
        for &(kw, kh, h_er, h_di, h_op, h_th) in rect_cases {
            let kr = MorphKernel::rect(kw, kh).unwrap();
            assert_eq!(fnv1a_u8(&erode_u8(&gray, 64, 48, &kr).unwrap()), h_er);
            assert_eq!(fnv1a_u8(&dilate_u8(&gray, 64, 48, &kr).unwrap()), h_di);
            assert_eq!(
                fnv1a_u8(&morph_open_rect_u8(&gray, 64, 48, kw, kh).unwrap()),
                h_op
            );
            assert_eq!(
                fnv1a_u8(&morph_tophat_rect_u8(&gray, 64, 48, kw, kh).unwrap()),
                h_th
            );
        }

        // Structured binary mask (blobs, holes, thin lines, border contact)
        let mut bin_m = vec![0u8; 64 * 48];
        let mut fill_rect = |x0: usize, y0: usize, x1: usize, y1: usize, val: u8| {
            for y in y0..y1 {
                for x in x0..x1 {
                    bin_m[y * 64 + x] = val;
                }
            }
        };
        fill_rect(0, 0, 26, 22, 255);
        fill_rect(10, 8, 13, 11, 0);
        fill_rect(28, 18, 58, 45, 255);
        fill_rect(38, 26, 44, 32, 0);
        fill_rect(35, 5, 55, 7, 255);
        fill_rect(5, 30, 12, 48, 255);

        let bin_cases: &[(u32, u64, u64, u64, u64, u64)] = &[
            (
                3,
                0x4238_ac5a_c543_23e8,
                0xd39e_93b3_0d4b_20c9,
                0x37f0_7461_1aad_d7d7,
                0x1c34_d1c9_8815_c6a4,
                0xff84_b0e6_7eec_51e0,
            ),
            (
                5,
                0x19b9_40c5_4c48_aa72,
                0xadfc_8681_8482_5179,
                0x46af_bd50_4b60_df64,
                0x757e_5f36_26af_8ea3,
                0x2927_bc17_23cc_4ca3,
            ),
            (
                11,
                0x1390_0939_309a_3855,
                0xe462_aa00_8b33_faeb,
                0xf00d_c41c_c5ec_92bc,
                0x42fb_592b_b611_99b7,
                0x0861_abbf_80cf_cabb,
            ),
        ];
        for &(sz, h_er, h_di, h_op, h_cl, h_th) in bin_cases {
            let k = morph_ellipse_kernel(sz, sz).unwrap();
            assert_eq!(fnv1a_u8(&erode_u8(&bin_m, 64, 48, &k).unwrap()), h_er);
            assert_eq!(fnv1a_u8(&dilate_u8(&bin_m, 64, 48, &k).unwrap()), h_di);
            assert_eq!(fnv1a_u8(&morph_open_u8(&bin_m, 64, 48, &k).unwrap()), h_op);
            assert_eq!(fnv1a_u8(&morph_close_u8(&bin_m, 64, 48, &k).unwrap()), h_cl);
            assert_eq!(fnv1a_u8(&morph_tophat_u8(&bin_m, 64, 48, &k).unwrap()), h_th);
        }
        assert_eq!(
            fnv1a_u8(&morph_open_rect_u8(&bin_m, 64, 48, 19, 19).unwrap()),
            0xd54a_3d2d_04b9_9e79
        );
        assert_eq!(
            fnv1a_u8(&morph_tophat_rect_u8(&bin_m, 64, 48, 19, 19).unwrap()),
            0x439f_557d_ce4b_d4d2
        );

        // Tiny image smaller than kernel (4x3 with 19x19 rect and 11x11 ellipse): zero panic,
        // BORDER_CONSTANT erode -> global min, dilate -> global max.
        let tiny = vec![10, 20, 30, 40, 50, 5, 60, 70, 80, 90, 200, 100];
        let k19 = MorphKernel::rect(19, 19).unwrap();
        assert_eq!(erode_u8(&tiny, 4, 3, &k19).unwrap(), vec![5; 12]);
        assert_eq!(dilate_u8(&tiny, 4, 3, &k19).unwrap(), vec![200; 12]);
        let k11e = morph_ellipse_kernel(11, 11).unwrap();
        assert_eq!(morph_open_u8(&tiny, 4, 3, &k11e).unwrap().len(), 12);
    }

    // -----------------------------------------------------------------------
    // 4. Chamfer L2 Distance Transform (3x3 & 5x5) vs OpenCV 4.10 (bit-exact)
    // -----------------------------------------------------------------------

    #[test]
    fn distance_transform_l2_matches_opencv_410_bit_exact() {
        let mut mask = vec![0u8; 48 * 36];
        let mut fill = |x0: usize, y0: usize, x1: usize, y1: usize, val: u8| {
            for y in y0..y1 {
                for x in x0..x1 {
                    mask[y * 48 + x] = val;
                }
            }
        };
        fill(0, 0, 20, 15, 255);
        fill(7, 5, 11, 8, 0);
        fill(22, 10, 45, 30, 255);
        fill(28, 16, 35, 22, 0);
        fill(30, 18, 32, 20, 255);
        fill(0, 28, 18, 36, 255);
        fill(32, 32, 33, 33, 255);
        fill(46, 0, 48, 36, 255);

        let d3 = distance_transform_l2_3x3(&mask, 48, 36).unwrap();
        let d5 = distance_transform_l2_5x5(&mask, 48, 36).unwrap();

        let d3_bits: Vec<u32> = d3.iter().map(|v| v.to_bits()).collect();
        let d5_bits: Vec<u32> = d5.iter().map(|v| v.to_bits()).collect();
        assert_eq!(fnv1a_u32_le(&d3_bits), 0x9ad4_75ff_9514_427e);
        assert_eq!(fnv1a_u32_le(&d5_bits), 0xe201_6061_36be_056d);

        // Sanity spot checks
        assert!((d3[0] - 8.756_469_7).abs() < 1e-6);
        assert!((d5[0] - 8.593_780_5).abs() < 1e-6);
        assert!((d3[12 * 48 + 15] - 2.865_005_5).abs() < 1e-6);
        assert!((d5[12 * 48 + 15] - 3.0).abs() < 1e-6);

        // All-255 safety (finite, no overflow, matches OpenCV sentinel)
        let all_fg = vec![255u8; 5 * 5];
        let d3_all = distance_transform_l2_3x3(&all_fg, 5, 5).unwrap();
        let d5_all = distance_transform_l2_5x5(&all_fg, 5, 5).unwrap();
        assert!(d3_all.iter().all(|v| v.is_finite() && *v > 65_000.0));
        assert!(d5_all.iter().all(|v| v.is_finite() && *v > 65_000.0));
        assert!((d3_all[0] - 65_534.628_906_25).abs() < 1e-3);
        assert!((d5_all[0] - 65_533.804_687_5).abs() < 1e-3);

        // All-zero mask
        let all_bg = vec![0u8; 8 * 6];
        assert!(distance_transform_l2_3x3(&all_bg, 8, 6)
            .unwrap()
            .iter()
            .all(|&v| v == 0.0));
        assert!(distance_transform_l2_5x5(&all_bg, 8, 6)
            .unwrap()
            .iter()
            .all(|&v| v == 0.0));
    }

    // -----------------------------------------------------------------------
    // 5. 8-Connected Components vs OpenCV 4.10 (exact labels, bbox, area, cx, cy)
    // -----------------------------------------------------------------------

    #[test]
    fn connected_components_8_matches_opencv_410_exact() {
        let mut mask = vec![0u8; 40 * 30];
        let mut fill = |x0: usize, y0: usize, x1: usize, y1: usize, val: u8| {
            for y in y0..y1 {
                for x in x0..x1 {
                    mask[y * 40 + x] = val;
                }
            }
        };
        // U-shape
        fill(3, 2, 6, 10, 255);
        fill(10, 2, 13, 10, 255);
        fill(3, 8, 13, 11, 255);
        // Diagonal 8-connected bridge
        fill(20, 3, 23, 6, 255);
        fill(23, 6, 24, 7, 255);
        fill(24, 7, 27, 10, 255);
        // Ring with inner island
        fill(5, 15, 16, 26, 255);
        fill(7, 17, 14, 24, 0);
        fill(9, 19, 12, 22, 255);
        // Single pixel & top-right edge
        fill(39, 29, 40, 30, 255);
        fill(38, 0, 40, 1, 255);

        let cc = connected_components_8(&mask, 40, 30).unwrap();
        assert_eq!(cc.width, 40);
        assert_eq!(cc.height, 30);
        assert_eq!(cc.stats.len(), 6);
        assert_eq!(fnv1a_u32_le(&cc.labels), 0x17ba_32c1_be83_66c5);

        let expected: &[(u32, u32, u32, u32, u32, u32, f64, f64)] = &[
            (1, 38, 0, 2, 1, 2, 38.5, 0.0),
            (2, 3, 2, 10, 9, 66, 7.5, 6.545_454_545_5),
            (3, 20, 3, 7, 7, 19, 23.0, 6.0),
            (4, 5, 15, 11, 11, 72, 10.0, 20.0),
            (5, 9, 19, 3, 3, 9, 10.0, 20.0),
            (6, 39, 29, 1, 1, 1, 39.0, 29.0),
        ];
        for (got, &(lbl, l, t, w, h, a, cx, cy)) in cc.stats.iter().zip(expected.iter()) {
            assert_eq!(got.label, lbl);
            assert_eq!((got.left, got.top, got.width, got.height, got.area), (l, t, w, h, a));
            assert!((got.cx - cx).abs() < 1e-8);
            assert!((got.cy - cy).abs() < 1e-8);
        }

        // Empty mask
        let empty = connected_components_8(&vec![0u8; 16], 4, 4).unwrap();
        assert!(empty.stats.is_empty());
        assert!(empty.labels.iter().all(|&v| v == 0));
    }

    // -----------------------------------------------------------------------
    // 6. Phase Correlation (rustfft) vs OpenCV 4.10 (< 0.15 px, actually < 1e-3 px)
    // -----------------------------------------------------------------------

    fn make_broadband_texture(w: usize, h: usize, dx: f64, dy: f64) -> Vec<f32> {
        let pad = 16usize;
        let gw = w + 2 * pad;
        let gh = h + 2 * pad;
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut grid = vec![0.0_f64; gw * gh];
        for slot in &mut grid {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            *slot = (((state >> 40) & 0x00ff_ffff) as f64) / (0x0100_0000 as f64) * 255.0;
        }
        let mut out = vec![0.0_f32; w * h];
        for y in 0..h {
            let sy = (y as f64) - dy + (pad as f64);
            let y0 = sy.floor() as usize;
            let fy = sy - (y0 as f64);
            for x in 0..w {
                let sx = (x as f64) - dx + (pad as f64);
                let x0 = sx.floor() as usize;
                let fx = sx - (x0 as f64);
                let v00 = grid[y0 * gw + x0];
                let v10 = grid[y0 * gw + x0 + 1];
                let v01 = grid[(y0 + 1) * gw + x0];
                let v11 = grid[(y0 + 1) * gw + x0 + 1];
                let v = (v00 * (1.0 - fx) + v10 * fx) * (1.0 - fy)
                    + (v01 * (1.0 - fx) + v11 * fx) * fy;
                out[y * w + x] = v as f32;
            }
        }
        out
    }

    #[test]
    fn phase_correlate_hann_matches_opencv_410_and_handles_flat() {
        let w = 280u32;
        let h = 120u32;
        let src = make_broadband_texture(w as usize, h as usize, 0.0, 0.0);

        // OpenCV 4.10 golden outputs on identical broadband 280x120 texture:
        // (true_dx, true_dy, cv2_sx, cv2_sy, cv2_resp)
        let cases: &[(f64, f64, f64, f64, f64)] = &[
            (0.0, 0.0, 0.0000_0000, 0.0000_0000, 1.0000_0000),
            (3.0, -2.0, 3.0027_8348, -1.9811_7635, 0.9896_3525),
            (-5.0, 4.0, -5.0118_7969, 3.9866_4651, 0.9583_2767),
            (1.5, -2.25, 1.1810_5813, -2.1981_2938, 0.9720_0532),
        ];

        for &(dx, dy, cv_sx, cv_sy, cv_resp) in cases {
            let dst = make_broadband_texture(w as usize, h as usize, dx, dy);
            let res = phase_correlate_hann(&src, &dst, w, h).unwrap();
            let err_x = (res.shift_x - cv_sx).abs();
            let err_y = (res.shift_y - cv_sy).abs();
            let err_r = (res.response - cv_resp).abs();
            assert!(
                err_x < 0.01 && err_y < 0.01,
                "shift ({dx},{dy}): got=({:.6},{:.6}), cv2=({:.6},{:.6}), err=({err_x:.6},{err_y:.6})",
                res.shift_x,
                res.shift_y,
                cv_sx,
                cv_sy
            );
            assert!(
                err_r < 0.01,
                "shift ({dx},{dy}): resp got={:.6}, cv2={:.6}",
                res.response,
                cv_resp
            );
            assert!(res.shift_x.is_finite() && res.shift_y.is_finite() && res.response.is_finite());
        }

        // Flat / all-zero / constant / NaN / tiny inputs safely return (0.0, 0.0, 0.0)
        let zeros = vec![0.0_f32; 32 * 32];
        assert_eq!(
            phase_correlate_hann(&zeros, &zeros, 32, 32).unwrap(),
            PhaseCorrelateResult::ZERO
        );
        let const_img = vec![123.5_f32; 32 * 32];
        assert_eq!(
            phase_correlate_hann(&const_img, &const_img, 32, 32).unwrap(),
            PhaseCorrelateResult::ZERO
        );
        let mut with_nan = src.clone();
        with_nan[100] = f32::NAN;
        assert_eq!(
            phase_correlate_hann(&with_nan, &src, w, h).unwrap(),
            PhaseCorrelateResult::ZERO
        );
        assert_eq!(
            phase_correlate_hann(&[1.0], &[1.0], 1, 1).unwrap(),
            PhaseCorrelateResult::ZERO
        );
    }

    // -----------------------------------------------------------------------
    // 7. Deterministic Line Segment Detection (multi-angle, dashed, noisy)
    // -----------------------------------------------------------------------

    fn draw_line(mask: &mut [u8], w: usize, h: usize, x0: i32, y0: i32, x1: i32, y1: i32) {
        let dx = (x1 - x0) as f64;
        let dy = (y1 - y0) as f64;
        let steps = dx.abs().max(dy.abs()).ceil() as usize;
        for i in 0..=steps {
            let t = if steps == 0 {
                0.0
            } else {
                (i as f64) / (steps as f64)
            };
            let x = (x0 as f64 + t * dx).round() as i32;
            let y = (y0 as f64 + t * dy).round() as i32;
            if x >= 0 && (x as usize) < w && y >= 0 && (y as usize) < h {
                mask[(y as usize) * w + (x as usize)] = 255;
            }
        }
    }

    fn endpoint_error(seg: LineSegment, ex1: i32, ey1: i32, ex2: i32, ey2: i32) -> f64 {
        let (p1, p2) = if (ex1, ey1) <= (ex2, ey2) {
            ((ex1, ey1), (ex2, ey2))
        } else {
            ((ex2, ey2), (ex1, ey1))
        };
        let d1 = ((seg.x1 - p1.0) as f64).hypot((seg.y1 - p1.1) as f64);
        let d2 = ((seg.x2 - p2.0) as f64).hypot((seg.y2 - p2.1) as f64);
        d1.max(d2)
    }

    #[test]
    fn detect_line_segments_multi_angle_dashed_noisy_and_deterministic() {
        let w = 240usize;
        let h = 180usize;
        let cfg = LineDetectConfig {
            rho_step: 1.0,
            theta_steps: 180,
            vote_threshold: 25,
            min_line_length: 40.0,
            max_line_gap: 10.0,
        };

        // Test single-line accuracy across horizontal, vertical, +30°, -30°, +45°, -45°
        let angle_cases: &[(&str, i32, i32, i32, i32)] = &[
            ("horiz", 30, 40, 180, 40),
            ("vert", 90, 20, 90, 150),
            ("+30deg", 20, 50, 140, 119),
            ("-30deg", 20, 130, 140, 61),
            ("+45deg", 40, 30, 140, 130),
            ("-45deg", 40, 140, 140, 40),
        ];

        for &(name, x1, y1, x2, y2) in angle_cases {
            let mut mask = vec![0u8; w * h];
            draw_line(&mut mask, w, h, x1, y1, x2, y2);
            // Sprinkle deterministic isolated noise specks
            let noise = lcg_bytes(120, 777);
            for c in noise.chunks_exact(2) {
                let nx = (c[0] as usize) % w;
                let ny = (c[1] as usize) % h;
                mask[ny * w + nx] = 255;
            }

            let segs = detect_line_segments(&mask, w as u32, h as u32, cfg).unwrap();
            assert!(!segs.is_empty(), "{name}: expected line segment");
            let err = endpoint_error(segs[0], x1, y1, x2, y2);
            assert!(
                err <= 2.0,
                "{name}: endpoint error {err:.2} px > 2.0 px (got {:?}, expected ({x1},{y1})-({x2},{y2}))",
                segs[0]
            );
        }

        // Dashed line with 6px gaps (<= max_line_gap=10) + determinism check across runs
        let mut dashed = vec![0u8; w * h];
        draw_line(&mut dashed, w, h, 20, 90, 65, 90);
        draw_line(&mut dashed, w, h, 72, 90, 120, 90);
        draw_line(&mut dashed, w, h, 127, 90, 180, 90);

        let run1 = detect_line_segments(&dashed, w as u32, h as u32, cfg).unwrap();
        let run2 = detect_line_segments(&dashed, w as u32, h as u32, cfg).unwrap();
        assert_eq!(run1, run2, "must be 100% deterministic");
        assert_eq!(run1.len(), 1);
        assert!(endpoint_error(run1[0], 20, 90, 180, 90) <= 2.0);

        // Crossing X-shape (+45° and -45°) detects both segments accurately
        let mut cross = vec![0u8; w * h];
        draw_line(&mut cross, w, h, 40, 30, 140, 130);
        draw_line(&mut cross, w, h, 40, 130, 140, 30);
        let cross_segs = detect_line_segments(&cross, w as u32, h as u32, cfg).unwrap();
        assert_eq!(cross_segs.len(), 2, "expected both arms of X, got {cross_segs:?}");
        let match_a = cross_segs
            .iter()
            .any(|&s| endpoint_error(s, 40, 30, 140, 130) <= 2.0);
        let match_b = cross_segs
            .iter()
            .any(|&s| endpoint_error(s, 40, 130, 140, 30) <= 2.0);
        assert!(match_a && match_b, "crossing arms inaccurate: {cross_segs:?}");

        // Blank mask safely returns empty
        let blank = vec![0u8; w * h];
        assert!(detect_line_segments(&blank, w as u32, h as u32, cfg)
            .unwrap()
            .is_empty());
    }

    // -----------------------------------------------------------------------
    // 8. Class-Agnostic NMS vs OpenCV 4.10 cv2.dnn.NMSBoxes
    // -----------------------------------------------------------------------

    #[test]
    fn nms_boxes_matches_opencv_410_and_handles_edge_cases() {
        let boxes = [
            BoundingBox::new(10.0, 10.0, 50.0, 50.0),
            BoundingBox::new(12.0, 11.0, 50.0, 50.0),
            BoundingBox::new(40.0, 10.0, 50.0, 50.0),
            BoundingBox::new(100.0, 100.0, 40.0, 60.0),
            BoundingBox::new(105.0, 102.0, 40.0, 60.0),
            BoundingBox::new(200.0, 200.0, 30.0, 30.0),
            BoundingBox::new(210.0, 200.0, 30.0, 30.0),
            BoundingBox::new(300.0, 300.0, 20.0, 20.0),
            BoundingBox::new(305.0, 305.0, 20.0, 20.0),
            BoundingBox::new(400.0, 100.0, 25.0, 25.0),
        ];
        let scores = [0.95, 0.90, 0.85, 0.80, 0.80, 0.60, 0.55, 0.20, 0.45, 0.72];

        assert_eq!(nms_boxes(&boxes, &scores, 0.3, 0.45), vec![0, 2, 3, 9, 5, 8]);
        assert_eq!(nms_boxes(&boxes, &scores, 0.3, 0.20), vec![0, 3, 9, 5, 8]);
        assert_eq!(nms_boxes(&boxes, &scores, 0.5, 0.50), vec![0, 2, 3, 9, 5, 6]);
        assert_eq!(nms_boxes(&boxes, &scores, 0.5, 0.49), vec![0, 2, 3, 9, 5]);

        // NaN scores and NaN threshold safety + score == score_thr inclusion
        let edge_boxes = [
            BoundingBox::new(0.0, 0.0, 10.0, 10.0),
            BoundingBox::new(50.0, 50.0, 10.0, 10.0),
            BoundingBox::new(100.0, 100.0, 10.0, 10.0),
        ];
        let edge_scores = [f32::NAN, 0.5, 0.5];
        assert_eq!(nms_boxes(&edge_boxes, &edge_scores, 0.5, 0.5), vec![1, 2]);
        assert!(nms_boxes(&edge_boxes, &edge_scores, f32::NAN, 0.5).is_empty());
        assert!(nms_boxes(&[], &[], 0.5, 0.5).is_empty());
    }

    // -----------------------------------------------------------------------
    // 9. Box Blur vs OpenCV 4.10 (0 pixel diff) & Numerically Stable Softmax
    // -----------------------------------------------------------------------

    #[test]
    fn box_blur_u8_matches_opencv_410_zero_diff() {
        let src = lcg_bytes(47 * 31, 401);
        let cases: &[(u32, u32, u64)] = &[
            (3, 3, 0x83d6_ecde_659f_c350),
            (5, 5, 0x713f_da05_b7fc_f397),
            (9, 9, 0xeeae_9b50_e79c_05ea),
            (9, 5, 0x6fa8_8530_06b5_5d10),
            (1, 1, 0x7ec7_c37a_f895_c829),
        ];
        for &(kw, kh, expected_hash) in cases {
            let blurred = box_blur_u8(&src, 47, 31, kw, kh).unwrap();
            assert_eq!(
                fnv1a_u8(&blurred),
                expected_hash,
                "box_blur_u8 mismatch for {kw}x{kh}"
            );
        }
        // Even 4x4 kernel matches exact integral-image mean with BORDER_REFLECT_101
        let b4 = box_blur_u8(&src, 47, 31, 4, 4).unwrap();
        assert_eq!(b4.len(), 47 * 31);
        // Spot-check (4, 0): exact sum=1719 -> 1719/16 = 107.4375 -> 107
        assert_eq!(b4[4], 107);
        // Tiny 1x1 image with large kernel must not panic
        assert_eq!(box_blur_u8(&[77], 1, 1, 9, 9).unwrap(), vec![77]);
        assert!(box_blur_u8(&src, 47, 31, 0, 3).is_err());
    }

    #[test]
    fn softmax_and_argmax_numerical_stability() {
        // Large logits (overflow-proof)
        let s = softmax_1d(&[1000.0, 1001.0, 1002.0]);
        let sum: f32 = s.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);
        assert!(s[2] > s[1] && s[1] > s[0]);

        // Edge inputs: empty, NaN, +inf, -inf
        assert!(softmax_1d(&[]).is_empty());
        assert_eq!(softmax_1d(&[1.0, f32::NAN, 2.0]), vec![0.0, 0.0, 0.0]);
        assert_eq!(
            softmax_1d(&[f32::INFINITY, 10.0, f32::INFINITY]),
            vec![0.5, 0.0, 0.5]
        );
        assert_eq!(
            softmax_1d(&[f32::NEG_INFINITY, f32::NEG_INFINITY]),
            vec![0.5, 0.5]
        );

        // CHW tensor [C=3, H=2, W=2]
        #[rustfmt::skip]
        let logits = vec![
            // c=0
            1.0, 100.0, -50.0, 0.0,
            // c=1
            2.0, 100.0, -50.0, 5.0,
            // c=2
            3.0,  99.0, -49.0, 5.0,
        ];
        let full = softmax_chw(&logits, 3, 2, 2).unwrap();
        let c1 = softmax_chw_class(&logits, 3, 2, 2, 1).unwrap();
        let am = argmax_chw(&logits, 3, 2, 2).unwrap();

        for p in 0..4 {
            let col_sum = full[p] + full[4 + p] + full[8 + p];
            assert!((col_sum - 1.0).abs() < 1e-6);
            assert!((c1[p] - full[4 + p]).abs() < 1e-6);
        }
        // Tie-break: pixel 1 has c0=c1=100 -> 0; pixel 3 has c1=c2=5 -> 1
        assert_eq!(am, vec![2, 0, 2, 1]);
        assert!(softmax_chw(&logits, 0, 2, 2).is_err());
        assert!(softmax_chw(&logits, 3, 2, 3).is_err());
        assert!(softmax_chw_class(&logits, 3, 2, 2, 3).is_err());
    }

    // -----------------------------------------------------------------------
    // Astra Round 1 Regression Tests (R1–R6)
    // -----------------------------------------------------------------------

    #[test]
    fn r1_r5_detect_line_segments_rejects_extreme_and_invalid_params() {
        let mut mask = vec![0u8; 32 * 32];
        draw_line(&mut mask, 32, 32, 2, 10, 30, 10);
        let base = LineDetectConfig {
            rho_step: 1.0,
            theta_steps: 180,
            vote_threshold: 5,
            min_line_length: 10.0,
            max_line_gap: 2.0,
        };

        // R1: extreme theta_steps / tiny rho_step / huge rho_step must fail fast without OOM/hang
        let r1_cases = [
            LineDetectConfig { theta_steps: usize::MAX, ..base },
            LineDetectConfig { theta_steps: MAX_HOUGH_THETA_STEPS + 1, ..base },
            LineDetectConfig { rho_step: 1e-300, ..base },
            LineDetectConfig { rho_step: 1e20, ..base },
            LineDetectConfig { rho_step: (MAX_HOUGH_HALF_BAND + 1) as f64, ..base },
        ];
        for cfg in r1_cases {
            assert!(
                matches!(
                    detect_line_segments(&mask, 32, 32, cfg),
                    Err(VisionError::InvalidParameter(_))
                ),
                "expected InvalidParameter for R1 config {cfg:?}"
            );
        }

        // R5: zero (including -0.0), negative, NaN, and ±inf across all config fields
        let r5_cases = [
            LineDetectConfig { rho_step: 0.0, ..base },
            LineDetectConfig { rho_step: -0.0, ..base },
            LineDetectConfig { rho_step: -1.0, ..base },
            LineDetectConfig { rho_step: f64::NAN, ..base },
            LineDetectConfig { rho_step: f64::INFINITY, ..base },
            LineDetectConfig { rho_step: f64::NEG_INFINITY, ..base },
            LineDetectConfig { theta_steps: 0, ..base },
            LineDetectConfig { vote_threshold: 0, ..base },
            LineDetectConfig { min_line_length: 0.0, ..base },
            LineDetectConfig { min_line_length: -0.0, ..base },
            LineDetectConfig { min_line_length: -3.0, ..base },
            LineDetectConfig { min_line_length: f64::NAN, ..base },
            LineDetectConfig { min_line_length: f64::INFINITY, ..base },
            LineDetectConfig { min_line_length: f64::NEG_INFINITY, ..base },
            LineDetectConfig { max_line_gap: -1.0, ..base },
            LineDetectConfig { max_line_gap: f64::NAN, ..base },
            LineDetectConfig { max_line_gap: f64::INFINITY, ..base },
            LineDetectConfig { max_line_gap: f64::NEG_INFINITY, ..base },
        ];
        for cfg in r5_cases {
            assert!(
                matches!(
                    detect_line_segments(&mask, 32, 32, cfg),
                    Err(VisionError::InvalidParameter(_))
                ),
                "expected InvalidParameter for R5 config {cfg:?}"
            );
        }

        // max_line_gap == 0.0 is valid (strictly contiguous segments)
        let zero_gap = LineDetectConfig { max_line_gap: 0.0, ..base };
        assert!(!detect_line_segments(&mask, 32, 32, zero_gap).unwrap().is_empty());
    }

    #[test]
    fn r2_oversized_allocations_van_herk_huge_kernels_and_o1_reflect_101() {
        // Oversized kernels & output allocations fail fast without OOM/panic
        assert!(matches!(
            MorphKernel::rect(u32::MAX, u32::MAX),
            Err(VisionError::InvalidParameter(_))
        ));
        assert!(matches!(
            morph_ellipse_kernel(u32::MAX, u32::MAX),
            Err(VisionError::InvalidParameter(_))
        ));
        assert!(matches!(
            resize_mask_nearest(&[1], 1, 1, u32::MAX, u32::MAX),
            Err(VisionError::InvalidImage(_))
        ));
        assert!(matches!(
            create_hanning_window(u32::MAX, u32::MAX),
            Err(VisionError::InvalidImage(_))
        ));

        // Huge horizontal kernel 1 << 31 on 1x1 must not overflow signed subtraction
        assert_eq!(morph_open_rect_u8(&[1], 1, 1, 1 << 31, 1).unwrap(), vec![1]);
        assert_eq!(
            morph_tophat_rect_u8(&[42], 1, 1, 1 << 31, 1).unwrap(),
            vec![0]
        );

        // Huge vertical/horizontal kernels on tiny 4x3 image clamp to O(W*H) without giant alloc
        let tiny = vec![10, 20, 30, 40, 50, 5, 60, 70, 80, 90, 200, 100];
        assert_eq!(
            morph_open_rect_u8(&tiny, 4, 3, u32::MAX, u32::MAX).unwrap(),
            vec![5; 12]
        );
        let expected_tophat: Vec<u8> = tiny.iter().map(|&v| v - 5).collect();
        assert_eq!(
            morph_tophat_rect_u8(&tiny, 4, 3, u32::MAX, u32::MAX).unwrap(),
            expected_tophat
        );

        // Huge vertical-only kernel on 4x3 (must only take column-wise min, not global min)
        assert_eq!(
            morph_open_rect_u8(&tiny, 4, 3, 1, u32::MAX).unwrap(),
            vec![10, 5, 30, 40, 10, 5, 30, 40, 10, 5, 30, 40]
        );

        // box_blur_u8 rejects oversized integral image allocation
        assert!(matches!(
            box_blur_u8(&tiny, 4, 3, u32::MAX, 1),
            Err(VisionError::InvalidParameter(_))
        ));
        assert!(matches!(
            box_blur_u8(&tiny, 4, 3, 50_000, 50_000),
            Err(VisionError::InvalidParameter(_))
        ));

        // O(1) reflect_101 at extreme offsets (len = 5 -> period = 8: 0,1,2,3,4,3,2,1)
        assert_eq!(reflect_101(-1, 5), 1);
        assert_eq!(reflect_101(-4, 5), 4);
        assert_eq!(reflect_101(-5, 5), 3);
        assert_eq!(reflect_101(5, 5), 3);
        assert_eq!(reflect_101(8, 5), 0);
        assert_eq!(reflect_101(-1_000_000_000, 5), 0);
        assert_eq!(reflect_101(1_000_000_001, 5), 1);
        assert!(reflect_101(isize::MIN, 5) < 5);
        assert!(reflect_101(isize::MAX, 5) < 5);
        assert_eq!(reflect_101(-999_999, 1), 0);
    }

    #[test]
    fn r3_degenerate_ellipse_kernels_match_opencv_410_exact() {
        // Verified directly against OpenCV 4.10 cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (w, h))
        let cases: &[(u32, u32, &[u8])] = &[
            (5, 1, &[0, 0, 1, 0, 0]),
            (4, 1, &[0, 0, 1, 0]),
            (3, 1, &[0, 1, 0]),
            (2, 1, &[0, 1]),
            (1, 5, &[1, 1, 1, 1, 1]),
            (1, 4, &[1, 1, 1, 1]),
            (1, 1, &[1]),
        ];
        for &(w, h, expected) in cases {
            let k = morph_ellipse_kernel(w, h).unwrap();
            assert_eq!(
                k.data(),
                expected,
                "degenerate ellipse {w}x{h} mismatch vs OpenCV 4.10"
            );
        }
    }

    #[test]
    fn r4_connected_components_dims_rejects_u32_overflow_without_allocating() {
        assert!(matches!(
            validate_connected_components_dims(65_536, 65_536),
            Err(VisionError::InvalidImage(_))
        ));
        assert!(matches!(
            validate_connected_components_dims(u32::MAX, 2),
            Err(VisionError::InvalidImage(_))
        ));
        assert!(matches!(
            validate_connected_components_dims(0, 10),
            Err(VisionError::InvalidImage(_))
        ));
        assert!(matches!(
            connected_components_8(&[], 65_536, 65_536),
            Err(VisionError::InvalidImage(_))
        ));
        assert_eq!(
            validate_connected_components_dims(1280, 720).unwrap(),
            1280 * 720
        );
    }

    #[test]
    fn r6_nms_boxes_filters_negative_and_zero_area_boxes() {
        let boxes = [
            BoundingBox::new(10.0, 10.0, -20.0, 30.0),  // 0: negative width
            BoundingBox::new(10.0, 10.0, 20.0, -30.0),  // 1: negative height
            BoundingBox::new(10.0, 10.0, -20.0, -30.0), // 2: both negative
            BoundingBox::new(10.0, 10.0, 0.0, 30.0),    // 3: zero width
            BoundingBox::new(10.0, 10.0, 20.0, 0.0),    // 4: zero height
            BoundingBox::new(10.0, 10.0, -0.0, -0.0),   // 5: -0.0 area
            BoundingBox::new(10.0, 10.0, 50.0, 50.0),   // 6: valid (0.80)
            BoundingBox::new(12.0, 12.0, 50.0, 50.0),   // 7: valid, suppressed by 6 (0.75)
            BoundingBox::new(200.0, 200.0, 30.0, 30.0), // 8: valid, kept (0.70)
        ];
        let scores = [0.99, 0.98, 0.97, 0.96, 0.95, 0.94, 0.80, 0.75, 0.70];
        assert_eq!(nms_boxes(&boxes, &scores, 0.5, 0.45), vec![6, 8]);
    }

    // -----------------------------------------------------------------------
    // Astra Round 2 Regression Tests (R1–R2 Auxiliary & Intermediate Budgets)
    // -----------------------------------------------------------------------

    #[test]
    fn round2_r1_hough_buffers_budget_and_streaming_voting() {
        // 8192x8192 with theta_steps=1, rho_step=1.0: because foreground pixels are streamed
        // from `remaining` without a 512 MiB `fg_points` Vec, total worst-case budget is ~65 MiB.
        let cfg_8k = LineDetectConfig {
            rho_step: 1.0,
            theta_steps: 1,
            vote_threshold: 10,
            min_line_length: 10.0,
            max_line_gap: 2.0,
        };
        let plan_8k = validate_hough_buffers_budget(8192, 8192, cfg_8k).unwrap();
        assert!(plan_8k.acc_cells <= MAX_HOUGH_ACCUM_CELLS);

        // ~16M accumulator cells (1400x1400, theta_steps=4096) would allow 389 MiB candidates:
        // must be rejected before allocation.
        let cfg_16m = LineDetectConfig {
            rho_step: 1.0,
            theta_steps: 4096,
            vote_threshold: 10,
            min_line_length: 10.0,
            max_line_gap: 2.0,
        };
        assert!(matches!(
            validate_hough_buffers_budget(1400, 1400, cfg_16m),
            Err(VisionError::InvalidParameter(_))
        ));

        // 16384x16384 exceeds combined MAX_ALLOC_BYTES once Hough buffers are added to remaining.
        assert!(matches!(
            validate_hough_buffers_budget(16_384, 16_384, cfg_8k),
            Err(VisionError::InvalidParameter(_))
        ));

        // Canonical 1280x720 default config passes comfortably.
        assert!(validate_hough_buffers_budget(1280, 720, LineDetectConfig::default()).is_ok());
    }

    #[test]
    fn round2_r2_general_morph_single_plane_and_van_herk_cc_budgets() {
        // 1. Alternating 4096x1 custom kernel (2048 distinct 1-px spans) executes with a SINGLE
        //    reusable work plane (no 1.76 GiB plane cache) and matches brute-force erode/dilate.
        let kw = 4096u32;
        let k_mask: Vec<u8> = (0..kw).map(|i| if i % 2 == 0 { 1 } else { 0 }).collect();
        let alt_kernel = MorphKernel::from_mask(kw, 1, k_mask).unwrap();
        assert_eq!(alt_kernel.active_count(), 2048);

        let w = 1280usize;
        let h = 4usize;
        let img = lcg_bytes(w * h, 1207);
        let got_erode = erode_u8(&img, w as u32, h as u32, &alt_kernel).unwrap();
        let got_dilate = dilate_u8(&img, w as u32, h as u32, &alt_kernel).unwrap();

        // Verify exact match against naive reference on row 0 and row 3
        let ax = (kw / 2) as isize;
        for &y in &[0usize, 3usize] {
            let row = &img[y * w..(y + 1) * w];
            for x in [0usize, 1, 7, 639, 640, 1278, 1279] {
                let mut exp_min = 255u8;
                let mut exp_max = 0u8;
                for kx in (0..kw as isize).step_by(2) {
                    let sx = (x as isize) + (kx - ax);
                    if sx >= 0 && (sx as usize) < w {
                        let v = row[sx as usize];
                        exp_min = exp_min.min(v);
                        exp_max = exp_max.max(v);
                    }
                }
                assert_eq!(got_erode[y * w + x], exp_min, "erode mismatch at ({x},{y})");
                assert_eq!(got_dilate[y * w + x], exp_max, "dilate mismatch at ({x},{y})");
            }
        }

        // 2. Vertical Van Herk scratch budget rejects 16384x16384 with kh=32766 (~1.5 GiB scratch)
        //    without allocating, while allowing full-column fast path and normal 720p kernels.
        let top_32766 = (32_766usize / 2).min(16_383);
        let bot_32766 = (32_766usize - 1 - 32_766usize / 2).min(16_383);
        assert!(matches!(
            validate_van_herk_vertical_budget(16_384, 16_384, top_32766, bot_32766),
            Err(VisionError::InvalidParameter(_))
        ));
        // Full-column fast path (both reaches >= height - 1) allocates only 1 row
        assert!(validate_van_herk_vertical_budget(16_384, 16_384, 16_383, 16_383).is_ok());
        assert!(validate_van_herk_vertical_budget(1280, 720, 9, 9).is_ok());

        // 3. Connected components worst-case checkerboard stats budget rejects 8192x8192
        //    (16.78M components -> 640 MiB Acc) without allocating, while allowing 4K UHD.
        assert!(matches!(
            validate_connected_components_dims(8192, 8192),
            Err(VisionError::InvalidImage(_))
        ));
        assert!(matches!(
            connected_components_8(&[], 8192, 8192),
            Err(VisionError::InvalidImage(_))
        ));
        assert_eq!(
            validate_connected_components_dims(3840, 2160).unwrap(),
            3840 * 2160
        );
    }

    // -----------------------------------------------------------------------
    // Release Performance Budget Test (<= 12.0 ms min for combined pipeline)
    // -----------------------------------------------------------------------

    #[test]
    fn release_perf_budget_fishing_cv_ops() {
        let w = 480u32;
        let h = 270u32;
        let bgr = BgrImage::new(w, h, lcg_bytes((w * h * 3) as usize, 901)).unwrap();
        let gray = lcg_bytes((w * h) as usize, 902);
        let mask: Vec<u8> = lcg_bytes((w * h) as usize, 903)
            .into_iter()
            .map(|v| if v > 80 { 255 } else { 0 })
            .collect();
        let pc_src = make_broadband_texture(280, 120, 0.0, 0.0);
        let pc_dst = make_broadband_texture(280, 120, 3.0, -2.0);

        // Warmup (initializes LAB LUTs & thread-local FFT plans)
        let _ = bgr_to_lab_u8(&bgr);
        let _ = morph_tophat_rect_u8(&gray, w, h, 19, 19).unwrap();
        let _ = distance_transform_l2_5x5(&mask, w, h).unwrap();
        let _ = phase_correlate_hann(&pc_src, &pc_dst, 280, 120).unwrap();

        let rounds: usize = if cfg!(debug_assertions) { 2 } else { 15 };
        let mut lab_ms = Vec::with_capacity(rounds);
        let mut tophat_ms = Vec::with_capacity(rounds);
        let mut dt_ms = Vec::with_capacity(rounds);
        let mut pc_ms = Vec::with_capacity(rounds);
        let mut total_ms = Vec::with_capacity(rounds);

        for _ in 0..rounds {
            let t0 = Instant::now();
            let lab = bgr_to_lab_u8(&bgr);
            let t1 = Instant::now();
            let th = morph_tophat_rect_u8(&gray, w, h, 19, 19).unwrap();
            let t2 = Instant::now();
            let dt = distance_transform_l2_5x5(&mask, w, h).unwrap();
            let t3 = Instant::now();
            let pc = phase_correlate_hann(&pc_src, &pc_dst, 280, 120).unwrap();
            let t4 = Instant::now();

            std::hint::black_box((&lab, &th, &dt, pc));
            lab_ms.push((t1 - t0).as_secs_f64() * 1000.0);
            tophat_ms.push((t2 - t1).as_secs_f64() * 1000.0);
            dt_ms.push((t3 - t2).as_secs_f64() * 1000.0);
            pc_ms.push((t4 - t3).as_secs_f64() * 1000.0);
            total_ms.push((t4 - t0).as_secs_f64() * 1000.0);
        }

        let stats = |v: &[f64]| -> (f64, f64) {
            let min = v.iter().copied().fold(f64::INFINITY, f64::min);
            let mean = v.iter().sum::<f64>() / (v.len() as f64);
            (min, mean)
        };
        let (lab_min, lab_mean) = stats(&lab_ms);
        let (th_min, th_mean) = stats(&tophat_ms);
        let (dt_min, dt_mean) = stats(&dt_ms);
        let (pc_min, pc_mean) = stats(&pc_ms);
        let (tot_min, tot_mean) = stats(&total_ms);

        eprintln!(
            "[vision::ops perf ({} rounds, mode={})]\n  \
             480x270 bgr_to_lab_u8:             min={lab_min:.3} ms  mean={lab_mean:.3} ms\n  \
             480x270 morph_tophat_rect_u8 19x19: min={th_min:.3} ms  mean={th_mean:.3} ms\n  \
             480x270 distance_transform_l2_5x5:  min={dt_min:.3} ms  mean={dt_mean:.3} ms\n  \
             280x120 phase_correlate_hann:       min={pc_min:.3} ms  mean={pc_mean:.3} ms\n  \
             COMBINED TOTAL:                     min={tot_min:.3} ms  mean={tot_mean:.3} ms",
            rounds,
            if cfg!(debug_assertions) { "debug" } else { "release" }
        );

        #[cfg(not(debug_assertions))]
        assert!(
            tot_min <= 12.0,
            "Release combined CV ops min {tot_min:.3} ms exceeded 12.0 ms budget (mean={tot_mean:.3} ms)"
        );
    }

    #[test]
    fn p2_convex_hull_2d_and_fill_convex_poly_u8() {
        // Degenerate inputs.
        assert!(convex_hull_2d(&[]).is_empty());
        assert_eq!(convex_hull_2d(&[(5, 5), (5, 5)]), vec![(5, 5)]);
        assert_eq!(
            convex_hull_2d(&[(0, 0), (2, 2), (4, 4)]),
            vec![(0, 0), (4, 4)]
        );

        // Concave C-shape with interior points -> hull reduces to the 4 outer corners.
        let pts = vec![
            (10, 10),
            (50, 10),
            (50, 50),
            (10, 50),
            (25, 30), // interior concavity
            (30, 10), // collinear edge point
            (10, 10), // duplicate
        ];
        let hull = convex_hull_2d(&pts);
        assert_eq!(hull.len(), 4);
        assert_eq!(hull, vec![(10, 10), (50, 10), (50, 50), (10, 50)]);

        let mut mask = vec![0u8; 64 * 64];
        fill_convex_poly_u8(&mut mask, 64, 64, &hull, 255).unwrap();
        // Interior concave point (25, 30) and all corners must be filled; outside (5, 5) stays 0.
        assert_eq!(mask[30 * 64 + 25], 255);
        assert_eq!(mask[10 * 64 + 10], 255);
        assert_eq!(mask[50 * 64 + 50], 255);
        assert_eq!(mask[5 * 64 + 5], 0);
        assert_eq!(mask[55 * 64 + 30], 0);

        // R4: Extreme i32 coordinates must not overflow `cross()` in `convex_hull_2d`.
        let extreme = vec![
            (i32::MIN, i32::MIN),
            (i32::MAX, i32::MIN),
            (i32::MAX, i32::MAX),
            (i32::MIN, i32::MAX),
            (0, 0),
        ];
        let extreme_hull = convex_hull_2d(&extreme);
        assert_eq!(extreme_hull.len(), 4);

        // R4: Completely off-canvas convex polygons (left, right, top, bottom) must paint ZERO
        // pixels instead of clamping onto column `0` or `width - 1`.
        for off_poly in [
            vec![(-20, 10), (-5, 10), (-5, 40), (-20, 40)],   // completely left
            vec![(70, 10), (95, 10), (95, 40), (70, 40)],     // completely right
            vec![(10, -20), (40, -20), (40, -5), (10, -5)],   // completely above
            vec![(10, 70), (40, 70), (40, 95), (10, 95)],     // completely below
        ] {
            let mut off_mask = vec![0u8; 64 * 64];
            fill_convex_poly_u8(&mut off_mask, 64, 64, &off_poly, 255).unwrap();
            assert!(
                off_mask.iter().all(|&v| v == 0),
                "completely off-canvas polygon {off_poly:?} must not paint any pixel"
            );
        }

        // Partially off-canvas polygon clips cleanly to `[0, width - 1]`.
        let mut partial_mask = vec![0u8; 64 * 64];
        fill_convex_poly_u8(
            &mut partial_mask,
            64,
            64,
            &[(-10, 10), (10, 10), (10, 30), (-10, 30)],
            255,
        )
        .unwrap();
        assert_eq!(partial_mask[20 * 64], 255);
        assert_eq!(partial_mask[20 * 64 + 10], 255);
        assert_eq!(partial_mask[20 * 64 + 11], 0);
        assert_eq!(partial_mask[20 * 64 + 63], 0);
    }
}

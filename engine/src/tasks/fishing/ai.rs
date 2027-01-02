//! Pure-Rust Stage 2 fishing AI model pre-processing and post-processing (fixed 16:9 / 1280×720).
//!
//! Covers all 4 shared fishing ONNX models using `LoadedModel::run_nchw_f32_output`,
//! `vision::cv`, and `vision::ops` (zero OpenCV / C bindings):
//! 1. `inland_seg` (`480×288` → 4 classes: `bg / white_line / inland_water / tilled_soil`)
//!    plus soil-guided white-line refinement & neural-seed component gating;
//! 2. `coastal_seg` (`320×192` → 3 classes: `other / ocean / wooden_pier`)
//!    plus wooden-pier obstacle geometry (`analyze_pier_obstacle`);
//! 3. `fish_det` (YOLOv8n `640×384` → 2 classes: `fish / gold`)
//!    plus water lighting classification/normalization and dual-pass deduplication;
//! 4. `reticle_cls` (`96×96` → 4 classes: `none / miss / solid / red`).

use crate::game::{REF_HEIGHT, REF_WIDTH};
use crate::vision::cv::{bgr_to_hsv, bgr_to_nchw_rgb_f32, resize_bgr, resize_bgr_area, BgrImage};
use crate::vision::onnx_pool::{
    LoadedModel, TensorOutput, COASTAL_SEG_SPEC, FISH_DET_SPEC, INLAND_SEG_SPEC, RETICLE_CLS_SPEC,
};
use crate::vision::ops::{
    bgr_to_lab_u8, connected_components_8, dilate_u8, distance_transform_l2_3x3,
    distance_transform_l2_5x5, morph_close_u8, morph_ellipse_kernel, morph_open_u8,
    morph_tophat_rect_u8, nms_boxes, resize_mask_nearest, softmax_1d, softmax_chw, BoundingBox,
};
use crate::vision::VisionError;
use serde::{Deserialize, Serialize};

pub const DEFAULT_PLAYER_XY: (f64, f64) = (640.0, 420.0);
pub const PLAYER_TILE_CENTER_XY: (u32, u32) = (640, 450);

const SOIL_CV_W: u32 = 480;
const SOIL_CV_H: u32 = 270;
const RETICLE_CROP_W: u32 = 192;
const RETICLE_CROP_H: u32 = 144;
pub const FISH_LETTERBOX_PAD_VAL: u8 = 114;
pub const FISH_DUAL_PASS_DEDUP_RADIUS_PX: f64 = 38.0;
pub const FISH_EXCLUDE_ELLIPSE_RX: f64 = 78.0;
pub const FISH_EXCLUDE_ELLIPSE_RY: f64 = 54.0;

// ===========================================================================
// Shared Mask & Geometry Helpers
// ===========================================================================

/// Build the 3D player character head/torso/boots exclusion mask (`255` = player) scaled
/// proportionally from canonical `1280×720` to `width × height`.
pub fn build_player_sprite_mask(width: u32, height: u32) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    let mut mask = vec![0u8; w * h];
    if w == 0 || h == 0 {
        return mask;
    }
    let sx = (width as f64) / (REF_WIDTH as f64);
    let sy = (height as f64) / (REF_HEIGHT as f64);

    let fill_rect = |mask: &mut [u8], x0_ref: f64, x1_ref: f64, y0_ref: f64, y1_ref: f64| {
        let x0 = ((x0_ref * sx).round() as isize).clamp(0, w as isize) as usize;
        let x1 = ((x1_ref * sx).round() as isize).clamp(0, w as isize) as usize;
        let y0 = ((y0_ref * sy).round() as isize).clamp(0, h as isize) as usize;
        let y1 = ((y1_ref * sy).round() as isize).clamp(0, h as isize) as usize;
        for y in y0..y1 {
            mask[y * w + x0..y * w + x1].fill(255);
        }
    };

    fill_rect(&mut mask, 609.0, 679.0, 306.0, 395.0);
    fill_rect(&mut mask, 607.0, 664.0, 395.0, 459.0);
    mask
}

/// Mask opaque HUD controls in canonical `1280×720` without cutting into adjacent water.
pub fn build_cast_hud_mask(width: u32, height: u32) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    let mut hud = vec![0u8; w * h];
    if w == 0 || h == 0 {
        return hud;
    }
    let top_h = 90usize.min(h);
    for y in 0..top_h {
        hud[y * w..(y + 1) * w].fill(255);
    }
    let bl_y0 = 633usize.min(h);
    let bl_x1 = 192usize.min(w);
    for y in bl_y0..h {
        hud[y * w..y * w + bl_x1].fill(255);
    }
    let br_y0 = 515usize.min(h);
    let br_x0 = 1150usize.min(w);
    for y in br_y0..h {
        hud[y * w + br_x0..y * w + w].fill(255);
    }
    hud
}

/// Mask static HUD corners plus warm quest-tracker glyphs in `1280×720` for fish detection.
pub fn build_fish_hud_mask(bgr: &BgrImage) -> Vec<u8> {
    let w = bgr.width() as usize;
    let h = bgr.height() as usize;
    let mut hud = build_cast_hud_mask(bgr.width(), bgr.height());
    let qy0 = 90usize.min(h);
    let qy1 = 318usize.min(h);
    let qx1 = 420usize.min(w);
    let qh = qy1.saturating_sub(qy0);
    let qw = qx1;
    if qh == 0 || qw == 0 {
        return hud;
    }
    let src = bgr.data();
    let mut glyphs = vec![0u8; qw * qh];
    for dy in 0..qh {
        let y = qy0 + dy;
        for x in 0..qw {
            if dy >= 182 && x >= 245 {
                continue;
            }
            let off = (y * w + x) * 3;
            let (hv, sv, vv) = bgr_to_hsv(src[off], src[off + 1], src[off + 2]);
            if (13..=45).contains(&hv) && sv >= 30 && vv >= 155 {
                glyphs[dy * qw + x] = 255;
            }
        }
    }
    if let Ok(kernel) = crate::vision::ops::MorphKernel::rect(7, 5) {
        if let Ok(dil) = dilate_u8(&glyphs, qw as u32, qh as u32, &kernel) {
            for dy in 0..qh {
                let y = qy0 + dy;
                for x in 0..qw {
                    if dil[dy * qw + x] != 0 {
                        hud[y * w + x] = 255;
                    }
                }
            }
        }
    }
    hud
}

#[inline]
fn count_nonzero(mask: &[u8]) -> usize {
    mask.iter().filter(|&&v| v != 0).count()
}

fn shift_bool_mask(mask: &[bool], w: usize, h: usize, dx: isize, dy: isize) -> Vec<bool> {
    let mut out = vec![false; w * h];
    let xs0 = (-dx).max(0) as usize;
    let xs1 = ((w as isize) - dx).clamp(0, w as isize) as usize;
    let ys0 = (-dy).max(0) as usize;
    let ys1 = ((h as isize) - dy).clamp(0, h as isize) as usize;
    if xs1 <= xs0 || ys1 <= ys0 {
        return out;
    }
    let xd0 = dx.max(0) as usize;
    let yd0 = dy.max(0) as usize;
    let span = xs1 - xs0;
    for r in 0..(ys1 - ys0) {
        let src_start = (ys0 + r) * w + xs0;
        let dst_start = (yd0 + r) * w + xd0;
        out[dst_start..dst_start + span].copy_from_slice(&mask[src_start..src_start + span]);
    }
    out
}

/// Linear-interpolated percentile matching `numpy.percentile` (`pct` in `0.0..=100.0`).
fn percentile_u8(values: &[u8], pct: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut hist = [0usize; 256];
    for &v in values {
        hist[v as usize] += 1;
    }
    let n = values.len();
    let pos = (pct.clamp(0.0, 100.0) / 100.0) * ((n - 1) as f64);
    let lo_idx = pos.floor() as usize;
    let hi_idx = pos.ceil() as usize;
    let frac = pos - (lo_idx as f64);

    let nth = |target: usize| -> f64 {
        let mut acc = 0usize;
        for (val, &cnt) in hist.iter().enumerate() {
            acc += cnt;
            if acc > target {
                return val as f64;
            }
        }
        255.0
    };
    let v0 = nth(lo_idx);
    if lo_idx == hi_idx {
        v0
    } else {
        v0 + (nth(hi_idx) - v0) * frac
    }
}

/// Linear-interpolated percentile over `u32` coordinates matching `numpy.percentile`.
fn percentile_u32(values: &mut [u32], pct: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_unstable();
    let n = values.len();
    let pos = (pct.clamp(0.0, 100.0) / 100.0) * ((n - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - (lo as f64);
    let v0 = values[lo] as f64;
    if lo == hi {
        v0
    } else {
        v0 + ((values[hi] as f64) - v0) * frac
    }
}

fn parse_chw_tensor_shape(
    model: &'static str,
    shape: &[i64],
    min_channels: usize,
) -> Result<(usize, usize, usize), VisionError> {
    let (c, h, w) = match shape {
        [1, c, h, w] => (*c, *h, *w),
        [c, h, w] => (*c, *h, *w),
        _ => {
            return Err(VisionError::Ort {
                model,
                message: format!("expected [1, C, H, W] or [C, H, W] output shape, got {shape:?}"),
            });
        }
    };
    if c < (min_channels as i64) || h <= 0 || w <= 0 {
        return Err(VisionError::Ort {
            model,
            message: format!(
                "invalid segmentation shape {shape:?} (require C >= {min_channels}, H > 0, W > 0)"
            ),
        });
    }
    Ok((c as usize, h as usize, w as usize))
}

// ===========================================================================
// 1. Inland Semantic Segmenter (`inland_seg`, 480×288 -> 4 classes)
// ===========================================================================

/// Thresholds and refinement flags for [`decode_inland_seg_output`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InlandSegOptions {
    pub white_line_thr: f32,
    pub water_thr: f32,
    pub soil_thr: f32,
    pub refine_white_line_cv: bool,
}

impl Default for InlandSegOptions {
    fn default() -> Self {
        Self {
            white_line_thr: 0.42,
            water_thr: 0.50,
            soil_thr: 0.45,
            refine_white_line_cv: true,
        }
    }
}

/// Decoded full-resolution (`1280×720`) inland segmentation masks and pixel counts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InlandSegResult {
    pub width: u32,
    pub height: u32,
    pub white_line_mask: Vec<u8>,
    pub water_mask: Vec<u8>,
    pub white_line_px: usize,
    pub water_px: usize,
    pub soil_mask: Option<Vec<u8>>,
    pub soil_px: usize,
}

/// Preprocess a `1280×720` BGR image for `inland_seg` (`INTER_AREA` resize to `480×288` + NCHW RGB `/255.0`).
pub fn preprocess_inland_seg(bgr_720: &BgrImage) -> Result<Vec<f32>, VisionError> {
    let dst_w = INLAND_SEG_SPEC.input_w as u32;
    let dst_h = INLAND_SEG_SPEC.input_h as u32;
    let small = resize_bgr_area(
        bgr_720.data(),
        bgr_720.width(),
        bgr_720.height(),
        dst_w,
        dst_h,
    )?;
    bgr_to_nchw_rgb_f32(small.data(), dst_w, dst_h, dst_w, dst_h)
}

fn build_valid_land_mask(
    width: u32,
    height: u32,
    water_mask: Option<&[u8]>,
    water_w: u32,
    water_h: u32,
    exclude_north_cliff: bool,
) -> Result<Vec<bool>, VisionError> {
    let w = width as usize;
    let h = height as usize;
    let total = w * h;
    let mut water_excl = vec![false; total];

    if let Some(wm_in) = water_mask {
        if !wm_in.is_empty() {
            let wm = if water_w == width && water_h == height {
                wm_in.to_vec()
            } else {
                resize_mask_nearest(wm_in, water_w, water_h, width, height)?
            };
            let k9 = morph_ellipse_kernel(9, 9)?;
            let wm_dil = dilate_u8(&wm, width, height, &k9)?;
            if exclude_north_cliff {
                let wm_b: Vec<bool> = wm.iter().map(|&v| v > 0).collect();
                let s6 = shift_bool_mask(&wm_b, w, h, 0, -6);
                let s12 = shift_bool_mask(&wm_b, w, h, 0, -12);
                let s16 = shift_bool_mask(&wm_b, w, h, 0, -16);
                for i in 0..total {
                    water_excl[i] = wm_dil[i] > 0 || s6[i] || s12[i] || s16[i];
                }
            } else {
                for i in 0..total {
                    water_excl[i] = wm_dil[i] > 0;
                }
            }
        }
    }

    let mut hud = vec![false; total];
    let mark_hud = |hud: &mut [bool], y0: usize, y1: usize, x0: usize, x1: usize| {
        for y in y0.min(h)..y1.min(h) {
            let row = &mut hud[y * w..(y + 1) * w];
            row[x0.min(w)..x1.min(w)].fill(true);
        }
    };
    let hf = h as f64;
    let wf = w as f64;
    mark_hud(&mut hud, 0, (hf * 0.12) as usize, (wf * 0.56) as usize, w);
    mark_hud(&mut hud, 0, (hf * 0.14) as usize, 0, (wf * 0.16) as usize);
    mark_hud(
        &mut hud,
        (hf * 0.12) as usize,
        (hf * 0.34) as usize,
        0,
        (wf * 0.24) as usize,
    );
    mark_hud(&mut hud, (hf * 0.84) as usize, h, 0, (wf * 0.16) as usize);
    mark_hud(&mut hud, (hf * 0.74) as usize, h, (wf * 0.86) as usize, w);
    mark_hud(&mut hud, (hf * 0.94) as usize, h, (wf * 0.82) as usize, w);

    let player_m = build_player_sprite_mask(width, height);
    let mut valid = vec![false; total];
    for i in 0..total {
        valid[i] = !water_excl[i] && !hud[i] && player_m[i] == 0;
    }
    Ok(valid)
}

#[allow(clippy::too_many_arguments)]
fn extract_thin_ribbons_in_corridor(
    im_bgr: &BgrImage,
    corridor: &[bool],
    valid_land: &[bool],
    soil_b: &[bool],
    sat_max: u8,
    tophat_min: u8,
    lum_delta: f64,
    lum_floor: f64,
    min_area: u32,
    min_span: u32,
    min_halo_soil_ratio: f64,
) -> Result<Vec<u8>, VisionError> {
    let width = im_bgr.width();
    let height = im_bgr.height();
    let w = width as usize;
    let h = height as usize;
    let total = w * h;

    let lab = bgr_to_lab_u8(im_bgr);
    let bgr_data = im_bgr.data();
    let mut l_plane = vec![0u8; total];
    let mut s_plane = vec![0u8; total];
    let mut soil_l_pixels = Vec::with_capacity(total / 8);

    for i in 0..total {
        let l_val = lab[i * 3];
        l_plane[i] = l_val;
        let (_, s_val, _) = bgr_to_hsv(bgr_data[i * 3], bgr_data[i * 3 + 1], bgr_data[i * 3 + 2]);
        s_plane[i] = s_val;
        if soil_b[i] {
            soil_l_pixels.push(l_val);
        }
    }

    if soil_l_pixels.len() < 120 {
        return Ok(vec![0u8; total]);
    }

    let soil_l_ref = percentile_u8(&soil_l_pixels, 45.0);
    let lum_thr = lum_floor.max(soil_l_ref + lum_delta);

    let l_tophat = morph_tophat_rect_u8(&l_plane, width, height, 19, 19)?;

    let mut cand = vec![0u8; total];
    for i in 0..total {
        if corridor[i]
            && valid_land[i]
            && l_tophat[i] >= tophat_min
            && (l_plane[i] as f64) >= lum_thr
            && s_plane[i] <= sat_max
        {
            cand[i] = 255;
        }
    }

    let k3 = morph_ellipse_kernel(3, 3)?;
    cand = morph_open_u8(&cand, width, height, &k3)?;
    cand = morph_close_u8(&cand, width, height, &k3)?;

    let dist = distance_transform_l2_5x5(&cand, width, height)?;
    let mut fat = vec![0u8; total];
    let mut has_fat = false;
    for i in 0..total {
        if dist[i] > 6.5 {
            fat[i] = 255;
            has_fat = true;
        }
    }
    if has_fat {
        let k13 = morph_ellipse_kernel(13, 13)?;
        let fat_dil = dilate_u8(&fat, width, height, &k13)?;
        for i in 0..total {
            if fat_dil[i] > 0 {
                cand[i] = 0;
            }
        }
    }

    let cc = connected_components_8(&cand, width, height)?;
    let k15 = morph_ellipse_kernel(15, 15)?;
    let mut wl = vec![0u8; total];

    for st in &cc.stats {
        if st.area < min_area || st.width.max(st.height) < min_span {
            continue;
        }
        let bbox_area = (st.width as f64 * st.height as f64).max(1.0);
        if (st.area as f64 / bbox_area) > 0.68 && st.width.min(st.height) > 14 {
            continue;
        }

        // Dilate strictly inside a padded bounding box (+8 px >= 15/2 radius) for exact halo stats.
        let pad = 8usize;
        let x0 = (st.left as usize).saturating_sub(pad);
        let y0 = (st.top as usize).saturating_sub(pad);
        let x1 = ((st.left + st.width) as usize + pad).min(w);
        let y1 = ((st.top + st.height) as usize + pad).min(h);
        let sub_w = x1 - x0;
        let sub_h = y1 - y0;
        let mut comp_sub = vec![0u8; sub_w * sub_h];
        for y in y0..y1 {
            let src_row = &cc.labels[y * w..(y + 1) * w];
            let dst_row = &mut comp_sub[(y - y0) * sub_w..(y - y0 + 1) * sub_w];
            for x in x0..x1 {
                if src_row[x] == st.label {
                    dst_row[x - x0] = 255;
                }
            }
        }
        let dil_sub = dilate_u8(&comp_sub, sub_w as u32, sub_h as u32, &k15)?;
        let mut halo_px = 0usize;
        let mut halo_soil_px = 0usize;
        for dy in 0..sub_h {
            let gy = y0 + dy;
            for dx in 0..sub_w {
                let idx_sub = dy * sub_w + dx;
                if dil_sub[idx_sub] > 0 && comp_sub[idx_sub] == 0 {
                    halo_px += 1;
                    if soil_b[gy * w + (x0 + dx)] {
                        halo_soil_px += 1;
                    }
                }
            }
        }
        if halo_px > 0 && (halo_soil_px as f64 / halo_px as f64) < min_halo_soil_ratio {
            continue;
        }

        for y in (st.top as usize)..((st.top + st.height) as usize) {
            for x in (st.left as usize)..((st.left + st.width) as usize) {
                let idx = y * w + x;
                if cc.labels[idx] == st.label {
                    wl[idx] = 255;
                }
            }
        }
    }

    Ok(wl)
}

/// Lighting-agnostic bright-ridge white-line extractor anchored inside neural `soil_mask`.
///
/// Mirrors `MaaPetit/src/maapetit/agent/inland_ai.py::extract_soil_guided_white_line` at
/// `480×270` using CIELAB `L*`, `19×19` rectangular Top-Hat, `5×5` Chamfer L2 distance
/// transform, and 8-connected components with soil-halo verification.
pub fn extract_soil_guided_white_line(
    bgr: &BgrImage,
    soil_mask: &[u8],
    water_mask: Option<&[u8]>,
    seed_line_mask: Option<&[u8]>,
) -> Result<Vec<u8>, VisionError> {
    let ow = bgr.width();
    let oh = bgr.height();
    let expected = (ow as usize) * (oh as usize);
    if soil_mask.len() != expected {
        return Err(VisionError::InvalidImage(format!(
            "soil_mask length {} does not match {}x{} ({expected})",
            soil_mask.len(),
            ow,
            oh
        )));
    }
    if let Some(wm) = water_mask {
        if wm.len() != expected {
            return Err(VisionError::InvalidImage(format!(
                "water_mask length {} does not match {}x{} ({expected})",
                wm.len(),
                ow,
                oh
            )));
        }
    }
    if let Some(lm) = seed_line_mask {
        if lm.len() != expected {
            return Err(VisionError::InvalidImage(format!(
                "seed_line_mask length {} does not match {}x{} ({expected})",
                lm.len(),
                ow,
                oh
            )));
        }
    }

    let im = if ow == SOIL_CV_W && oh == SOIL_CV_H {
        bgr.clone()
    } else {
        resize_bgr_area(bgr.data(), ow, oh, SOIL_CV_W, SOIL_CV_H)?
    };
    let sm = if ow == SOIL_CV_W && oh == SOIL_CV_H {
        soil_mask.to_vec()
    } else {
        resize_mask_nearest(soil_mask, ow, oh, SOIL_CV_W, SOIL_CV_H)?
    };

    let valid_land = build_valid_land_mask(SOIL_CV_W, SOIL_CV_H, water_mask, ow, oh, false)?;
    let total_s = (SOIL_CV_W as usize) * (SOIL_CV_H as usize);
    let mut soil_u8 = vec![0u8; total_s];
    let mut soil_cnt = 0usize;
    for i in 0..total_s {
        if sm[i] > 0 && valid_land[i] {
            soil_u8[i] = 255;
            soil_cnt += 1;
        }
    }
    if soil_cnt < 260 {
        return Ok(vec![0u8; expected]);
    }

    let mut road_seed = soil_u8.clone();
    if let Some(lm_in) = seed_line_mask {
        let lm = if ow == SOIL_CV_W && oh == SOIL_CV_H {
            lm_in.to_vec()
        } else {
            resize_mask_nearest(lm_in, ow, oh, SOIL_CV_W, SOIL_CV_H)?
        };
        for i in 0..total_s {
            if lm[i] > 0 && valid_land[i] {
                road_seed[i] = 255;
            }
        }
    }

    let k23 = morph_ellipse_kernel(23, 23)?;
    let soil_closed = morph_close_u8(&road_seed, SOIL_CV_W, SOIL_CV_H, &k23)?;
    let soil_b: Vec<bool> = soil_u8.iter().map(|&v| v > 0).collect();
    let corridor: Vec<bool> = (0..total_s)
        .map(|i| soil_closed[i] > 0 && valid_land[i])
        .collect();

    let wl_small = extract_thin_ribbons_in_corridor(
        &im,
        &corridor,
        &valid_land,
        &soil_b,
        134,
        22,
        24.0,
        80.0,
        42,
        15,
        0.30,
    )?;

    if ow == SOIL_CV_W && oh == SOIL_CV_H {
        Ok(wl_small)
    } else {
        resize_mask_nearest(&wl_small, SOIL_CV_W, SOIL_CV_H, ow, oh)
    }
}

/// Keep only `wl_cv` connected components touching a dilated `33×33` ellipse halo of neural
/// `wl_nn` (evaluated at `480×270`), preventing standalone false-positive islands on wooden
/// bridges or furniture while still bridging broken corners connected to the neural route.
pub fn gate_cv_components_by_neural_seed(
    wl_cv: &[u8],
    wl_nn: &[u8],
    width: u32,
    height: u32,
) -> Result<Vec<u8>, VisionError> {
    let expected = (width as usize) * (height as usize);
    if wl_cv.len() != expected || wl_nn.len() != expected {
        return Err(VisionError::InvalidImage(format!(
            "gate mask lengths ({}, {}) do not match {}x{} ({expected})",
            wl_cv.len(),
            wl_nn.len(),
            width,
            height
        )));
    }
    if count_nonzero(wl_cv) == 0 || count_nonzero(wl_nn) < 200 {
        return Ok(wl_cv.to_vec());
    }

    let cv_s = if width == SOIL_CV_W && height == SOIL_CV_H {
        wl_cv.to_vec()
    } else {
        resize_mask_nearest(wl_cv, width, height, SOIL_CV_W, SOIL_CV_H)?
    };
    let nn_s = if width == SOIL_CV_W && height == SOIL_CV_H {
        wl_nn.to_vec()
    } else {
        resize_mask_nearest(wl_nn, width, height, SOIL_CV_W, SOIL_CV_H)?
    };

    let nn_bin: Vec<u8> = nn_s.iter().map(|&v| if v > 0 { 255 } else { 0 }).collect();
    let k33 = morph_ellipse_kernel(33, 33)?;
    let halo = dilate_u8(&nn_bin, SOIL_CV_W, SOIL_CV_H, &k33)?;
    let cc = connected_components_8(&cv_s, SOIL_CV_W, SOIL_CV_H)?;

    let num_labels = cc.stats.len();
    let mut keep_label = vec![false; num_labels + 1];
    for (i, &lbl) in cc.labels.iter().enumerate() {
        if lbl != 0 && halo[i] > 0 {
            keep_label[lbl as usize] = true;
        }
    }

    let mut kept_s = vec![0u8; (SOIL_CV_W as usize) * (SOIL_CV_H as usize)];
    for (i, &lbl) in cc.labels.iter().enumerate() {
        if lbl != 0 && keep_label[lbl as usize] {
            kept_s[i] = 255;
        }
    }

    if width == SOIL_CV_W && height == SOIL_CV_H {
        Ok(kept_s)
    } else {
        resize_mask_nearest(&kept_s, SOIL_CV_W, SOIL_CV_H, width, height)
    }
}

/// Pure decoder for `inland_seg` output logits (`[1, 3|4, H, W]` or `[3|4, H, W]`).
///
/// Decoupled from ONNX Runtime so unit tests can verify softmax thresholding, morphology,
/// nearest-neighbor upscaling, soil-guided white-line refinement, and neural-seed gating
/// without requiring any `.onnx` model file.
pub fn decode_inland_seg_output(
    output: &TensorOutput,
    bgr_720: &BgrImage,
    opts: InlandSegOptions,
) -> Result<InlandSegResult, VisionError> {
    let (channels, out_h, out_w) = parse_chw_tensor_shape("inland_seg", &output.shape, 3)?;
    let probs = softmax_chw(&output.data, channels, out_h, out_w)?;
    let hw = out_h * out_w;
    let out_w_u32 = out_w as u32;
    let out_h_u32 = out_h as u32;
    let dst_w = bgr_720.width();
    let dst_h = bgr_720.height();

    let wl_s: Vec<u8> = probs[hw..2 * hw]
        .iter()
        .map(|&p| if p >= opts.white_line_thr { 255 } else { 0 })
        .collect();
    let wa_raw: Vec<u8> = probs[2 * hw..3 * hw]
        .iter()
        .map(|&p| if p >= opts.water_thr { 255 } else { 0 })
        .collect();

    let k3 = morph_ellipse_kernel(3, 3)?;
    let wa_s = morph_open_u8(&wa_raw, out_w_u32, out_h_u32, &k3)?;

    let mut wl_full = resize_mask_nearest(&wl_s, out_w_u32, out_h_u32, dst_w, dst_h)?;
    let wa_full = resize_mask_nearest(&wa_s, out_w_u32, out_h_u32, dst_w, dst_h)?;

    let mut soil_full: Option<Vec<u8>> = None;
    let mut soil_px = 0usize;
    if channels >= 4 {
        let so_raw: Vec<u8> = probs[3 * hw..4 * hw]
            .iter()
            .map(|&p| if p >= opts.soil_thr { 255 } else { 0 })
            .collect();
        let so_s = morph_open_u8(&so_raw, out_w_u32, out_h_u32, &k3)?;
        let mut so_up = resize_mask_nearest(&so_s, out_w_u32, out_h_u32, dst_w, dst_h)?;
        for (s, &w_px) in so_up.iter_mut().zip(wa_full.iter()) {
            if w_px > 0 {
                *s = 0;
            }
        }
        soil_px = count_nonzero(&so_up);
        soil_full = Some(so_up);
    }

    if opts.refine_white_line_cv {
        let nn_wl_px = count_nonzero(&wl_full);
        if let Some(ref soil_mask) = soil_full {
            let min_soil = if nn_wl_px >= 200 { 1200 } else { 3500 };
            if soil_px >= min_soil {
                let wl_cv = extract_soil_guided_white_line(
                    bgr_720,
                    soil_mask,
                    Some(&wa_full),
                    Some(&wl_full),
                )?;
                if count_nonzero(&wl_cv) > 0 {
                    let gated =
                        gate_cv_components_by_neural_seed(&wl_cv, &wl_full, dst_w, dst_h)?;
                    if count_nonzero(&gated) > 0 {
                        for i in 0..wl_full.len() {
                            if gated[i] > 0 {
                                wl_full[i] = 255;
                            }
                            if wa_full[i] > 0 {
                                wl_full[i] = 0;
                            }
                        }
                    }
                }
            }
        }
    }

    let white_line_px = count_nonzero(&wl_full);
    let water_px = count_nonzero(&wa_full);
    Ok(InlandSegResult {
        width: dst_w,
        height: dst_h,
        white_line_mask: wl_full,
        water_mask: wa_full,
        white_line_px,
        water_px,
        soil_mask: soil_full,
        soil_px,
    })
}

/// Run full `inland_seg` ONNX inference + decoding on a `1280×720` BGR frame.
pub fn run_inland_seg(
    model: &mut LoadedModel,
    bgr_720: &BgrImage,
    opts: InlandSegOptions,
) -> Result<InlandSegResult, VisionError> {
    let tensor = preprocess_inland_seg(bgr_720)?;
    let output = model.run_nchw_f32_output(&tensor)?;
    decode_inland_seg_output(&output, bgr_720, opts)
}

// ===========================================================================
// 2. Coastal Semantic Segmenter (`coastal_seg`, 320×192 -> 3 classes)
// ===========================================================================

/// Thresholds for [`decode_coastal_seg_output`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CoastalSegOptions {
    pub ocean_thr: f32,
    pub pier_thr: f32,
}

impl Default for CoastalSegOptions {
    fn default() -> Self {
        Self {
            ocean_thr: 0.50,
            pier_thr: 0.50,
        }
    }
}

/// Decoded full-resolution (`1280×720`) coastal ocean & wooden-pier masks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoastalSegResult {
    pub width: u32,
    pub height: u32,
    pub ocean_mask: Vec<u8>,
    pub pier_mask: Vec<u8>,
    pub ocean_px: usize,
    pub pier_px: usize,
}

/// Wooden-pier obstacle geometry measured from `pier_mask` (mirroring `coastal_ai.py`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum PierObstacle {
    Absent {
        total_px: usize,
    },
    Detected {
        ahead_px: usize,
        near_feet_px: usize,
        total_px: usize,
        pier_left_x: f64,
        pier_right_x: f64,
        pier_top_y: f64,
        pier_bottom_y: f64,
        side_front_px: usize,
        blocking_center: bool,
        triggers_bypass: bool,
    },
}

impl PierObstacle {
    pub fn triggers_bypass(&self) -> bool {
        matches!(
            self,
            Self::Detected {
                triggers_bypass: true,
                ..
            }
        )
    }

    pub fn total_px(&self) -> usize {
        match *self {
            Self::Absent { total_px } | Self::Detected { total_px, .. } => total_px,
        }
    }
}

/// Preprocess a `1280×720` BGR image for `coastal_seg` (`INTER_AREA` resize to `320×192` + NCHW RGB `/255.0`).
pub fn preprocess_coastal_seg(bgr_720: &BgrImage) -> Result<Vec<f32>, VisionError> {
    let dst_w = COASTAL_SEG_SPEC.input_w as u32;
    let dst_h = COASTAL_SEG_SPEC.input_h as u32;
    let small = resize_bgr_area(
        bgr_720.data(),
        bgr_720.width(),
        bgr_720.height(),
        dst_w,
        dst_h,
    )?;
    bgr_to_nchw_rgb_f32(small.data(), dst_w, dst_h, dst_w, dst_h)
}

/// Pure decoder for `coastal_seg` output logits (`[1, 3, H, W]` or `[3, H, W]`).
pub fn decode_coastal_seg_output(
    output: &TensorOutput,
    dst_w: u32,
    dst_h: u32,
    opts: CoastalSegOptions,
) -> Result<CoastalSegResult, VisionError> {
    let (channels, out_h, out_w) = parse_chw_tensor_shape("coastal_seg", &output.shape, 3)?;
    let probs = softmax_chw(&output.data, channels, out_h, out_w)?;
    let hw = out_h * out_w;
    let out_w_u32 = out_w as u32;
    let out_h_u32 = out_h as u32;

    let oc_raw: Vec<u8> = probs[hw..2 * hw]
        .iter()
        .map(|&p| if p >= opts.ocean_thr { 255 } else { 0 })
        .collect();
    let pr_raw: Vec<u8> = probs[2 * hw..3 * hw]
        .iter()
        .map(|&p| if p >= opts.pier_thr { 255 } else { 0 })
        .collect();

    let k3 = morph_ellipse_kernel(3, 3)?;
    let oc_s = morph_open_u8(&oc_raw, out_w_u32, out_h_u32, &k3)?;
    let pr_s = morph_open_u8(&pr_raw, out_w_u32, out_h_u32, &k3)?;

    let ocean_mask = resize_mask_nearest(&oc_s, out_w_u32, out_h_u32, dst_w, dst_h)?;
    let pier_mask = resize_mask_nearest(&pr_s, out_w_u32, out_h_u32, dst_w, dst_h)?;
    let ocean_px = count_nonzero(&ocean_mask);
    let pier_px = count_nonzero(&pier_mask);

    Ok(CoastalSegResult {
        width: dst_w,
        height: dst_h,
        ocean_mask,
        pier_mask,
        ocean_px,
        pier_px,
    })
}

/// Inspect a `width × height` (canonically `1280×720`) wooden-pier mask for proactive bypass.
///
/// Mirrors `MaaPetit/src/maapetit/agent/coastal_ai.py::analyze_pier_obstacle` (default
/// `ahead_min_px = 16000`).
pub fn analyze_pier_obstacle(
    pier_mask: &[u8],
    width: u32,
    height: u32,
    ahead_min_px: usize,
) -> PierObstacle {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || pier_mask.len() != w * h {
        return PierObstacle::Absent { total_px: 0 };
    }

    let total_px = count_nonzero(pier_mask);
    if total_px < 4000 {
        return PierObstacle::Absent { total_px };
    }

    let count_rect = |y0: usize, y1: usize, x0: usize, x1: usize| -> usize {
        let mut cnt = 0usize;
        for y in y0.min(h)..y1.min(h) {
            let row = &pier_mask[y * w..(y + 1) * w];
            for &v in &row[x0.min(w)..x1.min(w)] {
                if v != 0 {
                    cnt += 1;
                }
            }
        }
        cnt
    };

    let hf = h as f64;
    let wf = w as f64;
    let ahead_px = count_rect(
        (hf * 0.10) as usize,
        (hf * 0.61) as usize,
        (wf * 0.18) as usize,
        (wf * 0.82) as usize,
    );
    let near_feet_px = count_rect(
        (hf * 0.40) as usize,
        (hf * 0.65) as usize,
        (wf * 0.37) as usize,
        (wf * 0.63) as usize,
    );
    let center_px = count_rect(
        (hf * 0.16) as usize,
        (hf * 0.61) as usize,
        (wf * 0.34) as usize,
        (wf * 0.66) as usize,
    );
    let side_front_px = count_rect(0, (hf * 0.64) as usize, 0, w);

    let mut all_xs = Vec::with_capacity(total_px);
    let mut all_ys = Vec::with_capacity(total_px);
    for y in 0..h {
        let row = &pier_mask[y * w..(y + 1) * w];
        for (x, &v) in row.iter().enumerate() {
            if v != 0 {
                all_xs.push(x as u32);
                all_ys.push(y as u32);
            }
        }
    }

    let pier_left_x = percentile_u32(&mut all_xs, 2.0);
    let pier_right_x = percentile_u32(&mut all_xs, 98.0);
    let pier_top_y = percentile_u32(&mut all_ys, 2.0);
    let pier_bottom_y = percentile_u32(&mut all_ys, 98.0);

    let blocking_center = center_px >= 6000 || near_feet_px >= 2500;
    let triggers_bypass = ahead_px >= ahead_min_px && (blocking_center || ahead_px >= 32000);

    PierObstacle::Detected {
        ahead_px,
        near_feet_px,
        total_px,
        pier_left_x,
        pier_right_x,
        pier_top_y,
        pier_bottom_y,
        side_front_px,
        blocking_center,
        triggers_bypass,
    }
}

/// Run full `coastal_seg` ONNX inference + decoding on a `1280×720` BGR frame.
pub fn run_coastal_seg(
    model: &mut LoadedModel,
    bgr_720: &BgrImage,
    opts: CoastalSegOptions,
) -> Result<CoastalSegResult, VisionError> {
    let tensor = preprocess_coastal_seg(bgr_720)?;
    let output = model.run_nchw_f32_output(&tensor)?;
    decode_coastal_seg_output(&output, bgr_720.width(), bgr_720.height(), opts)
}

// ===========================================================================
// 3. Fish Shadow Detector (`fish_det`, YOLOv8n 640×384 -> 2 classes)
// ===========================================================================

/// Letterbox transform metadata used to map `fish_det` boxes back to `720p` coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LetterboxInfo {
    pub scale: f64,
    pub pad_x: u32,
    pub pad_y: u32,
    pub src_w: u32,
    pub src_h: u32,
}

/// Bilinear letterbox resize with centered constant padding (`pad_val = 114` for YOLOv8n).
pub fn letterbox_bgr(
    src: &BgrImage,
    dst_w: u32,
    dst_h: u32,
    pad_val: u8,
) -> Result<(BgrImage, LetterboxInfo), VisionError> {
    if dst_w == 0 || dst_h == 0 {
        return Err(VisionError::InvalidImage(format!(
            "letterbox target must be non-zero (got {dst_w}x{dst_h})"
        )));
    }
    let src_w = src.width();
    let src_h = src.height();
    let scale = (dst_w as f64 / src_w.max(1) as f64).min(dst_h as f64 / src_h.max(1) as f64);
    let nw = ((src_w as f64 * scale).round() as u32).clamp(1, dst_w);
    let nh = ((src_h as f64 * scale).round() as u32).clamp(1, dst_h);
    let resized = resize_bgr(src.data(), src_w, src_h, nw, nh)?;

    let pad_x = (dst_w - nw) / 2;
    let pad_y = (dst_h - nh) / 2;
    let mut canvas = BgrImage::filled(dst_w, dst_h, [pad_val, pad_val, pad_val])?;
    let dst_stride = (dst_w as usize) * 3;
    let src_stride = (nw as usize) * 3;
    let canvas_data = canvas.data_mut();
    let res_data = resized.data();
    for y in 0..(nh as usize) {
        let dst_off = ((pad_y as usize) + y) * dst_stride + (pad_x as usize) * 3;
        let src_off = y * src_stride;
        canvas_data[dst_off..dst_off + src_stride]
            .copy_from_slice(&res_data[src_off..src_off + src_stride]);
    }

    Ok((
        canvas,
        LetterboxInfo {
            scale,
            pad_x,
            pad_y,
            src_w,
            src_h,
        },
    ))
}

/// Preprocess a `1280×720` BGR image for `fish_det` (`640×384` letterbox pad 114 + NCHW RGB `/255.0`).
pub fn preprocess_fish_det(bgr_720: &BgrImage) -> Result<(Vec<f32>, LetterboxInfo), VisionError> {
    let dst_w = FISH_DET_SPEC.input_w as u32;
    let dst_h = FISH_DET_SPEC.input_h as u32;
    let (canvas, info) = letterbox_bgr(bgr_720, dst_w, dst_h, FISH_LETTERBOX_PAD_VAL)?;
    let tensor = bgr_to_nchw_rgb_f32(canvas.data(), dst_w, dst_h, dst_w, dst_h)?;
    Ok((tensor, info))
}

/// Single fish shadow or gold-rimmed fish detection in `720p` coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FishDetection {
    pub cx: f64,
    pub cy: f64,
    pub box_rect: [i32; 4],
    pub area_px: u32,
    pub confidence: f32,
    pub is_gold: bool,
    pub dist_to_player: f64,
}

/// Filtering and ranking options for [`decode_fish_det_output`].
#[derive(Debug, Clone, Copy)]
pub struct FishDetOptions<'a> {
    pub conf_fish: f32,
    pub conf_gold: f32,
    pub iou_nms: f32,
    pub min_y: i32,
    pub max_y: i32,
    pub hud_mask: Option<&'a [u8]>,
    pub exclude_xy: Option<(f64, f64)>,
    /// Horizontal semi-axis of `exclude_xy` ellipse (defaults to player sprite `78.0 px`;
    /// Aim reticle masking overrides this to the tighter bobber icon radius `28.0 px` so real
    /// fish shadows `>= 32 px` inside the aiming ring are never erased).
    pub exclude_rx: f64,
    /// Vertical semi-axis of `exclude_xy` ellipse (defaults to player sprite `54.0 px`).
    pub exclude_ry: f64,
    pub water_mask: Option<&'a [u8]>,
    pub max_water_dist_px: Option<f32>,
    pub pier_mask: Option<&'a [u8]>,
    pub player_xy: (f64, f64),
}

impl Default for FishDetOptions<'_> {
    fn default() -> Self {
        Self {
            conf_fish: 0.28,
            conf_gold: 0.35,
            iou_nms: 0.45,
            min_y: 65,
            max_y: 595,
            hud_mask: None,
            exclude_xy: None,
            exclude_rx: FISH_EXCLUDE_ELLIPSE_RX,
            exclude_ry: FISH_EXCLUDE_ELLIPSE_RY,
            water_mask: None,
            max_water_dist_px: None,
            pier_mask: None,
            player_xy: DEFAULT_PLAYER_XY,
        }
    }
}

fn sort_fish_detections(results: &mut [FishDetection]) {
    results.sort_by(|a, b| {
        a.dist_to_player
            .total_cmp(&b.dist_to_player)
            .then_with(|| b.confidence.total_cmp(&a.confidence))
            .then_with(|| a.cx.total_cmp(&b.cx))
            .then_with(|| a.cy.total_cmp(&b.cy))
    });
}

/// Pure YOLOv8n fish shadow decoder supporting both `[1, 6, N]` and `[1, N, 6]` output layouts.
///
/// Pure YOLOv8n fish shadow decoder supporting `[1, 6, N]`, `[6, N]`, `[1, N, 6]`, and `[N, 6]`
/// layouts (4 box coordinates + 2 class scores `fish`/`gold`).
///
/// For square `[1, 6, 6]` / `[6, 6]` tensors, defaults to row-major `[N, 6]` (`6` predictions of
/// `6` features). Returns `VisionError::Ort` for unsupported layouts or mismatched data lengths.
///
/// Performs class-agnostic NMS (`min(conf_fish, conf_gold)`, `iou_nms`), inverse letterbox
/// restoration to `720p`, `min_y`/`max_y` bounds, optional HUD / player-exclude ellipse
/// (`rx=78, ry=54`) / wooden-pier / water-proximity (`distance_transform_l2_3x3`) filtering,
/// and deterministic `(dist_to_player, -confidence)` sorting.
pub fn decode_fish_det_output(
    output: &TensorOutput,
    lb: LetterboxInfo,
    opts: &FishDetOptions<'_>,
) -> Result<Vec<FishDetection>, VisionError> {
    const FISH_DET_FEATURES: usize = 6;

    if !lb.scale.is_finite() || lb.scale <= 0.0 || lb.src_w == 0 || lb.src_h == 0 {
        return Err(VisionError::InvalidParameter(format!(
            "invalid LetterboxInfo: {lb:?}"
        )));
    }
    let (d0, d1) = match output.shape.as_slice() {
        [1, a, b] | [a, b] if *a > 0 && *b > 0 => {
            let a_u = usize::try_from(*a).map_err(|_| VisionError::Ort {
                model: "fish_det",
                message: format!("dimension {a} in shape {:?} overflows usize", output.shape),
            })?;
            let b_u = usize::try_from(*b).map_err(|_| VisionError::Ort {
                model: "fish_det",
                message: format!("dimension {b} in shape {:?} overflows usize", output.shape),
            })?;
            (a_u, b_u)
        }
        other => {
            return Err(VisionError::Ort {
                model: "fish_det",
                message: format!("expected [1, A, B] or [A, B] output shape, got {other:?}"),
            });
        }
    };

    let expected_elems = d0.checked_mul(d1).ok_or_else(|| VisionError::Ort {
        model: "fish_det",
        message: format!("fish_det shape {:?} element count overflows usize", output.shape),
    })?;
    if output.data.len() != expected_elems {
        return Err(VisionError::Ort {
            model: "fish_det",
            message: format!(
                "fish_det output data length {} does not match shape {:?} ({expected_elems} elements)",
                output.data.len(),
                output.shape
            ),
        });
    }

    let (transposed, num_preds, num_cols) = match (d0 == FISH_DET_FEATURES, d1 == FISH_DET_FEATURES) {
        (true, false) => (true, d1, FISH_DET_FEATURES),
        (false, true) => (false, d0, FISH_DET_FEATURES),
        // Square [1, 6, 6] / [6, 6]: documented default convention is row-major [N, 6].
        (true, true) => (false, d0, FISH_DET_FEATURES),
        (false, false) => {
            return Err(VisionError::Ort {
                model: "fish_det",
                message: format!(
                    "unsupported fish_det output layout {:?}: expected one dimension to equal {FISH_DET_FEATURES} (4 box coords + 2 classes)",
                    output.shape
                ),
            });
        }
    };

    let get = |row: usize, col: usize| -> f32 {
        if transposed {
            output.data[col * num_preds + row]
        } else {
            output.data[row * num_cols + col]
        }
    };

    let w = lb.src_w as usize;
    let h = lb.src_h as usize;
    let plane_len = w * h;
    for (label, mask_opt) in [
        ("hud_mask", opts.hud_mask),
        ("water_mask", opts.water_mask),
        ("pier_mask", opts.pier_mask),
    ] {
        if let Some(m) = mask_opt {
            if m.len() != plane_len {
                return Err(VisionError::InvalidImage(format!(
                    "{label} length {} does not match {}x{} ({plane_len})",
                    m.len(),
                    lb.src_w,
                    lb.src_h
                )));
            }
        }
    }

    let min_thr = opts.conf_fish.min(opts.conf_gold);
    let mut cand_boxes = Vec::new();
    let mut cand_scores = Vec::new();
    let mut cand_classes = Vec::new();

    for row in 0..num_preds {
        let mut best_cls = 0usize;
        let mut best_conf = f32::NEG_INFINITY;
        for c in 4..num_cols {
            let s = get(row, c);
            if s.is_finite() && s > best_conf {
                best_conf = s;
                best_cls = c - 4;
            }
        }
        if !best_conf.is_finite() || best_conf < min_thr {
            continue;
        }
        let raw_cx = get(row, 0) as f64;
        let raw_cy = get(row, 1) as f64;
        let raw_bw = get(row, 2) as f64;
        let raw_bh = get(row, 3) as f64;
        if !(raw_cx.is_finite() && raw_cy.is_finite() && raw_bw.is_finite() && raw_bh.is_finite()) {
            continue;
        }

        let cx = (raw_cx - lb.pad_x as f64) / lb.scale;
        let cy = (raw_cy - lb.pad_y as f64) / lb.scale;
        let bw = raw_bw / lb.scale;
        let bh = raw_bh / lb.scale;
        let x1 = (cx - bw * 0.5).clamp(0.0, (lb.src_w - 1) as f64);
        let y1 = (cy - bh * 0.5).clamp(0.0, (lb.src_h - 1) as f64);
        let x2 = (cx + bw * 0.5).clamp(1.0, lb.src_w as f64);
        let y2 = (cy + bh * 0.5).clamp(1.0, lb.src_h as f64);
        let box_w = (x2 - x1) as f32;
        let box_h = (y2 - y1) as f32;
        if box_w <= 0.0 || box_h <= 0.0 {
            continue;
        }
        cand_boxes.push(BoundingBox::new(x1 as f32, y1 as f32, box_w, box_h));
        cand_scores.push(best_conf);
        cand_classes.push(best_cls);
    }

    if cand_boxes.is_empty() {
        return Ok(Vec::new());
    }

    let kept = nms_boxes(&cand_boxes, &cand_scores, min_thr, opts.iou_nms);
    if kept.is_empty() {
        return Ok(Vec::new());
    }

    let water_dist: Option<Vec<f32>> = match (opts.water_mask, opts.max_water_dist_px) {
        (Some(wm), Some(_)) => {
            if count_nonzero(wm) == 0 {
                return Ok(Vec::new());
            }
            let inv: Vec<u8> = wm.iter().map(|&v| if v == 0 { 255 } else { 0 }).collect();
            Some(distance_transform_l2_3x3(&inv, lb.src_w, lb.src_h)?)
        }
        _ => None,
    };

    let (px, py) = opts.player_xy;
    let mut results = Vec::with_capacity(kept.len());
    for idx in kept {
        let is_gold = cand_classes[idx] == 1;
        let conf = cand_scores[idx];
        if is_gold && conf < opts.conf_gold {
            continue;
        }
        if !is_gold && conf < opts.conf_fish {
            continue;
        }

        let b = cand_boxes[idx];
        let bx = (b.x as f64).round() as i32;
        let by = (b.y as f64).round() as i32;
        let bw = ((b.w as f64).round() as i32).max(1);
        let bh = ((b.h as f64).round() as i32).max(1);
        let fcx = (bx as f64) + (bw as f64) * 0.5;
        let fcy = (by as f64) + (bh as f64) * 0.5;
        if fcy < (opts.min_y as f64) || fcy > (opts.max_y as f64) {
            continue;
        }

        let ix = (fcx.round() as isize).clamp(0, (w - 1) as isize) as usize;
        let iy = (fcy.round() as isize).clamp(0, (h - 1) as isize) as usize;
        let flat = iy * w + ix;

        if let Some(hud) = opts.hud_mask {
            if hud[flat] > 0 {
                continue;
            }
        }

        if let Some((ex, ey)) = opts.exclude_xy {
            let rx = opts.exclude_rx.max(1.0);
            let ry = opts.exclude_ry.max(1.0);
            let dx = (fcx - ex) / rx;
            let dy = (fcy - ey) / ry;
            if dx * dx + dy * dy <= 1.0 {
                continue;
            }
        }

        if let Some(pier) = opts.pier_mask {
            if pier[flat] > 0 {
                continue;
            }
        }

        if let (Some(wd), Some(max_d)) = (&water_dist, opts.max_water_dist_px) {
            if wd[flat] > max_d {
                continue;
            }
        } else if let Some(wm) = opts.water_mask {
            if wm[flat] == 0 {
                continue;
            }
        }

        let dist = (fcx - px).hypot(fcy - py);
        let area_px = (((bw as f64) * (bh as f64) * 0.55).round() as u32).max(1);
        results.push(FishDetection {
            cx: (fcx * 10.0).round() / 10.0,
            cy: (fcy * 10.0).round() / 10.0,
            box_rect: [bx, by, bw, bh],
            area_px,
            confidence: ((conf as f64) * 10_000.0).round() as f32 / 10_000.0,
            is_gold,
            dist_to_player: dist,
        });
    }

    sort_fish_detections(&mut results);
    Ok(results)
}

/// Water lighting classification used to trigger secondary color-normalized `fish_det` inference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct WaterLighting {
    pub is_warm_sunset: bool,
    pub is_dim_night: bool,
}

impl WaterLighting {
    pub const fn needs_normalization(self) -> bool {
        self.is_warm_sunset || self.is_dim_night
    }
}

/// Classify `(is_warm_sunset, is_dim_night)` from pixels strictly inside `water_mask`
/// (4× subsampled for <0.1 ms latency, mirroring `inland_fishing_vision.py`).
pub fn classify_water_lighting(bgr: &BgrImage, water_mask: Option<&[u8]>) -> WaterLighting {
    let Some(wm) = water_mask else {
        return WaterLighting {
            is_warm_sunset: false,
            is_dim_night: false,
        };
    };
    let w = bgr.width() as usize;
    let h = bgr.height() as usize;
    if w == 0 || h == 0 || wm.len() != w * h {
        return WaterLighting {
            is_warm_sunset: false,
            is_dim_night: false,
        };
    }

    let data = bgr.data();
    let mut sum_b = 0u64;
    let mut sum_g = 0u64;
    let mut sum_r = 0u64;
    let mut cnt = 0u64;
    for y in (0..h).step_by(4) {
        let row = y * w;
        for x in (0..w).step_by(4) {
            let idx = row + x;
            if wm[idx] > 0 {
                let off = idx * 3;
                sum_b += u64::from(data[off]);
                sum_g += u64::from(data[off + 1]);
                sum_r += u64::from(data[off + 2]);
                cnt += 1;
            }
        }
    }

    if cnt < 120 {
        return WaterLighting {
            is_warm_sunset: false,
            is_dim_night: false,
        };
    }

    let mean_b = (sum_b as f64) / (cnt as f64);
    let mean_g = (sum_g as f64) / (cnt as f64);
    let mean_r = (sum_r as f64) / (cnt as f64);
    let is_warm_sunset = mean_b < mean_g * 0.78 && mean_b < 72.0 && mean_g >= 30.0;
    let is_dim_night = mean_b.max(mean_g).max(mean_r) < 88.0;
    WaterLighting {
        is_warm_sunset,
        is_dim_night,
    }
}

/// Shift warm golden-olive sunset water (or dim dusk/night water) toward daylight cyan-teal
/// for a secondary `fish_det` pass.
pub fn normalize_water_for_fish_det(bgr: &BgrImage, is_warm_sunset: bool) -> BgrImage {
    let src = bgr.data();
    let mut out = vec![0u8; src.len()];
    if is_warm_sunset {
        for (dst_px, src_px) in out.chunks_exact_mut(3).zip(src.chunks_exact(3)) {
            let b = f32::from(src_px[0]);
            let g = f32::from(src_px[1]);
            let r = f32::from(src_px[2]);
            dst_px[0] = (g * 1.45 + b * 0.25).clamp(0.0, 255.0) as u8;
            dst_px[1] = (g * 1.25 + b * 0.15).clamp(0.0, 255.0) as u8;
            dst_px[2] = (r * 0.72 + b * 0.15).clamp(0.0, 255.0) as u8;
        }
    } else {
        for (dst_v, &src_v) in out.iter_mut().zip(src.iter()) {
            *dst_v = (f32::from(src_v) * 1.42 + 14.0).clamp(0.0, 255.0) as u8;
        }
    }
    BgrImage::new(bgr.width(), bgr.height(), out).expect("dimensions match source BgrImage")
}

/// Merge primary and lighting-normalized fish detections, deduplicating hits within
/// `dedup_radius_px` (canonically `38.0` px) by retaining the higher-confidence detection.
pub fn merge_fish_detections(
    mut primary: Vec<FishDetection>,
    extra: Vec<FishDetection>,
    dedup_radius_px: f64,
) -> Vec<FishDetection> {
    for eh in extra {
        if let Some(dup_idx) = primary
            .iter()
            .position(|h0| (eh.cx - h0.cx).hypot(eh.cy - h0.cy) <= dedup_radius_px)
        {
            if eh.confidence > primary[dup_idx].confidence {
                primary[dup_idx] = eh;
            }
        } else {
            primary.push(eh);
        }
    }
    sort_fish_detections(&mut primary);
    primary
}

/// Run single-pass `fish_det` ONNX inference + decoding on a `1280×720` BGR frame.
pub fn run_fish_det(
    model: &mut LoadedModel,
    bgr_720: &BgrImage,
    opts: &FishDetOptions<'_>,
) -> Result<Vec<FishDetection>, VisionError> {
    let (tensor, lb) = preprocess_fish_det(bgr_720)?;
    let output = model.run_nchw_f32_output(&tensor)?;
    decode_fish_det_output(&output, lb, opts)
}

/// Run single-pass `fish_det` using a pre-classified [`WaterLighting`] snapshot (e.g., cached
/// immediately before holding LMB to aim), avoiding redundant sunset/night dual-pass YOLOv8n
/// inference on latency-sensitive Aim frames.
pub fn run_fish_det_with_known_lighting(
    model: &mut LoadedModel,
    bgr_720: &BgrImage,
    opts: &FishDetOptions<'_>,
    lighting: WaterLighting,
) -> Result<Vec<FishDetection>, VisionError> {
    if opts.water_mask.is_some() && lighting.needs_normalization() {
        let norm_bgr = normalize_water_for_fish_det(bgr_720, lighting.is_warm_sunset);
        run_fish_det(model, &norm_bgr, opts)
    } else {
        run_fish_det(model, bgr_720, opts)
    }
}

/// Run `fish_det` with automatic sunset/night water lighting normalization and 38 px dual-pass merge.
pub fn run_fish_det_with_lighting_norm(
    model: &mut LoadedModel,
    bgr_720: &BgrImage,
    opts: &FishDetOptions<'_>,
) -> Result<(Vec<FishDetection>, WaterLighting), VisionError> {
    let primary = run_fish_det(model, bgr_720, opts)?;
    let lighting = classify_water_lighting(bgr_720, opts.water_mask);
    if opts.water_mask.is_some() && lighting.needs_normalization() {
        let norm_bgr = normalize_water_for_fish_det(bgr_720, lighting.is_warm_sunset);
        let extra = run_fish_det(model, &norm_bgr, opts)?;
        let merged = merge_fish_detections(primary, extra, FISH_DUAL_PASS_DEDUP_RADIUS_PX);
        Ok((merged, lighting))
    } else {
        Ok((primary, lighting))
    }
}

// ===========================================================================
// 4. Reticle Crop Classifier (`reticle_cls`, 96×96 -> 4 classes)
// ===========================================================================

/// 4-class cast reticle classification label (`none / miss / solid / red`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReticleClass {
    None,
    Miss,
    Solid,
    Red,
}

impl ReticleClass {
    pub const ALL: [Self; 4] = [Self::None, Self::Miss, Self::Solid, Self::Red];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Miss => "miss",
            Self::Solid => "solid",
            Self::Red => "red",
        }
    }
}

/// Decoded 4-class reticle classification result.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ReticleClassification {
    pub label: ReticleClass,
    pub confidence: f32,
    pub probs: [f32; 4],
}

/// Minimum source image width/height required by [`preprocess_reticle_cls`] (aligned with `coastal_ai.py`).
pub const RETICLE_CLS_MIN_IMAGE_DIM: u32 = 32;

/// Crop a `crop_w × crop_h` patch centered on `(cx, cy)` with OpenCV `BORDER_REPLICATE` padding.
///
/// Uses `i64` boundary arithmetic to prevent `i32` overflow on extreme coordinates and rejects
/// crops that have zero intersection with `bgr` (`VisionError::InvalidRoi`), matching
/// `coastal_ai.py::ReticleClassifierAI.classify`.
pub fn crop_bgr_replicate(
    bgr: &BgrImage,
    cx: i32,
    cy: i32,
    crop_w: u32,
    crop_h: u32,
) -> Result<BgrImage, VisionError> {
    if crop_w == 0 || crop_h == 0 {
        return Err(VisionError::InvalidRoi(format!(
            "reticle crop must be non-zero (got {crop_w}x{crop_h})"
        )));
    }
    let src_w = i64::from(bgr.width());
    let src_h = i64::from(bgr.height());
    let cw = i64::from(crop_w);
    let ch = i64::from(crop_h);
    let x0 = i64::from(cx) - cw / 2;
    let y0 = i64::from(cy) - ch / 2;
    let x1 = x0 + cw;
    let y1 = y0 + ch;

    let ix0 = x0.max(0);
    let iy0 = y0.max(0);
    let ix1 = x1.min(src_w);
    let iy1 = y1.min(src_h);
    if ix1 <= ix0 || iy1 <= iy0 {
        return Err(VisionError::InvalidRoi(format!(
            "reticle crop ({x0}..{x1}, {y0}..{y1}) centered at ({cx}, {cy}) does not intersect {}x{} image",
            bgr.width(),
            bgr.height()
        )));
    }

    let src = bgr.data();
    let src_stride = (bgr.width() as usize) * 3;
    let out_len = (crop_w as usize)
        .checked_mul(crop_h as usize)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| {
            VisionError::InvalidRoi(format!("reticle crop {crop_w}x{crop_h} overflows usize"))
        })?;
    let mut out = vec![0u8; out_len];

    for dy in 0..ch {
        let sy = (y0 + dy).clamp(0, src_h - 1) as usize;
        let src_row = &src[sy * src_stride..(sy + 1) * src_stride];
        let dst_row = &mut out[(dy as usize) * (crop_w as usize) * 3..];
        for dx in 0..cw {
            let sx = (x0 + dx).clamp(0, src_w - 1) as usize;
            let s_off = sx * 3;
            let d_off = (dx as usize) * 3;
            dst_row[d_off] = src_row[s_off];
            dst_row[d_off + 1] = src_row[s_off + 1];
            dst_row[d_off + 2] = src_row[s_off + 2];
        }
    }
    BgrImage::new(crop_w, crop_h, out)
}

/// Preprocess a BGR frame (`>= 32×32`) for `reticle_cls`:
/// `192×144` replicate-padded crop centered at `(cx, cy)` → `INTER_AREA` resize to `96×96`
/// → NCHW RGB `f32` normalized `/255.0`.
pub fn preprocess_reticle_cls(
    bgr_720: &BgrImage,
    cx: i32,
    cy: i32,
) -> Result<Vec<f32>, VisionError> {
    if bgr_720.width() < RETICLE_CLS_MIN_IMAGE_DIM || bgr_720.height() < RETICLE_CLS_MIN_IMAGE_DIM {
        return Err(VisionError::InvalidImage(format!(
            "reticle_cls requires image >= {min}x{min} (got {}x{})",
            bgr_720.width(),
            bgr_720.height(),
            min = RETICLE_CLS_MIN_IMAGE_DIM
        )));
    }
    let crop = crop_bgr_replicate(bgr_720, cx, cy, RETICLE_CROP_W, RETICLE_CROP_H)?;
    let dst_w = RETICLE_CLS_SPEC.input_w as u32;
    let dst_h = RETICLE_CLS_SPEC.input_h as u32;
    let resized = resize_bgr_area(crop.data(), crop.width(), crop.height(), dst_w, dst_h)?;
    bgr_to_nchw_rgb_f32(resized.data(), dst_w, dst_h, dst_w, dst_h)
}

/// Pure decoder for `reticle_cls` 4-class logits (`[1, 4]` or `[4]`).
///
/// Explicitly validates the allowed output shapes (`[1, 4]` or `[4]`), exact element count (`4`),
/// and rejects non-finite (`NaN` / `±Inf`) logits with [`VisionError::Ort`].
pub fn decode_reticle_output(output: &TensorOutput) -> Result<ReticleClassification, VisionError> {
    match output.shape.as_slice() {
        [1, 4] | [4] => {}
        other => {
            return Err(VisionError::Ort {
                model: "reticle_cls",
                message: format!("expected [1, 4] or [4] output shape, got {other:?}"),
            });
        }
    }
    if output.data.len() != 4 {
        return Err(VisionError::Ort {
            model: "reticle_cls",
            message: format!(
                "reticle_cls output data length {} does not match shape {:?} (expected 4 logits)",
                output.data.len(),
                output.shape
            ),
        });
    }
    if let Some((idx, &bad)) = output.data.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(VisionError::Ort {
            model: "reticle_cls",
            message: format!(
                "reticle_cls logit[{idx}] is non-finite ({bad}) for shape {:?}",
                output.shape
            ),
        });
    }
    let probs_vec = softmax_1d(&output.data);
    let probs = [probs_vec[0], probs_vec[1], probs_vec[2], probs_vec[3]];
    if probs.iter().any(|p| !p.is_finite()) {
        return Err(VisionError::Ort {
            model: "reticle_cls",
            message: format!("reticle_cls softmax produced non-finite probabilities: {probs:?}"),
        });
    }
    let mut best_idx = 0usize;
    let mut best_p = probs[0];
    for (idx, &p) in probs.iter().enumerate().skip(1) {
        if p > best_p {
            best_p = p;
            best_idx = idx;
        }
    }
    Ok(ReticleClassification {
        label: ReticleClass::ALL[best_idx],
        confidence: best_p,
        probs,
    })
}

/// Run full `reticle_cls` ONNX inference + decoding around `(cx, cy)` on a `1280×720` BGR frame.
pub fn run_reticle_cls(
    model: &mut LoadedModel,
    bgr_720: &BgrImage,
    cx: i32,
    cy: i32,
) -> Result<ReticleClassification, VisionError> {
    let tensor = preprocess_reticle_cls(bgr_720, cx, cy)?;
    let output = model.run_nchw_f32_output(&tensor)?;
    decode_reticle_output(&output)
}

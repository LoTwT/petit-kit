//! Pure-Rust Stage 2 shared fishing vision, zero-OCR dialogue detector, and zero-OCR stamina
//! detector (`16:9` / `1280×720`).
//!
//! Strictly zero OS input side effects, zero OpenCV dependency, zero OCR.
//! All 16 templates (6 fishing core, 5 dialogue settlement, 5 stamina/quick-food) are compiled in
//! via `include_bytes!`.
//!
//! **UID Mask Consistency (Sunna M3)**: Every bottom-right HUD ROI overlapping `UID_MASK_REF_RECT`
//! (`ROD_ACTION_ROI`, `ROD_ACTION_ACTIVE_ROI`, `SPRINT_GLOW_ROI`) masks its working copy via
//! `mask_uid_in_720_crop` before computing any HSV/threshold mask or template match so live
//! unmasked captures and UID-masked replay recordings produce bit-for-bit identical scores.

use crate::game::{uid_mask_rect, RefPoint, RefRect, REF_HEIGHT, REF_WIDTH, UID_MASK_REF_RECT};
use crate::tasks::fishing::ai::{
    build_cast_hud_mask, build_player_sprite_mask, PierObstacle, ReticleClassification,
    WaterLighting, PLAYER_TILE_CENTER_XY,
};
use crate::vision::cv::{
    bgr_pixel_to_gray, bgr_to_hsv, crop_roi, eval_bgr_masked_sqdiff_normed_at,
    load_template_bgr_bytes, load_template_gray_bytes, load_template_rgba_bytes,
    mask_uid_in_720_crop, match_template_bgr_masked_ncc, match_template_gray_ncc,
    match_template_ncc, resize_bgr, resize_bgr_area, BgrImage, FrameView, GrayImage,
    GrayTemplateSat, HsvRange, RgbaTemplate,
};
use crate::vision::ops::{
    box_blur_u8, connected_components_8, detect_line_segments, dilate_u8, morph_close_u8,
    morph_ellipse_kernel, morph_tophat_rect_u8, morph_tophat_u8, phase_correlate_hann,
    LineDetectConfig, MorphKernel,
};
use crate::vision::VisionError;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::f64::consts::PI;

// ===========================================================================
// Embedded 16 Templates (`include_bytes!`, sourced from MaaPetit)
// ===========================================================================

// 6 fishing core templates
const TPL_BITE_ICON_PNG: &[u8] =
    include_bytes!("../../../../assets/templates/fishing/bite_icon.png");
const TPL_CAST_BOBBER_HIT_PNG: &[u8] =
    include_bytes!("../../../../assets/templates/fishing/cast_bobber_hit.png");
const TPL_CAST_BOBBER_MISS_PNG: &[u8] =
    include_bytes!("../../../../assets/templates/fishing/cast_bobber_miss.png");
const TPL_ROD_ACTION_ICON_PNG: &[u8] =
    include_bytes!("../../../../assets/templates/fishing/rod_action_icon.png");
const TPL_TOOL_TAB_PNG: &[u8] =
    include_bytes!("../../../../assets/templates/fishing/tool_tab.png");
const TPL_WHEEL_ROD_ICON_PNG: &[u8] =
    include_bytes!("../../../../assets/templates/fishing/wheel_rod_icon.png");

// 5 zero-OCR dialogue settlement templates
const TPL_BUBBLE_QUOTE_PNG: &[u8] =
    include_bytes!("../../../../assets/templates/fishing/bubble_quote.png");
const TPL_CONTINUE_CREAM_PNG: &[u8] =
    include_bytes!("../../../../assets/templates/fishing/continue_cream.png");
const TPL_CONTINUE_DOTS_PNG: &[u8] =
    include_bytes!("../../../../assets/templates/fishing/continue_dots.png");
const TPL_CONTINUE_GOLD_PNG: &[u8] =
    include_bytes!("../../../../assets/templates/fishing/continue_gold.png");
const TPL_INTERACT_F_PNG: &[u8] =
    include_bytes!("../../../../assets/templates/fishing/interact_f.png");

// 5 zero-OCR stamina & portable food templates
const TPL_FOOD_NO_STAMINA_PNG: &[u8] =
    include_bytes!("../../../../assets/templates/fishing/food_no_stamina.png");
const TPL_FOOD_ZERO_MASK_PNG: &[u8] =
    include_bytes!("../../../../assets/templates/fishing/food_zero_mask.png");
const TPL_FOOD_EMPTY_PNG: &[u8] =
    include_bytes!("../../../../assets/templates/fishing/food_empty.png");
const TPL_FOOD_Z_KEY_PNG: &[u8] =
    include_bytes!("../../../../assets/templates/fishing/food_z_key.png");
const TPL_FOOD_UI_BLOCKED_PNG: &[u8] =
    include_bytes!("../../../../assets/templates/fishing/food_ui_blocked.png");

// ===========================================================================
// Canonical 16:9 (1280×720) ROIs & Thresholds
// ===========================================================================

pub const BITE_SEARCH_ROI: RefRect = RefRect::new(80, 40, 1120, 620);
pub const TOOL_TAB_ROI: RefRect = RefRect::new(1160, 535, 110, 95);
pub const ROD_ACTION_ROI: RefRect = RefRect::new(1104, 598, 108, 114);
pub const ROD_ACTION_ACTIVE_ROI: RefRect = RefRect::new(1176, 598, 90, 114);
pub const SPRINT_GLOW_ROI: RefRect = RefRect::new(1205, 655, 43, 40);
pub const WHEEL_SEARCH_ROI: RefRect = RefRect::new(390, 115, 500, 485);
pub const RED_LINE_ROI: RefRect = RefRect::new(80, 100, 1120, 480);
/// Left-side catch notification pill ROI (`1280×720`), clear of top-left minimap & bottom-left HUD.
pub const CATCH_TOAST_ROI: RefRect = RefRect::new(16, 220, 380, 260);

pub const BITE_SCALES: [f64; 8] = [0.72, 0.80, 0.88, 0.96, 1.00, 1.08, 1.18, 1.30];
pub const BITE_CC_THRESHOLD: f64 = 0.78;
pub const BITE_SQ_THRESHOLD: f64 = 0.70;

pub const TOOL_TAB_CC_THRESHOLD: f64 = 0.75;
pub const TOOL_TAB_SQ_THRESHOLD: f64 = 0.75;
pub const ROD_ACTION_CC_THRESHOLD: f64 = 0.62;
pub const ROD_ACTION_SCALES: [f64; 4] = [1.0, 0.95, 0.90, 0.85];
pub const WHEEL_ROD_SCALES: [f64; 5] = [1.05, 1.0, 0.95, 0.90, 0.85];
pub const DIM_ROD_MIN_BRIGHTNESS: u8 = 170;
pub const DIM_ROD_CC_THRESHOLD: f64 = 0.80;
pub const WHEEL_ROD_CC_THRESHOLD: f64 = 0.62;

pub const BOBBER_RETICLE_SCALES: [f64; 6] = [0.80, 0.88, 0.96, 1.0, 1.08, 1.16];
pub const BOBBER_RETICLE_MATCH_THRESHOLD: f64 = 0.56;

// Dialogue ROIs & thresholds (1280×720)
pub const BUBBLE_INTERIOR_ROI: RefRect = RefRect::new(360, 535, 560, 145);
pub const QUOTE_ROI: RefRect = RefRect::new(890, 512, 52, 42);
pub const CHOICE_ROI: RefRect = RefRect::new(820, 60, 420, 430);
pub const ARROW_ROI: RefRect = RefRect::new(615, 682, 50, 36);
pub const DOTS_ROI: RefRect = RefRect::new(605, 662, 70, 33);
pub const DOTS_BLOB_ROI: RefRect = RefRect::new(610, 666, 62, 22);
pub const DIALOGUE_INTERACT_F_ROI: RefRect = RefRect::new(820, 220, 70, 300);

pub const MIN_BUBBLE_CREAM_RATIO: f64 = 0.62;
pub const MIN_BUBBLE_TEXT_RATIO: f64 = 0.003;
pub const QUOTE_SQ_THRESHOLD: f64 = 0.95;
pub const QUOTE_CC_THRESHOLD: f64 = 0.88;
pub const ARROW_SQ_THRESHOLD: f64 = 0.91;
pub const ARROW_CC_THRESHOLD: f64 = 0.72;
pub const DOTS_SQ_THRESHOLD: f64 = 0.91;
pub const DOTS_CC_THRESHOLD: f64 = 0.75;
pub const INTERACT_F_CC_THRESHOLD: f64 = 0.84;
pub const DIALOGUE_INTERACT_F_SQ_THRESHOLD: f64 = 0.80;

// Stamina & portable quick-food ROIs & thresholds (1280×720)
pub const HUNGER_ZERO_ROI: RefRect = RefRect::new(1006, 560, 38, 32);
pub const FOOD_SLOT_ROI: RefRect = RefRect::new(1066, 554, 52, 46);
pub const FOOD_Z_ROI: RefRect = RefRect::new(1072, 588, 42, 34);
pub const FOOD_KEY_SEARCH_ROI: RefRect = RefRect::new(1048, 575, 110, 87);
pub const LOW_STAMINA_TOAST_ROI: RefRect = RefRect::new(380, 136, 520, 108);
pub const LOW_STAMINA_STRIP_ROI: RefRect = RefRect::new(585, 136, 110, 108);

pub const ZERO_MASK_CC_THRESHOLD: f64 = 0.76;
pub const EMPTY_SLOT_GRAY_CC_THRESHOLD: f64 = 0.78;
pub const LOW_STAMINA_TOAST_CC_THRESHOLD: f64 = 0.78;
pub const FOOD_Z_KEY_CC_THRESHOLD: f64 = 0.80;
pub const FOOD_Z_KEY_SQ_THRESHOLD: f64 = 0.78;
pub const FOOD_UI_BLOCKED_CC_THRESHOLD: f64 = LOW_STAMINA_TOAST_CC_THRESHOLD;

// Bobber ripple constants
const RIPPLE_INNER_RADIUS_PX: f64 = 14.0;
const RIPPLE_OUTER_RADIUS_PX: f64 = 45.0;
const RIPPLE_WHITE_S_MAX: u8 = 120;
const RIPPLE_WHITE_V_MIN: u8 = 140;
const RIPPLE_MIN_RATIO: f64 = 0.11;

// ===========================================================================
// Internal Helpers
// ===========================================================================

/// Crop `roi` from `view`'s `1280×720` representation while applying the exact same
/// raw-resolution UID mask (`mask_uid_bgr24`) as the recording path before resampling,
/// followed by canonical 720p `mask_uid_in_720_crop`.
///
/// For native `1280×720` frames this only masks the ROI crop directly (zero extra work).
/// For non-720p frames (including non-integer scales such as `1536×864` or `1366×768` where
/// row 691's area-resampling footprint overlaps the raw UID top edge), only the tiny strip of
/// pixels in `roi` outside `UID_MASK_REF_RECT` whose resampling footprint intersects
/// `uid_mask_rect(raw_w, raw_h)` is recomputed with raw UID pixels zeroed using the exact
/// `resize_bgr_area` / `resize_bgr` kernel, guaranteeing bit-for-bit identical crops between
/// live unmasked captures and UID-masked recordings.
fn crop_uid_masked_720(view: &FrameView<'_>, roi: RefRect) -> Result<BgrImage, VisionError> {
    let mut crop = crop_roi(view.frame_720(), roi)?;
    if !view.is_native_720() {
        let raw = view.raw_frame();
        let uid = uid_mask_rect(raw.width, raw.height);
        if uid.w > 0 && uid.h > 0 {
            let sw = raw.width as usize;
            let sh = raw.height as usize;
            let dw = REF_WIDTH as usize;
            let dh = REF_HEIGHT as usize;
            let src = &raw.bgr;
            let src_stride = sw * 3;
            let uid_x0 = uid.x as usize;
            let uid_y0 = uid.y as usize;
            let uid_x1 = uid.x.saturating_add(uid.w).min(raw.width) as usize;
            let uid_y1 = uid.y.saturating_add(uid.h).min(raw.height) as usize;

            let raw_px = |sx: usize, sy: usize| -> [u8; 3] {
                if sx >= uid_x0 && sx < uid_x1 && sy >= uid_y0 && sy < uid_y1 {
                    [0, 0, 0]
                } else {
                    let off = sy * src_stride + sx * 3;
                    [src[off], src[off + 1], src[off + 2]]
                }
            };

            let cw = crop.width() as usize;
            let ch = crop.height() as usize;
            let roi_x0 = roi.x as usize;
            let roi_y0 = roi.y as usize;
            let ref_uid_x0 = UID_MASK_REF_RECT.x as usize;
            let ref_uid_y0 = UID_MASK_REF_RECT.y as usize;
            let ref_uid_x1 = (UID_MASK_REF_RECT.x + UID_MASK_REF_RECT.w) as usize;
            let ref_uid_y1 = (UID_MASK_REF_RECT.y + UID_MASK_REF_RECT.h) as usize;

            let is_upscale = dw >= sw || dh >= sh;
            let is_exact_3_to_2 =
                !is_upscale && sw * 2 == dw * 3 && sh * 2 == dh * 3 && sw % 3 == 0 && sh % 3 == 0;

            if is_upscale {
                let scale_x = (raw.width as f64) / (REF_WIDTH as f64);
                let scale_y = (raw.height as f64) / (REF_HEIGHT as f64);
                let max_sx = (raw.width - 1) as f64;
                let max_sy = (raw.height - 1) as f64;

                for ly in 0..ch {
                    let dy = roi_y0 + ly;
                    let sy_f = ((dy as f64 + 0.5) * scale_y - 0.5).clamp(0.0, max_sy);
                    let y0 = sy_f.floor() as usize;
                    let y1 = (y0 + 1).min(sh - 1);
                    if y1 < uid_y0 || y0 >= uid_y1 {
                        continue;
                    }
                    let fy = (sy_f - y0 as f64) as f32;
                    let inv_fy = 1.0 - fy;
                    for lx in 0..cw {
                        let dx = roi_x0 + lx;
                        if dx >= ref_uid_x0 && dx < ref_uid_x1 && dy >= ref_uid_y0 && dy < ref_uid_y1 {
                            continue;
                        }
                        let sx_f = ((dx as f64 + 0.5) * scale_x - 0.5).clamp(0.0, max_sx);
                        let x0 = sx_f.floor() as usize;
                        let x1 = (x0 + 1).min(sw - 1);
                        if x1 < uid_x0 || x0 >= uid_x1 {
                            continue;
                        }
                        let fx = (sx_f - x0 as f64) as f32;
                        let inv_fx = 1.0 - fx;
                        let p00 = raw_px(x0, y0);
                        let p01 = raw_px(x1, y0);
                        let p10 = raw_px(x0, y1);
                        let p11 = raw_px(x1, y1);
                        let w00 = inv_fx * inv_fy;
                        let w01 = fx * inv_fy;
                        let w10 = inv_fx * fy;
                        let w11 = fx * fy;
                        let mut out_px = [0u8; 3];
                        for c in 0..3 {
                            let v = w00 * f32::from(p00[c])
                                + w01 * f32::from(p01[c])
                                + w10 * f32::from(p10[c])
                                + w11 * f32::from(p11[c]);
                            out_px[c] = (v + 0.5).clamp(0.0, 255.0) as u8;
                        }
                        crop.set_pixel(lx as u32, ly as u32, out_px);
                    }
                }
            } else if is_exact_3_to_2 {
                for ly in 0..ch {
                    let dy = roi_y0 + ly;
                    let by = dy / 2;
                    let sy = by * 3;
                    if sy + 3 <= uid_y0 || sy >= uid_y1 {
                        continue;
                    }
                    let sub_y = dy % 2;
                    for lx in 0..cw {
                        let dx = roi_x0 + lx;
                        if dx >= ref_uid_x0 && dx < ref_uid_x1 && dy >= ref_uid_y0 && dy < ref_uid_y1 {
                            continue;
                        }
                        let bx = dx / 2;
                        let sx = bx * 3;
                        if sx + 3 <= uid_x0 || sx >= uid_x1 {
                            continue;
                        }
                        let sub_x = dx % 2;
                        let p00 = raw_px(sx, sy);
                        let p01 = raw_px(sx + 1, sy);
                        let p02 = raw_px(sx + 2, sy);
                        let p10 = raw_px(sx, sy + 1);
                        let p11 = raw_px(sx + 1, sy + 1);
                        let p12 = raw_px(sx + 2, sy + 1);
                        let p20 = raw_px(sx, sy + 2);
                        let p21 = raw_px(sx + 1, sy + 2);
                        let p22 = raw_px(sx + 2, sy + 2);
                        let mut out_px = [0u8; 3];
                        for c in 0..3 {
                            let num = match (sub_x, sub_y) {
                                (0, 0) => {
                                    4 * u32::from(p00[c])
                                        + 2 * u32::from(p01[c])
                                        + 2 * u32::from(p10[c])
                                        + u32::from(p11[c])
                                }
                                (1, 0) => {
                                    2 * u32::from(p01[c])
                                        + 4 * u32::from(p02[c])
                                        + u32::from(p11[c])
                                        + 2 * u32::from(p12[c])
                                }
                                (0, 1) => {
                                    2 * u32::from(p10[c])
                                        + u32::from(p11[c])
                                        + 4 * u32::from(p20[c])
                                        + 2 * u32::from(p21[c])
                                }
                                _ => {
                                    u32::from(p11[c])
                                        + 2 * u32::from(p12[c])
                                        + 2 * u32::from(p21[c])
                                        + 4 * u32::from(p22[c])
                                }
                            };
                            out_px[c] = ((num + 4) / 9) as u8;
                        }
                        crop.set_pixel(lx as u32, ly as u32, out_px);
                    }
                }
            } else {
                let build_span = |d: usize, src_n: usize, dst_n: usize| -> (usize, Vec<f32>) {
                    let scale = (src_n as f64) / (dst_n as f64);
                    let inv_scale = 1.0 / scale;
                    let f0 = (d as f64) * scale;
                    let f1 = ((d + 1) as f64) * scale;
                    let i0 = (f0.floor() as usize).min(src_n - 1);
                    let i1 = (f1.ceil() as usize).min(src_n);
                    let mut weights = Vec::with_capacity(i1.saturating_sub(i0).max(1));
                    for s in i0..i1 {
                        let lo = (s as f64).max(f0);
                        let hi = ((s + 1) as f64).min(f1);
                        weights.push(((hi - lo).max(0.0) * inv_scale) as f32);
                    }
                    (i0, weights)
                };

                for ly in 0..ch {
                    let dy = roi_y0 + ly;
                    let (sy0, y_weights) = build_span(dy, sh, dh);
                    let sy1 = sy0 + y_weights.len();
                    if sy1 <= uid_y0 || sy0 >= uid_y1 {
                        continue;
                    }
                    for lx in 0..cw {
                        let dx = roi_x0 + lx;
                        if dx >= ref_uid_x0 && dx < ref_uid_x1 && dy >= ref_uid_y0 && dy < ref_uid_y1 {
                            continue;
                        }
                        let (sx0, x_weights) = build_span(dx, sw, dw);
                        let sx1 = sx0 + x_weights.len();
                        if sx1 <= uid_x0 || sx0 >= uid_x1 {
                            continue;
                        }
                        let mut acc = [0.0f32; 3];
                        for (j, &yw) in y_weights.iter().enumerate() {
                            let sy = sy0 + j;
                            let mut row_acc = [0.0f32; 3];
                            for (k, &xw) in x_weights.iter().enumerate() {
                                let px = raw_px(sx0 + k, sy);
                                row_acc[0] += f32::from(px[0]) * xw;
                                row_acc[1] += f32::from(px[1]) * xw;
                                row_acc[2] += f32::from(px[2]) * xw;
                            }
                            acc[0] += row_acc[0] * yw;
                            acc[1] += row_acc[1] * yw;
                            acc[2] += row_acc[2] * yw;
                        }
                        let out_px = [
                            (acc[0] + 0.5).clamp(0.0, 255.0) as u8,
                            (acc[1] + 0.5).clamp(0.0, 255.0) as u8,
                            (acc[2] + 0.5).clamp(0.0, 255.0) as u8,
                        ];
                        crop.set_pixel(lx as u32, ly as u32, out_px);
                    }
                }
            }
        }
    }
    mask_uid_in_720_crop(&mut crop, roi);
    Ok(crop)
}

/// Bilinear resize of a `GrayImage` using OpenCV pixel-center `INTER_LINEAR`.
fn resize_gray_bilinear(src: &GrayImage, dst_w: u32, dst_h: u32) -> Result<GrayImage, VisionError> {
    if src.width() == dst_w && src.height() == dst_h {
        return Ok(src.clone());
    }
    if dst_w == 0 || dst_h == 0 {
        return Err(VisionError::InvalidImage(format!(
            "target gray dimensions must be non-zero (got {dst_w}x{dst_h})"
        )));
    }
    let sw = src.width() as usize;
    let sh = src.height() as usize;
    let dw = dst_w as usize;
    let dh = dst_h as usize;
    let scale_x = (src.width() as f64) / (dst_w as f64);
    let scale_y = (src.height() as f64) / (dst_h as f64);
    let max_sx = (src.width() - 1) as f64;
    let max_sy = (src.height() - 1) as f64;

    let mut x_table = Vec::with_capacity(dw);
    for dx in 0..dw {
        let sx = ((dx as f64 + 0.5) * scale_x - 0.5).clamp(0.0, max_sx);
        let x0 = sx.floor() as usize;
        let x1 = (x0 + 1).min(sw - 1);
        let fx = (sx - x0 as f64) as f32;
        x_table.push((x0, x1, fx));
    }

    let sdata = src.data();
    let mut out = vec![0u8; dw * dh];
    for dy in 0..dh {
        let sy = ((dy as f64 + 0.5) * scale_y - 0.5).clamp(0.0, max_sy);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let fy = (sy - y0 as f64) as f32;
        let inv_fy = 1.0 - fy;
        let row0 = &sdata[y0 * sw..(y0 + 1) * sw];
        let row1 = &sdata[y1 * sw..(y1 + 1) * sw];
        let dst_row = &mut out[dy * dw..(dy + 1) * dw];
        for (dx, &(x0, x1, fx)) in x_table.iter().enumerate() {
            let inv_fx = 1.0 - fx;
            let v = inv_fx * inv_fy * f32::from(row0[x0])
                + fx * inv_fy * f32::from(row0[x1])
                + inv_fx * fy * f32::from(row1[x0])
                + fx * fy * f32::from(row1[x1]);
            dst_row[dx] = (v + 0.5).clamp(0.0, 255.0) as u8;
        }
    }
    GrayImage::new(dst_w, dst_h, out)
}

/// Box-area downsampling for a `GrayImage` (falling back to bilinear if upscaling).
fn resize_gray_area(src: &GrayImage, dst_w: u32, dst_h: u32) -> Result<GrayImage, VisionError> {
    if src.width() == dst_w && src.height() == dst_h {
        return Ok(src.clone());
    }
    if dst_w >= src.width() || dst_h >= src.height() {
        return resize_gray_bilinear(src, dst_w, dst_h);
    }
    let sw = src.width() as usize;
    let sh = src.height() as usize;
    let dw = dst_w as usize;
    let dh = dst_h as usize;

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
                weights.push(((hi - lo).max(0.0) * inv_scale) as f32);
            }
            spans.push((i0, weights));
        }
        spans
    };

    let x_spans = build_spans(sw, dw);
    let y_spans = build_spans(sh, dh);
    let sdata = src.data();
    let mut tmp = vec![0.0f32; sh * dw];
    for sy in 0..sh {
        let srow = &sdata[sy * sw..(sy + 1) * sw];
        let trow = &mut tmp[sy * dw..(sy + 1) * dw];
        for (dx, (sx0, weights)) in x_spans.iter().enumerate() {
            let mut acc = 0.0f32;
            for (k, &w) in weights.iter().enumerate() {
                acc += f32::from(srow[*sx0 + k]) * w;
            }
            trow[dx] = acc;
        }
    }

    let mut out = vec![0u8; dw * dh];
    for (dy, (sy0, weights)) in y_spans.iter().enumerate() {
        let drow = &mut out[dy * dw..(dy + 1) * dw];
        for dx in 0..dw {
            let mut acc = 0.0f32;
            for (k, &w) in weights.iter().enumerate() {
                acc += tmp[(*sy0 + k) * dw + dx] * w;
            }
            drow[dx] = (acc + 0.5).clamp(0.0, 255.0) as u8;
        }
    }
    GrayImage::new(dst_w, dst_h, out)
}

/// Evaluate unmasked 3-channel `1.0 - TM_SQDIFF_NORMED` at `(x, y)` inside `haystack`.
fn eval_bgr_sqdiff_similarity_at(
    haystack: &BgrImage,
    x: u32,
    y: u32,
    template: &BgrImage,
) -> f64 {
    let tw = template.width() as usize;
    let th = template.height() as usize;
    if x.saturating_add(template.width()) > haystack.width()
        || y.saturating_add(template.height()) > haystack.height()
    {
        return 0.0;
    }
    let h_stride = (haystack.width() as usize) * 3;
    let t_stride = tw * 3;
    let h_data = haystack.data();
    let t_data = template.data();
    let x_u = x as usize;
    let y_u = y as usize;

    let mut sqdiff = 0u64;
    let mut t_energy = 0u64;
    let mut i_energy = 0u64;
    for ty in 0..th {
        let h_slice = &h_data[(y_u + ty) * h_stride + x_u * 3..][..t_stride];
        let t_slice = &t_data[ty * t_stride..][..t_stride];
        for k in 0..t_stride {
            let iv = i64::from(h_slice[k]);
            let tv = i64::from(t_slice[k]);
            let d = iv - tv;
            sqdiff += (d * d) as u64;
            t_energy += (tv * tv) as u64;
            i_energy += (iv * iv) as u64;
        }
    }
    if t_energy == 0 || i_energy == 0 {
        return 0.0;
    }
    let denom = ((t_energy as f64) * (i_energy as f64)).sqrt();
    if denom <= 1e-12 || !denom.is_finite() {
        return 0.0;
    }
    let sim = 1.0 - (sqdiff as f64) / denom;
    if sim.is_finite() {
        sim
    } else {
        0.0
    }
}

/// Evaluate masked `1.0 - TM_SQDIFF_NORMED` and masked ZNCC (`TM_CCOEFF_NORMED`) over `crop`.
///
/// Mirrors `DialogueDetector._match_masked`, evaluating `SQDIFF` at the NCC peak and also
/// scanning `SQDIFF` over the small ROI so both match OpenCV's independent `minMaxLoc` peaks.
fn match_bgr_masked_sq_and_cc(crop: &BgrImage, tpl: &RgbaTemplate) -> (f64, f64) {
    let cw = crop.width();
    let ch = crop.height();
    let tw = tpl.width();
    let th = tpl.height();
    if cw < tw || ch < th {
        return (0.0, 0.0);
    }
    let full_roi = RefRect::new(0, 0, cw, ch);
    let cc_match = match match_template_bgr_masked_ncc(crop, full_roi, &tpl.bgr, &tpl.mask) {
        Ok(m) => m,
        Err(_) => return (0.0, 0.0),
    };
    let mut best_sq = eval_bgr_masked_sqdiff_normed_at(
        crop,
        cc_match.x,
        cc_match.y,
        &tpl.bgr,
        &tpl.mask,
    )
    .unwrap_or(0.0);
    // For small dialogue ROIs (e.g. 52×42), check the full offset grid for best SQDIFF too
    // in case illumination shifts shift the SQDIFF minimum by 1-2 px relative to NCC peak.
    let max_ox = cw - tw;
    let max_oy = ch - th;
    if (max_ox as usize + 1) * (max_oy as usize + 1) <= 1024 {
        for oy in 0..=max_oy {
            for ox in 0..=max_ox {
                if ox == cc_match.x && oy == cc_match.y {
                    continue;
                }
                if let Ok(sq) =
                    eval_bgr_masked_sqdiff_normed_at(crop, ox, oy, &tpl.bgr, &tpl.mask)
                {
                    if sq > best_sq {
                        best_sq = sq;
                    }
                }
            }
        }
    }
    (best_sq, cc_match.score)
}

fn median_f64(values: &mut [f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(|a, b| a.total_cmp(b));
    let mid = values.len() / 2;
    if values.len() % 2 == 1 {
        values[mid]
    } else {
        0.5 * (values[mid - 1] + values[mid])
    }
}

fn percentile_u8_slice(values: &[u8], pct: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut hist = [0usize; 256];
    for &v in values {
        hist[v as usize] += 1;
    }
    let n = values.len();
    let pos = (pct.clamp(0.0, 100.0) / 100.0) * ((n - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - (lo as f64);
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
    let v0 = nth(lo);
    if lo == hi {
        v0
    } else {
        v0 + (nth(hi) - v0) * frac
    }
}

fn shift_u8_plane(img: &[u8], w: usize, h: usize, dx: i32, dy: i32) -> Vec<u8> {
    if dx == 0 && dy == 0 {
        return img.to_vec();
    }
    let mut out = vec![0u8; w * h];
    let sx0 = (-dx).max(0) as usize;
    let sx1 = ((w as i32) - dx).clamp(0, w as i32) as usize;
    let sy0 = (-dy).max(0) as usize;
    let sy1 = ((h as i32) - dy).clamp(0, h as i32) as usize;
    if sx1 <= sx0 || sy1 <= sy0 {
        return out;
    }
    let dx0 = dx.max(0) as usize;
    let dy0 = dy.max(0) as usize;
    let span = sx1 - sx0;
    for r in 0..(sy1 - sy0) {
        let src_start = (sy0 + r) * w + sx0;
        let dst_start = (dy0 + r) * w + dx0;
        out[dst_start..dst_start + span].copy_from_slice(&img[src_start..src_start + span]);
    }
    out
}

// ===========================================================================
// Fishing Vision Types (Bite, Reticle, Red Line, ReelBackgroundModel, Lock)
// ===========================================================================

/// Detected golden hook bite icon in `1280×720` coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BiteHit {
    pub scale: f64,
    pub cc_score: f64,
    pub sq_score: f64,
    pub rect: RefRect,
}

/// Template-detected cast reticle state (`hit` = solid ring, `miss` = dashed ring).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReticleTemplateKind {
    Hit,
    Miss,
}

/// Detected cast reticle from embedded `cast_bobber_hit.png` / `cast_bobber_miss.png` + ring analysis.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ReticleTemplateHit {
    pub kind: ReticleTemplateKind,
    pub center: RefPoint,
    pub scale: f64,
    pub score: f64,
    pub coverage: f64,
    pub transitions: usize,
    pub inner_bright: usize,
    /// True when adaptive bright-water contrast thresholds (`c_thr < 28.0`) were engaged in
    /// `classify_bobber_ring`. Callers must require 2 consecutive confirmed frames before
    /// releasing a cast when `reticle_cls` does not independently confirm `Solid >= 0.72`.
    #[serde(default)]
    pub relaxed_bright_water: bool,
}

/// Geometric hollow red cast-reticle candidate returned by
/// [`FishingVision::detect_red_cast_reticle_candidates_detailed`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RedReticleCandidate {
    pub center: RefPoint,
    /// True when all 6 interlocked pure-geometry conditions pass (aspect, pixel count, fill
    /// ratio, 36-angle / 4-quadrant ring completeness, hollow middle moat, and isolated center
    /// mark), allowing safe OOD `Red` confirmation when `reticle_cls` collapses to `None`.
    pub strong_geometry: bool,
}

/// Detailed red cast-reticle scan result carrying `searched_full_frame` so callers never
/// execute a redundant second full-frame HSV/top-hat scan after a local hint misses.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RedReticleScan {
    pub candidates: Vec<RedReticleCandidate>,
    pub searched_full_frame: bool,
}

impl ReticleTemplateHit {
    /// Returns `true` when elliptical ring continuity classified the white reticle as a solid
    /// lock (`ReticleTemplateKind::Hit`).
    pub const fn is_solid(self) -> bool {
        matches!(self.kind, ReticleTemplateKind::Hit)
    }
}

/// Raw bobber template match whose elliptical ring continuity did not pass over bright shallow
/// water, exposed so `probe_cast_reticle_with_scale` can invoke the `reticle_cls` fallback
/// (`_refine_white_reticle`, aligned with MaaPetit `coastal_vision.py`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RawBobberPeak {
    pub center: RefPoint,
    pub scale: f64,
    pub score: f64,
}

/// Detailed result of [`FishingVision::detect_cast_reticle_template_detailed`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum ReticleTemplateMatch {
    /// Both bobber template match and elliptical ring continuity succeeded.
    Confirmed(ReticleTemplateHit),
    /// Bobber template matched (`score >= 0.72`) but bright-water ring continuity returned `None`;
    /// `center` already includes the `round(8.0 * scale)` ring-center downward offset.
    BrightWaterPeak(RawBobberPeak),
}

/// Multi-candidate white-bobber template scan result with explicit `searched_full_frame` flag
/// so callers never execute redundant full-frame high-pass scans after a hint miss falls through.
#[derive(Debug, Clone, PartialEq)]
pub struct ReticleTemplateScan {
    pub matches: Vec<ReticleTemplateMatch>,
    pub best_raw: Option<(f64, RefPoint)>,
    pub searched_full_frame: bool,
}

/// Pure-visual non-dialogue HUD occlusion classification (zero OCR, zero blind clicks).
///
/// Used on persistent HUD loss to emit a specific named `SafetyStop` code instead of a generic
/// `hud_occluded`, helping users diagnose whether a phone call, full-screen map, or modal dialog
/// interrupted fishing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HudOcclusionKind {
    /// Incoming in-game call banner (high-contrast pill with green accept + red decline buttons).
    IncomingCall,
    /// Full-screen map overlay (dominant warm parchment/map surface with top-left map header).
    MapOverlay,
    /// Centered modal dialog over a darkened scrim backdrop.
    ModalDialog,
    /// Unclassified non-dialogue HUD occlusion.
    Unknown,
}

impl HudOcclusionKind {
    pub const fn safety_stop_code(self) -> &'static str {
        match self {
            Self::IncomingCall => "incoming_call_occluded",
            Self::MapOverlay => "map_overlay_occluded",
            Self::ModalDialog => "modal_dialog_occluded",
            Self::Unknown => "hud_occluded",
        }
    }
}

/// Detected taut thin red fishing line segment in `1280×720` coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RedLineHit {
    pub x1: i32,
    pub y1: i32,
    pub x2: i32,
    pub y2: i32,
    pub length: f64,
}

/// Zero-OCR left-side catch notification pill visual evidence (`1280×720`):
/// dark translucent bar + left colored fish badge icon + right high-contrast white text density.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CatchToastHit {
    pub rect: RefRect,
    pub dark_ratio: f64,
    pub white_text_ratio: f64,
    pub text_contrast: f64,
    pub icon_chromatic_px: usize,
}

impl RedLineHit {
    pub fn as_tuple(self) -> (i32, i32, i32, i32) {
        (self.x1, self.y1, self.x2, self.y2)
    }
}

fn lines_compatible(
    a: (i32, i32, i32, i32),
    b: (i32, i32, i32, i32),
    max_angle_deg: f64,
    max_perp_px: f64,
) -> bool {
    let avx = (a.2 - a.0) as f64;
    let avy = (a.3 - a.1) as f64;
    let bvx = (b.2 - b.0) as f64;
    let bvy = (b.3 - b.1) as f64;
    let alen = avx.hypot(avy);
    if alen < 1.0 {
        return false;
    }
    let angle_a = avy.atan2(avx);
    let angle_b = bvy.atan2(bvx);
    let diff = ((angle_b - angle_a + PI * 0.5).rem_euclid(PI) - PI * 0.5).abs();
    if diff >= max_angle_deg.to_radians() {
        return false;
    }
    let mx = (b.0 + b.2) as f64 * 0.5 - a.0 as f64;
    let my = (b.1 + b.3) as f64 * 0.5 - a.1 as f64;
    let perp = (avx * my - avy * mx).abs() / alen;
    perp <= max_perp_px
}

fn segments_match_static_bg(seg: (i32, i32, i32, i32), bg_seg: (i32, i32, i32, i32)) -> bool {
    if !lines_compatible(seg, bg_seg, 18.0, 28.0) {
        return false;
    }
    let bvx = (bg_seg.2 - bg_seg.0) as f64;
    let bvy = (bg_seg.3 - bg_seg.1) as f64;
    let blen = bvx.hypot(bvy);
    if blen < 1.0 {
        return false;
    }
    let ux = bvx / blen;
    let uy = bvy / blen;
    let p1 = (seg.0 - bg_seg.0) as f64 * ux + (seg.1 - bg_seg.1) as f64 * uy;
    let p2 = (seg.2 - bg_seg.0) as f64 * ux + (seg.3 - bg_seg.1) as f64 * uy;
    let (lo, hi) = if p1 <= p2 { (p1, p2) } else { (p2, p1) };
    hi >= -36.0 && lo <= blen + 36.0
}

/// Latches a padded search ROI around the active fishing line once two geometrically compatible
/// line observations confirm its location during a reel round.
#[derive(Debug, Clone)]
pub struct RoundLineLock {
    bounds: RefRect,
    region: Option<RefRect>,
    anchor: Option<(i32, i32, i32, i32)>,
    bbox: Option<(i32, i32, i32, i32)>,
    samples: usize,
}

impl Default for RoundLineLock {
    fn default() -> Self {
        Self::new(RED_LINE_ROI)
    }
}

impl RoundLineLock {
    pub fn new(bounds: RefRect) -> Self {
        Self {
            bounds,
            region: None,
            anchor: None,
            bbox: None,
            samples: 0,
        }
    }

    pub fn bounds(&self) -> RefRect {
        self.bounds
    }

    pub fn region(&self) -> Option<RefRect> {
        self.region
    }

    pub fn reset(&mut self) {
        self.region = None;
        self.anchor = None;
        self.bbox = None;
        self.samples = 0;
    }

    pub fn observe(&mut self, line: Option<RedLineHit>) -> Option<RefRect> {
        if self.region.is_some() {
            return self.region;
        }
        let line = line?.as_tuple();
        let seg_box = (
            line.0.min(line.2),
            line.1.min(line.3),
            line.0.max(line.2),
            line.1.max(line.3),
        );
        if let Some(anchor) = self.anchor {
            if lines_compatible(anchor, line, 18.0, 24.0) {
                let prev = self.bbox.unwrap_or(seg_box);
                self.bbox = Some((
                    prev.0.min(seg_box.0),
                    prev.1.min(seg_box.1),
                    prev.2.max(seg_box.2),
                    prev.3.max(seg_box.3),
                ));
                self.samples += 1;
            } else {
                self.anchor = Some(line);
                self.bbox = Some(seg_box);
                self.samples = 1;
            }
        } else {
            self.anchor = Some(line);
            self.bbox = Some(seg_box);
            self.samples = 1;
        }

        if self.samples >= 2 {
            if let Some(b) = self.bbox {
                let bx0 = self.bounds.x as i32;
                let by0 = self.bounds.y as i32;
                let bx1 = (self.bounds.x + self.bounds.w) as i32;
                let by1 = (self.bounds.y + self.bounds.h) as i32;
                let x0 = (b.0 - 110).max(bx0);
                let y0 = (b.1 - 75).max(by0);
                let x1 = (b.2 + 110).min(bx1);
                let y1 = (b.3 + 75).min(by1);
                if x1 - x0 >= 140 && y1 - y0 >= 60 {
                    self.region = Some(RefRect::new(
                        x0 as u32,
                        y0 as u32,
                        (x1 - x0) as u32,
                        (y1 - y0) as u32,
                    ));
                }
            }
        }
        self.region
    }
}

/// Camera-aligned static redness baseline returned by [`ReelBackgroundModel::aligned_bg`].
#[derive(Debug, Clone)]
pub struct AlignedReelBg {
    pub red_pos: Vec<u8>,
    pub rg_pos: Vec<u8>,
    pub bounds: RefRect,
}

struct SafeSnapshot {
    ts: f64,
    small_gray: Vec<f32>,
    red_pos: Vec<u8>,
    rg_pos: Vec<u8>,
}

/// Camera-aligned dual-snapshot static redness baseline for side-view reeling (`280×120` 1/4-res
/// Hann-windowed phase correlation via `vision::ops::phase_correlate_hann`).
///
/// Fails open (`None`) on low phase-correlation confidence or large camera jumps so single-frame
/// red detection always protects against line snaps.
pub struct ReelBackgroundModel {
    bounds: RefRect,
    small_w: u32,
    small_h: u32,
    dilate_kernel: MorphKernel,
    history: VecDeque<SafeSnapshot>,
    locked_bg: Option<(Vec<f32>, Vec<u8>, Vec<u8>)>,
    last_observe_ts: f64,
    pub last_shift: (i32, i32),
    pub last_response: f64,
}

impl Default for ReelBackgroundModel {
    fn default() -> Self {
        Self::new(RED_LINE_ROI)
    }
}

impl ReelBackgroundModel {
    const SUBSAMPLE: u32 = 4;
    const OBSERVE_INTERVAL_S: f64 = 0.16;
    const MIN_SPAN_S: f64 = 0.30;
    const DILATE_KSIZE: u32 = 9;
    const MIN_PHASE_RESPONSE: f64 = 0.15;
    const MAX_SHIFT_X: i32 = 120;
    const MAX_SHIFT_Y: i32 = 90;
    pub const MIN_DELTA_RED: u8 = 28;

    pub fn new(bounds: RefRect) -> Self {
        let small_w = (bounds.w / Self::SUBSAMPLE).max(16);
        let small_h = (bounds.h / Self::SUBSAMPLE).max(16);
        let dilate_kernel =
            morph_ellipse_kernel(Self::DILATE_KSIZE, Self::DILATE_KSIZE).expect("9x9 ellipse");
        Self {
            bounds,
            small_w,
            small_h,
            dilate_kernel,
            history: VecDeque::with_capacity(16),
            locked_bg: None,
            last_observe_ts: -1e9,
            last_shift: (0, 0),
            last_response: 0.0,
        }
    }

    pub fn bounds(&self) -> RefRect {
        self.bounds
    }

    pub fn has_background(&self) -> bool {
        self.locked_bg.is_some()
    }

    pub fn reset(&mut self) {
        self.history.clear();
        self.locked_bg = None;
        self.last_observe_ts = -1e9;
        self.last_shift = (0, 0);
        self.last_response = 0.0;
    }

    fn valid_frame(&self, bgr: &BgrImage) -> bool {
        self.bounds.w >= 32
            && self.bounds.h >= 32
            && self.bounds.x.saturating_add(self.bounds.w) <= bgr.width()
            && self.bounds.y.saturating_add(self.bounds.h) <= bgr.height()
    }

    fn small_gray_f32(&self, bgr: &BgrImage) -> Vec<f32> {
        let step = Self::SUBSAMPLE as usize;
        let rx = self.bounds.x as usize;
        let ry = self.bounds.y as usize;
        let rw = self.bounds.w as usize;
        let rh = self.bounds.h as usize;
        let sw = self.small_w as usize;
        let sh = self.small_h as usize;
        let stride = (bgr.width() as usize) * 3;
        let data = bgr.data();

        let sub_w = rw.div_ceil(step);
        let sub_h = rh.div_ceil(step);
        let mut sub_gray = vec![0u8; sub_w * sub_h];
        for (sy, y) in (ry..ry + rh).step_by(step).enumerate() {
            let row_off = y * stride;
            for (sx, x) in (rx..rx + rw).step_by(step).enumerate() {
                let off = row_off + x * 3;
                sub_gray[sy * sub_w + sx] =
                    bgr_pixel_to_gray(data[off], data[off + 1], data[off + 2]);
            }
        }
        let final_gray = if sub_w == sw && sub_h == sh {
            sub_gray
        } else {
            let g = GrayImage::new(sub_w as u32, sub_h as u32, sub_gray)
                .expect("subsampled gray dimensions valid");
            resize_gray_area(&g, self.small_w, self.small_h)
                .map(GrayImage::into_data)
                .unwrap_or_else(|_| vec![0u8; sw * sh])
        };
        final_gray.into_iter().map(f32::from).collect()
    }

    fn extract_red_maps(&self, bgr: &BgrImage) -> (Vec<u8>, Vec<u8>) {
        let rx = self.bounds.x as usize;
        let ry = self.bounds.y as usize;
        let rw = self.bounds.w as usize;
        let rh = self.bounds.h as usize;
        let stride = (bgr.width() as usize) * 3;
        let data = bgr.data();
        let total = rw * rh;
        let mut red_pos = vec![0u8; total];
        let mut rg_pos = vec![0u8; total];
        for dy in 0..rh {
            let row_off = (ry + dy) * stride + rx * 3;
            let dst_off = dy * rw;
            for dx in 0..rw {
                let off = row_off + dx * 3;
                let b = data[off];
                let g = data[off + 1];
                let r = data[off + 2];
                red_pos[dst_off + dx] = r.saturating_sub(g.max(b));
                rg_pos[dst_off + dx] = r.saturating_sub(g);
            }
        }
        (red_pos, rg_pos)
    }

    fn align_shift(&self, src_small: &[f32], dst_small: &[f32]) -> (i32, i32, f64, bool) {
        let Ok(res) = phase_correlate_hann(src_small, dst_small, self.small_w, self.small_h) else {
            return (0, 0, 0.0, false);
        };
        if !(res.shift_x.is_finite() && res.shift_y.is_finite() && res.response.is_finite()) {
            return (0, 0, 0.0, false);
        }
        let dx = (res.shift_x * Self::SUBSAMPLE as f64).round() as i32;
        let dy = (res.shift_y * Self::SUBSAMPLE as f64).round() as i32;
        let ok = res.response >= Self::MIN_PHASE_RESPONSE
            && dx.abs() <= Self::MAX_SHIFT_X
            && dy.abs() <= Self::MAX_SHIFT_Y;
        (dx, dy, res.response, ok)
    }

    /// Record a non-red safe frame at timestamp `ts_secs` and refresh the dilated dual-snapshot
    /// static redness floor.
    pub fn observe_safe(&mut self, ts_secs: f64, view: &FrameView<'_>) -> bool {
        if (ts_secs - self.last_observe_ts) < Self::OBSERVE_INTERVAL_S {
            return false;
        }
        let bgr = view.frame_720();
        if !self.valid_frame(bgr) {
            return false;
        }
        self.last_observe_ts = ts_secs;
        let small = self.small_gray_f32(bgr);
        let (red_pos, rg_pos) = self.extract_red_maps(bgr);

        if self.history.len() == 16 {
            self.history.pop_front();
        }
        self.history.push_back(SafeSnapshot {
            ts: ts_secs,
            small_gray: small.clone(),
            red_pos: red_pos.clone(),
            rg_pos: rg_pos.clone(),
        });

        let mut old_idx = 0usize;
        for (idx, item) in self.history.iter().enumerate() {
            if (ts_secs - item.ts) >= Self::MIN_SPAN_S {
                old_idx = idx;
            }
        }
        let last_idx = self.history.len() - 1;
        let (min_red, min_rg) = if old_idx == last_idx {
            (red_pos, rg_pos)
        } else {
            let old = &self.history[old_idx];
            let (dx, dy, _, ok) = self.align_shift(&old.small_gray, &small);
            if ok {
                let rw = self.bounds.w as usize;
                let rh = self.bounds.h as usize;
                let s_red = shift_u8_plane(&old.red_pos, rw, rh, dx, dy);
                let s_rg = shift_u8_plane(&old.rg_pos, rw, rh, dx, dy);
                let mr: Vec<u8> = s_red
                    .iter()
                    .zip(red_pos.iter())
                    .map(|(&a, &b)| a.min(b))
                    .collect();
                let mrg: Vec<u8> = s_rg
                    .iter()
                    .zip(rg_pos.iter())
                    .map(|(&a, &b)| a.min(b))
                    .collect();
                (mr, mrg)
            } else {
                (red_pos, rg_pos)
            }
        };

        let dil_red = dilate_u8(&min_red, self.bounds.w, self.bounds.h, &self.dilate_kernel)
            .unwrap_or(min_red);
        let dil_rg = dilate_u8(&min_rg, self.bounds.w, self.bounds.h, &self.dilate_kernel)
            .unwrap_or(min_rg);
        self.locked_bg = Some((small, dil_red, dil_rg));
        true
    }

    /// Align the static redness baseline to `view` via phase correlation, or fail open (`None`).
    pub fn aligned_bg(&mut self, view: &FrameView<'_>) -> Option<AlignedReelBg> {
        let bgr = view.frame_720();
        if !self.valid_frame(bgr) {
            return None;
        }
        let small_cur = self.small_gray_f32(bgr);
        let (dx, dy, resp, ok) = {
            let (ref_small, _, _) = self.locked_bg.as_ref()?;
            self.align_shift(ref_small, &small_cur)
        };
        self.last_shift = (dx, dy);
        self.last_response = resp;
        if !ok {
            return None;
        }
        let (_, dil_red, dil_rg) = self.locked_bg.as_ref()?;
        let rw = self.bounds.w as usize;
        let rh = self.bounds.h as usize;
        Some(AlignedReelBg {
            red_pos: shift_u8_plane(dil_red, rw, rh, dx, dy),
            rg_pos: shift_u8_plane(dil_rg, rw, rh, dx, dy),
            bounds: self.bounds,
        })
    }
}

// ===========================================================================
// `FishingVision` (6 embedded core fishing templates + red line + bobber)
// ===========================================================================

struct ScaledBobberTemplate {
    kind: ReticleTemplateKind,
    scale: f64,
    full: GrayImage,
    half: GrayImage,
}

/// Shared pure-Rust fishing HUD, bite, reticle, red-line, and inland bobber vision detectors.
pub struct FishingVision {
    bite_templates: Vec<(f64, BgrImage)>,
    bite_templates_half: Vec<(f64, BgrImage)>,
    max_bite_dim: u32,
    tool_tab: BgrImage,
    tool_tab_keycap_scales: Vec<BgrImage>,
    rod_action_templates: Vec<GrayImage>,
    wheel_rod_templates: Vec<GrayImage>,
    bobber_templates: Vec<ScaledBobberTemplate>,
}

impl FishingVision {
    /// Decode and pre-scale all 6 embedded fishing templates (`include_bytes!`).
    pub fn new() -> Result<Self, VisionError> {
        let bite_base = load_template_bgr_bytes(TPL_BITE_ICON_PNG)?;
        let bw = bite_base.width();
        let bh = bite_base.height();
        let mut bite_templates = Vec::with_capacity(BITE_SCALES.len());
        let mut bite_templates_half = Vec::with_capacity(BITE_SCALES.len());
        let mut max_bite_dim = 0u32;
        for &scale in &BITE_SCALES {
            let sw = ((bw as f64 * scale).round() as u32).max(8);
            let sh = ((bh as f64 * scale).round() as u32).max(8);
            let scaled = if sw == bw && sh == bh {
                bite_base.clone()
            } else if scale < 1.0 {
                resize_bgr_area(bite_base.data(), bw, bh, sw, sh)?
            } else {
                resize_bgr(bite_base.data(), bw, bh, sw, sh)?
            };
            max_bite_dim = max_bite_dim.max(sw).max(sh);
            let hw = ((sw as f64 * 0.5).round() as u32).max(5);
            let hh = ((sh as f64 * 0.5).round() as u32).max(5);
            let half = resize_bgr_area(scaled.data(), sw, sh, hw, hh)?;
            bite_templates.push((scale, scaled));
            bite_templates_half.push((scale, half));
        }

        let tool_tab = load_template_bgr_bytes(TPL_TOOL_TAB_PNG)?;
        let mut tool_tab_keycap_scales = Vec::new();
        if tool_tab.height() > 12 {
            let keycap = crop_roi(
                &tool_tab,
                RefRect::new(0, 12, tool_tab.width(), tool_tab.height() - 12),
            )?;
            for &s in &[1.0_f64, 0.90, 1.10] {
                let kh = ((keycap.height() as f64 * s).round() as u32).max(1);
                let scaled = if kh == keycap.height() {
                    keycap.clone()
                } else {
                    resize_bgr(keycap.data(), keycap.width(), keycap.height(), keycap.width(), kh)?
                };
                tool_tab_keycap_scales.push(scaled);
            }
        }

        let rod_base = load_template_gray_bytes(TPL_ROD_ACTION_ICON_PNG)?;
        let mut rod_action_templates = Vec::with_capacity(ROD_ACTION_SCALES.len());
        for &s in &ROD_ACTION_SCALES {
            let sw = ((rod_base.width() as f64 * s).round() as u32).max(2);
            let sh = ((rod_base.height() as f64 * s).round() as u32).max(2);
            rod_action_templates.push(resize_gray_area(&rod_base, sw, sh)?);
        }

        let wheel_base = load_template_gray_bytes(TPL_WHEEL_ROD_ICON_PNG)?;
        let mut wheel_rod_templates = Vec::with_capacity(WHEEL_ROD_SCALES.len());
        for &s in &WHEEL_ROD_SCALES {
            let sw = ((wheel_base.width() as f64 * s).round() as u32).max(2);
            let sh = ((wheel_base.height() as f64 * s).round() as u32).max(2);
            let scaled = if s < 1.0 {
                resize_gray_area(&wheel_base, sw, sh)?
            } else {
                resize_gray_bilinear(&wheel_base, sw, sh)?
            };
            wheel_rod_templates.push(scaled);
        }

        let mut bobber_templates = Vec::new();
        for (kind, bytes) in [
            (ReticleTemplateKind::Miss, TPL_CAST_BOBBER_MISS_PNG),
            (ReticleTemplateKind::Hit, TPL_CAST_BOBBER_HIT_PNG),
        ] {
            let base = load_template_gray_bytes(bytes)?;
            let tw = base.width();
            let th = base.height();
            for &scale in &BOBBER_RETICLE_SCALES {
                let sw = ((tw as f64 * scale).round() as u32).max(8);
                let sh = ((th as f64 * scale).round() as u32).max(8);
                let full = if sw == tw && sh == th {
                    base.clone()
                } else if sw <= tw && sh <= th {
                    resize_gray_area(&base, sw, sh)?
                } else {
                    resize_gray_bilinear(&base, sw, sh)?
                };
                let hw = ((sw as f64 * 0.5).round() as u32).max(5);
                let hh = ((sh as f64 * 0.5).round() as u32).max(5);
                let half = resize_gray_area(&full, hw, hh)?;
                bobber_templates.push(ScaledBobberTemplate {
                    kind,
                    scale,
                    full,
                    half,
                });
            }
        }

        Ok(Self {
            bite_templates,
            bite_templates_half,
            max_bite_dim: max_bite_dim.max(32),
            tool_tab,
            tool_tab_keycap_scales,
            rod_action_templates,
            wheel_rod_templates,
            bobber_templates,
        })
    }

    /// Compute `(cc_score, sq_score)` for the idle bottom-right `[Tab]` tool indicator.
    pub fn tool_tab_scores(&self, view: &FrameView<'_>) -> (f64, f64) {
        let f720 = view.frame_720();
        let eval_in = |roi: RefRect, tpl: &BgrImage| -> (f64, f64) {
            let Ok(m) = match_template_ncc(f720, roi, tpl) else {
                return (0.0, 0.0);
            };
            let sq = eval_bgr_sqdiff_similarity_at(f720, m.x, m.y, tpl);
            (m.score, sq)
        };

        let full = eval_in(TOOL_TAB_ROI, &self.tool_tab);
        if full.0 >= TOOL_TAB_CC_THRESHOLD && full.1 >= TOOL_TAB_SQ_THRESHOLD {
            return full;
        }

        let keycap_roi = RefRect::new(
            TOOL_TAB_ROI.x,
            TOOL_TAB_ROI.y,
            TOOL_TAB_ROI.w,
            660u32.saturating_sub(TOOL_TAB_ROI.y),
        );
        for tpl in &self.tool_tab_keycap_scales {
            let (cc, sq) = eval_in(keycap_roi, tpl);
            if cc >= 0.82 && sq >= 0.85 {
                return (cc, sq);
            }
        }
        full
    }

    /// Return `true` when the bottom-right `Tab` tool indicator is visible (idle / not fishing).
    pub fn is_tool_visible(&self, view: &FrameView<'_>) -> bool {
        let (cc, sq) = self.tool_tab_scores(view);
        cc >= TOOL_TAB_CC_THRESHOLD && sq >= TOOL_TAB_SQ_THRESHOLD
    }

    /// Match the skin-independent bottom-right white fishing-rod action silhouette.
    ///
    /// Always applies `mask_uid_in_720_crop` to the working crop before HSV thresholding so live
    /// frames and UID-masked replay recordings produce strictly identical scores.
    pub fn rod_action_score(
        &self,
        view: &FrameView<'_>,
        roi: RefRect,
        min_brightness: u8,
    ) -> f64 {
        let Ok(crop) = crop_uid_masked_720(view, roi) else {
            return 0.0;
        };
        let cw = crop.width();
        let ch = crop.height();
        let total = (cw as usize) * (ch as usize);
        let data = crop.data();

        let mut v_plane = vec![0u8; total];
        let mut s_plane = vec![0u8; total];
        let mut white_mask = vec![0u8; total];
        let mut nz = 0usize;
        for i in 0..total {
            let (_, s, v) = bgr_to_hsv(data[i * 3], data[i * 3 + 1], data[i * 3 + 2]);
            v_plane[i] = v;
            s_plane[i] = s;
            if v >= min_brightness && s <= 60 {
                white_mask[i] = 255;
                nz += 1;
            }
        }

        let match_mask = |mask: Vec<u8>| -> f64 {
            if mask.iter().filter(|&&x| x != 0).count() < 80 {
                return 0.0;
            }
            let Ok(gray) = GrayImage::new(cw, ch, mask) else {
                return 0.0;
            };
            let full_roi = RefRect::new(0, 0, cw, ch);
            let mut best = 0.0_f64;
            for tpl in &self.rod_action_templates {
                if tpl.width() <= cw && tpl.height() <= ch {
                    if let Ok(m) = match_template_gray_ncc(&gray, full_roi, tpl) {
                        if m.score > best {
                            best = m.score;
                        }
                    }
                }
            }
            best
        };

        let mut best = if nz >= 80 {
            match_mask(white_mask)
        } else {
            0.0
        };
        if best >= ROD_ACTION_CC_THRESHOLD {
            return best;
        }

        let fill_ratio = (nz as f64) / (total.max(1) as f64);
        if fill_ratio >= 0.14 {
            let hi_v = min_brightness.saturating_add(30).max(225);
            let hi_mask: Vec<u8> = (0..total)
                .map(|i| if v_plane[i] >= hi_v && s_plane[i] <= 55 { 255 } else { 0 })
                .collect();
            best = best.max(match_mask(hi_mask));
            if best < ROD_ACTION_CC_THRESHOLD {
                if let Ok(k9) = morph_ellipse_kernel(9, 9) {
                    if let Ok(th) = morph_tophat_u8(&v_plane, cw, ch, &k9) {
                        let th_mask: Vec<u8> = (0..total)
                            .map(|i| {
                                if th[i] >= 12 && v_plane[i] >= min_brightness && s_plane[i] <= 65 {
                                    255
                                } else {
                                    0
                                }
                            })
                            .collect();
                        best = best.max(match_mask(th_mask));
                    }
                }
            }
        }
        best
    }

    /// Return `true` when the bottom-right HUD shows the fishing rod as the idle equipped tool.
    pub fn is_fishing_rod_equipped(&self, view: &FrameView<'_>) -> bool {
        if self.rod_action_score(view, ROD_ACTION_ROI, 195) >= ROD_ACTION_CC_THRESHOLD {
            return true;
        }
        self.is_tool_visible(view)
            && self.rod_action_score(view, ROD_ACTION_ROI, DIM_ROD_MIN_BRIGHTNESS)
                >= DIM_ROD_CC_THRESHOLD
    }

    /// Return `true` when the rod icon is in its shifted active slot (aiming or cast in water).
    pub fn is_fishing_rod_active(&self, view: &FrameView<'_>) -> bool {
        if self.is_tool_visible(view) {
            return false;
        }
        if self.rod_action_score(view, ROD_ACTION_ACTIVE_ROI, 195) >= ROD_ACTION_CC_THRESHOLD {
            return true;
        }
        self.rod_action_score(view, ROD_ACTION_ACTIVE_ROI, DIM_ROD_MIN_BRIGHTNESS)
            >= DIM_ROD_CC_THRESHOLD
    }

    /// Detect the golden sprint glow behind the bottom-right sprint icon (UID-masked for consistency).
    pub fn is_sprinting(&self, view: &FrameView<'_>) -> bool {
        let Ok(crop) = crop_uid_masked_720(view, SPRINT_GLOW_ROI) else {
            return false;
        };
        let total = (crop.width() as usize) * (crop.height() as usize);
        if total == 0 {
            return false;
        }
        let mut matched = 0usize;
        for px in crop.data().chunks_exact(3) {
            let (h, s, v) = bgr_to_hsv(px[0], px[1], px[2]);
            if (15..=38).contains(&h) && s >= 60 && v >= 140 {
                matched += 1;
            }
        }
        (matched as f64) / (total as f64) >= 0.08
    }

    /// Locate the fishing rod icon inside an open `Tab` radial tool wheel (`1280×720`).
    pub fn find_wheel_rod_slot(&self, view: &FrameView<'_>) -> Option<RefPoint> {
        let crop = crop_roi(view.frame_720(), WHEEL_SEARCH_ROI).ok()?;
        let cw = crop.width();
        let ch = crop.height();
        let total = (cw as usize) * (ch as usize);
        let data = crop.data();

        let mut v_plane = vec![0u8; total];
        let mut bright_bg = vec![0u8; total];
        for i in 0..total {
            let (_, _, v) = bgr_to_hsv(data[i * 3], data[i * 3 + 1], data[i * 3 + 2]);
            v_plane[i] = v;
            if v >= 170 {
                bright_bg[i] = 255;
            }
        }
        let k15 = morph_ellipse_kernel(15, 15).ok()?;
        let bright_dil = dilate_u8(&bright_bg, cw, ch, &k15).ok()?;
        let mut glyph_mask = vec![0u8; total];
        let mut nz = 0usize;
        for i in 0..total {
            if v_plane[i] < 135 && bright_dil[i] > 0 {
                glyph_mask[i] = 255;
                nz += 1;
            }
        }
        if nz < 120 {
            return None;
        }
        let gray = GrayImage::new(cw, ch, glyph_mask).ok()?;
        let full_roi = RefRect::new(0, 0, cw, ch);

        let mut best_val = -1.0_f64;
        let mut best_center: Option<RefPoint> = None;
        for tpl in &self.wheel_rod_templates {
            if tpl.width() > cw || tpl.height() > ch {
                continue;
            }
            if let Ok(m) = match_template_gray_ncc(&gray, full_roi, tpl) {
                if m.score > best_val {
                    best_val = m.score;
                    best_center = Some(RefPoint::new(
                        WHEEL_SEARCH_ROI.x + m.x + tpl.width() / 2,
                        WHEEL_SEARCH_ROI.y + m.y + tpl.height() / 2,
                    ));
                }
            }
        }
        if best_val >= WHEEL_ROD_CC_THRESHOLD {
            best_center
        } else {
            None
        }
    }

    /// Return `true` when the `Tab` wheel slot at `slot_xy` displays the bright golden selection fill.
    pub fn is_wheel_slot_highlighted(&self, view: &FrameView<'_>, slot_xy: RefPoint) -> bool {
        let f720 = view.frame_720();
        let x0 = slot_xy.x.saturating_sub(48);
        let y0 = slot_xy.y.saturating_sub(48);
        let x1 = slot_xy.x.saturating_add(48).min(REF_WIDTH);
        let y1 = slot_xy.y.saturating_add(48).min(REF_HEIGHT);
        if x1 <= x0 || y1 <= y0 {
            return false;
        }
        let stride = (f720.width() as usize) * 3;
        let data = f720.data();
        let mut gold_cnt = 0usize;
        for y in (y0 as usize)..(y1 as usize) {
            let row = y * stride;
            for x in (x0 as usize)..(x1 as usize) {
                let off = row + x * 3;
                let (h, s, v) = bgr_to_hsv(data[off], data[off + 1], data[off + 2]);
                if (14..=36).contains(&h) && s >= 95 && v >= 185 {
                    gold_cnt += 1;
                }
            }
        }
        gold_cnt >= 900
    }

    fn match_bite_in_crop(
        &self,
        f720: &BgrImage,
        roi: RefRect,
        mut best: Option<BiteHit>,
    ) -> Option<BiteHit> {
        for (scale, tpl) in &self.bite_templates {
            if roi.w < tpl.width() || roi.h < tpl.height() {
                continue;
            }
            let Ok(m) = match_template_ncc(f720, roi, tpl) else {
                continue;
            };
            if m.score < BITE_CC_THRESHOLD {
                continue;
            }
            let sq_score = eval_bgr_sqdiff_similarity_at(f720, m.x, m.y, tpl);
            if sq_score < BITE_SQ_THRESHOLD {
                continue;
            }
            if best.is_none_or(|b| m.score > b.cc_score) {
                best = Some(BiteHit {
                    scale: *scale,
                    cc_score: m.score,
                    sq_score,
                    rect: RefRect::new(m.x, m.y, tpl.width(), tpl.height()),
                });
            }
        }
        best
    }

    /// Multi-scale shape + color match for the golden hook bite icon (`BITE_SEARCH_ROI`).
    pub fn detect_bite(&self, view: &FrameView<'_>) -> Option<BiteHit> {
        self.detect_bite_in_roi(view, BITE_SEARCH_ROI)
    }

    /// Fast local `240×220` bite-icon scan centered slightly above `hint` (e.g. bobber drop point),
    /// clamped inside `BITE_SEARCH_ROI` (aligned with MaaPetit `fast_bite`).
    pub fn detect_bite_with_hint(&self, view: &FrameView<'_>, hint: Option<RefPoint>) -> Option<BiteHit> {
        if let Some(pt) = hint {
            let x0 = pt.x.saturating_sub(120).max(BITE_SEARCH_ROI.x);
            let y0 = pt.y.saturating_sub(160).max(BITE_SEARCH_ROI.y);
            let max_x = BITE_SEARCH_ROI.x + BITE_SEARCH_ROI.w;
            let max_y = BITE_SEARCH_ROI.y + BITE_SEARCH_ROI.h;
            let x1 = pt.x.saturating_add(120).min(max_x);
            let y1 = pt.y.saturating_add(60).min(max_y);
            let w = x1.saturating_sub(x0);
            let h = y1.saturating_sub(y0);
            if w >= 64 && h >= 64 {
                return self.detect_bite_in_roi(view, RefRect::new(x0, y0, w, h));
            }
        }
        self.detect_bite_in_roi(view, BITE_SEARCH_ROI)
    }

    /// Multi-scale shape + color match for the golden hook bite icon inside an arbitrary ROI.
    pub fn detect_bite_in_roi(&self, view: &FrameView<'_>, search_roi: RefRect) -> Option<BiteHit> {
        let f720 = view.frame_720();
        let crop = crop_roi(f720, search_roi).ok()?;
        let cw = crop.width();
        let ch = crop.height();
        if cw < 16 || ch < 16 {
            return None;
        }

        let hw_c = (cw / 2).max(8);
        let hh_c = (ch / 2).max(8);
        let crop_half = resize_bgr_area(crop.data(), cw, ch, hw_c, hh_c).ok()?;
        let sx = (cw as f64) / (hw_c as f64);
        let sy = (ch as f64) / (hh_c as f64);

        let half_len = (hw_c as usize) * (hh_c as usize);
        let mut gold_half = vec![0u8; half_len];
        let mut gold_cnt = 0usize;
        for (idx, px) in crop_half.data().chunks_exact(3).enumerate() {
            let b = i16::from(px[0]);
            let g = i16::from(px[1]);
            let r = i16::from(px[2]);
            if r >= 200 && g >= 150 && (r - b) >= 65 && (g - b) >= 35 {
                gold_half[idx] = 255;
                gold_cnt += 1;
            }
        }
        if gold_cnt < 8 {
            return None;
        }

        let k15 = morph_ellipse_kernel(15, 15).ok()?;
        let gold_dil = dilate_u8(&gold_half, hw_c, hh_c, &k15).ok()?;
        let cc = connected_components_8(&gold_dil, hw_c, hh_c).ok()?;
        let pad = self.max_bite_dim + 12;

        let mut boxes: Vec<(u32, u32, u32, u32)> = Vec::new();
        for st in &cc.stats {
            let mut raw_px = 0usize;
            for y in st.top..(st.top + st.height) {
                let row = (y as usize) * (hw_c as usize);
                for x in st.left..(st.left + st.width) {
                    if gold_half[row + (x as usize)] > 0 {
                        raw_px += 1;
                    }
                }
            }
            if raw_px < 8 {
                continue;
            }
            let x0 = ((st.left as f64 * sx) as u32).saturating_sub(pad);
            let y0 = ((st.top as f64 * sy) as u32).saturating_sub(pad);
            let x1 = (((st.left + st.width) as f64 * sx) as u32 + 1 + pad).min(cw);
            let y1 = (((st.top + st.height) as f64 * sy) as u32 + 1 + pad).min(ch);
            if x1 > x0 && y1 > y0 {
                boxes.push((x0, y0, x1, y1));
            }
        }
        if boxes.is_empty() {
            return None;
        }

        boxes.sort_unstable();
        let mut merged: Vec<[u32; 4]> = Vec::new();
        for (x0, y0, x1, y1) in boxes {
            let mut placed = false;
            for mb in &mut merged {
                if x0 <= mb[2] && x1 >= mb[0] && y0 <= mb[3] && y1 >= mb[1] {
                    mb[0] = mb[0].min(x0);
                    mb[1] = mb[1].min(y0);
                    mb[2] = mb[2].max(x1);
                    mb[3] = mb[3].max(y1);
                    placed = true;
                    break;
                }
            }
            if !placed {
                merged.push([x0, y0, x1, y1]);
            }
        }

        let total_area: u64 = merged
            .iter()
            .map(|b| u64::from(b[2] - b[0]) * u64::from(b[3] - b[1]))
            .sum();
        let mut best: Option<BiteHit> = None;
        if total_area <= (u64::from(cw) * u64::from(ch)) / 5 && merged.len() <= 10 {
            for b in merged {
                let roi = RefRect::new(
                    search_roi.x + b[0],
                    search_roi.y + b[1],
                    b[2] - b[0],
                    b[3] - b[1],
                );
                best = self.match_bite_in_crop(f720, roi, best);
            }
            return best;
        }

        // Coarse-to-fine 0.5x fallback when bright warm sand fills >20% of ROI.
        let coarse_thresh = BITE_CC_THRESHOLD - 0.16;
        let half_roi = RefRect::new(0, 0, hw_c, hh_c);
        let mut peaks: Vec<(f64, u32, u32)> = Vec::new();
        for (_, tpl_h) in &self.bite_templates_half {
            if hw_c < tpl_h.width() || hh_c < tpl_h.height() {
                continue;
            }
            if let Ok(m) = match_template_ncc(&crop_half, half_roi, tpl_h) {
                if m.score >= coarse_thresh {
                    peaks.push((
                        m.score,
                        (m.x as f64 * sx).round() as u32,
                        (m.y as f64 * sy).round() as u32,
                    ));
                }
            }
        }
        peaks.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut chosen: Vec<(u32, u32)> = Vec::new();
        for (_, px, py) in peaks {
            if chosen
                .iter()
                .all(|&(ox, oy)| px.abs_diff(ox) > 24 || py.abs_diff(oy) > 24)
            {
                chosen.push((px, py));
                if chosen.len() >= 4 {
                    break;
                }
            }
        }
        for (px, py) in chosen {
            let x0 = px.saturating_sub(pad);
            let y0 = py.saturating_sub(pad);
            let x1 = (px + self.max_bite_dim + pad).min(cw);
            let y1 = (py + self.max_bite_dim + pad).min(ch);
            if x1 > x0 && y1 > y0 {
                let roi = RefRect::new(
                    search_roi.x + x0,
                    search_roi.y + y0,
                    x1 - x0,
                    y1 - y0,
                );
                best = self.match_bite_in_crop(f720, roi, best);
            }
        }
        best
    }

    /// Pure-visual classifier for persistent non-dialogue HUD occlusion (`IncomingCall`,
    /// `MapOverlay`, `ModalDialog`, or `Unknown`). Strictly zero-OCR and read-only.
    pub fn classify_hud_occlusion(&self, view: &FrameView<'_>) -> HudOcclusionKind {
        let f720 = view.frame_720();
        let data = f720.data();
        let stride = (REF_WIDTH as usize) * 3;

        // 1. Incoming call banner check in upper-right / upper-center band (x: 420..1240, y: 40..220):
        //    look for simultaneous distinct green-accept AND red-decline saturated button clusters.
        let mut green_px = 0usize;
        let mut red_px = 0usize;
        let mut bright_pill_px = 0usize;
        let mut banner_total = 0usize;
        for y in (40..220).step_by(2) {
            let row = y * stride;
            for x in (420..1240).step_by(2) {
                let off = row + x * 3;
                let (b, g, r) = (data[off], data[off + 1], data[off + 2]);
                banner_total += 1;
                if g >= 165 && i16::from(g) - i16::from(r) >= 45 && i16::from(g) - i16::from(b) >= 45
                {
                    green_px += 1;
                } else if r >= 185
                    && i16::from(r) - i16::from(g) >= 55
                    && i16::from(r) - i16::from(b) >= 55
                {
                    red_px += 1;
                } else if r >= 225 && g >= 220 && b >= 205 {
                    bright_pill_px += 1;
                }
            }
        }
        if green_px >= 90 && red_px >= 90 && bright_pill_px >= banner_total / 25 {
            return HudOcclusionKind::IncomingCall;
        }

        // 2. Centered modal dialog over darkened scrim backdrop:
        //    4 outer corners uniformly dimmed (`mean_v < 70`), center card notably brighter (`mean_v > 145`, delta >= 80).
        let region_mean_v = |x0: usize, y0: usize, x1: usize, y1: usize| -> f64 {
            let mut sum = 0u64;
            let mut cnt = 0u64;
            for y in (y0..y1).step_by(4) {
                let row = y * stride;
                for x in (x0..x1).step_by(4) {
                    let off = row + x * 3;
                    let v = data[off].max(data[off + 1]).max(data[off + 2]);
                    sum += u64::from(v);
                    cnt += 1;
                }
            }
            if cnt == 0 {
                0.0
            } else {
                (sum as f64) / (cnt as f64)
            }
        };
        let corner_v = (region_mean_v(20, 20, 180, 140)
            + region_mean_v(1100, 20, 1260, 140)
            + region_mean_v(20, 560, 180, 680)
            + region_mean_v(1100, 560, 1260, 680))
            * 0.25;
        let center_v = region_mean_v(440, 210, 840, 510);
        if corner_v <= 70.0 && center_v >= 145.0 && (center_v - corner_v) >= 80.0 {
            return HudOcclusionKind::ModalDialog;
        }

        // 3. Full-screen map overlay: high fraction (>= 55%) of warm parchment/cream map surface
        //    across the interior (`x: 160..1120, y: 120..620`).
        let mut parchment_px = 0usize;
        let mut map_total = 0usize;
        for y in (120..620).step_by(6) {
            let row = y * stride;
            for x in (160..1120).step_by(6) {
                let off = row + x * 3;
                let (b, g, r) = (data[off], data[off + 1], data[off + 2]);
                map_total += 1;
                if r >= 185
                    && g >= 165
                    && b >= 115
                    && r >= g
                    && g >= b
                    && (i16::from(r) - i16::from(b)) >= 20
                    && (i16::from(r) - i16::from(b)) <= 95
                {
                    parchment_px += 1;
                }
            }
        }
        if map_total > 0 && (parchment_px * 100) / map_total >= 55 {
            return HudOcclusionKind::MapOverlay;
        }

        HudOcclusionKind::Unknown
    }

    fn whiteness_highpass(bgr: &BgrImage) -> Result<GrayImage, VisionError> {
        let w = bgr.width();
        let h = bgr.height();
        let total = (w as usize) * (h as usize);
        let mut wmap = vec![0u8; total];
        // Pure integer exact-equivalent `clamp(V - 0.45 * S, 0, 255)` skipping `f64` Hue math.
        for (dst, px) in wmap.iter_mut().zip(bgr.data().chunks_exact(3)) {
            let b = px[0];
            let g = px[1];
            let r = px[2];
            let v = r.max(g).max(b);
            if v == 0 {
                *dst = 0;
                continue;
            }
            let min_c = r.min(g).min(b);
            let delta = v - min_c;
            if delta == 0 {
                *dst = v;
            } else {
                let s = ((u32::from(delta) * 255 + u32::from(v) / 2) / u32::from(v)).min(255);
                let sub = (s * 45) / 100;
                *dst = v.saturating_sub(sub as u8);
            }
        }
        let wmap_img = GrayImage::new(w, h, wmap)?;
        let sw = (w / 2).max(8);
        let sh = (h / 2).max(8);
        let small = resize_gray_area(&wmap_img, sw, sh)?;
        // 11×11 box blur at 0.5x approximates Gaussian sigma=2.5 (5.0 at full-res).
        let bg_small_data = box_blur_u8(small.data(), sw, sh, 11, 11)?;
        let bg_small = GrayImage::new(sw, sh, bg_small_data)?;
        let bg = resize_gray_bilinear(&bg_small, w, h)?;
        let hp: Vec<u8> = wmap_img
            .data()
            .iter()
            .zip(bg.data().iter())
            .map(|(&a, &b)| a.saturating_sub(b))
            .collect();
        GrayImage::new(w, h, hp)
    }

    fn match_bobber_in_hp_with_fast_scale(
        &self,
        hp: &GrayImage,
        roi: RefRect,
        mut best: Option<(f64, f64, u32, u32, ReticleTemplateKind)>,
        fast_scale: Option<f64>,
        scale_band: Option<(f64, f64)>,
    ) -> Option<(f64, f64, u32, u32, ReticleTemplateKind)> {
        let sat = GrayTemplateSat::new(hp, roi).ok()?;
        let rw = sat.roi_width();
        let rh = sat.roi_height();
        let in_band = |sc: f64| match scale_band {
            Some((center, half)) => (sc - center).abs() <= half,
            None => true,
        };
        if let Some(fs) = fast_scale {
            for tpl in &self.bobber_templates {
                if !in_band(tpl.scale) || (tpl.scale - fs).abs() > 0.14 {
                    continue;
                }
                if rw < tpl.full.width() || rh < tpl.full.height() {
                    continue;
                }
                if let Ok(m) = sat.match_best(&tpl.full, true) {
                    if best.is_none_or(|b| m.score > b.0) {
                        let cx = m.x + tpl.full.width() / 2;
                        let cy = m.y + tpl.full.height() / 2;
                        best = Some((m.score, tpl.scale, cx, cy, tpl.kind));
                    }
                }
            }
            if best.is_some_and(|b| b.0 >= BOBBER_RETICLE_MATCH_THRESHOLD) {
                return best;
            }
        }
        for tpl in &self.bobber_templates {
            if !in_band(tpl.scale) {
                continue;
            }
            if let Some(fs) = fast_scale {
                if (tpl.scale - fs).abs() <= 0.14 {
                    continue;
                }
            }
            if rw < tpl.full.width() || rh < tpl.full.height() {
                continue;
            }
            if let Ok(m) = sat.match_best(&tpl.full, true) {
                if best.is_none_or(|b| m.score > b.0) {
                    let cx = m.x + tpl.full.width() / 2;
                    let cy = m.y + tpl.full.height() / 2;
                    best = Some((m.score, tpl.scale, cx, cy, tpl.kind));
                }
            }
        }
        best
    }

    fn classify_bobber_ring(
        bgr_720: &BgrImage,
        score: f64,
        scale: f64,
        cx: u32,
        cy: u32,
    ) -> Option<ReticleTemplateHit> {
        let rx0 = cx.saturating_sub(105);
        let ry0 = cy.saturating_sub(105);
        let rx1 = cx.saturating_add(105).min(REF_WIDTH);
        let ry1 = cy.saturating_add(105).min(REF_HEIGHT);
        if rx1 <= rx0 || ry1 <= ry0 {
            return None;
        }
        let rw = (rx1 - rx0) as usize;
        let rh = (ry1 - ry0) as usize;
        let lx = (cx - rx0) as f64;
        let ly = (cy - ry0) as f64;
        let y_offset = (8.0 * scale).round() as i32;
        let ry_center_l = ly + f64::from(y_offset);

        let stride = (bgr_720.width() as usize) * 3;
        let data = bgr_720.data();
        let mut ring_map = vec![0.0_f32; rw * rh];
        let mut v_map = vec![0.0_f32; rw * rh];
        let mut s_map = vec![0.0_f32; rw * rh];
        for dy in 0..rh {
            let row_off = ((ry0 as usize) + dy) * stride + (rx0 as usize) * 3;
            let dst = dy * rw;
            for dx in 0..rw {
                let off = row_off + dx * 3;
                let b = data[off];
                let g = data[off + 1];
                let r = data[off + 2];
                // Exact integer V and S (Hue is unused here), ~5x faster than f64 `bgr_to_hsv`.
                let v = b.max(g).max(r);
                let min_c = b.min(g).min(r);
                let s = if v == 0 {
                    0u8
                } else {
                    (((u32::from(v - min_c) * 255) + u32::from(v) / 2) / u32::from(v)) as u8
                };
                let vf = f32::from(v);
                let sf = f32::from(s);
                v_map[dst + dx] = vf;
                s_map[dst + dx] = sf;
                ring_map[dst + dx] = (vf - 0.35 * sf).clamp(0.0, 255.0);
            }
        }

        const ANGLES: usize = 72;
        let mut cos_a = [0.0_f64; ANGLES];
        let mut sin_a = [0.0_f64; ANGLES];
        for i in 0..ANGLES {
            let th = (i as f64) * 2.0 * PI / (ANGLES as f64);
            cos_a[i] = th.cos();
            sin_a[i] = th.sin();
        }

        let rx_lo = ((48.0 * scale).round() as i32).max(36);
        let rx_hi = ((72.0 * scale).round() as i32).min(92);
        // (admitted, dashed_only, mean_c, cov72, tr, p50, c_thr, crest_c)
        let mut best_ring: Option<(bool, bool, f64, f64, usize, f64, f64, [f64; ANGLES])> = None;
        let mut contrasts = [0.0_f64; ANGLES];
        let mut crest_c = [0.0_f64; ANGLES];
        let mut on_flags = [false; ANGLES];
        let mut bg_samples = Vec::with_capacity(ANGLES);

        let mut rx_i = rx_lo;
        while rx_i < rx_hi {
            let rx_f = rx_i as f64;
            for &aspect in &[0.48_f64, 0.56, 0.64, 0.72, 0.80] {
                let ry_f = rx_f * aspect;
                // R2: Estimate local background median from inner (`0.65 R`) and outer (`1.25 R`)
                // reference rings so bright sunset/pink-peach water (`bg_med ~ 200`) adapts its
                // contrast threshold smoothly without lowering dark-water selectivity.
                bg_samples.clear();
                for i in (0..ANGLES).step_by(2) {
                    let ix = (lx + rx_f * 0.65 * cos_a[i])
                        .round()
                        .clamp(0.0, (rw - 1) as f64) as usize;
                    let iy = (ry_center_l + ry_f * 0.65 * sin_a[i])
                        .round()
                        .clamp(0.0, (rh - 1) as f64) as usize;
                    bg_samples.push(f64::from(ring_map[iy * rw + ix]));

                    let ox = (lx + rx_f * 1.25 * cos_a[i])
                        .round()
                        .clamp(0.0, (rw - 1) as f64) as usize;
                    let oy = (ry_center_l + ry_f * 1.25 * sin_a[i])
                        .round()
                        .clamp(0.0, (rh - 1) as f64) as usize;
                    bg_samples.push(f64::from(ring_map[oy * rw + ox]));
                }
                let bg_med = median_f64(&mut bg_samples);
                let c_thr = 32.0_f64.min((0.45 * (255.0 - bg_med)).max(16.0));
                let val_floor = (bg_med + c_thr).max(145.0);
                let mean_c_floor = (0.70 * c_thr).max(13.0).min(22.0);
                let relaxed_bw = c_thr < 28.0;

                let mut sum_c = 0.0_f64;
                let mut on_sum_c = 0.0_f64;
                let mut on_cnt = 0usize;
                let mut quad_on = [0usize; 4];
                for i in 0..ANGLES {
                    let mut best_val = 0.0_f32;
                    for &dr in &[-2.0_f64, -1.0, 0.0, 1.0, 2.0] {
                        let px = (lx + (rx_f + dr) * cos_a[i])
                            .round()
                            .clamp(0.0, (rw - 1) as f64) as usize;
                        let py = (ry_center_l + (ry_f + dr * aspect) * sin_a[i])
                            .round()
                            .clamp(0.0, (rh - 1) as f64) as usize;
                        let val = ring_map[py * rw + px];
                        if val > best_val {
                            best_val = val;
                        }
                    }
                    let ix = (lx + rx_f * 0.72 * cos_a[i])
                        .round()
                        .clamp(0.0, (rw - 1) as f64) as usize;
                    let iy = (ry_center_l + ry_f * 0.72 * sin_a[i])
                        .round()
                        .clamp(0.0, (rh - 1) as f64) as usize;
                    let c = f64::from(best_val - ring_map[iy * rw + ix]);
                    contrasts[i] = c;
                    // Measure ring crest prominence relative to unified `bg_med` (not local
                    // `0.72 R`) so a dark fish shadow inside the ring cannot inflate `p80` and
                    // falsely downgrade a real continuous `Solid` ring to `Miss`.
                    crest_c[i] = (f64::from(best_val) - bg_med).max(0.0);
                    sum_c += c;
                    let on = c >= c_thr && f64::from(best_val) >= val_floor;
                    on_flags[i] = on;
                    if on {
                        on_cnt += 1;
                        on_sum_c += c;
                        quad_on[i / (ANGLES / 4)] += 1;
                    }
                }
                let mean_c = sum_c / (ANGLES as f64);
                let cov72 = (on_cnt as f64) / (ANGLES as f64);
                let on_mean_c = if on_cnt > 0 {
                    on_sum_c / (on_cnt as f64)
                } else {
                    0.0
                };
                let quads_hit = quad_on.iter().filter(|&&q| q >= 3).count();

                // Standard ring admission (solid or high-contrast dashed).
                let standard_ok = cov72 >= 0.30 && mean_c >= mean_c_floor;
                // Bright-water dashed `Miss` admission: on pink-peach sunset water (`bg_med ~ 201`),
                // a real dashed `Miss` ring has ~30-40% white dashes (`c ~ 35-44`) and ~60-70%
                // empty water gaps (`c ~ 0`), pulling 72-angle `mean_c` down to `~11-15 < 16.85`.
                // Admit as strictly `Miss` (never `Solid`) when >= 3/4 quadrants carry bright dashes
                // with `on_mean_c >= 1.12 * c_thr` and `cov72 >= 0.25`.
                let dashed_bw_ok = !standard_ok
                    && relaxed_bw
                    && cov72 >= 0.25
                    && mean_c >= (0.35 * c_thr).max(7.5)
                    && on_mean_c >= c_thr * 1.12
                    && quads_hit >= 3;
                let admitted = standard_ok || dashed_bw_ok;

                let is_better = match best_ring {
                    None => true,
                    Some((prev_adm, _, prev_mean, _, _, _, _, _)) => {
                        (admitted && !prev_adm) || (admitted == prev_adm && mean_c > prev_mean)
                    }
                };
                if is_better {
                    let mut tr = 0usize;
                    for i in 0..ANGLES {
                        if on_flags[i] != on_flags[(i + ANGLES - 1) % ANGLES] {
                            tr += 1;
                        }
                    }
                    let mut c_copy = contrasts;
                    let p50 = median_f64(&mut c_copy);
                    best_ring = Some((
                        admitted,
                        dashed_bw_ok,
                        mean_c,
                        cov72,
                        tr,
                        p50,
                        c_thr,
                        crest_c,
                    ));
                }
            }
            rx_i += 2;
        }

        let (admitted, dashed_only, _mean_c, cov, tr, p50, c_thr, best_crest_c) = best_ring?;
        if !admitted {
            return None;
        }
        let ly_i = ly as usize;
        let lx_i = lx as usize;
        let py0 = ly_i.saturating_sub(12);
        let py1 = (ly_i + 13).min(rh);
        let px0 = lx_i.saturating_sub(12);
        let px1 = (lx_i + 13).min(rw);
        let mut inner_bright = 0usize;
        for y in py0..py1 {
            for x in px0..px1 {
                let idx = y * rw + x;
                if v_map[idx] >= 200.0 && s_map[idx] <= 130.0 {
                    inner_bright += 1;
                }
            }
        }
        let relaxed_bright_water = c_thr < 28.0;
        let mut is_hit = !dashed_only
            && ((cov >= 0.58 && tr <= 10)
                || (cov >= 0.50 && tr <= 6)
                || (tr <= 10 && inner_bright >= 170 && p50 >= 65.0));
        // R2: When adaptive bright-water contrast is engaged (`c_thr < 28.0`), dashed `Miss` rings
        // can bleed a soft bright halo across inter-dash gaps. Reject any tentative `Hit` whose
        // 72-angle ring-crest modulation (`best_val - bg_med`) exceeds 42% of P80.
        if relaxed_bright_water && is_hit {
            let mut c_sorted = best_crest_c;
            c_sorted.sort_by(|a, b| a.total_cmp(b));
            let p25 = c_sorted[ANGLES / 4];
            let p80 = c_sorted[(ANGLES * 4) / 5];
            if p80 > 1e-6 && (p80 - p25) > 0.42 * p80 {
                is_hit = false;
            }
        }
        let out_cy = (cy as i32 + y_offset).clamp(0, (REF_HEIGHT - 1) as i32) as u32;
        Some(ReticleTemplateHit {
            kind: if is_hit {
                ReticleTemplateKind::Hit
            } else {
                ReticleTemplateKind::Miss
            },
            center: RefPoint::new(cx, out_cy),
            scale,
            score,
            coverage: cov,
            transitions: tr,
            inner_bright,
            relaxed_bright_water,
        })
    }

    /// Template-based cast reticle detector (`cast_bobber_hit.png` / `cast_bobber_miss.png`)
    /// with 0.5× coarse-to-fine search and elliptical ring continuity classification.
    pub fn detect_cast_reticle_template(&self, view: &FrameView<'_>) -> Option<ReticleTemplateHit> {
        self.detect_cast_reticle_template_with_hint(view, None)
    }

    /// Variant of [`Self::detect_cast_reticle_template`] with an optional local search `hint`.
    pub fn detect_cast_reticle_template_with_hint(
        &self,
        view: &FrameView<'_>,
        hint: Option<RefPoint>,
    ) -> Option<ReticleTemplateHit> {
        match self.detect_cast_reticle_template_detailed(view, hint, None)? {
            ReticleTemplateMatch::Confirmed(hit) => Some(hit),
            ReticleTemplateMatch::BrightWaterPeak(_) => None,
        }
    }

    fn peak_to_template_match(
        f720: &BgrImage,
        score: f64,
        scale: f64,
        cx: u32,
        cy: u32,
    ) -> Option<ReticleTemplateMatch> {
        if score < BOBBER_RETICLE_MATCH_THRESHOLD {
            return None;
        }
        if let Some(hit) = Self::classify_bobber_ring(f720, score, scale, cx, cy) {
            return Some(ReticleTemplateMatch::Confirmed(hit));
        }
        let y_offset = (8.0 * scale).round() as i32;
        let out_cy = (cy as i32 + y_offset).clamp(0, (REF_HEIGHT - 1) as i32) as u32;
        Some(ReticleTemplateMatch::BrightWaterPeak(RawBobberPeak {
            center: RefPoint::new(cx, out_cy),
            scale,
            score,
        }))
    }

    /// Detailed variant of [`Self::detect_cast_reticle_template_with_hint`] supporting:
    /// - `fast_scale`: prioritizes bobber templates within `|scale - fast_scale| <= 0.14` and
    ///   early-exits once `score >= 0.56` (reducing CPU template latency ~3× during Aim tracking);
    /// - [`ReticleTemplateMatch::BrightWaterPeak`]: returns raw bobber peaks (`score >= 0.56`)
    ///   whose geometric ring continuity did not pass over bright shallow water so callers can
    ///   recover via `reticle_cls` (`_refine_white_reticle`, conf >= 0.85).
    pub fn detect_cast_reticle_template_detailed(
        &self,
        view: &FrameView<'_>,
        hint: Option<RefPoint>,
        fast_scale: Option<f64>,
    ) -> Option<ReticleTemplateMatch> {
        self.detect_cast_reticle_template_candidates(view, hint, fast_scale)
            .matches
            .into_iter()
            .next()
    }

    /// Multi-candidate variant of [`Self::detect_cast_reticle_template_detailed`] returning up to
    /// 4 spatially distinct `ReticleTemplateMatch` candidates (preferring `Confirmed` ring hits
    /// over `BrightWaterPeak`s), the highest raw template `(score, center)` for diagnostics, and
    /// whether a full-frame high-pass scan was executed (preventing redundant second scans).
    ///
    /// Uses a single shared [`GrayTemplateSat`] on `hp_half` with conservative flat-block pruning
    /// (`mean < 1.0` or `std < 1.41`), 4 representative coarse templates, and safe `max_tpl_half + 14`
    /// local refinement crops (~8–15 ms full-frame vs ~220 ms naive scalar scanning).
    pub fn detect_cast_reticle_template_candidates(
        &self,
        view: &FrameView<'_>,
        hint: Option<RefPoint>,
        fast_scale: Option<f64>,
    ) -> ReticleTemplateScan {
        let f720 = view.frame_720();
        let hud = build_cast_hud_mask(REF_WIDTH, REF_HEIGHT);
        let mut best_raw: Option<(f64, RefPoint)> = None;
        let update_raw = |best: &mut Option<(f64, RefPoint)>, score: f64, cx: u32, cy: u32| {
            if score.is_finite() && best.is_none_or(|b| score > b.0) {
                *best = Some((score, RefPoint::new(cx.min(REF_WIDTH - 1), cy.min(REF_HEIGHT - 1))));
            }
        };

        if let Some(hpt) = hint {
            if hpt.x < REF_WIDTH && hpt.y < REF_HEIGHT {
                let x0 = hpt.x.saturating_sub(180);
                let y0 = hpt.y.saturating_sub(140);
                let x1 = hpt.x.saturating_add(180).min(REF_WIDTH);
                let y1 = hpt.y.saturating_add(140).min(REF_HEIGHT);
                let sub_w = x1.saturating_sub(x0);
                let sub_h = y1.saturating_sub(y0);
                if sub_w >= 80 && sub_h >= 80 {
                    let sub_roi = RefRect::new(x0, y0, sub_w, sub_h);
                    if let Ok(sub_bgr) = crop_roi(f720, sub_roi) {
                        if let Ok(mut sub_hp) = Self::whiteness_highpass(&sub_bgr) {
                            let sw = sub_hp.width() as usize;
                            let sh = sub_hp.height() as usize;
                            let data = sub_hp.data_mut();
                            for dy in 0..sh {
                                for dx in 0..sw {
                                    if hud[((y0 as usize) + dy) * (REF_WIDTH as usize) + (x0 as usize) + dx] > 0 {
                                        data[dy * sw + dx] = 0;
                                    }
                                }
                            }
                            if let Some((score, scale, lx, ly, _)) = self
                                .match_bobber_in_hp_with_fast_scale(
                                    &sub_hp,
                                    RefRect::new(0, 0, sub_hp.width(), sub_hp.height()),
                                    None,
                                    fast_scale,
                                    None,
                                )
                            {
                                update_raw(&mut best_raw, score, x0 + lx, y0 + ly);
                                if let Some(matched) =
                                    Self::peak_to_template_match(f720, score, scale, x0 + lx, y0 + ly)
                                {
                                    return ReticleTemplateScan {
                                        matches: vec![matched],
                                        best_raw,
                                        searched_full_frame: false,
                                    };
                                }
                            }
                        }
                    }
                }
            }
        }

        let Ok(mut hp) = Self::whiteness_highpass(f720) else {
            return ReticleTemplateScan {
                matches: Vec::new(),
                best_raw,
                searched_full_frame: true,
            };
        };
        for (dst, &h_px) in hp.data_mut().iter_mut().zip(hud.iter()) {
            if h_px > 0 {
                *dst = 0;
            }
        }

        let hw = REF_WIDTH / 2;
        let hh = REF_HEIGHT / 2;
        let Ok(hp_half) = resize_gray_area(&hp, hw, hh) else {
            return ReticleTemplateScan {
                matches: Vec::new(),
                best_raw,
                searched_full_frame: true,
            };
        };
        let half_roi = RefRect::new(0, 0, hw, hh);
        let Ok(hp_half_sat) = GrayTemplateSat::new(&hp_half, half_roi) else {
            return ReticleTemplateScan {
                matches: Vec::new(),
                best_raw,
                searched_full_frame: true,
            };
        };
        let coarse_floor = BOBBER_RETICLE_MATCH_THRESHOLD - 0.16;

        // Safe refine half-dimensions (`max_tpl_half + 14`) guarantee even the largest 1.16×
        // template (`35×42`) never triggers `TemplateTooLarge` while cutting local scan area ~6×.
        let max_tpl_w = self
            .bobber_templates
            .iter()
            .map(|t| t.full.width())
            .max()
            .unwrap_or(36);
        let max_tpl_h = self
            .bobber_templates
            .iter()
            .map(|t| t.full.height())
            .max()
            .unwrap_or(42);
        let refine_half_w = max_tpl_w / 2 + 14;
        let refine_half_h = max_tpl_h / 2 + 14;

        let scan_coarse_peaks = |filter_fast: Option<bool>| -> Vec<(f64, u32, u32, f64)> {
            let mut peaks: Vec<(f64, u32, u32, f64)> = Vec::new();
            for (idx, tpl) in self.bobber_templates.iter().enumerate() {
                if let (Some(fs), Some(want_fast)) = (fast_scale, filter_fast) {
                    let is_fast = (tpl.scale - fs).abs() <= 0.14;
                    if is_fast != want_fast {
                        continue;
                    }
                    // Within fast/rest coarse passes, skip redundant Hit duplicates except at 1.0×
                    // because Hit and Miss share the identical 30×36 bobber silhouette.
                    if tpl.kind == ReticleTemplateKind::Hit && (tpl.scale - 1.0).abs() > 0.05 {
                        continue;
                    }
                } else if self.bobber_templates.len() >= 12 {
                    // 4 representative coarse templates spanning 0.80..1.16:
                    // Miss @ [0.80 (idx 0), 0.96 (idx 2), 1.16 (idx 5)] + Hit @ 1.00 (idx 9).
                    if !matches!(idx, 0 | 2 | 5 | 9) {
                        continue;
                    }
                }
                if hw < tpl.half.width() || hh < tpl.half.height() {
                    continue;
                }
                if let Ok(top_k) = hp_half_sat.match_top_k(&tpl.half, coarse_floor, 4, 16, true) {
                    for m in top_k {
                        peaks.push((
                            m.score,
                            (m.x + tpl.half.width() / 2) * 2,
                            (m.y + tpl.half.height() / 2) * 2,
                            tpl.scale,
                        ));
                    }
                }
            }
            peaks.sort_by(|a, b| b.0.total_cmp(&a.0));
            let mut chosen: Vec<(f64, u32, u32, f64)> = Vec::new();
            for (sc, px, py, c_scale) in peaks {
                if chosen
                    .iter()
                    .all(|&(_, ox, oy, _)| px.abs_diff(ox) > 28 || py.abs_diff(oy) > 28)
                {
                    chosen.push((sc, px, py, c_scale));
                    if chosen.len() >= 4 {
                        break;
                    }
                }
            }
            chosen
        };

        let refine_peaks = |chosen: &[(f64, u32, u32, f64)],
                            fast_opt: Option<f64>,
                            best_raw: &mut Option<(f64, RefPoint)>|
         -> Vec<ReticleTemplateMatch> {
            let mut results: Vec<ReticleTemplateMatch> = Vec::new();
            for &(_, px, py, coarse_scale) in chosen {
                let x0 = px.saturating_sub(refine_half_w);
                let y0 = py.saturating_sub(refine_half_h);
                let x1 = px.saturating_add(refine_half_w).min(REF_WIDTH);
                let y1 = py.saturating_add(refine_half_h).min(REF_HEIGHT);
                if x1 <= x0 || y1 <= y0 {
                    continue;
                }
                if let Some((score, scale, cx, cy, _)) = self.match_bobber_in_hp_with_fast_scale(
                    &hp,
                    RefRect::new(x0, y0, x1 - x0, y1 - y0),
                    None,
                    fast_opt,
                    Some((coarse_scale, 0.16)),
                ) {
                    update_raw(best_raw, score, cx, cy);
                    if let Some(m) = Self::peak_to_template_match(f720, score, scale, cx, cy) {
                        let m_center = match m {
                            ReticleTemplateMatch::Confirmed(h) => h.center,
                            ReticleTemplateMatch::BrightWaterPeak(p) => p.center,
                        };
                        if results.iter().all(|prev| {
                            let pc = match prev {
                                ReticleTemplateMatch::Confirmed(h) => h.center,
                                ReticleTemplateMatch::BrightWaterPeak(p) => p.center,
                            };
                            pc.x.abs_diff(m_center.x) > 20 || pc.y.abs_diff(m_center.y) > 20
                        }) {
                            results.push(m);
                        }
                    }
                }
            }
            results.sort_by(|a, b| {
                let key = |m: &ReticleTemplateMatch| match m {
                    ReticleTemplateMatch::Confirmed(h) => (0u8, h.score),
                    ReticleTemplateMatch::BrightWaterPeak(p) => (1u8, p.score),
                };
                let ka = key(a);
                let kb = key(b);
                ka.0.cmp(&kb.0).then_with(|| kb.1.total_cmp(&ka.1))
            });
            results.truncate(4);
            results
        };

        let mut matches = if fast_scale.is_some() {
            let fast_chosen = scan_coarse_peaks(Some(true));
            let mut fast_res = refine_peaks(&fast_chosen, fast_scale, &mut best_raw);
            let has_confirmed = fast_res
                .iter()
                .any(|m| matches!(m, ReticleTemplateMatch::Confirmed(_)));
            if !has_confirmed {
                let rest_chosen = scan_coarse_peaks(Some(false));
                let rest_res = refine_peaks(&rest_chosen, None, &mut best_raw);
                for m in rest_res {
                    let mc = match m {
                        ReticleTemplateMatch::Confirmed(h) => h.center,
                        ReticleTemplateMatch::BrightWaterPeak(p) => p.center,
                    };
                    if fast_res.iter().all(|prev| {
                        let pc = match prev {
                            ReticleTemplateMatch::Confirmed(h) => h.center,
                            ReticleTemplateMatch::BrightWaterPeak(p) => p.center,
                        };
                        pc.x.abs_diff(mc.x) > 20 || pc.y.abs_diff(mc.y) > 20
                    }) {
                        fast_res.push(m);
                    }
                }
                fast_res.sort_by(|a, b| {
                    let key = |m: &ReticleTemplateMatch| match m {
                        ReticleTemplateMatch::Confirmed(h) => (0u8, h.score),
                        ReticleTemplateMatch::BrightWaterPeak(p) => (1u8, p.score),
                    };
                    let ka = key(a);
                    let kb = key(b);
                    ka.0.cmp(&kb.0).then_with(|| kb.1.total_cmp(&ka.1))
                });
                fast_res.truncate(4);
            }
            fast_res
        } else {
            let chosen = scan_coarse_peaks(None);
            refine_peaks(&chosen, None, &mut best_raw)
        };

        // Ensure `best_raw` also captures sub-threshold global max for diagnostics when no peak
        // passed `coarse_floor` (reusing already-built `hp_half_sat`).
        if best_raw.is_none() {
            if let Some(tpl) = self.bobber_templates.first() {
                if hw >= tpl.half.width() && hh >= tpl.half.height() {
                    if let Ok(m) = hp_half_sat.match_best(&tpl.half, true) {
                        update_raw(
                            &mut best_raw,
                            m.score,
                            (m.x + tpl.half.width() / 2) * 2,
                            (m.y + tpl.half.height() / 2) * 2,
                        );
                    }
                }
            }
        }
        matches.truncate(4);
        ReticleTemplateScan {
            matches,
            best_raw,
            searched_full_frame: true,
        }
    }

    /// Scan a binary red mask in ROI `(ox, oy, rw, rh)` for hollow elliptical red cast reticle
    /// rings (aligned with MaaPetit `_detect_red_reticle`), returning `(quality_score, RefPoint)`
    /// candidates sorted descending by geometric quality and whether any oversized component was
    /// observed (triggering warm-sand top-hat fallback).
    fn scan_red_reticle_mask(
        red_mask: &[u8],
        rw: u32,
        rh: u32,
        ox: u32,
        oy: u32,
    ) -> (Vec<(f64, RedReticleCandidate)>, bool) {
        const MIN_RED_PX: usize = 90;
        const MAX_RED_PX: usize = 2200;
        const MIN_RED_FILL: f64 = 0.032;
        const MAX_RED_FILL: f64 = 0.34;
        const MIN_W: u32 = 42;
        const MAX_W: u32 = 130;
        const MIN_H: u32 = 32;
        const MAX_H: u32 = 115;
        const MIN_ASPECT: f64 = 0.85;
        const MAX_ASPECT: f64 = 1.68;
        const ANGLES: usize = 36;

        let total_nz = red_mask.iter().filter(|&&v| v > 0).count();
        if total_nz < MIN_RED_PX {
            return (Vec::new(), false);
        }

        let Ok(k9) = morph_ellipse_kernel(9, 9) else {
            return (Vec::new(), false);
        };
        let Ok(dil) = dilate_u8(red_mask, rw, rh, &k9) else {
            return (Vec::new(), false);
        };
        let Ok(cc) = connected_components_8(&dil, rw, rh) else {
            return (Vec::new(), false);
        };

        let mut cos_a = [0.0_f64; ANGLES];
        let mut sin_a = [0.0_f64; ANGLES];
        for i in 0..ANGLES {
            let th = (i as f64) * 2.0 * PI / (ANGLES as f64);
            cos_a[i] = th.cos();
            sin_a[i] = th.sin();
        }

        let rw_u = rw as usize;
        let rh_u = rh as usize;
        let mut had_oversized = false;
        let mut hits: Vec<(f64, RedReticleCandidate)> = Vec::new();

        for st in &cc.stats {
            let bw = st.width;
            let bh = st.height;
            if bw > MAX_W || bh > MAX_H {
                had_oversized = true;
                continue;
            }
            if bw < MIN_W || bh < MIN_H {
                continue;
            }
            let aspect = f64::from(bw) / f64::from(bh.max(1));
            if !(MIN_ASPECT..=MAX_ASPECT).contains(&aspect) {
                continue;
            }

            let mut px = 0usize;
            for y in st.top..(st.top + bh) {
                let row = (y as usize) * rw_u;
                for x in st.left..(st.left + bw) {
                    if red_mask[row + (x as usize)] > 0 {
                        px += 1;
                    }
                }
            }
            if px > MAX_RED_PX {
                had_oversized = true;
                continue;
            }
            let fill_ratio = (px as f64) / (f64::from(bw) * f64::from(bh));
            if px < MIN_RED_PX || !(MIN_RED_FILL..=MAX_RED_FILL).contains(&fill_ratio) {
                continue;
            }

            let rcx = f64::from(st.left) + f64::from(bw) * 0.5;
            let rcy = f64::from(st.top) + f64::from(bh) * 0.5;
            let rx_e = f64::from(bw) * 0.40;
            let ry_e = f64::from(bh) * 0.40;
            let mut ring_hits = 0usize;
            let mut quad_hits = [0usize; 4];
            let mut mid_hits = 0usize;

            for i in 0..ANGLES {
                let px1 = (rcx + rx_e * cos_a[i]).round() as i32;
                let py1 = (rcy + ry_e * sin_a[i]).round() as i32;
                if px1 >= 0 && px1 < rw as i32 && py1 >= 0 && py1 < rh as i32 {
                    let y0 = (py1 - 2).max(0) as usize;
                    let y1 = (py1 + 3).min(rh as i32) as usize;
                    let x0 = (px1 - 2).max(0) as usize;
                    let x1 = (px1 + 3).min(rw as i32) as usize;
                    'outer_box: for yy in y0..y1 {
                        let row = yy * rw_u;
                        for xx in x0..x1 {
                            if red_mask[row + xx] > 0 {
                                ring_hits += 1;
                                quad_hits[i / 9] += 1;
                                break 'outer_box;
                            }
                        }
                    }
                }

                let px2 = (rcx + rx_e * 0.52 * cos_a[i]).round() as i32;
                let py2 = (rcy + ry_e * 0.52 * sin_a[i]).round() as i32;
                if px2 >= 0
                    && px2 < rw as i32
                    && py2 >= 0
                    && py2 < rh as i32
                    && red_mask[(py2 as usize) * rw_u + (px2 as usize)] > 0
                {
                    mid_hits += 1;
                }
            }

            let cx_l = rcx.round() as i32;
            let cy_l = rcy.round() as i32;
            let cy0 = (cy_l - 10).max(0) as usize;
            let cy1 = (cy_l + 11).min(rh_u as i32) as usize;
            let cx0 = (cx_l - 12).max(0) as usize;
            let cx1 = (cx_l + 13).min(rw_u as i32) as usize;
            let mut center_px = 0usize;
            for yy in cy0..cy1 {
                let row = yy * rw_u;
                for xx in cx0..cx1 {
                    if red_mask[row + xx] > 0 {
                        center_px += 1;
                    }
                }
            }

            if ring_hits >= 11 && mid_hits <= 9 && center_px >= 6 {
                // R3: Evaluate 6-condition pure-geometry strength for safe OOD `Red` confirmation.
                // Measure isolated center core (`r_norm <= 0.34`) and clean hollow moat ring
                // (`0.36 <= r_norm <= 0.66`) inside the dilated bbox so real red reticles (e.g.
                // 68x48 -> dilated 76x56 with ~145 px center mark) pass cleanly while solid red
                // buoys, arcs, or banners are strictly rejected.
                let inv_rx = 1.0 / rx_e.max(1.0);
                let inv_ry = 1.0 / ry_e.max(1.0);
                let mut core_px = 0usize;
                let mut moat_red_px = 0usize;
                let mut moat_total_px = 0usize;
                for y in st.top..(st.top + bh) {
                    let ny = (f64::from(y) - rcy) * inv_ry;
                    let ny2 = ny * ny;
                    let row = (y as usize) * rw_u;
                    for x in st.left..(st.left + bw) {
                        let nx = (f64::from(x) - rcx) * inv_rx;
                        let r2 = nx * nx + ny2;
                        if r2 <= 0.34 * 0.34 {
                            if red_mask[row + (x as usize)] > 0 {
                                core_px += 1;
                            }
                        } else if (0.36 * 0.36..=0.66 * 0.66).contains(&r2) {
                            moat_total_px += 1;
                            if red_mask[row + (x as usize)] > 0 {
                                moat_red_px += 1;
                            }
                        }
                    }
                }
                let moat_density = if moat_total_px > 0 {
                    (moat_red_px as f64) / (moat_total_px as f64)
                } else {
                    1.0
                };
                let strong_geometry = (1.05..=1.62).contains(&aspect)
                    && (120..=1400).contains(&px)
                    && (0.045..=0.28).contains(&fill_ratio)
                    && ring_hits >= 18
                    && quad_hits.iter().all(|&q| q >= 3)
                    && mid_hits <= 4
                    && (8..=220).contains(&core_px)
                    && core_px * 2 <= px
                    && moat_density <= 0.04;

                let cx_i = (ox as i32) + cx_l;
                let cy_i = (oy as i32) + cy_l;
                if cx_i >= 0
                    && cx_i < REF_WIDTH as i32
                    && cy_i >= 0
                    && cy_i < REF_HEIGHT as i32
                {
                    let quality = (ring_hits as f64) * 4.0
                        - (mid_hits as f64) * 3.0
                        + (center_px.min(80) as f64) * 0.1
                        - (aspect - 1.25).abs() * 2.0
                        + if strong_geometry { 20.0 } else { 0.0 };
                    hits.push((
                        quality,
                        RedReticleCandidate {
                            center: RefPoint::new(cx_i as u32, cy_i as u32),
                            strong_geometry,
                        },
                    ));
                }
            }
        }

        hits.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| a.1.center.y.cmp(&b.1.center.y))
                .then_with(|| a.1.center.x.cmp(&b.1.center.x))
        });
        (hits, had_oversized)
    }

    fn detect_red_candidates_in_roi(
        f720: &BgrImage,
        hud: &[u8],
        roi: RefRect,
        allow_warm_fallback: bool,
    ) -> Vec<RedReticleCandidate> {
        let rw = roi.w;
        let rh = roi.h;
        if rw < 42 || rh < 32 {
            return Vec::new();
        }
        let rw_u = rw as usize;
        let rh_u = rh as usize;
        let total = rw_u * rh_u;
        let ox = roi.x as usize;
        let oy = roi.y as usize;
        let stride = (f720.width() as usize) * 3;
        let data = f720.data();

        let mut h_buf = vec![0u8; total];
        let mut s_buf = vec![0u8; total];
        let mut v_buf = vec![0u8; total];
        let mut red_mask = vec![0u8; total];
        let mut r_sum = 0u64;
        let mut non_hud_cnt = 0u64;

        for dy in 0..rh_u {
            let fy = oy + dy;
            let f_row = fy * stride;
            let hud_row = fy * (REF_WIDTH as usize);
            let dst_row = dy * rw_u;
            for dx in 0..rw_u {
                let fx = ox + dx;
                if hud[hud_row + fx] != 0 {
                    continue;
                }
                let off = f_row + fx * 3;
                let b = data[off];
                let g = data[off + 1];
                let r = data[off + 2];
                r_sum += u64::from(r);
                non_hud_cnt += 1;
                // Integer pre-filter: red hues (`h <= 10 || h >= 170`) with `s >= 100 && v >= 130`
                // strictly imply `r >= 130 && r > g && r > b`, skipping ~85% of f64 HSV calls.
                if r < 130 || r <= g || r <= b {
                    continue;
                }
                let (h, s, v) = bgr_to_hsv(b, g, r);
                let idx = dst_row + dx;
                h_buf[idx] = h;
                s_buf[idx] = s;
                v_buf[idx] = v;
                // R3: Capture salmon-orange sunset red reticles (`H=5..9, S=125..155, V=221..232`)
                // while rejecting pink-peach pond water (`H=11, S=74..105`).
                if (h <= 10 || h >= 170) && s >= 115 && v >= 150 {
                    red_mask[idx] = 255;
                }
            }
        }

        let (mut primary_hits, had_oversized) =
            Self::scan_red_reticle_mask(&red_mask, rw, rh, roi.x, roi.y);
        let has_strong_primary = primary_hits.iter().any(|(_, c)| c.strong_geometry);
        let roi_mean_r = if non_hud_cnt > 0 {
            (r_sum as f64) / (non_hud_cnt as f64)
        } else {
            0.0
        };

        // Run the 15×15 warm-sand top-hat fallback if:
        // 1) primary scan found nothing and `had_oversized || roi_mean_r >= 185.0`, OR
        // 2) `had_oversized` occurred (real red ring merged into warm sand) and primary hits only
        //    contained weak non-`strong_geometry` shore noise (merging recovered candidates).
        let should_run_tophat = allow_warm_fallback
            && ((primary_hits.is_empty() && (had_oversized || roi_mean_r >= 185.0))
                || (had_oversized && !has_strong_primary));
        if should_run_tophat {
            let mut red_prom = vec![0u8; total];
            for dy in 0..rh_u {
                let fy = oy + dy;
                let f_row = fy * stride;
                let dst_row = dy * rw_u;
                for dx in 0..rw_u {
                    let off = f_row + (ox + dx) * 3;
                    let b = data[off];
                    let g = data[off + 1];
                    let r = data[off + 2];
                    red_prom[dst_row + dx] = r.saturating_sub(g.max(b));
                }
            }
            if let Ok(red_th) = morph_tophat_rect_u8(&red_prom, rw, rh, 15, 15) {
                let mut red_local = vec![0u8; total];
                for dy in 0..rh_u {
                    let hud_row = (oy + dy) * (REF_WIDTH as usize);
                    let dst_row = dy * rw_u;
                    for dx in 0..rw_u {
                        let idx = dst_row + dx;
                        let h = h_buf[idx];
                        if hud[hud_row + ox + dx] == 0
                            && red_th[idx] >= 22
                            && (h <= 10 || h >= 170)
                            && s_buf[idx] >= 100
                            && v_buf[idx] >= 130
                        {
                            red_local[idx] = 255;
                        }
                    }
                }
                let (fallback_hits, _) =
                    Self::scan_red_reticle_mask(&red_local, rw, rh, roi.x, roi.y);
                for (q, cand) in fallback_hits {
                    if let Some(existing) = primary_hits.iter_mut().find(|(_, p)| {
                        p.center.x.abs_diff(cand.center.x) <= 10
                            && p.center.y.abs_diff(cand.center.y) <= 10
                    }) {
                        if q > existing.0 || (cand.strong_geometry && !existing.1.strong_geometry) {
                            *existing = (q, cand);
                        }
                    } else {
                        primary_hits.push((q, cand));
                    }
                }
                primary_hits.sort_by(|a, b| {
                    b.0.total_cmp(&a.0)
                        .then_with(|| a.1.center.y.cmp(&b.1.center.y))
                        .then_with(|| a.1.center.x.cmp(&b.1.center.x))
                });
            }
        }

        primary_hits.into_iter().map(|(_, cand)| cand).collect()
    }

    /// Scan only the local `360×280` hint ROI for hollow red reticle candidates (without falling
    /// back to a full-frame scan). Used when a bright-water confirmed white bobber was already
    /// matched inside `hint` to avoid an unnecessary 1280×720 red top-hat cascade (~80 ms).
    pub fn detect_red_cast_reticle_local_hint(
        &self,
        view: &FrameView<'_>,
        hint: RefPoint,
    ) -> Vec<RedReticleCandidate> {
        if hint.x >= REF_WIDTH || hint.y >= REF_HEIGHT {
            return Vec::new();
        }
        let x0 = hint.x.saturating_sub(180);
        let y0 = hint.y.saturating_sub(140);
        let x1 = hint.x.saturating_add(180).min(REF_WIDTH);
        let y1 = hint.y.saturating_add(140).min(REF_HEIGHT);
        let sub_w = x1.saturating_sub(x0);
        let sub_h = y1.saturating_sub(y0);
        if sub_w < 80 || sub_h < 80 {
            return Vec::new();
        }
        let hud = build_cast_hud_mask(REF_WIDTH, REF_HEIGHT);
        Self::detect_red_candidates_in_roi(
            view.frame_720(),
            &hud,
            RefRect::new(x0, y0, sub_w, sub_h),
            true,
        )
    }

    /// Pure-Rust hollow red cast-reticle scan returning both candidates and whether a full-frame
    /// scan was already executed (preventing redundant second full-frame HSV/top-hat scans).
    pub fn detect_red_cast_reticle_scan(
        &self,
        view: &FrameView<'_>,
        hint: Option<RefPoint>,
    ) -> RedReticleScan {
        let f720 = view.frame_720();
        let hud = build_cast_hud_mask(REF_WIDTH, REF_HEIGHT);

        if let Some(hpt) = hint {
            if hpt.x < REF_WIDTH && hpt.y < REF_HEIGHT {
                let x0 = hpt.x.saturating_sub(180);
                let y0 = hpt.y.saturating_sub(140);
                let x1 = hpt.x.saturating_add(180).min(REF_WIDTH);
                let y1 = hpt.y.saturating_add(140).min(REF_HEIGHT);
                let sub_w = x1.saturating_sub(x0);
                let sub_h = y1.saturating_sub(y0);
                if sub_w >= 80 && sub_h >= 80 {
                    let local = Self::detect_red_candidates_in_roi(
                        f720,
                        &hud,
                        RefRect::new(x0, y0, sub_w, sub_h),
                        true,
                    );
                    if !local.is_empty() {
                        return RedReticleScan {
                            candidates: local,
                            searched_full_frame: false,
                        };
                    }
                }
            }
        }

        let candidates = Self::detect_red_candidates_in_roi(
            f720,
            &hud,
            RefRect::new(0, 0, REF_WIDTH, REF_HEIGHT),
            true,
        );
        RedReticleScan {
            candidates,
            searched_full_frame: true,
        }
    }

    /// Pure-Rust hollow red cast-reticle candidate detector (zero OpenCV), returning detailed
    /// [`RedReticleCandidate`] entries sorted descending by geometric quality.
    pub fn detect_red_cast_reticle_candidates_detailed(
        &self,
        view: &FrameView<'_>,
        hint: Option<RefPoint>,
    ) -> Vec<RedReticleCandidate> {
        self.detect_red_cast_reticle_scan(view, hint).candidates
    }

    /// Pure-Rust hollow red cast-reticle candidate detector (zero OpenCV), returning candidate
    /// centers in `1280×720` coordinates sorted descending by geometric quality.
    pub fn detect_red_cast_reticle_candidates(
        &self,
        view: &FrameView<'_>,
        hint: Option<RefPoint>,
    ) -> Vec<RefPoint> {
        self.detect_red_cast_reticle_candidates_detailed(view, hint)
            .into_iter()
            .map(|c| c.center)
            .collect()
    }

    /// Detect the taut thin red fishing line (anti-snap signal) using 6 HSV red ranges,
    /// optional camera-aligned `ReelBackgroundModel` subtraction, 11×11 ellipse redness Top-Hat,
    /// 3×3 dilation, deterministic Hough line segment detection, and two-sided ridge verification.
    pub fn detect_red_line(
        &self,
        view: &FrameView<'_>,
        bg_model: Option<&mut ReelBackgroundModel>,
        line_lock: Option<&mut RoundLineLock>,
    ) -> Option<RedLineHit> {
        let region = line_lock
            .as_deref()
            .map(|lock| lock.region().unwrap_or_else(|| lock.bounds()))
            .unwrap_or(RED_LINE_ROI);
        let hit = self.detect_red_line_in_region(view, region, &[], bg_model);
        if let Some(lock) = line_lock {
            lock.observe(hit);
        }
        hit
    }

    /// Region- and static-segment-configurable entry point for [`Self::detect_red_line`].
    pub fn detect_red_line_in_region(
        &self,
        view: &FrameView<'_>,
        region: RefRect,
        ignore_segments: &[(i32, i32, i32, i32)],
        bg_model: Option<&mut ReelBackgroundModel>,
    ) -> Option<RedLineHit> {
        let f720 = view.frame_720();
        let rx = region.x.min(REF_WIDTH - 1);
        let ry = region.y.min(REF_HEIGHT - 1);
        let rw = region.w.min(REF_WIDTH - rx).max(1);
        let rh = region.h.min(REF_HEIGHT - ry).max(1);
        let clamped_region = RefRect::new(rx, ry, rw, rh);
        let roi = crop_roi(f720, clamped_region).ok()?;
        let rw_u = rw as usize;
        let rh_u = rh as usize;
        let total = rw_u * rh_u;
        let data = roi.data();

        // 6 exact MaaPetit HSV red ranges.
        const HIGH_VIVID: HsvRange = HsvRange::new(166, 179, 110, 255, 140, 255);
        const PURE_VIVID: HsvRange = HsvRange::new(0, 2, 130, 255, 150, 255);
        const WARM_VIVID: HsvRange = HsvRange::new(3, 8, 185, 255, 180, 255);
        const HIGH_AA: HsvRange = HsvRange::new(170, 179, 75, 255, 165, 255);
        const PURE_AA: HsvRange = HsvRange::new(0, 2, 95, 255, 180, 255);
        const COOL_HSV: HsvRange = HsvRange::new(146, 165, 85, 255, 165, 255);

        let mut raw_red_mask = vec![0u8; total];
        let mut mask_cool_crimson = vec![0u8; total];
        let mut redness = vec![0i16; total];
        let mut redness_u8 = vec![0u8; total];
        let mut raw_cnt = 0usize;
        let mut cool_cnt = 0usize;

        for i in 0..total {
            let b = data[i * 3];
            let g = data[i * 3 + 1];
            let r = data[i * 3 + 2];
            let red_val = i16::from(r) - i16::from(g.max(b));
            redness[i] = red_val;
            redness_u8[i] = (red_val + 128).clamp(0, 255) as u8;

            let (h, s, v) = bgr_to_hsv(b, g, r);
            let is_core = HIGH_VIVID.contains(h, s, v)
                || PURE_VIVID.contains(h, s, v)
                || WARM_VIVID.contains(h, s, v)
                || HIGH_AA.contains(h, s, v)
                || PURE_AA.contains(h, s, v);
            let is_cool = COOL_HSV.contains(h, s, v) && (i16::from(r) - i16::from(g)) >= 50;
            if is_cool {
                mask_cool_crimson[i] = 255;
                cool_cnt += 1;
            }
            if is_core || is_cool {
                raw_red_mask[i] = 255;
                raw_cnt += 1;
            }
        }
        if raw_cnt < 60 {
            return None;
        }

        if let Some(bg) = bg_model {
            if let Some(aligned) = bg.aligned_bg(view) {
                let br = aligned.bounds;
                if rx >= br.x
                    && ry >= br.y
                    && rx + rw <= br.x + br.w
                    && ry + rh <= br.y + br.h
                {
                    let ox = (rx - br.x) as usize;
                    let oy = (ry - br.y) as usize;
                    let brw = br.w as usize;
                    let mut remaining = 0usize;
                    for dy in 0..rh_u {
                        let bg_row = (oy + dy) * brw + ox;
                        let roi_row = dy * rw_u;
                        for dx in 0..rw_u {
                            let idx = roi_row + dx;
                            if raw_red_mask[idx] == 0 {
                                continue;
                            }
                            let b = data[idx * 3];
                            let g = data[idx * 3 + 1];
                            let r = data[idx * 3 + 2];
                            let red_pos = r.saturating_sub(g.max(b));
                            let delta_red = red_pos.saturating_sub(aligned.red_pos[bg_row + dx]);
                            let mut ok = delta_red >= ReelBackgroundModel::MIN_DELTA_RED;
                            if !ok && cool_cnt > 0 && mask_cool_crimson[idx] > 0 {
                                let rg_pos = r.saturating_sub(g);
                                let delta_rg = rg_pos.saturating_sub(aligned.rg_pos[bg_row + dx]);
                                ok = delta_rg >= ReelBackgroundModel::MIN_DELTA_RED;
                            }
                            if ok {
                                remaining += 1;
                            } else {
                                raw_red_mask[idx] = 0;
                            }
                        }
                    }
                    if remaining < 60 {
                        return None;
                    }
                }
            }
        }

        let k11 = morph_ellipse_kernel(11, 11).ok()?;
        let red_tophat = morph_tophat_u8(&redness_u8, rw, rh, &k11).ok()?;
        let mut red_mask = vec![0u8; total];
        let mut red_cnt = 0usize;
        for i in 0..total {
            if raw_red_mask[i] > 0 && red_tophat[i] >= 28 {
                red_mask[i] = 255;
                red_cnt += 1;
            }
        }
        if red_cnt < 60 {
            return None;
        }

        let k3_rect = MorphKernel::rect(3, 3).ok()?;
        let dilated = dilate_u8(&red_mask, rw, rh, &k3_rect).ok()?;
        let segments = detect_line_segments(
            &dilated,
            rw,
            rh,
            LineDetectConfig {
                rho_step: 1.0,
                theta_steps: 180,
                vote_threshold: 22,
                min_line_length: 55.0,
                max_line_gap: 16.0,
            },
        )
        .ok()?;
        if segments.is_empty() {
            return None;
        }

        let mut nz_pts: Option<Vec<(f32, f32)>> = None;
        let mut checked = 0usize;

        for seg in segments {
            if seg.length < 75.0 || checked >= 12 {
                break;
            }
            let global_seg = (
                rx as i32 + seg.x1,
                ry as i32 + seg.y1,
                rx as i32 + seg.x2,
                ry as i32 + seg.y2,
            );
            if ignore_segments
                .iter()
                .any(|&bg| segments_match_static_bg(global_seg, bg))
            {
                continue;
            }
            checked += 1;

            let best_len = seg.length;
            let ux = (seg.x2 - seg.x1) as f64 / best_len;
            let uy = (seg.y2 - seg.y1) as f64 / best_len;
            let nx = -uy;
            let ny = ux;

            const SAMPLE_COUNT: usize = 40;
            let mut thicknesses: Vec<f64> = Vec::with_capacity(SAMPLE_COUNT);
            let mut ridges: Vec<f64> = Vec::with_capacity(SAMPLE_COUNT);
            let mut hit_samples = 0usize;
            let mut flank_red_hits = 0usize;

            for i in 0..SAMPLE_COUNT {
                let t = (i as f64 + 0.5) / (SAMPLE_COUNT as f64);
                let cx = seg.x1 as f64 + (seg.x2 - seg.x1) as f64 * t;
                let cy = seg.y1 as f64 + (seg.y2 - seg.y1) as f64 * t;
                let center_x = cx.round() as i32;
                let center_y = cy.round() as i32;
                if center_x < 0 || center_x >= rw as i32 || center_y < 0 || center_y >= rh as i32 {
                    continue;
                }
                let mut found_center = false;
                let mut center_red = -999i16;
                let mut peak_d = 0i32;
                for d in [0, -1, 1, -2, 2] {
                    let px = (cx + nx * d as f64).round() as i32;
                    let py = (cy + ny * d as f64).round() as i32;
                    if px >= 0 && px < rw as i32 && py >= 0 && py < rh as i32 {
                        let idx = (py as usize) * rw_u + (px as usize);
                        let rv = redness[idx];
                        if rv > center_red {
                            center_red = rv;
                            peak_d = d;
                        }
                        if red_mask[idx] > 0 {
                            found_center = true;
                        }
                    }
                }
                if !found_center {
                    continue;
                }
                hit_samples += 1;
                let pcx = cx + nx * peak_d as f64;
                let pcy = cy + ny * peak_d as f64;
                let mut width = 1usize;
                for dir in [1.0_f64, -1.0] {
                    for step in 1..11 {
                        let px = (pcx + nx * dir * step as f64).round() as i32;
                        let py = (pcy + ny * dir * step as f64).round() as i32;
                        if px >= 0
                            && px < rw as i32
                            && py >= 0
                            && py < rh as i32
                            && red_mask[(py as usize) * rw_u + (px as usize)] > 0
                        {
                            width += 1;
                        } else {
                            break;
                        }
                    }
                }
                thicknesses.push(width as f64);

                let mut pos_flank = Vec::with_capacity(3);
                let mut neg_flank = Vec::with_capacity(3);
                for d in [7.0_f64, 9.0, 12.0] {
                    let px_p = (pcx + nx * d).round() as i32;
                    let py_p = (pcy + ny * d).round() as i32;
                    if px_p >= 0 && px_p < rw as i32 && py_p >= 0 && py_p < rh as i32 {
                        let idx = (py_p as usize) * rw_u + (px_p as usize);
                        if red_mask[idx] > 0 {
                            flank_red_hits += 1;
                        }
                        pos_flank.push(f64::from(redness[idx]));
                    }
                    let px_n = (pcx - nx * d).round() as i32;
                    let py_n = (pcy - ny * d).round() as i32;
                    if px_n >= 0 && px_n < rw as i32 && py_n >= 0 && py_n < rh as i32 {
                        let idx = (py_n as usize) * rw_u + (px_n as usize);
                        if red_mask[idx] > 0 {
                            flank_red_hits += 1;
                        }
                        neg_flank.push(f64::from(redness[idx]));
                    }
                }
                if !pos_flank.is_empty() && !neg_flank.is_empty() {
                    let r_pos = f64::from(center_red) - median_f64(&mut pos_flank);
                    let r_neg = f64::from(center_red) - median_f64(&mut neg_flank);
                    ridges.push(r_pos.min(r_neg));
                }
            }

            if hit_samples < 26 || thicknesses.is_empty() || ridges.is_empty() {
                continue;
            }
            if median_f64(&mut thicknesses) > 6.5 {
                continue;
            }
            if (flank_red_hits as f64) / ((hit_samples * 6).max(1) as f64) > 0.18 {
                continue;
            }
            if median_f64(&mut ridges) < 45.0 {
                continue;
            }

            let pts = nz_pts.get_or_insert_with(|| {
                let mut v = Vec::with_capacity(red_cnt);
                for y in 0..rh_u {
                    let row = y * rw_u;
                    for x in 0..rw_u {
                        if red_mask[row + x] > 0 {
                            v.push((x as f32, y as f32));
                        }
                    }
                }
                v
            });
            if pts.is_empty() {
                return None;
            }

            const BINS: usize = 9;
            let mut bin_counts = [0usize; BINS];
            let mut near_total = 0usize;
            for &(px, py) in pts.iter() {
                let dx = f64::from(px) - seg.x1 as f64;
                let dy = f64::from(py) - seg.y1 as f64;
                let proj = dx * ux + dy * uy;
                let perp = (dx * nx + dy * ny).abs();
                if perp <= 6.0 && proj >= 0.0 && proj <= best_len {
                    near_total += 1;
                    let b_idx = ((proj / best_len * (BINS as f64)) as isize)
                        .clamp(0, (BINS - 1) as isize) as usize;
                    bin_counts[b_idx] += 1;
                }
            }
            if near_total < 25 {
                continue;
            }
            let min_bin_px = if best_len < 130.0 { 4 } else { 5 };
            let min_active_bins = if best_len < 130.0 { 6 } else { 4 };
            let active_bins = bin_counts.iter().filter(|&&c| c >= min_bin_px).count();
            if active_bins < min_active_bins {
                continue;
            }

            return Some(RedLineHit {
                x1: global_seg.0,
                y1: global_seg.1,
                x2: global_seg.2,
                y2: global_seg.3,
                length: best_len,
            });
        }
        None
    }

    /// Locate the floating red-and-white fishing bobber inside `water_mask` (`1280×720`).
    pub fn detect_inland_bobber(
        &self,
        view: &FrameView<'_>,
        water_mask: &[u8],
    ) -> Option<RefPoint> {
        let w = REF_WIDTH as usize;
        let h = REF_HEIGHT as usize;
        if water_mask.len() != w * h {
            return None;
        }
        let f720 = view.frame_720();
        let mut wm_roi = water_mask.to_vec();

        // Clip outer margins and bottom-right food/tool HUD slots.
        for y in 0..110 {
            wm_roi[y * w..(y + 1) * w].fill(0);
        }
        for y in 635..h {
            wm_roi[y * w..(y + 1) * w].fill(0);
        }
        for y in 110..635 {
            let row = &mut wm_roi[y * w..(y + 1) * w];
            row[..160].fill(0);
            row[1160..w].fill(0);
        }
        for y in 525..h {
            wm_roi[y * w + 1005..y * w + w].fill(0);
        }

        // Exclude character sprite + 78 px circle around player tile center.
        let mut player_excl = build_player_sprite_mask(REF_WIDTH, REF_HEIGHT);
        let pcx = PLAYER_TILE_CENTER_XY.0 as i32;
        let pcy = PLAYER_TILE_CENTER_XY.1 as i32;
        let r2 = 78 * 78;
        for y in (pcy - 78).max(0)..=(pcy + 78).min(h as i32 - 1) {
            let dy = y - pcy;
            for x in (pcx - 78).max(0)..=(pcx + 78).min(w as i32 - 1) {
                let dx = x - pcx;
                if dx * dx + dy * dy <= r2 {
                    player_excl[(y as usize) * w + (x as usize)] = 255;
                }
            }
        }
        let mut water_cnt = 0usize;
        for i in 0..wm_roi.len() {
            if player_excl[i] > 0 {
                wm_roi[i] = 0;
            } else if wm_roi[i] > 0 {
                water_cnt += 1;
            }
        }
        if water_cnt < 1500 {
            return None;
        }

        let k29 = morph_ellipse_kernel(29, 29).ok()?;
        let mut wm_dil = dilate_u8(&wm_roi, REF_WIDTH, REF_HEIGHT, &k29).ok()?;
        for i in 0..wm_dil.len() {
            if player_excl[i] > 0 {
                wm_dil[i] = 0;
            }
        }

        let data = f720.data();
        let mut red = vec![0u8; w * h];
        for i in 0..(w * h) {
            if wm_dil[i] == 0 {
                continue;
            }
            let (hv, sv, vv) = bgr_to_hsv(data[i * 3], data[i * 3 + 1], data[i * 3 + 2]);
            if (hv <= 15 || hv >= 166) && sv >= 75 && vv >= 85 {
                red[i] = 255;
            }
        }
        let k5 = morph_ellipse_kernel(5, 5).ok()?;
        let red_closed = morph_close_u8(&red, REF_WIDTH, REF_HEIGHT, &k5).ok()?;
        let cc = connected_components_8(&red_closed, REF_WIDTH, REF_HEIGHT).ok()?;

        let rect_water_mean = |x0: usize, x1: usize, y0: usize, y1: usize| -> f64 {
            if x1 <= x0 || y1 <= y0 {
                return 0.0;
            }
            let mut cnt = 0usize;
            for y in y0..y1 {
                let row = &wm_roi[y * w..(y + 1) * w];
                for &v in &row[x0..x1] {
                    if v > 0 {
                        cnt += 1;
                    }
                }
            }
            (cnt as f64) / (((x1 - x0) * (y1 - y0)) as f64)
        };

        let mut best_xy: Option<RefPoint> = None;
        let mut best_score = 0.0_f64;

        for st in &cc.stats {
            if !(35..=380).contains(&st.area)
                || !(6..=30).contains(&st.width)
                || !(6..=30).contains(&st.height)
            {
                continue;
            }
            let aspect = (st.width.max(st.height) as f64) / (st.width.min(st.height).max(1) as f64);
            if aspect > 2.2 {
                continue;
            }
            let ix = st.cx.round() as usize;
            let iy = st.cy.round() as usize;
            let x0 = ix.saturating_sub(56);
            let x1 = (ix + 57).min(w);
            let y0 = iy.saturating_sub(56);
            let y1 = (iy + 57).min(h);
            let water_ring = rect_water_mean(x0, x1, y0, y1);
            if water_ring < 0.52 {
                continue;
            }

            let sides = [
                (ix.saturating_sub(56), ix.saturating_sub(14), iy.saturating_sub(18), (iy + 19).min(h)),
                ((ix + 14).min(w), (ix + 56).min(w), iy.saturating_sub(18), (iy + 19).min(h)),
                (ix.saturating_sub(18), (ix + 19).min(w), iy.saturating_sub(56), iy.saturating_sub(14)),
                (ix.saturating_sub(18), (ix + 19).min(w), (iy + 14).min(h), (iy + 56).min(h)),
            ];
            let sides_in_water = sides
                .iter()
                .filter(|&&(sx0, sx1, sy0, sy1)| rect_water_mean(sx0, sx1, sy0, sy1) >= 0.22)
                .count();
            if sides_in_water < 4 {
                continue;
            }

            let lx0 = (st.cx as usize).saturating_sub(24);
            let lx1 = ((st.cx as usize) + 25).min(w);
            let ly0 = (st.cy as usize).saturating_sub(24);
            let ly1 = ((st.cy as usize) + 25).min(h);
            let mut white_px = 0usize;
            for y in ly0..ly1 {
                let row = y * w;
                for x in lx0..lx1 {
                    let off = (row + x) * 3;
                    let (_, sv, vv) = bgr_to_hsv(data[off], data[off + 1], data[off + 2]);
                    if sv <= 70 && vv >= 155 {
                        white_px += 1;
                    }
                }
            }
            if white_px < 40 {
                continue;
            }

            let score = (st.area as f64).min(180.0)
                + (white_px as f64).min(240.0)
                + water_ring * 120.0;
            if score > best_score {
                best_score = score;
                best_xy = Some(RefPoint::new(ix as u32, iy as u32));
            }
        }
        best_xy
    }

    /// Detect water-ripple rings around `bobber_xy` inside `water_mask` (`1280×720`):
    /// 1. Inner/outer annulus (`r = 14..45 px`) bright low-sat white ratio in `[0.11, 0.75)`
    ///    (rejects uniform glare `>= 0.75`);
    /// 2. 9×9 `box_blur_u8` local-contrast cyan arc detection across 12 angular sectors (`>= 7/12`).
    pub fn detect_inland_bobber_ripple(
        &self,
        view: &FrameView<'_>,
        water_mask: &[u8],
        bobber_xy: RefPoint,
    ) -> bool {
        let w = REF_WIDTH as usize;
        let h = REF_HEIGHT as usize;
        if water_mask.len() != w * h || bobber_xy.x >= REF_WIDTH || bobber_xy.y >= REF_HEIGHT {
            return false;
        }
        let f720 = view.frame_720();
        let cx = i64::from(bobber_xy.x);
        let cy = i64::from(bobber_xy.y);
        let rin = RIPPLE_INNER_RADIUS_PX;
        let rout = RIPPLE_OUTER_RADIUS_PX;
        let rin2 = rin * rin;
        let rout2 = rout * rout;

        let x0 = ((cx as f64 - rout).floor() as i64).clamp(0, REF_WIDTH as i64) as usize;
        let x1 = ((cx as f64 + rout).ceil() as i64 + 1).clamp(0, REF_WIDTH as i64) as usize;
        let y0 = ((cy as f64 - rout).floor() as i64).clamp(0, REF_HEIGHT as i64) as usize;
        let y1 = ((cy as f64 + rout).ceil() as i64 + 1).clamp(0, REF_HEIGHT as i64) as usize;
        let rw = x1.saturating_sub(x0);
        let rh = y1.saturating_sub(y0);
        if rw == 0 || rh == 0 {
            return false;
        }
        let data = f720.data();

        let mut total_annulus = 0usize;
        let mut white_annulus = 0usize;
        let mut v_roi = vec![0u8; rw * rh];
        let mut blue_water = vec![false; rw * rh];
        let mut blue_cnt = 0usize;

        for dy in 0..rh {
            let gy = y0 + dy;
            let fdy = (gy as i64 - cy) as f64;
            for dx in 0..rw {
                let gx = x0 + dx;
                let idx_full = gy * w + gx;
                let idx_roi = dy * rw + dx;
                let off = idx_full * 3;
                let (hv, sv, vv) = bgr_to_hsv(data[off], data[off + 1], data[off + 2]);
                v_roi[idx_roi] = vv;
                let in_water = water_mask[idx_full] > 0;
                if in_water {
                    let fdx = (gx as i64 - cx) as f64;
                    let dist2 = fdx * fdx + fdy * fdy;
                    if dist2 >= rin2 && dist2 <= rout2 {
                        total_annulus += 1;
                        if sv <= RIPPLE_WHITE_S_MAX && vv >= RIPPLE_WHITE_V_MIN {
                            white_annulus += 1;
                        }
                    }
                    if (86..=116).contains(&hv) && sv >= 42 && vv >= 145 {
                        blue_water[idx_roi] = true;
                        blue_cnt += 1;
                    }
                }
            }
        }

        let min_total = (0.4 * PI * (rout2 - rin2)).max(64.0);
        if (total_annulus as f64) < min_total {
            return false;
        }

        let ratio = (white_annulus as f64) / (total_annulus as f64);
        if ratio >= 0.75 {
            return false;
        }
        if ratio >= RIPPLE_MIN_RATIO {
            return true;
        }

        // Cyan contact arc check using 9×9 local box blur and 12 angular sectors.
        if blue_cnt < 12 {
            return false;
        }
        let Ok(local) = box_blur_u8(&v_roi, rw as u32, rh as u32, 9, 9) else {
            return false;
        };
        let mut bright_pts: Vec<(f64, f64)> = Vec::new();
        for dy in 0..rh {
            for dx in 0..rw {
                let idx = dy * rw + dx;
                if blue_water[idx] && v_roi[idx].saturating_sub(local[idx]) >= 18 {
                    bright_pts.push(((x0 + dx) as f64 - cx as f64, (y0 + dy) as f64 - cy as f64));
                }
            }
        }
        if bright_pts.len() < 30 {
            return false;
        }

        for offset in [0.0_f64, 7.0, 14.0, 21.0] {
            for inner in [7.0_f64, 12.0, 17.0, 22.0, 27.0, 32.0] {
                let outer = inner + 10.0;
                let mut bins = [0usize; 12];
                for &(dx, dy_raw) in &bright_pts {
                    let dy_s = (dy_raw + offset) * 1.35;
                    let radius = dx.hypot(dy_s);
                    if radius >= inner && radius < outer {
                        let sector =
                            ((dy_s.atan2(dx) * (6.0 / PI)).floor() as i32).rem_euclid(12) as usize;
                        bins[sector] += 1;
                    }
                }
                if bins.iter().filter(|&&c| c >= 3).count() >= 7 {
                    return true;
                }
            }
        }
        false
    }

    /// Zero-OCR pure-Rust visual detector for the left-side catch notification capsule
    /// (`CATCH_TOAST_ROI` in `1280×720`), verifying three illumination-adaptive structural features:
    /// 1. Translucent dark pill bar validated via **local vertical luminance contrast** against
    ///    exterior neighbor bands above and below the candidate pill (handles alpha-blended tint
    ///    over high-saturation cyan/dusk water and bright sandy beaches while rejecting uniform
    ///    dark night ground with no pill boundary).
    /// 2. Left fish badge / item thumbnail measured **relative to the candidate pill's own blended
    ///    background BGR** (chromatic foreground distinct from the blended bar color).
    /// 3. Right high-contrast bright white text span with **horizontal stroke alternation**
    ///    (short glyph strokes and multiple dark↔white runs across multiple text rows, rejecting
    ///    continuous patrol white lines, sea foam streaks, and boundary-crossing blobs).
    pub fn detect_catch_toast(&self, view: &FrameView<'_>) -> Option<CatchToastHit> {
        let crop = crop_roi(view.frame_720(), CATCH_TOAST_ROI).ok()?;
        let w = crop.width() as usize;
        let h = crop.height() as usize;
        if w < 120 || h < 64 {
            return None;
        }
        let data = crop.data();
        let total = w * h;

        let mut bar_px_ok = vec![false; total];
        let mut white_text = vec![false; total];
        let mut hsv_s = vec![0u8; total];
        let mut hsv_v = vec![0u8; total];
        let mut gray = vec![0u8; total];

        for i in 0..total {
            let b = data[i * 3];
            let g = data[i * 3 + 1];
            let r = data[i * 3 + 2];
            let gy = bgr_pixel_to_gray(b, g, r);
            gray[i] = gy;
            let (_, s, v) = bgr_to_hsv(b, g, r);
            hsv_s[i] = s;
            hsv_v[i] = v;
            if v >= 185 && s <= 65 {
                white_text[i] = true;
            }
            // Allow translucent dark bar pixels even when pure-black alpha-blended over
            // high-saturation cyan/dusk water, grass, or bright beaches: use luminance plus
            // scale-shrinking absolute chroma (`max_c - min_c <= 145`) rather than scale-invariant
            // HSV saturation `S`.
            let max_c = b.max(g).max(r);
            let min_c = b.min(g).min(r);
            if gy <= 145 && max_c.saturating_sub(min_c) <= 145 {
                bar_px_ok[i] = true;
            }
        }

        const BAND_H: usize = 40;
        const EXT_PAD: usize = 10;
        const EDGE_BAR_H: usize = 14;
        const ICON_W: usize = 48;
        const MIN_PILL_W: usize = 100;
        const MAX_PILL_W: usize = 365;
        let mut best: Option<(f64, CatchToastHit)> = None;
        let mut bar_grays = Vec::with_capacity(MAX_PILL_W * BAND_H / 2);
        let mut top_bar_grays = Vec::with_capacity(MAX_PILL_W * EDGE_BAR_H / 2);
        let mut bot_bar_grays = Vec::with_capacity(MAX_PILL_W * EDGE_BAR_H / 2);

        // Require exterior padding rows above and below the candidate pill for local boundary contrast.
        for y0 in (EXT_PAD..=h - BAND_H - EXT_PAD).step_by(4) {
            let y1 = y0 + BAND_H;
            let ext_top_y0 = y0 - EXT_PAD;
            let ext_bot_y1 = y1 + EXT_PAD;

            let max_ix0 = w.saturating_sub(MIN_PILL_W).min(160);
            for ix0 in (0..=max_ix0).step_by(4) {
                let ix1 = (ix0 + ICON_W).min(w);
                if ix1 <= ix0 + 16 {
                    continue;
                }

                // Locate right white-text span paired with this candidate icon window, bounded by
                // the contiguous translucent dark bar run so bright exterior backgrounds (such as
                // white sandy beaches) past the pill's right edge never bleed into the text span.
                let tx0 = (ix1 + 2).min(w);
                let tx_limit = (ix0 + MAX_PILL_W).min(w);
                if tx_limit <= tx0 + 36 {
                    continue;
                }
                let mut bar_run_end = ix0;
                let mut bar_gap = 0usize;
                for cx in ix0..tx_limit {
                    let mut col_bar = 0usize;
                    for y in y0..y1 {
                        let idx = y * w + cx;
                        if bar_px_ok[idx] && !white_text[idx] {
                            col_bar += 1;
                        }
                    }
                    if col_bar * 4 >= BAND_H {
                        bar_run_end = cx + 1;
                        bar_gap = 0;
                    } else {
                        bar_gap += 1;
                        if bar_gap > 4 {
                            break;
                        }
                    }
                }
                let tx_cap = bar_run_end.min(tx_limit);
                if tx_cap <= tx0 + 36 {
                    continue;
                }
                let mut last_text_x: Option<usize> = None;
                for cx in tx0..tx_cap {
                    for y in (y0 + 3)..(y1 - 3) {
                        if white_text[y * w + cx] {
                            last_text_x = Some(cx);
                            break;
                        }
                    }
                }
                let Some(last_tx) = last_text_x else {
                    continue;
                };
                let tx1 = (last_tx + 8).min(tx_cap);
                if tx1 <= tx0 + 36 {
                    continue;
                }

                let pill_x0 = ix0.saturating_sub(6);
                let pill_x1 = tx1;
                let pw = pill_x1.saturating_sub(pill_x0);
                if !(MIN_PILL_W..=MAX_PILL_W).contains(&pw) {
                    continue;
                }

                // 1. Estimate the candidate pill's own blended bar background (gray & BGR) plus
                //    upper/lower edge-adjacent interior bands, and verify uniform dark-bar coverage.
                let pill_area = pw * BAND_H;
                let mut bar_px = 0usize;
                let mut bar_cols = 0usize;
                bar_grays.clear();
                top_bar_grays.clear();
                bot_bar_grays.clear();
                for cx in pill_x0..pill_x1 {
                    let mut col_bar = 0usize;
                    for y in y0..y1 {
                        let idx = y * w + cx;
                        if bar_px_ok[idx] && !white_text[idx] {
                            bar_px += 1;
                            col_bar += 1;
                            let gy = gray[idx];
                            bar_grays.push(gy);
                            if y < y0 + EDGE_BAR_H {
                                top_bar_grays.push(gy);
                            }
                            if y >= y1 - EDGE_BAR_H {
                                bot_bar_grays.push(gy);
                            }
                        }
                    }
                    if col_bar * 4 >= BAND_H {
                        bar_cols += 1;
                    }
                }
                let dark_ratio = (bar_px as f64) / (pill_area as f64);
                if dark_ratio < 0.35
                    || (bar_cols as f64) / (pw as f64) < 0.70
                    || bar_grays.is_empty()
                {
                    continue;
                }
                let pill_bg_med = percentile_u8_slice(&bar_grays, 50.0);
                let pill_bg_iqr =
                    percentile_u8_slice(&bar_grays, 75.0) - percentile_u8_slice(&bar_grays, 25.0);
                if pill_bg_med > 136.0 {
                    continue;
                }
                let top_bar_med = if top_bar_grays.is_empty() {
                    pill_bg_med
                } else {
                    percentile_u8_slice(&top_bar_grays, 50.0)
                };
                let bot_bar_med = if bot_bar_grays.is_empty() {
                    pill_bg_med
                } else {
                    percentile_u8_slice(&bot_bar_grays, 50.0)
                };

                // 1b. Per-edge local vertical boundary check comparing exterior strips above &
                //     below the pill (`top_med` / `bot_med`) against the pill's own upper / lower
                //     band background medians (`top_bar_med` / `bot_bar_med`), handling skewed
                //     bright-water/dark-shadow shoreline seams (even in the bottom ~10–15 px) and
                //     deep-night dark-on-dark fixed points while still rejecting seamless night ground.
                let mut top_grays = Vec::with_capacity(pw * EXT_PAD);
                let mut bot_grays = Vec::with_capacity(pw * EXT_PAD);
                let mut ext_white_in_text = 0usize;
                let ext_text_area = (tx1 - tx0) * EXT_PAD * 2;
                for y in ext_top_y0..y0 {
                    let row = y * w;
                    for cx in pill_x0..pill_x1 {
                        let idx = row + cx;
                        top_grays.push(gray[idx]);
                        if cx >= tx0 && cx < tx1 && white_text[idx] {
                            ext_white_in_text += 1;
                        }
                    }
                }
                for y in y1..ext_bot_y1 {
                    let row = y * w;
                    for cx in pill_x0..pill_x1 {
                        let idx = row + cx;
                        bot_grays.push(gray[idx]);
                        if cx >= tx0 && cx < tx1 && white_text[idx] {
                            ext_white_in_text += 1;
                        }
                    }
                }
                let top_med = percentile_u8_slice(&top_grays, 50.0);
                let bot_med = percentile_u8_slice(&bot_grays, 50.0);
                let ext_med = 0.5 * (top_med + bot_med);
                let iqr_limit = 38.0 + 0.55 * (top_med - bot_med).abs();
                if pill_bg_iqr > iqr_limit {
                    continue;
                }
                let edge_ok = |edge_med: f64, local_bar_med: f64| -> bool {
                    if edge_med >= 52.0 {
                        edge_med - local_bar_med >= 10.0 && local_bar_med <= edge_med * 0.84
                    } else {
                        local_bar_med <= 55.0 && local_bar_med <= edge_med + 12.0
                    }
                };
                if !edge_ok(top_med, top_bar_med) || !edge_ok(bot_med, bot_bar_med) {
                    continue;
                }
                let both_edges_dark = top_med < 52.0 && bot_med < 52.0;
                let has_dark_boundary_step =
                    (top_med - top_bar_med).abs().min((bot_med - bot_bar_med).abs()) >= 5.0;

                // 2. Right white-text zone density, vertical containment, contrast, and horizontal
                //    stroke alternation (rejects continuous patrol white lines & glare bands).
                let text_w = tx1 - tx0;
                let text_area = text_w * BAND_H;
                let mut white_px = 0usize;
                let mut active_text_cols = 0usize;
                let mut text_grays = Vec::with_capacity(text_area);
                let mut text_bg_b = Vec::with_capacity(text_area);
                let mut text_bg_g = Vec::with_capacity(text_area);
                let mut text_bg_r = Vec::with_capacity(text_area);
                let white_lum_floor = (pill_bg_med + 55.0).min(235.0) as u8;

                for cx in tx0..tx1 {
                    let mut col_has_white = false;
                    for y in y0..y1 {
                        let idx = y * w + cx;
                        let gy = gray[idx];
                        text_grays.push(gy);
                        if white_text[idx] && gy >= white_lum_floor {
                            white_px += 1;
                            col_has_white = true;
                        } else if bar_px_ok[idx] {
                            text_bg_b.push(data[idx * 3]);
                            text_bg_g.push(data[idx * 3 + 1]);
                            text_bg_r.push(data[idx * 3 + 2]);
                        }
                    }
                    if col_has_white {
                        active_text_cols += 1;
                    }
                }
                let white_text_ratio = (white_px as f64) / (text_area as f64);
                if white_px < 30
                    || !(0.02..=0.45).contains(&white_text_ratio)
                    || active_text_cols < 16
                    || text_bg_b.is_empty()
                {
                    continue;
                }
                // Reject white streaks bleeding across the top/bottom pill boundaries (unless
                // the exterior itself is bright sandy beach where exterior pixels are naturally
                // bright neutral — checked via `ext_med < 180.0`).
                if ext_med < 180.0
                    && ext_text_area > 0
                    && (ext_white_in_text as f64) / (ext_text_area as f64) > 0.15
                {
                    continue;
                }
                let text_contrast = percentile_u8_slice(&text_grays, 98.0) - pill_bg_med;
                if text_contrast < 75.0 {
                    continue;
                }

                // Horizontal stroke structure across core text rows (`y0 + 4 .. y1 - 4`):
                // require multiple short bright↔dark glyph strokes rather than a solid white bar.
                let mut max_row_transitions = 0usize;
                let mut rows_with_multi_runs = 0usize;
                let mut core_white_px = 0usize;
                let mut short_stroke_px = 0usize;
                for y in (y0 + 4)..(y1 - 4) {
                    let row = y * w;
                    let mut prev_on = false;
                    let mut transitions = 0usize;
                    let mut runs_in_row = 0usize;
                    let mut cur_run = 0usize;
                    for cx in tx0..tx1 {
                        let idx = row + cx;
                        let on = white_text[idx] && gray[idx] >= white_lum_floor;
                        if on {
                            core_white_px += 1;
                            cur_run += 1;
                        }
                        if on != prev_on {
                            transitions += 1;
                            if on {
                                runs_in_row += 1;
                            } else if cur_run <= 12 {
                                short_stroke_px += cur_run;
                            }
                            if !on {
                                cur_run = 0;
                            }
                            prev_on = on;
                        }
                    }
                    if prev_on {
                        transitions += 1;
                        if cur_run <= 12 {
                            short_stroke_px += cur_run;
                        }
                    }
                    if transitions > max_row_transitions {
                        max_row_transitions = transitions;
                    }
                    if runs_in_row >= 3 {
                        rows_with_multi_runs += 1;
                    }
                }
                if core_white_px < 24
                    || max_row_transitions < 6
                    || rows_with_multi_runs < 4
                    || (short_stroke_px as f64) / (core_white_px as f64) < 0.55
                {
                    continue;
                }

                // 3. Left fish badge / item thumbnail measured relative to the pill's blended BGR
                //    so alpha-tinted cyan/dusk bars do not flood `icon_fg_ratio`.
                let bg_b = percentile_u8_slice(&text_bg_b, 50.0) as i32;
                let bg_g = percentile_u8_slice(&text_bg_g, 50.0) as i32;
                let bg_r = percentile_u8_slice(&text_bg_r, 50.0) as i32;
                let icon_area = (ix1 - ix0) * BAND_H;
                let mut icon_fg_px = 0usize;
                let mut icon_chromatic_px = 0usize;
                let mut icon_bright_px = 0usize;
                for y in y0..y1 {
                    let row = y * w;
                    for cx in ix0..ix1 {
                        let idx = row + cx;
                        let b = i32::from(data[idx * 3]);
                        let g = i32::from(data[idx * 3 + 1]);
                        let r = i32::from(data[idx * 3 + 2]);
                        let l1_diff = (b - bg_b).abs() + (g - bg_g).abs() + (r - bg_r).abs();
                        if l1_diff >= 60 && hsv_v[idx] >= 85 {
                            icon_fg_px += 1;
                            if hsv_v[idx] >= 125 {
                                icon_bright_px += 1;
                            }
                            if hsv_s[idx] >= 45 && l1_diff >= 75 {
                                icon_chromatic_px += 1;
                            }
                        }
                    }
                }
                let icon_fg_ratio = (icon_fg_px as f64) / (icon_area as f64);
                if icon_fg_px < 40
                    || !(0.06..=0.85).contains(&icon_fg_ratio)
                    || icon_chromatic_px < 20
                {
                    continue;
                }
                // Under deep-night dark-on-dark scenes (`top_med < 52 && bot_med < 52`) where the
                // translucent bar sits near the fixed-point luminance (`min_edge_step < 5.0`),
                // require bright UI icon highlights (`V >= 125`), rejecting dim night-water patches
                // (`max V <= 90`) paired with white lines or glints.
                if both_edges_dark && !has_dark_boundary_step && icon_bright_px < 12 {
                    continue;
                }

                let score = dark_ratio
                    + white_text_ratio * 2.0
                    + (text_contrast / 255.0)
                    + ((icon_chromatic_px.min(200) as f64) / 400.0);
                let hit = CatchToastHit {
                    rect: RefRect::new(
                        CATCH_TOAST_ROI.x + pill_x0 as u32,
                        CATCH_TOAST_ROI.y + y0 as u32,
                        pw as u32,
                        BAND_H as u32,
                    ),
                    dark_ratio,
                    white_text_ratio,
                    text_contrast,
                    icon_chromatic_px,
                };
                if best.as_ref().is_none_or(|(s, _)| score > *s) {
                    best = Some((score, hit));
                }
            }
        }

        best.map(|(_, hit)| hit)
    }
}

// ===========================================================================
// `DialogueDetector` (5 embedded zero-OCR dialogue templates)
// ===========================================================================

/// Detected zero-OCR dialogue state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DialogueKind {
    Choice,
    Teardrop,
    Waiting,
    Typing,
}

/// Zero-OCR dialogue detection hit (used by PR-6 to recognize and dismiss catch dialogues).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DialogueHit {
    pub kind: DialogueKind,
    pub template: String,
    pub sq_score: f64,
    pub cc_score: f64,
    pub box_rect: Option<RefRect>,
    pub choice_count: usize,
    pub choice_boxes: Vec<RefRect>,
}

impl DialogueHit {
    /// Returns `true` when pressing advance (`F` / click) is appropriate (`Teardrop` or `Typing`).
    pub const fn should_advance(&self) -> bool {
        matches!(self.kind, DialogueKind::Teardrop | DialogueKind::Typing)
    }
}

/// Zero-OCR dialogue bubble / continue arrow / waiting dots / `[F]` prompt detector (`1280×720`).
pub struct DialogueDetector {
    quote_tpl: RgbaTemplate,
    arrow_tpls: Vec<(&'static str, RgbaTemplate)>,
    dots_tpl: RgbaTemplate,
    interact_f_tpl: BgrImage,
}

impl DialogueDetector {
    /// Decode all 5 embedded dialogue templates (`include_bytes!`).
    pub fn new() -> Result<Self, VisionError> {
        let quote_tpl = load_template_rgba_bytes(TPL_BUBBLE_QUOTE_PNG)?;
        let cream_tpl = load_template_rgba_bytes(TPL_CONTINUE_CREAM_PNG)?;
        let gold_tpl = load_template_rgba_bytes(TPL_CONTINUE_GOLD_PNG)?;
        let dots_tpl = load_template_rgba_bytes(TPL_CONTINUE_DOTS_PNG)?;
        let interact_f_tpl = load_template_bgr_bytes(TPL_INTERACT_F_PNG)?;
        Ok(Self {
            quote_tpl,
            arrow_tpls: vec![
                ("continue_cream.png", cream_tpl),
                ("continue_gold.png", gold_tpl),
            ],
            dots_tpl,
            interact_f_tpl,
        })
    }

    /// Return `true` when the warm-cream dialogue bubble interior with ink text is present.
    pub fn has_bubble_body(&self, view: &FrameView<'_>) -> bool {
        let Ok(crop) = crop_roi(view.frame_720(), BUBBLE_INTERIOR_ROI) else {
            return false;
        };
        let total = (crop.width() as usize) * (crop.height() as usize);
        if total == 0 {
            return false;
        }
        let mut cream_cnt = 0usize;
        let mut ink_cnt = 0usize;
        for px in crop.data().chunks_exact(3) {
            let b = i16::from(px[0]);
            let g = i16::from(px[1]);
            let r = i16::from(px[2]);
            if (190..=238).contains(&b)
                && (215..=252).contains(&g)
                && (220..=254).contains(&r)
                && r >= b + 10
            {
                cream_cnt += 1;
            }
            let diff = (b - 212).abs().max((g - 234).abs()).max((r - 236).abs());
            if diff > 35 {
                ink_cnt += 1;
            }
        }
        let cream_ratio = (cream_cnt as f64) / (total as f64);
        let ink_ratio = (ink_cnt as f64) / (total as f64);
        cream_ratio >= MIN_BUBBLE_CREAM_RATIO && ink_ratio >= MIN_BUBBLE_TEXT_RATIO
    }

    /// Return `true` when an overworld `[F]` interact prompt is visible (`DIALOGUE_INTERACT_F_ROI`).
    pub fn has_overworld_interact_f(&self, view: &FrameView<'_>) -> bool {
        let f720 = view.frame_720();
        let Ok(m) = match_template_ncc(f720, DIALOGUE_INTERACT_F_ROI, &self.interact_f_tpl) else {
            return false;
        };
        if m.score < INTERACT_F_CC_THRESHOLD {
            return false;
        }
        let sq = eval_bgr_sqdiff_similarity_at(f720, m.x, m.y, &self.interact_f_tpl);
        sq >= DIALOGUE_INTERACT_F_SQ_THRESHOLD
    }

    fn match_bubble_quote(&self, f720: &BgrImage) -> Option<(f64, f64)> {
        let crop = crop_roi(f720, QUOTE_ROI).ok()?;
        let (sq, cc) = match_bgr_masked_sq_and_cc(&crop, &self.quote_tpl);
        if sq >= QUOTE_SQ_THRESHOLD && cc >= QUOTE_CC_THRESHOLD {
            Some((sq, cc))
        } else {
            None
        }
    }

    fn extract_pill_boxes(mask: &[u8], w: u32, h: u32) -> Vec<RefRect> {
        const MIN_H: u32 = 30;
        const MAX_H: u32 = 96;
        const MIN_W: u32 = 85;
        const MIN_ROW_PX: usize = 32;

        let Ok(cc) = connected_components_8(mask, w, h) else {
            return Vec::new();
        };
        let wu = w as usize;
        let mut boxes = Vec::new();
        for st in &cc.stats {
            if st.width < MIN_W {
                continue;
            }
            let fill = (st.area as f64) / ((st.width as f64) * (st.height as f64));
            if st.height >= MIN_H && st.height <= MAX_H && fill >= 0.50 {
                boxes.push(RefRect::new(st.left, st.top, st.width, st.height));
                continue;
            }
            if st.height > MAX_H || fill < 0.50 {
                let sw = st.width as usize;
                let sh = st.height as usize;
                let mut pruned = vec![0u8; sw * sh];
                let mut had_thin = false;
                for dy in 0..sh {
                    let gy = (st.top as usize) + dy;
                    let mut row_cnt = 0usize;
                    for dx in 0..sw {
                        if cc.labels[gy * wu + (st.left as usize) + dx] == st.label {
                            pruned[dy * sw + dx] = 1;
                            row_cnt += 1;
                        }
                    }
                    if row_cnt < MIN_ROW_PX {
                        pruned[dy * sw..(dy + 1) * sw].fill(0);
                        had_thin = true;
                    }
                }
                if !had_thin {
                    continue;
                }
                if let Ok(sub_cc) = connected_components_8(&pruned, st.width, st.height) {
                    for sub in &sub_cc.stats {
                        let sfill = (sub.area as f64) / ((sub.width as f64) * (sub.height as f64));
                        if sub.width >= MIN_W
                            && sub.height >= MIN_H
                            && sub.height <= MAX_H
                            && sfill >= 0.50
                        {
                            boxes.push(RefRect::new(
                                st.left + sub.left,
                                st.top + sub.top,
                                sub.width,
                                sub.height,
                            ));
                        }
                    }
                }
            }
        }
        boxes
    }

    fn find_choice_pills(&self, f720: &BgrImage) -> Vec<RefRect> {
        let Ok(roi) = crop_roi(f720, CHOICE_ROI) else {
            return Vec::new();
        };
        let rw = roi.width();
        let rh = roi.height();
        let rwu = rw as usize;
        let total = rwu * (rh as usize);
        let data = roi.data();

        let mut gold_mask = vec![0u8; total];
        let mut char_mask = vec![0u8; total];
        for i in 0..total {
            let b = i16::from(data[i * 3]);
            let g = i16::from(data[i * 3 + 1]);
            let r = i16::from(data[i * 3 + 2]);
            if (b - 106).abs() <= 4 && (g - 211).abs() <= 4 && (r - 244).abs() <= 4 {
                gold_mask[i] = 1;
            }
            if (b - 42).abs() <= 5 && (g - 46).abs() <= 5 && (r - 53).abs() <= 5 {
                char_mask[i] = 1;
            }
        }

        let mut found: Vec<(u8, RefRect)> = Vec::new();
        for rect in Self::extract_pill_boxes(&gold_mask, rw, rh) {
            let mut dark = 0usize;
            let area = (rect.w as usize) * (rect.h as usize);
            for y in rect.y..(rect.y + rect.h) {
                for x in rect.x..(rect.x + rect.w) {
                    let off = ((y as usize) * rwu + (x as usize)) * 3;
                    if data[off] < 120 && data[off + 1] < 120 && data[off + 2] < 130 {
                        dark += 1;
                    }
                }
            }
            if (dark as f64) / (area.max(1) as f64) >= 0.015 {
                found.push((
                    0,
                    RefRect::new(CHOICE_ROI.x + rect.x, CHOICE_ROI.y + rect.y, rect.w, rect.h),
                ));
            }
        }
        for rect in Self::extract_pill_boxes(&char_mask, rw, rh) {
            let mut white = 0usize;
            let area = (rect.w as usize) * (rect.h as usize);
            for y in rect.y..(rect.y + rect.h) {
                for x in rect.x..(rect.x + rect.w) {
                    let off = ((y as usize) * rwu + (x as usize)) * 3;
                    if data[off] > 190 && data[off + 1] > 190 && data[off + 2] > 190 {
                        white += 1;
                    }
                }
            }
            if (white as f64) / (area.max(1) as f64) >= 0.015 {
                found.push((
                    1,
                    RefRect::new(CHOICE_ROI.x + rect.x, CHOICE_ROI.y + rect.y, rect.w, rect.h),
                ));
            }
        }

        found.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.y.cmp(&b.1.y)));
        found.into_iter().map(|(_, r)| r).collect()
    }

    fn has_waiting_dots(&self, f720: &BgrImage) -> bool {
        if let Ok(crop) = crop_roi(f720, DOTS_BLOB_ROI) {
            let cw = crop.width();
            let ch = crop.height();
            let mut mask = vec![0u8; (cw as usize) * (ch as usize)];
            for (dst, px) in mask.iter_mut().zip(crop.data().chunks_exact(3)) {
                let diff = (i16::from(px[0]) - 212)
                    .abs()
                    .max((i16::from(px[1]) - 234).abs())
                    .max((i16::from(px[2]) - 236).abs());
                if diff > 25 {
                    *dst = 1;
                }
            }
            if let Ok(cc) = connected_components_8(&mask, cw, ch) {
                let dots: Vec<u32> = cc
                    .stats
                    .iter()
                    .filter(|s| {
                        (8..=18).contains(&s.width)
                            && (8..=18).contains(&s.height)
                            && s.area >= 50
                    })
                    .map(|s| s.top)
                    .collect();
                if dots.len() >= 3 {
                    let min_y = *dots.iter().min().unwrap();
                    let max_y = *dots.iter().max().unwrap();
                    if max_y - min_y <= 4 {
                        return true;
                    }
                }
            }
        }

        if let Ok(dots_crop) = crop_roi(f720, DOTS_ROI) {
            let (sq, cc) = match_bgr_masked_sq_and_cc(&dots_crop, &self.dots_tpl);
            if sq >= DOTS_SQ_THRESHOLD && cc >= DOTS_CC_THRESHOLD {
                return true;
            }
        }
        false
    }

    /// Detect active dialogue state (`Choice`, `Waiting`, `Teardrop`, or `Typing`),
    /// returning `None` when no dialogue bubble is present or an overworld `[F]` prompt
    /// suppresses a fading bubble.
    pub fn detect_dialogue(&self, view: &FrameView<'_>) -> Option<DialogueHit> {
        self.detect_dialogue_with_waiting(view, true)
    }

    /// Same as [`Self::detect_dialogue`] with explicit control over returning `Waiting` hits.
    pub fn detect_dialogue_with_waiting(
        &self,
        view: &FrameView<'_>,
        include_waiting: bool,
    ) -> Option<DialogueHit> {
        let f720 = view.frame_720();
        if !self.has_bubble_body(view) {
            return None;
        }
        let quote_scores = self.match_bubble_quote(f720)?;
        if self.has_overworld_interact_f(view) {
            return None;
        }

        let pills = self.find_choice_pills(f720);
        if !pills.is_empty() {
            return Some(DialogueHit {
                kind: DialogueKind::Choice,
                template: format!("choice_{}", pills.len()),
                sq_score: 1.0,
                cc_score: 1.0,
                box_rect: Some(pills[0]),
                choice_count: pills.len(),
                choice_boxes: pills,
            });
        }

        if self.has_waiting_dots(f720) {
            return if include_waiting {
                Some(DialogueHit {
                    kind: DialogueKind::Waiting,
                    template: "continue_dots.png".to_string(),
                    sq_score: 1.0,
                    cc_score: 1.0,
                    box_rect: Some(DOTS_ROI),
                    choice_count: 0,
                    choice_boxes: Vec::new(),
                })
            } else {
                None
            };
        }

        if let Ok(arrow_crop) = crop_roi(f720, ARROW_ROI) {
            let mut best_arrow: Option<DialogueHit> = None;
            for (name, tpl) in &self.arrow_tpls {
                let (sq, cc) = match_bgr_masked_sq_and_cc(&arrow_crop, tpl);
                if sq >= ARROW_SQ_THRESHOLD && cc >= ARROW_CC_THRESHOLD {
                    let better = best_arrow.as_ref().is_none_or(|b| {
                        (cc, sq) > (b.cc_score, b.sq_score)
                    });
                    if better {
                        best_arrow = Some(DialogueHit {
                            kind: DialogueKind::Teardrop,
                            template: (*name).to_string(),
                            sq_score: sq,
                            cc_score: cc,
                            box_rect: Some(ARROW_ROI),
                            choice_count: 0,
                            choice_boxes: Vec::new(),
                        });
                    }
                }
            }
            if best_arrow.is_some() {
                return best_arrow;
            }
        }

        Some(DialogueHit {
            kind: DialogueKind::Typing,
            template: "bubble_quote.png".to_string(),
            sq_score: quote_scores.0,
            cc_score: quote_scores.1,
            box_rect: Some(QUOTE_ROI),
            choice_count: 0,
            choice_boxes: Vec::new(),
        })
    }
}

// ===========================================================================
// `StaminaVision` (5 embedded zero-OCR stamina & quick-food templates)
// ===========================================================================

/// Zero-OCR low-stamina / zero-hunger / `[Z]` quick-food HUD / empty-slot / blocked-UI detector
/// (`1280×720`).
pub struct StaminaVision {
    no_stamina_tpls: Vec<GrayImage>,
    ui_blocked_tpls: Vec<GrayImage>,
    zero_shape: GrayImage,
    empty_tpls: Vec<GrayImage>,
    z_key_tpls: Vec<BgrImage>,
}

impl StaminaVision {
    /// Decode all 5 embedded stamina & quick-food templates (`include_bytes!`).
    pub fn new() -> Result<Self, VisionError> {
        let no_stamina = load_template_gray_bytes(TPL_FOOD_NO_STAMINA_PNG)?;
        let compact_h = ((no_stamina.height() as f64 * 0.90).round() as u32).max(1);
        let no_stamina_compact = resize_gray_bilinear(&no_stamina, no_stamina.width(), compact_h)?;

        let ui_blocked = load_template_gray_bytes(TPL_FOOD_UI_BLOCKED_PNG)?;
        let blocked_compact_h = ((ui_blocked.height() as f64 * 0.90).round() as u32).max(1);
        let ui_blocked_compact =
            resize_gray_bilinear(&ui_blocked, ui_blocked.width(), blocked_compact_h)?;

        let zero_raw = load_template_gray_bytes(TPL_FOOD_ZERO_MASK_PNG)?;
        let zero_shape = Self::crop_nonzero_bbox(&zero_raw)?;

        let empty_base = load_template_gray_bytes(TPL_FOOD_EMPTY_PNG)?;
        let mut empty_tpls = vec![empty_base.clone()];
        for &sy in &[0.90_f64, 1.06] {
            let eh = ((empty_base.height() as f64 * sy).round() as u32).max(1);
            empty_tpls.push(resize_gray_bilinear(&empty_base, empty_base.width(), eh)?);
        }

        let z_base = load_template_bgr_bytes(TPL_FOOD_Z_KEY_PNG)?;
        let mut z_key_tpls = vec![z_base.clone()];
        for &sy in &[0.90_f64, 1.06] {
            let zh = ((z_base.height() as f64 * sy).round() as u32).max(1);
            let scaled = resize_bgr(
                z_base.data(),
                z_base.width(),
                z_base.height(),
                z_base.width(),
                zh,
            )?;
            z_key_tpls.push(scaled);
        }

        Ok(Self {
            no_stamina_tpls: vec![no_stamina, no_stamina_compact],
            ui_blocked_tpls: vec![ui_blocked, ui_blocked_compact],
            zero_shape,
            empty_tpls,
            z_key_tpls,
        })
    }

    fn crop_nonzero_bbox(gray: &GrayImage) -> Result<GrayImage, VisionError> {
        let w = gray.width();
        let h = gray.height();
        let data = gray.data();
        let mut min_x = w;
        let mut min_y = h;
        let mut max_x = 0u32;
        let mut max_y = 0u32;
        let mut any = false;
        for y in 0..h {
            for x in 0..w {
                if data[(y as usize) * (w as usize) + (x as usize)] > 0 {
                    min_x = min_x.min(x);
                    min_y = min_y.min(y);
                    max_x = max_x.max(x);
                    max_y = max_y.max(y);
                    any = true;
                }
            }
        }
        if !any {
            return Ok(gray.clone());
        }
        gray.crop_roi(RefRect::new(
            min_x,
            min_y,
            max_x - min_x + 1,
            max_y - min_y + 1,
        ))
    }

    fn dark_toast_strip(f720: &BgrImage) -> Option<(Vec<bool>, usize, usize)> {
        let strip = crop_roi(f720, LOW_STAMINA_STRIP_ROI).ok()?;
        let sw = strip.width() as usize;
        let sh = strip.height() as usize;
        let total = sw * sh;
        if total == 0 {
            return None;
        }
        let mut dark = vec![false; total];
        let mut cnt = 0usize;
        for (idx, px) in strip.data().chunks_exact(3).enumerate() {
            let b = i16::from(px[0]);
            let g = i16::from(px[1]);
            let r = i16::from(px[2]);
            if b < 118 && g < 118 && r < 122 && (r - b).abs() < 35 {
                dark[idx] = true;
                cnt += 1;
            }
        }
        if (cnt as f64) / (total as f64) < 0.16 {
            return None;
        }
        Some((dark, sw, sh))
    }

    /// Return the hollow orange `0` ZNCC score in `HUNGER_ZERO_ROI`.
    pub fn zero_hunger_score(&self, view: &FrameView<'_>) -> f64 {
        let Ok(patch) = crop_roi(view.frame_720(), HUNGER_ZERO_ROI) else {
            return 0.0;
        };
        let pw = patch.width();
        let ph = patch.height();
        let pwu = pw as usize;
        let phu = ph as usize;
        let mut orange = vec![0u8; pwu * phu];
        let mut nz = 0usize;
        for (idx, px) in patch.data().chunks_exact(3).enumerate() {
            let (h, s, v) = bgr_to_hsv(px[0], px[1], px[2]);
            if (4..=22).contains(&h) && s >= 135 && v >= 135 {
                orange[idx] = 255;
                nz += 1;
            }
        }
        if nz < 45 {
            return 0.0;
        }
        let Ok(cc) = connected_components_8(&orange, pw, ph) else {
            return 0.0;
        };
        let mut best = 0.0_f64;
        for st in &cc.stats {
            if !(45..=135).contains(&st.area)
                || !(7..=16).contains(&st.width)
                || !(11..=21).contains(&st.height)
            {
                continue;
            }
            // Reject multi-digit numbers (adjacent orange pixels within 7 px horizontally).
            let sx = st.left as usize;
            let sy = st.top as usize;
            let sw = st.width as usize;
            let sh = st.height as usize;
            let left_x0 = sx.saturating_sub(7);
            let right_x1 = (sx + sw + 7).min(pwu);
            let mut neighbor_px = 0usize;
            for y in sy..(sy + sh) {
                let row = y * pwu;
                for x in left_x0..sx {
                    if orange[row + x] > 0 {
                        neighbor_px += 1;
                    }
                }
                for x in (sx + sw)..right_x1 {
                    if orange[row + x] > 0 {
                        neighbor_px += 1;
                    }
                }
            }
            if neighbor_px > 8 {
                continue;
            }

            // Require hollow center (middle third fill <= 0.35).
            let mut glyph = vec![0u8; sw * sh];
            for dy in 0..sh {
                for dx in 0..sw {
                    if cc.labels[(sy + dy) * pwu + (sx + dx)] == st.label {
                        glyph[dy * sw + dx] = 255;
                    }
                }
            }
            let cy0 = sh / 3;
            let cy1 = (2 * sh) / 3;
            let cx0 = sw / 3;
            let cx1 = (2 * sw) / 3;
            let inner_area = cy1.saturating_sub(cy0) * cx1.saturating_sub(cx0);
            if inner_area > 0 {
                let mut inner_on = 0usize;
                for dy in cy0..cy1 {
                    for dx in cx0..cx1 {
                        if glyph[dy * sw + dx] > 0 {
                            inner_on += 1;
                        }
                    }
                }
                if (inner_on as f64) / (inner_area as f64) > 0.35 {
                    continue;
                }
            }

            let Ok(glyph_img) = GrayImage::new(st.width, st.height, glyph) else {
                continue;
            };
            let Ok(norm) =
                resize_gray_bilinear(&glyph_img, self.zero_shape.width(), self.zero_shape.height())
            else {
                continue;
            };
            if let Ok(m) = match_template_gray_ncc(
                &norm,
                RefRect::new(0, 0, norm.width(), norm.height()),
                &self.zero_shape,
            ) {
                if m.score > best {
                    best = m.score;
                }
            }
        }
        best
    }

    /// Return `true` when the bottom-right hunger gauge displays a standalone bright orange `0`.
    pub fn is_zero_hunger(&self, view: &FrameView<'_>) -> bool {
        self.zero_hunger_score(view) >= ZERO_MASK_CC_THRESHOLD
    }

    /// Pure-pixel (zero-OCR) `12×16` silhouette matcher for standalone low-stamina single digits
    /// `1..=5` in `HUNGER_ZERO_ROI`.
    ///
    /// - Rejects multi-digit numbers (any horizontal neighbor orange pixels within `7 px`).
    /// - Never returns `Some(0)` (zero hunger stays exclusively on the fail-closed `is_zero_hunger`
    ///   path).
    /// - Requires winning digit in `1..=5` with ZNCC `>= 0.58` and `>= 0.08` margin over all
    ///   non-low digits `{0, 6, 7, 8, 9}` so proactive `[Z]` eating never misfires on higher values.
    pub fn detect_low_stamina_digit(&self, view: &FrameView<'_>) -> Option<u8> {
        if self.is_zero_hunger(view) {
            return None;
        }
        let patch = crop_roi(view.frame_720(), HUNGER_ZERO_ROI).ok()?;
        let pw = patch.width();
        let ph = patch.height();
        let pwu = pw as usize;
        let phu = ph as usize;
        let mut orange = vec![0u8; pwu * phu];
        let mut nz = 0usize;
        for (idx, px) in patch.data().chunks_exact(3).enumerate() {
            let (h, s, v) = bgr_to_hsv(px[0], px[1], px[2]);
            if (4..=22).contains(&h) && s >= 135 && v >= 135 {
                orange[idx] = 255;
                nz += 1;
            }
        }
        if nz < 24 {
            return None;
        }
        let cc = connected_components_8(&orange, pw, ph).ok()?;
        let mut best: Option<(u8, f64)> = None;
        for st in &cc.stats {
            if !(24..=145).contains(&st.area)
                || !(4..=16).contains(&st.width)
                || !(11..=21).contains(&st.height)
            {
                continue;
            }
            let sx = st.left as usize;
            let sy = st.top as usize;
            let sw = st.width as usize;
            let sh = st.height as usize;
            let left_x0 = sx.saturating_sub(7);
            let right_x1 = (sx + sw + 7).min(pwu);
            let mut neighbor_px = 0usize;
            for y in sy..(sy + sh) {
                let row = y * pwu;
                for x in left_x0..sx {
                    if orange[row + x] > 0 {
                        neighbor_px += 1;
                    }
                }
                for x in (sx + sw)..right_x1 {
                    if orange[row + x] > 0 {
                        neighbor_px += 1;
                    }
                }
            }
            if neighbor_px > 8 {
                continue;
            }
            let mut glyph = vec![0u8; sw * sh];
            for dy in 0..sh {
                for dx in 0..sw {
                    if cc.labels[(sy + dy) * pwu + (sx + dx)] == st.label {
                        glyph[dy * sw + dx] = 255;
                    }
                }
            }
            let Ok(glyph_img) = GrayImage::new(st.width, st.height, glyph) else {
                continue;
            };
            let Ok(norm) = resize_gray_bilinear(&glyph_img, 12, 16) else {
                continue;
            };
            if let Some((digit, score)) = Self::match_low_stamina_glyph_12x16(norm.data()) {
                if best.is_none_or(|(_, b)| score > b) {
                    best = Some((digit, score));
                }
            }
        }
        best.map(|(d, _)| d)
    }

    /// Match a `12×16` grayscale silhouette against canonical pure-pixel digit bitmaps `0..=9`,
    /// returning `Some((digit, zncc))` only when `digit ∈ 1..=5`, `zncc >= 0.58`, and margin over
    /// `{0, 6, 7, 8, 9}` is `>= 0.08`.
    pub fn match_low_stamina_glyph_12x16(glyph_12x16: &[u8]) -> Option<(u8, f64)> {
        if glyph_12x16.len() != 12 * 16 {
            return None;
        }
        const TEMPLATES: [[&str; 16]; 10] = [
            // 0
            [
                "...######...",
                "..########..",
                ".###....###.",
                "###......###",
                "##........##",
                "##........##",
                "##........##",
                "##........##",
                "##........##",
                "##........##",
                "##........##",
                "##........##",
                "###......###",
                ".###....###.",
                "..########..",
                "...######...",
            ],
            // 1
            [
                ".....###....",
                "....####....",
                "...#####....",
                "..######....",
                ".....###....",
                ".....###....",
                ".....###....",
                ".....###....",
                ".....###....",
                ".....###....",
                ".....###....",
                ".....###....",
                ".....###....",
                ".....###....",
                "..########..",
                "..########..",
            ],
            // 2
            [
                "..########..",
                ".##########.",
                "###......###",
                "##........##",
                "..........##",
                ".........###",
                "........###.",
                "......####..",
                ".....####...",
                "...####.....",
                "..###.......",
                ".###........",
                "##..........",
                "##..........",
                "############",
                "############",
            ],
            // 3
            [
                "..########..",
                ".##########.",
                "###......###",
                "..........##",
                ".........###",
                ".......####.",
                ".....#####..",
                ".....#####..",
                ".......####.",
                ".........###",
                "..........##",
                "..........##",
                "###......###",
                "###......###",
                ".##########.",
                "..########..",
            ],
            // 4
            [
                ".......###..",
                "......####..",
                ".....#####..",
                "....######..",
                "...###.###..",
                "..###..###..",
                ".###...###..",
                "###....###..",
                "##.....###..",
                "############",
                "############",
                ".......###..",
                ".......###..",
                ".......###..",
                ".......###..",
                ".......###..",
            ],
            // 5
            [
                "###########.",
                "###########.",
                "##..........",
                "##..........",
                "##..........",
                "#########...",
                "##########..",
                "........###.",
                ".........###",
                "..........##",
                "..........##",
                "..........##",
                "##.......###",
                "###.....###.",
                ".#########..",
                "..#######...",
            ],
            // 6
            [
                "...#######..",
                "..########..",
                ".###........",
                "###.........",
                "##..........",
                "##.#######..",
                "###########.",
                "####.....###",
                "##........##",
                "##........##",
                "##........##",
                "##........##",
                "###......###",
                ".###....###.",
                "..########..",
                "...######...",
            ],
            // 7
            [
                "############",
                "############",
                "..........##",
                ".........###",
                "........###.",
                "........##..",
                ".......###..",
                "......###...",
                "......##....",
                ".....###....",
                ".....##.....",
                "....###.....",
                "....##......",
                "...###......",
                "...##.......",
                "...##.......",
            ],
            // 8
            [
                "..########..",
                ".##########.",
                "###......###",
                "##........##",
                "###......###",
                ".###....###.",
                "..########..",
                "..########..",
                ".###....###.",
                "###......###",
                "##........##",
                "##........##",
                "###......###",
                "###......###",
                ".##########.",
                "..########..",
            ],
            // 9
            [
                "...######...",
                "..########..",
                ".###....###.",
                "##........##",
                "##........##",
                "##........##",
                "###......###",
                ".###########",
                "..#######.##",
                "..........##",
                ".........###",
                "........###.",
                ".......###..",
                "..#######...",
                "..######....",
                "...####.....",
            ],
        ];

        let n = 192.0_f64;
        let g_mean: f64 = glyph_12x16.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
        let mut g_var = 0.0_f64;
        for &v in glyph_12x16 {
            let d = f64::from(v) - g_mean;
            g_var += d * d;
        }
        if g_var < 1e-3 {
            return None;
        }
        let g_std = g_var.sqrt();

        let mut best_digit = 0u8;
        let mut best_score = f64::NEG_INFINITY;
        let mut best_non_low = f64::NEG_INFINITY;

        for (digit, rows) in TEMPLATES.iter().enumerate() {
            let mut t_vals = [0.0_f64; 192];
            let mut t_sum = 0.0_f64;
            for (r, row_str) in rows.iter().enumerate() {
                for (c, b) in row_str.bytes().enumerate() {
                    let val = if b == b'#' { 255.0 } else { 0.0 };
                    t_vals[r * 12 + c] = val;
                    t_sum += val;
                }
            }
            let t_mean = t_sum / n;
            let mut num = 0.0_f64;
            let mut t_var = 0.0_f64;
            for i in 0..192 {
                let gd = f64::from(glyph_12x16[i]) - g_mean;
                let td = t_vals[i] - t_mean;
                num += gd * td;
                t_var += td * td;
            }
            let zncc = if t_var > 1e-3 {
                num / (g_std * t_var.sqrt())
            } else {
                0.0
            };
            let d_u8 = digit as u8;
            if zncc > best_score {
                best_score = zncc;
                best_digit = d_u8;
            }
            if !(1..=5).contains(&d_u8) && zncc > best_non_low {
                best_non_low = zncc;
            }
        }

        if (1..=5).contains(&best_digit)
            && best_score >= 0.58
            && (best_score - best_non_low) >= 0.08
        {
            Some((best_digit, best_score))
        } else {
            None
        }
    }

    fn match_tool_toast_score(f720: &BgrImage, tpls: &[GrayImage]) -> f64 {
        let Some((dark, sw, sh)) = Self::dark_toast_strip(f720) else {
            return 0.0;
        };
        // Restrict vertical search strictly to the padded dark-pill row span (valid matches must
        // average >= 0.45 dark strip coverage across their height), avoiding scanning bright sky/water rows.
        let mut min_r = sh;
        let mut max_r = 0usize;
        for r in 0..sh {
            let row_cnt = dark[r * sw..(r + 1) * sw].iter().filter(|&&d| d).count();
            if (row_cnt as f64) / (sw as f64) >= 0.25 {
                min_r = min_r.min(r);
                max_r = max_r.max(r);
            }
        }
        if min_r > max_r {
            return 0.0;
        }
        let Ok(crop_bgr) = crop_roi(f720, LOW_STAMINA_TOAST_ROI) else {
            return 0.0;
        };
        let crop_gray = GrayImage::from_bgr(&crop_bgr);
        let y0 = min_r.saturating_sub(4) as u32;
        let y1 = (max_r + 5).min(crop_gray.height() as usize) as u32;
        let search_roi = RefRect::new(0, y0, crop_gray.width(), y1.saturating_sub(y0));
        let mut best = 0.0_f64;

        for tpl in tpls {
            if search_roi.w < tpl.width() || search_roi.h < tpl.height() {
                continue;
            }
            let Ok(m) = match_template_gray_ncc(&crop_gray, search_roi, tpl) else {
                continue;
            };
            if m.score < LOW_STAMINA_TOAST_CC_THRESHOLD {
                best = best.max(m.score);
                continue;
            }
            let ly = m.y as usize;
            let th = tpl.height() as usize;
            let row_end = (ly + th).min(sh);
            if row_end <= ly {
                continue;
            }
            let mut dark_in_rows = 0usize;
            for r in ly..row_end {
                for c in 0..sw {
                    if dark[r * sw + c] {
                        dark_in_rows += 1;
                    }
                }
            }
            if (dark_in_rows as f64) / (((row_end - ly) * sw) as f64) < 0.45 {
                continue;
            }
            let Ok(patch) = crop_gray.crop_roi(RefRect::new(m.x, m.y, tpl.width(), tpl.height()))
            else {
                continue;
            };
            let pw = patch.width() as usize;
            let ph = patch.height() as usize;
            let pdata = patch.data();
            let top_rows = ph.min(3);
            let bot_start = ph.saturating_sub(3);
            let mut margin = Vec::with_capacity((top_rows + (ph - bot_start)) * pw);
            margin.extend_from_slice(&pdata[..top_rows * pw]);
            margin.extend_from_slice(&pdata[bot_start * pw..]);
            if percentile_u8_slice(&margin, 50.0) > 115.0 {
                continue;
            }
            let contrast = percentile_u8_slice(pdata, 96.0) - percentile_u8_slice(pdata, 15.0);
            if contrast < 65.0 {
                continue;
            }
            best = best.max(m.score);
            if best >= LOW_STAMINA_TOAST_CC_THRESHOLD {
                break;
            }
        }
        best
    }

    /// Compute the verified ZNCC score of the top-center `"没有力气"` toast template.
    pub fn no_stamina_toast_score(&self, view: &FrameView<'_>) -> f64 {
        Self::match_tool_toast_score(view.frame_720(), &self.no_stamina_tpls)
    }

    /// Return `true` when the top-center `"没有力气"` low-stamina toast is matched and verified.
    pub fn has_no_stamina_icon(&self, view: &FrameView<'_>) -> bool {
        self.no_stamina_toast_score(view) >= LOW_STAMINA_TOAST_CC_THRESHOLD
    }

    /// Compute the verified ZNCC score of the top-center `"当前状态无法打开界面"` blocked toast.
    pub fn ui_blocked_toast_score(&self, view: &FrameView<'_>) -> f64 {
        Self::match_tool_toast_score(view.frame_720(), &self.ui_blocked_tpls)
    }

    /// Return `true` when the game rejects quick-food UI access (`"当前状态无法打开界面"`).
    pub fn is_food_ui_blocked(&self, view: &FrameView<'_>) -> bool {
        self.ui_blocked_toast_score(view) >= FOOD_UI_BLOCKED_CC_THRESHOLD
    }

    /// Language-agnostic visual precheck for a top-center dark charcoal toast pill containing
    /// bright text (catches non-zh-CN toasts and short-lived stamina notices without OCR).
    pub fn has_center_toast_pill(&self, view: &FrameView<'_>) -> bool {
        let f720 = view.frame_720();
        let Some((dark, sw, sh)) = Self::dark_toast_strip(f720) else {
            return false;
        };
        let Ok(crop_bgr) = crop_roi(f720, LOW_STAMINA_TOAST_ROI) else {
            return false;
        };
        let band_h = 32usize.min(sh);
        if band_h == 0 || sh < band_h {
            return false;
        }
        let mut row_dark = vec![0.0_f64; sh];
        for r in 0..sh {
            let mut cnt = 0usize;
            for c in 0..sw {
                if dark[r * sw + c] {
                    cnt += 1;
                }
            }
            row_dark[r] = (cnt as f64) / (sw as f64);
        }
        let mut first_q: Option<usize> = None;
        let mut last_q: usize = 0;
        for start in 0..=(sh - band_h) {
            let avg = row_dark[start..start + band_h].iter().sum::<f64>() / (band_h as f64);
            if avg >= 0.45 {
                if first_q.is_none() {
                    first_q = Some(start);
                }
                last_q = start;
            }
        }
        let Some(y0) = first_q else {
            return false;
        };
        let y1 = (last_q + band_h).min(crop_bgr.height() as usize);
        if y1 <= y0 {
            return false;
        }
        let Ok(band_bgr) = crop_roi(
            &crop_bgr,
            RefRect::new(0, y0 as u32, crop_bgr.width(), (y1 - y0) as u32),
        ) else {
            return false;
        };
        let band_gray = GrayImage::from_bgr(&band_bgr);
        let gdata = band_gray.data();
        let bright_px = gdata.iter().filter(|&&v| v >= 165).count();
        if bright_px < 20 {
            return false;
        }
        let contrast = percentile_u8_slice(gdata, 98.0) - percentile_u8_slice(gdata, 20.0);
        contrast >= 65.0
    }

    /// Locate the bottom-right `[Z]` quick-eat keycap center in canonical `1280×720` coordinates.
    ///
    /// Runs 3-channel BGR ZNCC (`>= 0.80`) directly across `FOOD_KEY_SEARCH_ROI` followed by
    /// normalized BGR SQDIFF similarity (`>= 0.78`) against the embedded `food_z_key.png` template
    /// (with vertical scale variants `0.90` / `1.06`), avoiding grayscale false peaks or 1 px
    /// chroma-peak shifts masking the real `[Z]` keycap.
    pub fn locate_z_keycap(&self, view: &FrameView<'_>) -> Option<RefPoint> {
        let f720 = view.frame_720();
        let mut best_hit: Option<(f64, RefPoint)> = None;
        for tpl_bgr in &self.z_key_tpls {
            if FOOD_KEY_SEARCH_ROI.w < tpl_bgr.width() || FOOD_KEY_SEARCH_ROI.h < tpl_bgr.height() {
                continue;
            }
            let Ok(m) = match_template_ncc(f720, FOOD_KEY_SEARCH_ROI, tpl_bgr) else {
                continue;
            };
            if m.score < FOOD_Z_KEY_CC_THRESHOLD {
                continue;
            }
            let sim = eval_bgr_sqdiff_similarity_at(f720, m.x, m.y, tpl_bgr);
            if sim >= FOOD_Z_KEY_SQ_THRESHOLD {
                let score = m.score + sim;
                let center = RefPoint::new(
                    m.x + tpl_bgr.width() / 2,
                    m.y + tpl_bgr.height() / 2,
                );
                if best_hit.is_none_or(|(bs, _)| score > bs) {
                    best_hit = Some((score, center));
                }
                continue;
            }

            // Fallback when a high-contrast/scaled-luminance decoy inside `FOOD_KEY_SEARCH_ROI`
            // reached `ZNCC >= FOOD_Z_KEY_CC_THRESHOLD` yet failed `SQDIFF`: evaluate offsets
            // passing `SQDIFF` first and verify 3-channel `ZNCC` so a contrast decoy never hides
            // the genuine `[Z]` keycap.
            let max_x = FOOD_KEY_SEARCH_ROI.x + FOOD_KEY_SEARCH_ROI.w - tpl_bgr.width();
            let max_y = FOOD_KEY_SEARCH_ROI.y + FOOD_KEY_SEARCH_ROI.h - tpl_bgr.height();
            for y in FOOD_KEY_SEARCH_ROI.y..=max_y {
                for x in FOOD_KEY_SEARCH_ROI.x..=max_x {
                    let sq = eval_bgr_sqdiff_similarity_at(f720, x, y, tpl_bgr);
                    if sq < FOOD_Z_KEY_SQ_THRESHOLD {
                        continue;
                    }
                    let patch_roi = RefRect::new(x, y, tpl_bgr.width(), tpl_bgr.height());
                    let Ok(pm) = match_template_ncc(f720, patch_roi, tpl_bgr) else {
                        continue;
                    };
                    if pm.score >= FOOD_Z_KEY_CC_THRESHOLD {
                        let score = pm.score + sq;
                        let center = RefPoint::new(
                            x + tpl_bgr.width() / 2,
                            y + tpl_bgr.height() / 2,
                        );
                        if best_hit.is_none_or(|(bs, _)| score > bs) {
                            best_hit = Some((score, center));
                        }
                    }
                }
            }
        }
        best_hit.map(|(_, pt)| pt)
    }

    /// Return `true` when the bottom-right `[Z]` quick-eat keycap HUD widget is visible.
    pub fn is_food_hud_visible(&self, view: &FrameView<'_>) -> bool {
        self.locate_z_keycap(view).is_some()
    }

    /// Grayscale ZNCC score against the crossed spoon-and-fork empty food slot placeholder above
    /// the located `[Z]` keycap.
    pub fn empty_slot_score_above(&self, view: &FrameView<'_>, key_xy: RefPoint) -> f64 {
        let f720 = view.frame_720();
        let left = key_xy.x.saturating_sub(33);
        let right = key_xy.x.saturating_add(33).min(f720.width());
        let top = key_xy.y.saturating_sub(54);
        let bottom = key_xy.y.saturating_sub(4).min(f720.height());
        if right <= left || bottom <= top {
            return 0.0;
        }
        let slot_roi = RefRect::new(left, top, right - left, bottom - top);
        let Ok(crop_bgr) = crop_roi(f720, slot_roi) else {
            return 0.0;
        };
        let crop_gray = GrayImage::from_bgr(&crop_bgr);
        let full_roi = RefRect::new(0, 0, crop_gray.width(), crop_gray.height());
        let mut best = 0.0_f64;
        for tpl in &self.empty_tpls {
            if crop_gray.width() < tpl.width() || crop_gray.height() < tpl.height() {
                continue;
            }
            if let Ok(m) = match_template_gray_ncc(&crop_gray, full_roi, tpl) {
                if m.score > best {
                    best = m.score;
                }
            }
        }
        best
    }

    /// Grayscale ZNCC score against the crossed spoon-and-fork empty food slot placeholder.
    ///
    /// Enforces `[Z]` keycap visibility first: returns `0.0` when `[Z]` is not visible so hidden
    /// or occluded HUD frames are never misclassified.
    pub fn empty_slot_score(&self, view: &FrameView<'_>) -> f64 {
        let Some(key_xy) = self.locate_z_keycap(view) else {
            return 0.0;
        };
        self.empty_slot_score_above(view, key_xy)
    }

    /// Return `true` when the bottom-right `[Z]` keycap is visible AND the quick-eat food slot
    /// displays the crossed spoon-and-fork empty placeholder icon.
    pub fn is_food_slot_empty(&self, view: &FrameView<'_>) -> bool {
        let Some(key_xy) = self.locate_z_keycap(view) else {
            return false;
        };
        self.empty_slot_score_above(view, key_xy) >= EMPTY_SLOT_GRAY_CC_THRESHOLD
    }

    /// Return `true` ONLY when the `[Z]` keycap is visibly confirmed AND the slot above it is NOT
    /// the empty placeholder icon.
    ///
    /// Eliminates the false positive where a hidden/occluded HUD (or full-stamina auto-hidden HUD)
    /// scores low against `food_empty.png` and would otherwise be misread as "food is equipped".
    pub fn has_quick_food_available(&self, view: &FrameView<'_>) -> bool {
        let Some(key_xy) = self.locate_z_keycap(view) else {
            return false;
        };
        self.empty_slot_score_above(view, key_xy) < EMPTY_SLOT_GRAY_CC_THRESHOLD
    }
}

// ===========================================================================
// Unified `FishingFrameReport` (`Serialize`, used by `petit-cli replay`)
// ===========================================================================

/// Optional ONNX model summary attached to [`FishingFrameReport`] when fishing models are loaded.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FishingModelSummary {
    pub mode: String,
    pub water_px: usize,
    pub white_line_px: Option<usize>,
    pub soil_px: Option<usize>,
    pub pier_px: Option<usize>,
    pub pier_obstacle: Option<PierObstacle>,
    pub fish_count: usize,
    pub gold_fish_count: usize,
    pub nearest_fish_xy: Option<[f64; 2]>,
    pub bobber_xy: Option<RefPoint>,
    pub bobber_ripple: Option<bool>,
    pub reticle_cls: Option<ReticleClassification>,
    pub water_lighting: Option<WaterLighting>,
}

/// Unified serializable per-frame fishing vision report combining template/CV detectors
/// (HUD, rod, bite, reticle, red line, dialogue, stamina) and optional ONNX model summaries.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FishingFrameReport {
    pub tool_visible: bool,
    pub rod_equipped: bool,
    pub rod_active: bool,
    pub sprinting: bool,
    pub wheel_rod_slot: Option<RefPoint>,
    pub wheel_rod_highlighted: bool,
    pub bite: Option<BiteHit>,
    pub reticle_template: Option<ReticleTemplateHit>,
    pub red_line: Option<RedLineHit>,
    pub dialogue: Option<DialogueHit>,
    pub overworld_interact_f: bool,
    pub zero_hunger: bool,
    pub no_stamina_icon: bool,
    pub center_toast_pill: bool,
    #[serde(default)]
    pub food_hud_visible: bool,
    pub food_slot_empty: bool,
    #[serde(default)]
    pub food_ui_blocked: bool,
    pub models: Option<FishingModelSummary>,
}

/// Convenience bundle combining `FishingVision`, `DialogueDetector`, and `StaminaVision`.
pub struct FishingVisionBundle {
    pub fishing: FishingVision,
    pub dialogue: DialogueDetector,
    pub stamina: StaminaVision,
}

impl FishingVisionBundle {
    pub fn new() -> Result<Self, VisionError> {
        Ok(Self {
            fishing: FishingVision::new()?,
            dialogue: DialogueDetector::new()?,
            stamina: StaminaVision::new()?,
        })
    }

    /// Run all pure-Rust template & CV detectors on one `FrameView`, attaching optional
    /// model-derived `FishingModelSummary`.
    pub fn inspect_frame(
        &self,
        view: &FrameView<'_>,
        bg_model: Option<&mut ReelBackgroundModel>,
        line_lock: Option<&mut RoundLineLock>,
        models: Option<FishingModelSummary>,
    ) -> FishingFrameReport {
        let tool_visible = self.fishing.is_tool_visible(view);
        let rod_equipped = self.fishing.is_fishing_rod_equipped(view);
        let rod_active = self.fishing.is_fishing_rod_active(view);
        let sprinting = self.fishing.is_sprinting(view);
        let wheel_rod_slot = self.fishing.find_wheel_rod_slot(view);
        let wheel_rod_highlighted = wheel_rod_slot
            .map(|pt| self.fishing.is_wheel_slot_highlighted(view, pt))
            .unwrap_or(false);
        let bite = self.fishing.detect_bite(view);
        let reticle_template = self.fishing.detect_cast_reticle_template(view);
        let red_line = self.fishing.detect_red_line(view, bg_model, line_lock);
        let dialogue = self.dialogue.detect_dialogue(view);
        let overworld_interact_f = self.dialogue.has_overworld_interact_f(view);
        let zero_hunger = self.stamina.is_zero_hunger(view);
        let no_stamina_icon = self.stamina.has_no_stamina_icon(view);
        let center_toast_pill = self.stamina.has_center_toast_pill(view);
        let food_hud_visible = self.stamina.is_food_hud_visible(view);
        let food_slot_empty = self.stamina.is_food_slot_empty(view);
        let food_ui_blocked = self.stamina.is_food_ui_blocked(view);

        FishingFrameReport {
            tool_visible,
            rod_equipped,
            rod_active,
            sprinting,
            wheel_rod_slot,
            wheel_rod_highlighted,
            bite,
            reticle_template,
            red_line,
            dialogue,
            overworld_interact_f,
            zero_hunger,
            no_stamina_icon,
            center_toast_pill,
            food_hud_visible,
            food_slot_empty,
            food_ui_blocked,
            models,
        }
    }
}

//! Comprehensive offline unit tests for Stage 2 fishing AI decoders & vision detectors.
//!
//! Strictly self-contained (zero external paths, zero `.onnx` files, cross-platform macOS/Windows).

use crate::game::{RefPoint, RefRect, REF_HEIGHT, REF_WIDTH, UID_MASK_REF_RECT};
use crate::platform::Frame;
use crate::tasks::fishing::ai::{
    analyze_pier_obstacle, classify_water_lighting, crop_bgr_replicate, decode_coastal_seg_output,
    decode_fish_det_output, decode_inland_seg_output, decode_reticle_output,
    extract_soil_guided_white_line, gate_cv_components_by_neural_seed, letterbox_bgr,
    merge_fish_detections, normalize_water_for_fish_det, preprocess_coastal_seg,
    preprocess_fish_det, preprocess_inland_seg, preprocess_reticle_cls, CoastalSegOptions,
    FishDetOptions, FishDetection, InlandSegOptions, PierObstacle, ReticleClass,
    FISH_DUAL_PASS_DEDUP_RADIUS_PX, FISH_LETTERBOX_PAD_VAL,
};
use crate::tasks::fishing::vision::{
    DialogueDetector, DialogueKind, FishingVision, FishingVisionBundle, ReelBackgroundModel,
    ReticleTemplateKind, RoundLineLock, StaminaVision, ARROW_ROI, BUBBLE_INTERIOR_ROI,
    DIALOGUE_INTERACT_F_ROI, DOTS_ROI, FOOD_SLOT_ROI, HUNGER_ZERO_ROI, LOW_STAMINA_TOAST_ROI,
    QUOTE_ROI, RED_LINE_ROI, ROD_ACTION_ACTIVE_ROI, ROD_ACTION_ROI, TOOL_TAB_ROI,
};
use crate::vision::cv::{
    load_template_bgr_bytes, load_template_gray_bytes, load_template_rgba_bytes,
    mask_uid_in_720_bgr, BgrImage, FrameView,
};
use crate::vision::onnx_pool::TensorOutput;
use std::f64::consts::PI;
use std::time::{Duration, Instant};

fn make_frame_720(img: &BgrImage) -> Frame {
    Frame {
        seq: 1,
        captured_at: Instant::now(),
        captured_at_reliable: true,
        system_relative_time_100ns: Some(1_000_000),
        geometry_epoch: 1,
        width: img.width(),
        height: img.height(),
        bgr: img.data().to_vec(),
    }
}

fn paste_bgr(dst: &mut BgrImage, src: &BgrImage, ox: u32, oy: u32) {
    for y in 0..src.height() {
        for x in 0..src.width() {
            if let Some(px) = src.pixel(x, y) {
                dst.set_pixel(ox + x, oy + y, px);
            }
        }
    }
}

fn paste_rgba_masked(dst: &mut BgrImage, tpl: &crate::vision::cv::RgbaTemplate, ox: u32, oy: u32) {
    let tw = tpl.width() as usize;
    for y in 0..tpl.height() {
        for x in 0..tpl.width() {
            if tpl.mask[(y as usize) * tw + (x as usize)] != 0 {
                if let Some(px) = tpl.bgr.pixel(x, y) {
                    dst.set_pixel(ox + x, oy + y, px);
                }
            }
        }
    }
}

fn fill_rect_bgr(img: &mut BgrImage, rect: RefRect, color: [u8; 3]) {
    let x1 = rect.x.saturating_add(rect.w).min(img.width());
    let y1 = rect.y.saturating_add(rect.h).min(img.height());
    for y in rect.y..y1 {
        for x in rect.x..x1 {
            img.set_pixel(x, y, color);
        }
    }
}

fn draw_line_bgr(img: &mut BgrImage, x0: i32, y0: i32, x1: i32, y1: i32, color: [u8; 3], half_thick: i32) {
    let steps = (x1 - x0).abs().max((y1 - y0).abs()).max(1);
    for i in 0..=steps {
        let t = (i as f64) / (steps as f64);
        let cx = (x0 as f64 + (x1 - x0) as f64 * t).round() as i32;
        let cy = (y0 as f64 + (y1 - y0) as f64 * t).round() as i32;
        for dy in -half_thick..=half_thick {
            for dx in -half_thick..=half_thick {
                let px = cx + dx;
                let py = cy + dy;
                if px >= 0 && py >= 0 && (px as u32) < img.width() && (py as u32) < img.height() {
                    img.set_pixel(px as u32, py as u32, color);
                }
            }
        }
    }
}

// ===========================================================================
// 1. All 16 Embedded Templates Decode Cleanly
// ===========================================================================

#[test]
fn all_16_embedded_fishing_templates_decode_cleanly() {
    let templates: [(&str, &[u8], u32, u32); 16] = [
        ("bite_icon.png", include_bytes!("../../../../assets/templates/fishing/bite_icon.png"), 21, 22),
        ("cast_bobber_hit.png", include_bytes!("../../../../assets/templates/fishing/cast_bobber_hit.png"), 30, 36),
        ("cast_bobber_miss.png", include_bytes!("../../../../assets/templates/fishing/cast_bobber_miss.png"), 30, 36),
        ("rod_action_icon.png", include_bytes!("../../../../assets/templates/fishing/rod_action_icon.png"), 43, 55),
        ("tool_tab.png", include_bytes!("../../../../assets/templates/fishing/tool_tab.png"), 40, 29),
        ("wheel_rod_icon.png", include_bytes!("../../../../assets/templates/fishing/wheel_rod_icon.png"), 40, 41),
        ("bubble_quote.png", include_bytes!("../../../../assets/templates/fishing/bubble_quote.png"), 28, 19),
        ("continue_cream.png", include_bytes!("../../../../assets/templates/fishing/continue_cream.png"), 22, 15),
        ("continue_dots.png", include_bytes!("../../../../assets/templates/fishing/continue_dots.png"), 46, 16),
        ("continue_gold.png", include_bytes!("../../../../assets/templates/fishing/continue_gold.png"), 22, 15),
        ("interact_f.png", include_bytes!("../../../../assets/templates/fishing/interact_f.png"), 17, 14),
        ("food_no_stamina.png", include_bytes!("../../../../assets/templates/fishing/food_no_stamina.png"), 66, 24),
        ("food_zero_mask.png", include_bytes!("../../../../assets/templates/fishing/food_zero_mask.png"), 15, 20),
        ("food_empty.png", include_bytes!("../../../../assets/templates/fishing/food_empty.png"), 33, 30),
        ("food_z_key.png", include_bytes!("../../../../assets/templates/fishing/food_z_key.png"), 23, 19),
        ("food_ui_blocked.png", include_bytes!("../../../../assets/templates/fishing/food_ui_blocked.png"), 182, 27),
    ];

    for (name, bytes, exp_w, exp_h) in templates {
        let img = load_template_bgr_bytes(bytes)
            .unwrap_or_else(|e| panic!("failed to decode embedded {name}: {e}"));
        assert_eq!((img.width(), img.height()), (exp_w, exp_h), "unexpected size for {name}");
    }

    // Verify all 3 vision bundles initialize cleanly from embedded bytes.
    let bundle = FishingVisionBundle::new().expect("FishingVisionBundle::new()");
    let empty_img = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [40, 60, 80]).unwrap();
    let frame = make_frame_720(&empty_img);
    let view = FrameView::new(&frame).unwrap();
    let report = bundle.inspect_frame(&view, None, None, None);
    assert!(!report.tool_visible);
    assert!(!report.rod_equipped);
    assert!(!report.rod_active);
    assert!(report.bite.is_none());
    assert!(report.dialogue.is_none());
    assert!(!report.zero_hunger);
    assert!(!report.no_stamina_icon);
    assert!(!report.food_hud_visible);
    assert!(!report.food_slot_empty);
    assert!(!report.food_ui_blocked);
}

// ===========================================================================
// 2. 4-Model Pure Preprocessors & Decoders
// ===========================================================================

#[test]
fn inland_seg_decoder_softmax_morphology_soil_guided_refinement_and_gating() {
    // 1. Preprocess shape & normalization check.
    let mut bgr = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [55, 85, 115]).unwrap();
    let tensor = preprocess_inland_seg(&bgr).unwrap();
    assert_eq!(tensor.len(), 3 * 288 * 480);
    // R = 115/255, G = 85/255, B = 55/255
    assert!((tensor[0] - 115.0 / 255.0).abs() < 0.01);
    assert!((tensor[288 * 480] - 85.0 / 255.0).abs() < 0.01);
    assert!((tensor[2 * 288 * 480] - 55.0 / 255.0).abs() < 0.01);

    // 2. Synthetic soil road + bright thin white ribbon in BGR (y=240..440, x=240..540;
    //    ribbon along x=360..374, y=260..420), plus water region on the right (x=760..1120).
    for y in 220..460 {
        for x in 200..560 {
            bgr.set_pixel(x, y, [50, 75, 110]); // warm brown tilled soil
        }
    }
    for y in 250..430 {
        for x in 364..376 {
            bgr.set_pixel(x, y, [235, 240, 242]); // bright low-sat white ribbon
        }
    }

    // Build synthetic [1, 4, 36, 60] logits:
    // - class 1 (white_line): partial neural seed at upper half of ribbon (y=250..320)
    // - class 2 (water): right block + isolated 1-pixel noise speck (must be removed by 3x3 open)
    // - class 3 (soil): roadbed covering both ribbon halves (overlapping water edge to test water exclusion)
    let (oh, ow) = (36usize, 60usize);
    let hw = oh * ow;
    let mut data = vec![0.0_f32; 4 * hw];
    for p in 0..hw {
        data[p] = 4.0; // default bg
    }
    // Isolated 1-px water speck at (2, 2) -> should vanish after 3x3 ellipse open.
    data[2 * hw + 2 * ow + 2] = 10.0;

    for y in 11..23 {
        for x in 9..26 {
            data[3 * hw + y * ow + x] = 9.0; // soil roadbed
        }
    }
    // Neural white-line seed covering upper portion of ribbon
    for y in 12..17 {
        for x in 17..18 {
            data[hw + y * ow + x] = 10.0;
        }
    }
    // Water block on the right (partially overlapping soil x=24..26)
    for y in 10..26 {
        for x in 24..50 {
            data[2 * hw + y * ow + x] = 12.0;
        }
    }

    let out = TensorOutput::from_raw(
        "inland_seg",
        vec![1, 4, oh as i64, ow as i64],
        data,
        Duration::from_millis(5),
    )
    .unwrap();

    // Decode without CV refinement first to verify neural counts & water/soil exclusion.
    let res_nn = decode_inland_seg_output(
        &out,
        &bgr,
        InlandSegOptions {
            refine_white_line_cv: false,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!((res_nn.width, res_nn.height), (REF_WIDTH, REF_HEIGHT));
    assert!(res_nn.water_px > 50_000);
    assert!(res_nn.white_line_px > 500);
    let soil_nn = res_nn.soil_mask.as_ref().expect("4-class soil mask");
    // Isolated speck at top-left (x≈45, y≈45) must be eliminated by 3x3 ellipse opening.
    assert_eq!(res_nn.water_mask[45 * (REF_WIDTH as usize) + 45], 0);
    // Soil must never overlap water.
    for i in 0..soil_nn.len() {
        assert!(!(soil_nn[i] > 0 && res_nn.water_mask[i] > 0));
    }

    // Soil-guided CV extraction should recover the full ribbon including the lower half!
    let wl_cv = extract_soil_guided_white_line(
        &bgr,
        soil_nn,
        Some(&res_nn.water_mask),
        Some(&res_nn.white_line_mask),
    )
    .unwrap();
    let lower_ribbon_px = (360..410usize)
        .filter(|&y| wl_cv[y * (REF_WIDTH as usize) + 370] > 0)
        .count();
    assert!(
        lower_ribbon_px >= 30,
        "soil-guided white line should recover lower ribbon pixels, got {lower_ribbon_px}"
    );

    // Full decode with CV refinement must expand white_line_px beyond neural-only seed.
    let res_refined = decode_inland_seg_output(&out, &bgr, InlandSegOptions::default()).unwrap();
    assert!(
        res_refined.white_line_px > res_nn.white_line_px + 500,
        "expected CV refinement to extend white_line_px ({} vs {})",
        res_refined.white_line_px,
        res_nn.white_line_px
    );
    // Refined white line must still have zero overlap with water.
    for i in 0..res_refined.white_line_mask.len() {
        assert!(!(res_refined.white_line_mask[i] > 0 && res_refined.water_mask[i] > 0));
    }

    // Neural-seed gating must keep the component near seed and drop a far standalone island.
    let mut cv_with_island = wl_cv.clone();
    for y in 520..560usize {
        for x in 100..112usize {
            cv_with_island[y * (REF_WIDTH as usize) + x] = 255;
        }
    }
    let gated = gate_cv_components_by_neural_seed(
        &cv_with_island,
        &res_nn.white_line_mask,
        REF_WIDTH,
        REF_HEIGHT,
    )
    .unwrap();
    assert_eq!(
        gated[540 * (REF_WIDTH as usize) + 106],
        0,
        "far standalone CV island must be rejected by neural-seed gate"
    );
    assert_ne!(
        gated[380 * (REF_WIDTH as usize) + 370],
        0,
        "ribbon connected to neural seed halo must be kept"
    );
}

#[test]
fn coastal_seg_decoder_and_pier_obstacle_analysis() {
    let bgr = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [180, 140, 40]).unwrap();
    let tensor = preprocess_coastal_seg(&bgr).unwrap();
    assert_eq!(tensor.len(), 3 * 192 * 320);

    // [1, 3, 24, 40] logits: ocean on left, big wooden pier centered ahead.
    let (oh, ow) = (24usize, 40usize);
    let hw = oh * ow;
    let mut data = vec![0.0_f32; 3 * hw];
    for p in 0..hw {
        data[p] = 5.0; // other
    }
    for y in 0..oh {
        for x in 0..14 {
            data[hw + y * ow + x] = 10.0; // ocean
        }
    }
    for y in 4..15 {
        for x in 14..28 {
            data[2 * hw + y * ow + x] = 10.0; // central wooden pier ahead
        }
    }
    // Isolated 1-px pier speck at (1, 38) -> stripped by 3x3 ellipse open.
    data[2 * hw + ow + 38] = 12.0;

    let out = TensorOutput::from_raw(
        "coastal_seg",
        vec![1, 3, oh as i64, ow as i64],
        data,
        Duration::from_millis(3),
    )
    .unwrap();
    let seg = decode_coastal_seg_output(&out, REF_WIDTH, REF_HEIGHT, CoastalSegOptions::default())
        .unwrap();
    assert!(seg.ocean_px > 200_000);
    assert!(seg.pier_px > 50_000);
    assert_eq!(seg.pier_mask[40 * (REF_WIDTH as usize) + 1220], 0);

    let obs = analyze_pier_obstacle(&seg.pier_mask, REF_WIDTH, REF_HEIGHT, 16_000);
    match obs {
        PierObstacle::Detected {
            ahead_px,
            blocking_center,
            triggers_bypass,
            pier_left_x,
            pier_right_x,
            pier_top_y,
            pier_bottom_y,
            ..
        } => {
            assert!(ahead_px >= 16_000);
            assert!(blocking_center);
            assert!(triggers_bypass);
            assert!(pier_left_x < pier_right_x);
            assert!(pier_top_y < pier_bottom_y);
        }
        other => panic!("expected PierObstacle::Detected, got {other:?}"),
    }

    // Small pier (< 4000 px) -> Absent.
    let mut tiny_pier = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    for y in 100..150usize {
        for x in 100..150usize {
            tiny_pier[y * (REF_WIDTH as usize) + x] = 255; // 2500 px
        }
    }
    assert_eq!(
        analyze_pier_obstacle(&tiny_pier, REF_WIDTH, REF_HEIGHT, 16_000),
        PierObstacle::Absent { total_px: 2500 }
    );
}

#[test]
fn fish_det_decoder_transpose_nms_filters_and_sunset_normalization() {
    let bgr = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [30, 80, 120]).unwrap();
    let (canvas, lb) = letterbox_bgr(&bgr, 640, 384, FISH_LETTERBOX_PAD_VAL).unwrap();
    assert_eq!((canvas.width(), canvas.height()), (640, 384));
    assert!((lb.scale - 0.5).abs() < 1e-6);
    assert_eq!((lb.pad_x, lb.pad_y), (0, 12));
    // Top letterbox border row must equal pad_val 114.
    assert_eq!(canvas.pixel(100, 0), Some([114, 114, 114]));
    let (tensor, lb2) = preprocess_fish_det(&bgr).unwrap();
    assert_eq!(tensor.len(), 3 * 384 * 640);
    assert_eq!(lb2, lb);

    // 5 raw detections in letterbox space (640x384, pad_y=12, scale=0.5):
    // #0: regular fish at 720p (600, 320), box 60x40, conf=0.80 -> KEEP (nearest to player 640,420)
    // #1: overlapping duplicate of #0 at (604, 322), conf=0.65 -> SUPPRESSED by NMS
    // #2: gold fish at 720p (300, 300), box 50x36, conf=0.72 -> KEEP (farther)
    // #3: fish inside exclude_xy ellipse around (800, 320) -> FILTERED
    // #4: fish far from water_mask at (1050, 320) -> FILTERED by distance_transform_l2_3x3
    // #5: gold fish below conf_gold (0.31 < 0.35) -> FILTERED
    let rows: [[f32; 6]; 6] = [
        [300.0, 172.0, 30.0, 20.0, 0.80, 0.05], // 720p (600, 320)
        [302.0, 173.0, 30.0, 20.0, 0.65, 0.05], // dup of #0
        [150.0, 162.0, 25.0, 18.0, 0.10, 0.72], // 720p (300, 300) gold
        [400.0, 172.0, 24.0, 18.0, 0.90, 0.05], // 720p (800, 320) excluded
        [525.0, 172.0, 24.0, 18.0, 0.88, 0.05], // 720p (1050, 320) far from water
        [200.0, 172.0, 24.0, 18.0, 0.10, 0.31], // gold below 0.35
    ];

    // Layout A: [1, N, 6]
    let flat_n6: Vec<f32> = rows.iter().flat_map(|r| r.iter().copied()).collect();
    let out_n6 = TensorOutput::from_raw("fish_det", vec![1, 6, 6], flat_n6.clone(), Duration::ZERO).unwrap();

    // Layout B: [1, 6, N] with N=7 (add dummy zero row so d0 < d1 triggers transpose!)
    let mut rows7 = rows.to_vec();
    rows7.push([10.0, 10.0, 4.0, 4.0, 0.01, 0.01]);
    let n7 = rows7.len();
    let mut flat_6n = vec![0.0_f32; 6 * n7];
    for (r_idx, r) in rows7.iter().enumerate() {
        for c in 0..6 {
            flat_6n[c * n7 + r_idx] = r[c];
        }
    }
    let out_6n = TensorOutput::from_raw("fish_det", vec![1, 6, n7 as i64], flat_6n, Duration::ZERO).unwrap();

    // Water covers x=150..900, y=150..500 (so x=1050 is 150 px outside water > max_water_dist_px=28).
    let mut water_mask = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    for y in 150..500usize {
        for x in 150..900usize {
            water_mask[y * (REF_WIDTH as usize) + x] = 255;
        }
    }

    let opts = FishDetOptions {
        exclude_xy: Some((810.0, 325.0)),
        water_mask: Some(&water_mask),
        max_water_dist_px: Some(28.0),
        ..Default::default()
    };

    let dets_a = decode_fish_det_output(&out_n6, lb, &opts).unwrap();
    let dets_b = decode_fish_det_output(&out_6n, lb, &opts).unwrap();
    assert_eq!(dets_a, dets_b, "[1, 6, N] and [1, N, 6] layouts must decode identically");
    assert_eq!(dets_a.len(), 2, "expected 2 surviving fish, got {dets_a:?}");
    assert!(!dets_a[0].is_gold);
    assert!((dets_a[0].cx - 600.0).abs() <= 1.0);
    assert!((dets_a[0].cy - 320.0).abs() <= 1.0);
    assert!(dets_a[1].is_gold);
    assert!((dets_a[1].cx - 300.0).abs() <= 1.0);
    assert!(dets_a[0].dist_to_player < dets_a[1].dist_to_player);

    // Custom tight bobber-icon exclusion (`28×24 px`, reproducing `476_1.png`):
    // reticle at (752, 295) must exclude a false bobber hit at (760, 296) (`8 px <= 28 px`)
    // while preserving the real fish shadow at (786, 297) (`34 px > 28 px`, which the old
    // player-sprite `78×54 px` ellipse wrongly erased!).
    let tight_rows: [[f32; 6]; 2] = [
        [380.0, 160.0, 14.0, 14.0, 0.70, 0.05], // 720p (760, 296) -> inside 28x24
        [393.0, 160.5, 24.0, 18.0, 0.85, 0.05], // 720p (786, 297) -> 34 px away, MUST KEEP
    ];
    let tight_flat: Vec<f32> = tight_rows.iter().flat_map(|r| r.iter().copied()).collect();
    let tight_out = TensorOutput::from_raw("fish_det", vec![1, 2, 6], tight_flat, Duration::ZERO).unwrap();
    let tight_opts = FishDetOptions {
        exclude_xy: Some((752.0, 295.0)),
        exclude_rx: 28.0,
        exclude_ry: 24.0,
        water_mask: Some(&water_mask),
        max_water_dist_px: Some(28.0),
        ..Default::default()
    };
    let tight_dets = decode_fish_det_output(&tight_out, lb, &tight_opts).unwrap();
    assert_eq!(tight_dets.len(), 1, "tight 28x24 bobber exclusion must keep fish at 34 px: {tight_dets:?}");
    assert!((tight_dets[0].cx - 786.0).abs() <= 1.0);
    assert!((tight_dets[0].cy - 297.0).abs() <= 1.0);

    // Sunset & dim-night water lighting classification + normalization + 38 px dedup merge.
    let sunset_bgr = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [45, 95, 140]).unwrap();
    let light_sunset = classify_water_lighting(&sunset_bgr, Some(&water_mask));
    assert!(light_sunset.is_warm_sunset);
    assert!(!light_sunset.is_dim_night);
    let norm_sunset = normalize_water_for_fish_det(&sunset_bgr, true);
    let npx = norm_sunset.pixel(400, 300).unwrap();
    assert!(npx[0] > sunset_bgr.pixel(400, 300).unwrap()[0], "blue channel boosted toward cyan-teal");

    let night_bgr = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [40, 45, 35]).unwrap();
    let light_night = classify_water_lighting(&night_bgr, Some(&water_mask));
    assert!(light_night.is_dim_night);

    let merged = merge_fish_detections(
        dets_a.clone(),
        vec![
            FishDetection {
                cx: 615.0,
                cy: 325.0,
                box_rect: [585, 305, 60, 40],
                area_px: 1320,
                confidence: 0.92, // higher confidence within 38 px of (600, 320) -> replaces
                is_gold: false,
                dist_to_player: 100.0,
            },
            FishDetection {
                cx: 450.0,
                cy: 360.0,
                box_rect: [430, 345, 40, 30],
                area_px: 660,
                confidence: 0.60, // distinct fish -> appended
                is_gold: false,
                dist_to_player: 200.0,
            },
        ],
        FISH_DUAL_PASS_DEDUP_RADIUS_PX,
    );
    assert_eq!(merged.len(), 3);
    assert!((merged[0].confidence - 0.92).abs() < 1e-4);
}

#[test]
fn reticle_cls_preprocess_replicate_crop_and_4class_softmax() {
    let mut bgr = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [10, 20, 30]).unwrap();
    bgr.set_pixel(0, 0, [200, 150, 100]);
    let crop = crop_bgr_replicate(&bgr, 0, 0, 192, 144).unwrap();
    assert_eq!((crop.width(), crop.height()), (192, 144));
    // Top-left padded pixels replicate (0, 0).
    assert_eq!(crop.pixel(0, 0), Some([200, 150, 100]));

    let tensor = preprocess_reticle_cls(&bgr, 640, 360).unwrap();
    assert_eq!(tensor.len(), 3 * 96 * 96);

    for (idx, expected_cls) in ReticleClass::ALL.iter().enumerate() {
        let mut logits = vec![-1.0_f32; 4];
        logits[idx] = 5.0;
        let out = TensorOutput::from_raw("reticle_cls", vec![1, 4], logits, Duration::ZERO).unwrap();
        let res = decode_reticle_output(&out).unwrap();
        assert_eq!(res.label, *expected_cls);
        assert!(res.confidence > 0.95);
        let sum: f32 = res.probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);
    }

    // 1D `[4]` shape is also explicitly supported.
    let out_1d =
        TensorOutput::from_raw("reticle_cls", vec![4], vec![-1.0, -1.0, 4.0, -1.0], Duration::ZERO)
            .unwrap();
    assert_eq!(decode_reticle_output(&out_1d).unwrap().label, ReticleClass::Solid);
}

#[test]
fn reticle_cls_rejects_invalid_shapes_and_non_finite_logits() {
    use crate::vision::VisionError;
    // Reject wrong shapes instead of silently slicing the first 4 elements.
    let bad_shapes: &[(&[i64], Vec<f32>)] = &[
        (&[2, 4], vec![0.0; 8]),
        (&[1, 5], vec![0.0; 5]),
        (&[1, 3], vec![0.0; 3]),
        (&[4, 1], vec![0.0; 4]),
        (&[1, 4, 1], vec![0.0; 4]),
        (&[], vec![0.0; 4]),
    ];
    for (shape, data) in bad_shapes {
        let out = TensorOutput {
            shape: shape.to_vec(),
            data: data.clone(),
            elapsed: Duration::ZERO,
        };
        let err = decode_reticle_output(&out).expect_err("invalid shape must be rejected");
        assert!(
            matches!(err, VisionError::Ort { model: "reticle_cls", .. }),
            "expected VisionError::Ort for shape {shape:?}, got {err:?}"
        );
    }

    // Reject mismatched data lengths even with valid shape metadata.
    for bad_len in [3usize, 5usize] {
        let out = TensorOutput {
            shape: vec![1, 4],
            data: vec![0.0; bad_len],
            elapsed: Duration::ZERO,
        };
        assert!(matches!(
            decode_reticle_output(&out),
            Err(VisionError::Ort {
                model: "reticle_cls",
                ..
            })
        ));
    }

    // Reject NaN, +Inf, and -Inf logits.
    for bad_val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for pos in 0..4 {
            let mut logits = vec![0.1_f32; 4];
            logits[pos] = bad_val;
            let out =
                TensorOutput::from_raw("reticle_cls", vec![1, 4], logits, Duration::ZERO).unwrap();
            let err = decode_reticle_output(&out)
                .expect_err("non-finite reticle_cls logit must be rejected");
            assert!(
                matches!(err, VisionError::Ort { model: "reticle_cls", .. }),
                "expected VisionError::Ort for bad_val={bad_val} at pos={pos}, got {err:?}"
            );
        }
    }
}

// ===========================================================================
// 3. FishingVision Detectors + Sunna M3 UID Mask Consistency
// ===========================================================================

#[test]
fn sunna_m3_rod_action_and_sprint_scores_are_strictly_identical_with_or_without_uid_mask() {
    let vision = FishingVision::new().unwrap();
    let rod_tpl = load_template_gray_bytes(include_bytes!(
        "../../../../assets/templates/fishing/rod_action_icon.png"
    ))
    .unwrap();

    // Helper: draw white rod icon silhouette at (ox, oy) and inject bright noisy UID pixels
    // across the entire UID_MASK_REF_RECT (1120, 692, 160x28).
    let paint_rod_and_uid = |ox: u32, oy: u32, with_rod: bool, with_sprint_glow: bool| -> BgrImage {
        let mut img = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [30, 50, 70]).unwrap();
        if with_rod {
            for y in 0..rod_tpl.height() {
                for x in 0..rod_tpl.width() {
                    if rod_tpl.pixel(x, y).unwrap_or(0) > 128 {
                        img.set_pixel(ox + x, oy + y, [245, 245, 245]);
                    }
                }
            }
        }
        if with_sprint_glow {
            fill_rect_bgr(&mut img, RefRect::new(1210, 660, 28, 28), [40, 200, 240]);
        }
        // Paint intense bright white & gold fake UID glyphs inside UID_MASK_REF_RECT!
        for y in UID_MASK_REF_RECT.y..(UID_MASK_REF_RECT.y + UID_MASK_REF_RECT.h) {
            for x in UID_MASK_REF_RECT.x..(UID_MASK_REF_RECT.x + UID_MASK_REF_RECT.w) {
                let color = if (x + y) % 2 == 0 {
                    [255, 255, 255]
                } else {
                    [30, 210, 250]
                };
                img.set_pixel(x, y, color);
            }
        }
        img
    };

    // Case A: Idle equipped rod (in ROD_ACTION_ROI) + bright UID clutter.
    let live_idle = paint_rod_and_uid(1130, 620, true, false);
    let mut rec_idle = live_idle.clone();
    mask_uid_in_720_bgr(&mut rec_idle);
    let f_live_idle = make_frame_720(&live_idle);
    let f_rec_idle = make_frame_720(&rec_idle);
    let v_live_idle = FrameView::new(&f_live_idle).unwrap();
    let v_rec_idle = FrameView::new(&f_rec_idle).unwrap();

    let s_live_idle = vision.rod_action_score(&v_live_idle, ROD_ACTION_ROI, 195);
    let s_rec_idle = vision.rod_action_score(&v_rec_idle, ROD_ACTION_ROI, 195);
    assert_eq!(s_live_idle.to_bits(), s_rec_idle.to_bits());
    assert!(s_live_idle >= 0.85, "expected strong rod match, got {s_live_idle}");
    assert!(vision.is_fishing_rod_equipped(&v_live_idle));
    assert!(vision.is_fishing_rod_equipped(&v_rec_idle));

    // Case B: Shifted active cast rod (in ROD_ACTION_ACTIVE_ROI, above sprint glow) + sprint glow + bright UID clutter.
    let live_active = paint_rod_and_uid(1200, 602, true, true);
    let mut rec_active = live_active.clone();
    mask_uid_in_720_bgr(&mut rec_active);
    let f_live_active = make_frame_720(&live_active);
    let f_rec_active = make_frame_720(&rec_active);
    let v_live_active = FrameView::new(&f_live_active).unwrap();
    let v_rec_active = FrameView::new(&f_rec_active).unwrap();

    let s_live_act = vision.rod_action_score(&v_live_active, ROD_ACTION_ACTIVE_ROI, 195);
    let s_rec_act = vision.rod_action_score(&v_rec_active, ROD_ACTION_ACTIVE_ROI, 195);
    assert_eq!(s_live_act.to_bits(), s_rec_act.to_bits());
    assert!(s_live_act >= 0.85, "expected strong active rod match, got {s_live_act}");
    assert!(vision.is_fishing_rod_active(&v_live_active));
    assert!(vision.is_fishing_rod_active(&v_rec_active));
    assert_eq!(
        vision.is_sprinting(&v_live_active),
        vision.is_sprinting(&v_rec_active)
    );
    assert!(vision.is_sprinting(&v_live_active));

    // Case C: No rod & no sprint glow, ONLY intense UID clutter in bottom-right corner.
    let live_empty = paint_rod_and_uid(1130, 620, false, false);
    let mut rec_empty = live_empty.clone();
    mask_uid_in_720_bgr(&mut rec_empty);
    let f_live_empty = make_frame_720(&live_empty);
    let f_rec_empty = make_frame_720(&rec_empty);
    let v_live_empty = FrameView::new(&f_live_empty).unwrap();
    let v_rec_empty = FrameView::new(&f_rec_empty).unwrap();

    assert_eq!(
        vision.rod_action_score(&v_live_empty, ROD_ACTION_ROI, 195).to_bits(),
        vision.rod_action_score(&v_rec_empty, ROD_ACTION_ROI, 195).to_bits()
    );
    assert_eq!(
        vision.rod_action_score(&v_live_empty, ROD_ACTION_ACTIVE_ROI, 195).to_bits(),
        vision.rod_action_score(&v_rec_empty, ROD_ACTION_ACTIVE_ROI, 195).to_bits()
    );
    assert!(!vision.is_fishing_rod_equipped(&v_live_empty));
    assert!(!vision.is_fishing_rod_active(&v_live_empty));
    assert!(!vision.is_sprinting(&v_live_empty));
    assert!(!vision.is_sprinting(&v_rec_empty));
}

#[test]
fn fishing_vision_tool_tab_wheel_bite_and_cast_reticle_templates() {
    let vision = FishingVision::new().unwrap();

    // 1. Tool tab
    let tab_tpl = load_template_bgr_bytes(include_bytes!(
        "../../../../assets/templates/fishing/tool_tab.png"
    ))
    .unwrap();
    let mut img = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [40, 80, 90]).unwrap();
    paste_bgr(&mut img, &tab_tpl, TOOL_TAB_ROI.x + 20, TOOL_TAB_ROI.y + 20);
    let f = make_frame_720(&img);
    assert!(vision.is_tool_visible(&FrameView::new(&f).unwrap()));

    // 2. Wheel rod slot + golden highlight
    let wheel_tpl = load_template_gray_bytes(include_bytes!(
        "../../../../assets/templates/fishing/wheel_rod_icon.png"
    ))
    .unwrap();
    let mut wheel_img = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [40, 50, 60]).unwrap();
    // Draw bright golden wheel wedge at (640, 220) with dark rod glyph inside.
    fill_rect_bgr(&mut wheel_img, RefRect::new(595, 175, 90, 90), [30, 210, 245]);
    for y in 0..wheel_tpl.height() {
        for x in 0..wheel_tpl.width() {
            if wheel_tpl.pixel(x, y).unwrap_or(0) > 128 {
                wheel_img.set_pixel(620 + x, 200 + y, [40, 45, 50]);
            }
        }
    }
    let wf = make_frame_720(&wheel_img);
    let wv = FrameView::new(&wf).unwrap();
    let slot = vision.find_wheel_rod_slot(&wv).expect("should find wheel rod slot");
    assert!((slot.x as i32 - 640).abs() <= 6 && (slot.y as i32 - 220).abs() <= 6);
    assert!(vision.is_wheel_slot_highlighted(&wv, slot));
    assert!(!vision.is_wheel_slot_highlighted(&wv, RefPoint::new(200, 200)));

    // 3. Bite icon
    let bite_tpl = load_template_bgr_bytes(include_bytes!(
        "../../../../assets/templates/fishing/bite_icon.png"
    ))
    .unwrap();
    let mut bite_img = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [140, 110, 40]).unwrap();
    paste_bgr(&mut bite_img, &bite_tpl, 520, 260);
    let bf = make_frame_720(&bite_img);
    let hit = vision
        .detect_bite(&FrameView::new(&bf).unwrap())
        .expect("should detect golden bite icon");
    assert!(hit.cc_score >= 0.90 && hit.sq_score >= 0.90);
    assert!((hit.rect.x as i32 - 520).abs() <= 3 && (hit.rect.y as i32 - 260).abs() <= 3);

    // 4. Cast reticle template: solid ring -> Hit, dashed ring -> Miss
    let bobber_hit_tpl = load_template_gray_bytes(include_bytes!(
        "../../../../assets/templates/fishing/cast_bobber_hit.png"
    ))
    .unwrap();
    let build_reticle_scene = |dashed: bool| -> BgrImage {
        let mut sc = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [110, 95, 45]).unwrap();
        let cx = 560i32;
        let cy = 340i32;
        // Paste high-contrast white bobber centered at (cx, cy)
        let ox = (cx - (bobber_hit_tpl.width() as i32) / 2) as u32;
        let oy = (cy - (bobber_hit_tpl.height() as i32) / 2) as u32;
        for y in 0..bobber_hit_tpl.height() {
            for x in 0..bobber_hit_tpl.width() {
                let g = bobber_hit_tpl.pixel(x, y).unwrap_or(0);
                if g > 10 {
                    let b = (110u16 + u16::from(g) * 145 / 255).min(255) as u8;
                    let gr = (95u16 + u16::from(g) * 160 / 255).min(255) as u8;
                    let r = (45u16 + u16::from(g) * 210 / 255).min(255) as u8;
                    sc.set_pixel(ox + x, oy + y, [b, gr, r]);
                }
            }
        }
        // Draw elliptical ring around (cx, cy + 8) with rx=56, ry=36
        let rx = 56.0_f64;
        let ry = 36.0_f64;
        let rcy = (cy + 8) as f64;
        for deg in 0..360 {
            if dashed && (deg / 10) % 2 == 1 {
                continue;
            }
            let th = (deg as f64).to_radians();
            for dr in [-1.0_f64, 0.0, 1.0] {
                let px = (cx as f64 + (rx + dr) * th.cos()).round() as u32;
                let py = (rcy + (ry + dr * 0.64) * th.sin()).round() as u32;
                sc.set_pixel(px, py, [245, 245, 245]);
            }
        }
        sc
    };

    let solid_scene = build_reticle_scene(false);
    let sf = make_frame_720(&solid_scene);
    let solid_hit = vision
        .detect_cast_reticle_template(&FrameView::new(&sf).unwrap())
        .expect("should detect solid hit reticle");
    assert_eq!(solid_hit.kind, ReticleTemplateKind::Hit);

    let dashed_scene = build_reticle_scene(true);
    let df = make_frame_720(&dashed_scene);
    let dashed_hit = vision
        .detect_cast_reticle_template(&FrameView::new(&df).unwrap())
        .expect("should detect dashed miss reticle");
    assert_eq!(dashed_hit.kind, ReticleTemplateKind::Miss);
}

#[test]
fn red_line_detection_and_reel_background_model_suppresses_static_red_clutter() {
    let vision = FishingVision::new().unwrap();

    // Build a textured blue-teal ocean scene (rich luminance texture so phase correlation locks!)
    // with a static red wooden railing at y=220 (x=220..420).
    let make_ocean_with_railing = |with_fishing_line: bool| -> BgrImage {
        let mut img = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [150, 110, 35]).unwrap();
        for y in 0..REF_HEIGHT {
            for x in 0..REF_WIDTH {
                let wave = (((x / 17 + y / 13) % 7) as u8) * 9;
                let ripple = (((x * 3 + y * 5) % 19) as u8) * 2;
                img.set_pixel(
                    x,
                    y,
                    [
                        120u8.saturating_add(wave),
                        90u8.saturating_add(ripple),
                        30u8.saturating_add(wave / 2),
                    ],
                );
            }
        }
        // Static thin bright-red railing segment (looks line-like on a single frame!).
        draw_line_bgr(&mut img, 220, 220, 420, 220, [30, 35, 245], 1);
        if with_fishing_line {
            // Dynamic taut danger-red fishing line (diagonal from rod tip to fish).
            draw_line_bgr(&mut img, 560, 210, 740, 360, [30, 35, 250], 1);
        }
        img
    };

    let bg_img = make_ocean_with_railing(false);
    let bg_frame = make_frame_720(&bg_img);
    let bg_view = FrameView::new(&bg_frame).unwrap();

    // Without ReelBackgroundModel, the static thin red railing triggers single-frame detection.
    let single_hit = vision.detect_red_line(&bg_view, None, None);
    assert!(
        single_hit.is_some(),
        "static thin red railing should trigger single-frame detector without bg_model"
    );

    // Feed two safe frames spaced >= 0.30s into ReelBackgroundModel.
    let mut bg_model = ReelBackgroundModel::new(RED_LINE_ROI);
    assert!(bg_model.observe_safe(1.00, &bg_view));
    assert!(bg_model.observe_safe(1.40, &bg_view));
    assert!(bg_model.has_background());

    // With ReelBackgroundModel active, the static red railing is suppressed!
    let suppressed = vision.detect_red_line(&bg_view, Some(&mut bg_model), None);
    assert!(
        suppressed.is_none(),
        "ReelBackgroundModel must suppress static background red railing, got {suppressed:?}"
    );
    assert!(bg_model.last_response >= 0.15);

    // When the real dynamic red fishing line appears, it IS detected even with bg_model active!
    let line_img = make_ocean_with_railing(true);
    let line_frame = make_frame_720(&line_img);
    let line_view = FrameView::new(&line_frame).unwrap();
    let mut line_lock = RoundLineLock::default();
    let hit1 = vision
        .detect_red_line(&line_view, Some(&mut bg_model), Some(&mut line_lock))
        .expect("dynamic red fishing line must be detected through bg_model");
    assert!(hit1.length >= 75.0);
    // Second compatible observation latches RoundLineLock!
    let hit2 = vision
        .detect_red_line(&line_view, Some(&mut bg_model), Some(&mut line_lock))
        .expect("second red line observation");
    assert!(hit2.length >= 75.0);
    assert!(
        line_lock.region().is_some(),
        "RoundLineLock should latch padded search region after 2 compatible observations"
    );

    // Solid thick red block (not a thin line) must be rejected by top-hat + ridge verification.
    let mut wall_img = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [140, 110, 40]).unwrap();
    fill_rect_bgr(&mut wall_img, RefRect::new(300, 200, 260, 160), [30, 35, 245]);
    let wall_frame = make_frame_720(&wall_img);
    assert!(
        vision
            .detect_red_line(&FrameView::new(&wall_frame).unwrap(), None, None)
            .is_none(),
        "solid 2D red surface must not trigger thin red line detection"
    );
}

#[test]
fn inland_bobber_and_ripple_white_ring_cyan_arc_and_glare_rejection() {
    let vision = FishingVision::new().unwrap();

    // Water pond covering left half of screen (x=200..520, y=180..540).
    let mut water_mask = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    for y in 180..540usize {
        for x in 200..520usize {
            water_mask[y * (REF_WIDTH as usize) + x] = 255;
        }
    }

    // 1. Bobber centered at (360, 340): red cap (12x12) + white belly right beneath it.
    let mut pond_img = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [145, 115, 45]).unwrap();
    fill_rect_bgr(&mut pond_img, RefRect::new(354, 334, 12, 12), [25, 35, 240]);
    fill_rect_bgr(&mut pond_img, RefRect::new(352, 346, 16, 10), [235, 240, 245]);
    let pf = make_frame_720(&pond_img);
    let pv = FrameView::new(&pf).unwrap();

    let bobber = vision
        .detect_inland_bobber(&pv, &water_mask)
        .expect("should locate red-and-white bobber in open pond water");
    assert!((bobber.x as i32 - 360).abs() <= 4 && (bobber.y as i32 - 340).abs() <= 4);

    // Calm water around bobber -> no ripple.
    assert!(!vision.detect_inland_bobber_ripple(&pv, &water_mask, bobber));

    // 2. White ripple ring around bobber (r = 24..28) -> ripple detected!
    let mut white_ripple_img = pond_img.clone();
    for y in 295..385i32 {
        for x in 315..405i32 {
            let d = ((x - 360) as f64).hypot((y - 340) as f64);
            if (22.0..=28.0).contains(&d) {
                white_ripple_img.set_pixel(x as u32, y as u32, [230, 235, 240]);
            }
        }
    }
    let wrf = make_frame_720(&white_ripple_img);
    assert!(
        vision.detect_inland_bobber_ripple(&FrameView::new(&wrf).unwrap(), &water_mask, bobber),
        "white ripple ring should be detected"
    );

    // 3. Uniform bright glare across the entire annulus (ratio >= 0.75) -> REJECTED!
    let mut glare_img = pond_img.clone();
    fill_rect_bgr(&mut glare_img, RefRect::new(300, 280, 120, 120), [240, 240, 240]);
    let gf = make_frame_720(&glare_img);
    assert!(
        !vision.detect_inland_bobber_ripple(&FrameView::new(&gf).unwrap(), &water_mask, bobber),
        "uniform bright glare (ratio >= 0.75) must be rejected"
    );

    // 4. Narrow bright cyan contact arc over darker teal water (12-sector arc check) -> DETECTED!
    // Darker teal water: BGR [130, 100, 30] (H≈100, S≈196, V≈130).
    // Narrow bright cyan arc: BGR [235, 195, 70] (H≈103, S≈179, V≈235 -> V - local >= 18, S > 120 so white_ratio = 0).
    let mut cyan_img = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [130, 100, 30]).unwrap();
    for deg in 0..360 {
        let th = (deg as f64) * PI / 180.0;
        let dx = 22.0 * th.cos();
        let dy = (22.0 * th.sin()) / 1.35;
        let px = (360.0 + dx).round() as u32;
        let py = (340.0 + dy).round() as u32;
        cyan_img.set_pixel(px, py, [235, 195, 70]);
        cyan_img.set_pixel(px.saturating_add(1), py, [235, 195, 70]);
    }
    let cf = make_frame_720(&cyan_img);
    assert!(
        vision.detect_inland_bobber_ripple(&FrameView::new(&cf).unwrap(), &water_mask, bobber),
        "bright narrow cyan 12-sector contact arc should be detected"
    );
}

// ===========================================================================
// 4. DialogueDetector & StaminaVision Positive / Negative Tests
// ===========================================================================

#[test]
fn dialogue_detector_distinguishes_typing_teardrop_waiting_choice_and_interact_f_suppression() {
    let detector = DialogueDetector::new().unwrap();
    let quote_tpl = load_template_rgba_bytes(include_bytes!(
        "../../../../assets/templates/fishing/bubble_quote.png"
    ))
    .unwrap();
    let cream_tpl = load_template_rgba_bytes(include_bytes!(
        "../../../../assets/templates/fishing/continue_cream.png"
    ))
    .unwrap();
    let dots_tpl = load_template_rgba_bytes(include_bytes!(
        "../../../../assets/templates/fishing/continue_dots.png"
    ))
    .unwrap();
    let interact_f_tpl = load_template_bgr_bytes(include_bytes!(
        "../../../../assets/templates/fishing/interact_f.png"
    ))
    .unwrap();

    // Base overworld frame -> no dialogue
    let plain = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [90, 130, 80]).unwrap();
    let pf = make_frame_720(&plain);
    assert!(detector.detect_dialogue(&FrameView::new(&pf).unwrap()).is_none());

    // Build cream dialogue bubble + text ink + bubble_quote watermark -> Typing
    let mut base_bubble = plain.clone();
    fill_rect_bgr(&mut base_bubble, BUBBLE_INTERIOR_ROI, [212, 234, 236]);
    // Dark brown dialogue text ink inside bubble (>0.3%)
    fill_rect_bgr(&mut base_bubble, RefRect::new(420, 580, 260, 18), [60, 75, 95]);
    paste_rgba_masked(&mut base_bubble, &quote_tpl, QUOTE_ROI.x + 8, QUOTE_ROI.y + 8);

    let f_typing = make_frame_720(&base_bubble);
    let hit_typing = detector
        .detect_dialogue(&FrameView::new(&f_typing).unwrap())
        .expect("should detect typing dialogue");
    assert_eq!(hit_typing.kind, DialogueKind::Typing);
    assert!(hit_typing.should_advance());

    // Add continue_cream teardrop -> Teardrop
    let mut teardrop_img = base_bubble.clone();
    paste_rgba_masked(&mut teardrop_img, &cream_tpl, ARROW_ROI.x + 10, ARROW_ROI.y + 8);
    let f_tear = make_frame_720(&teardrop_img);
    let hit_tear = detector
        .detect_dialogue(&FrameView::new(&f_tear).unwrap())
        .expect("should detect teardrop continue arrow");
    assert_eq!(hit_tear.kind, DialogueKind::Teardrop);
    assert_eq!(hit_tear.template, "continue_cream.png");
    assert!(hit_tear.should_advance());

    // Add continue_dots -> Waiting
    let mut dots_img = base_bubble.clone();
    paste_rgba_masked(&mut dots_img, &dots_tpl, DOTS_ROI.x + 10, DOTS_ROI.y + 6);
    let f_dots = make_frame_720(&dots_img);
    let hit_dots = detector
        .detect_dialogue(&FrameView::new(&f_dots).unwrap())
        .expect("should detect waiting dots");
    assert_eq!(hit_dots.kind, DialogueKind::Waiting);
    assert!(!hit_dots.should_advance());

    // Add charcoal choice pill with white text -> Choice
    let mut choice_img = base_bubble.clone();
    fill_rect_bgr(&mut choice_img, RefRect::new(860, 320, 140, 46), [42, 46, 53]);
    fill_rect_bgr(&mut choice_img, RefRect::new(880, 336, 60, 12), [235, 235, 235]);
    let f_choice = make_frame_720(&choice_img);
    let hit_choice = detector
        .detect_dialogue(&FrameView::new(&f_choice).unwrap())
        .expect("should detect choice pill");
    assert_eq!(hit_choice.kind, DialogueKind::Choice);
    assert_eq!(hit_choice.choice_count, 1);

    // Overworld [F] interact prompt suppresses fading dialogue bubble!
    let mut f_suppressed_img = teardrop_img.clone();
    paste_bgr(
        &mut f_suppressed_img,
        &interact_f_tpl,
        DIALOGUE_INTERACT_F_ROI.x + 16,
        DIALOGUE_INTERACT_F_ROI.y + 120,
    );
    let f_sup = make_frame_720(&f_suppressed_img);
    let v_sup = FrameView::new(&f_sup).unwrap();
    assert!(detector.has_overworld_interact_f(&v_sup));
    assert!(
        detector.detect_dialogue(&v_sup).is_none(),
        "overworld [F] prompt must suppress fading dialogue detection"
    );
}

#[test]
fn stamina_vision_detects_zero_hunger_no_stamina_toast_center_pill_and_empty_slot() {
    let stamina = StaminaVision::new().unwrap();
    let zero_tpl = load_template_gray_bytes(include_bytes!(
        "../../../../assets/templates/fishing/food_zero_mask.png"
    ))
    .unwrap();
    let no_stamina_tpl = load_template_gray_bytes(include_bytes!(
        "../../../../assets/templates/fishing/food_no_stamina.png"
    ))
    .unwrap();
    let empty_tpl = load_template_bgr_bytes(include_bytes!(
        "../../../../assets/templates/fishing/food_empty.png"
    ))
    .unwrap();

    // Negative baseline
    let plain = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [110, 140, 160]).unwrap();
    let pf = make_frame_720(&plain);
    let pv = FrameView::new(&pf).unwrap();
    assert!(!stamina.is_zero_hunger(&pv));
    assert!(!stamina.has_no_stamina_icon(&pv));
    assert!(!stamina.has_center_toast_pill(&pv));
    assert!(!stamina.is_food_slot_empty(&pv));

    // 1. Standalone bright orange hollow '0' inside HUNGER_ZERO_ROI
    let mut zero_img = plain.clone();
    for y in 0..zero_tpl.height() {
        for x in 0..zero_tpl.width() {
            if zero_tpl.pixel(x, y).unwrap_or(0) > 128 {
                // Vivid orange (H≈14, S≈230, V≈245)
                zero_img.set_pixel(HUNGER_ZERO_ROI.x + 12 + x, HUNGER_ZERO_ROI.y + 6 + y, [25, 130, 245]);
            }
        }
    }
    let zf = make_frame_720(&zero_img);
    assert!(stamina.is_zero_hunger(&FrameView::new(&zf).unwrap()));

    // Adjacent digit next to '0' (e.g. "10") must be rejected!
    let mut multi_digit_img = zero_img.clone();
    fill_rect_bgr(
        &mut multi_digit_img,
        RefRect::new(HUNGER_ZERO_ROI.x + 8, HUNGER_ZERO_ROI.y + 7, 3, 14),
        [25, 130, 245],
    );
    let mf = make_frame_720(&multi_digit_img);
    assert!(
        !stamina.is_zero_hunger(&FrameView::new(&mf).unwrap()),
        "multi-digit number ending in 0 must not trigger zero_hunger"
    );

    // 2. Dark charcoal top-center toast pill with food_no_stamina.png text
    let mut toast_img = plain.clone();
    fill_rect_bgr(&mut toast_img, RefRect::new(410, 162, 462, 46), [42, 44, 48]);
    for y in 0..no_stamina_tpl.height() {
        for x in 0..no_stamina_tpl.width() {
            let v = no_stamina_tpl.pixel(x, y).unwrap_or(0);
            toast_img.set_pixel(LOW_STAMINA_TOAST_ROI.x + 52 + x, 173 + y, [v, v, v]);
        }
    }
    let tf = make_frame_720(&toast_img);
    let tv = FrameView::new(&tf).unwrap();
    assert!(stamina.has_no_stamina_icon(&tv));
    assert!(stamina.has_center_toast_pill(&tv));

    // 3. Language-agnostic dark center toast pill with arbitrary bright text (no zh-CN template)
    let mut en_toast_img = plain.clone();
    fill_rect_bgr(&mut en_toast_img, RefRect::new(410, 162, 462, 46), [40, 42, 46]);
    fill_rect_bgr(&mut en_toast_img, RefRect::new(500, 178, 120, 10), [235, 235, 235]);
    let ef = make_frame_720(&en_toast_img);
    let ev = FrameView::new(&ef).unwrap();
    assert!(stamina.has_center_toast_pill(&ev));
    assert!(!stamina.has_no_stamina_icon(&ev));

    // 4. Empty food slot icon requires `[Z]` keycap visibility first.
    let z_key_tpl = load_template_bgr_bytes(include_bytes!(
        "../../../../assets/templates/fishing/food_z_key.png"
    ))
    .unwrap();
    let ui_blocked_tpl = load_template_gray_bytes(include_bytes!(
        "../../../../assets/templates/fishing/food_ui_blocked.png"
    ))
    .unwrap();

    // Without `[Z]` keycap (hidden/occluded HUD), BOTH `is_food_slot_empty` AND
    // `has_quick_food_available` MUST return `false` (no false positive "has food"!).
    let mut empty_without_z = plain.clone();
    paste_bgr(&mut empty_without_z, &empty_tpl, FOOD_SLOT_ROI.x + 8, FOOD_SLOT_ROI.y + 8);
    let ewz_f = make_frame_720(&empty_without_z);
    let ewz_v = FrameView::new(&ewz_f).unwrap();
    assert!(!stamina.is_food_hud_visible(&ewz_v));
    assert!(!stamina.is_food_slot_empty(&ewz_v));
    assert!(!stamina.has_quick_food_available(&ewz_v));
    assert!(!stamina.has_quick_food_available(&pv));

    // With `[Z]` keycap + empty placeholder -> empty=true, available=false.
    let mut empty_slot_img = empty_without_z;
    paste_bgr(&mut empty_slot_img, &z_key_tpl, 1081, 595);
    let esf = make_frame_720(&empty_slot_img);
    let esv = FrameView::new(&esf).unwrap();
    assert!(stamina.is_food_hud_visible(&esv));
    assert!(stamina.is_food_slot_empty(&esv));
    assert!(!stamina.has_quick_food_available(&esv));

    // With `[Z]` keycap + non-empty slot (food icon present) -> empty=false, available=true.
    let mut equipped_food_img = plain.clone();
    paste_bgr(&mut equipped_food_img, &z_key_tpl, 1081, 595);
    fill_rect_bgr(&mut equipped_food_img, RefRect::new(1076, 560, 28, 28), [40, 180, 230]);
    let eqf = make_frame_720(&equipped_food_img);
    let eqv = FrameView::new(&eqf).unwrap();
    assert!(stamina.is_food_hud_visible(&eqv));
    assert!(!stamina.is_food_slot_empty(&eqv));
    assert!(stamina.has_quick_food_available(&eqv));

    // 5. Top-center UI-blocked toast (`food_ui_blocked.png`)
    let mut blocked_img = plain.clone();
    fill_rect_bgr(&mut blocked_img, RefRect::new(410, 162, 462, 46), [42, 44, 48]);
    for y in 0..ui_blocked_tpl.height() {
        for x in 0..ui_blocked_tpl.width() {
            let v = ui_blocked_tpl.pixel(x, y).unwrap_or(0);
            blocked_img.set_pixel(LOW_STAMINA_TOAST_ROI.x + 120 + x, 172 + y, [v, v, v]);
        }
    }
    let bf = make_frame_720(&blocked_img);
    let bv = FrameView::new(&bf).unwrap();
    assert!(stamina.is_food_ui_blocked(&bv));
    assert!(!stamina.is_food_ui_blocked(&pv));
}

// ===========================================================================
// 5. Round 1 Regression Tests (R1–R4)
// ===========================================================================

#[test]
fn r1_non_integer_and_hd_scaling_uid_mask_consistency_live_vs_recorded() {
    use crate::game::{mask_uid_bgr24, uid_mask_rect};
    use crate::vision::cv::resize_bgr;

    let vision = FishingVision::new().unwrap();
    let rod_tpl = load_template_gray_bytes(include_bytes!(
        "../../../../assets/templates/fishing/rod_action_icon.png"
    ))
    .unwrap();

    // Build a 720p base scene for each scenario, scale it to raw target dimensions, then inject
    // high-contrast UID pixels strictly inside raw `uid_mask_rect(raw_w, raw_h)` (including raw
    // row `uid.y`, which bleeds into 720p row 691 under non-integer area downsampling at 1536x864
    // and 1366x768). Compare live unmasked raw frame vs recorded `mask_uid_bgr24`-masked raw frame.
    let make_raw_pair = |raw_w: u32, raw_h: u32, with_idle_rod: bool, with_active_rod: bool, with_sprint: bool| -> (Frame, Frame) {
        let mut base720 = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [35, 55, 75]).unwrap();
        if with_idle_rod {
            for y in 0..rod_tpl.height() {
                for x in 0..rod_tpl.width() {
                    if rod_tpl.pixel(x, y).unwrap_or(0) > 128 {
                        base720.set_pixel(1130 + x, 620 + y, [245, 245, 245]);
                    }
                }
            }
        }
        if with_active_rod {
            for y in 0..rod_tpl.height() {
                for x in 0..rod_tpl.width() {
                    if rod_tpl.pixel(x, y).unwrap_or(0) > 128 {
                        base720.set_pixel(1200 + x, 602 + y, [245, 245, 245]);
                    }
                }
            }
        }
        if with_sprint {
            fill_rect_bgr(&mut base720, RefRect::new(1210, 660, 28, 28), [40, 200, 240]);
        }

        let mut raw_img = resize_bgr(base720.data(), REF_WIDTH, REF_HEIGHT, raw_w, raw_h).unwrap();
        let raw_uid = uid_mask_rect(raw_w, raw_h);
        for y in raw_uid.y..(raw_uid.y + raw_uid.h).min(raw_h) {
            for x in raw_uid.x..(raw_uid.x + raw_uid.w).min(raw_w) {
                let color = if (x + y) % 2 == 0 {
                    [255, 255, 255]
                } else {
                    [25, 220, 255]
                };
                raw_img.set_pixel(x, y, color);
            }
        }

        let live_bgr = raw_img.into_data();
        let mut rec_bgr = live_bgr.clone();
        mask_uid_bgr24(&mut rec_bgr, raw_w, raw_h);

        let now = Instant::now();
        let live_frame = Frame {
            seq: 1,
            captured_at: now,
            captured_at_reliable: true,
            system_relative_time_100ns: Some(1_000_000),
            geometry_epoch: 1,
            width: raw_w,
            height: raw_h,
            bgr: live_bgr,
        };
        let rec_frame = Frame {
            seq: 2,
            captured_at: now,
            captured_at_reliable: true,
            system_relative_time_100ns: Some(1_000_000),
            geometry_epoch: 1,
            width: raw_w,
            height: raw_h,
            bgr: rec_bgr,
        };
        (live_frame, rec_frame)
    };

    // Confirm our 1536x864 fixture genuinely triggers the row-691 raw-UID bleed in unmasked 720p!
    {
        let (live_1536, rec_1536) = make_raw_pair(1536, 864, true, false, false);
        let v_live = FrameView::new(&live_1536).unwrap();
        let v_rec = FrameView::new(&rec_1536).unwrap();
        assert_ne!(
            v_live.frame_720().pixel(1150, 691),
            v_rec.frame_720().pixel(1150, 691),
            "1536x864 row 691 must reflect raw UID bleed before crop_uid_masked_720 correction"
        );
    }

    for (raw_w, raw_h) in [(1536u32, 864u32), (1366, 768), (1920, 1080), (960, 540)] {
        for (with_idle, with_active, with_sprint) in [
            (true, false, false),
            (false, true, true),
            (false, false, false),
        ] {
            let (live_f, rec_f) = make_raw_pair(raw_w, raw_h, with_idle, with_active, with_sprint);
            let v_live = FrameView::new(&live_f).unwrap();
            let v_rec = FrameView::new(&rec_f).unwrap();

            for min_v in [195u8, 170u8] {
                let s_idle_live = vision.rod_action_score(&v_live, ROD_ACTION_ROI, min_v);
                let s_idle_rec = vision.rod_action_score(&v_rec, ROD_ACTION_ROI, min_v);
                assert_eq!(
                    s_idle_live.to_bits(),
                    s_idle_rec.to_bits(),
                    "ROD_ACTION_ROI mismatch at {raw_w}x{raw_h} (min_v={min_v}, idle={with_idle}, active={with_active}, sprint={with_sprint}): live={s_idle_live} rec={s_idle_rec}"
                );

                let s_act_live = vision.rod_action_score(&v_live, ROD_ACTION_ACTIVE_ROI, min_v);
                let s_act_rec = vision.rod_action_score(&v_rec, ROD_ACTION_ACTIVE_ROI, min_v);
                assert_eq!(
                    s_act_live.to_bits(),
                    s_act_rec.to_bits(),
                    "ROD_ACTION_ACTIVE_ROI mismatch at {raw_w}x{raw_h} (min_v={min_v}, idle={with_idle}, active={with_active}, sprint={with_sprint}): live={s_act_live} rec={s_act_rec}"
                );
            }

            assert_eq!(
                vision.is_fishing_rod_equipped(&v_live),
                vision.is_fishing_rod_equipped(&v_rec),
                "is_fishing_rod_equipped mismatch at {raw_w}x{raw_h}"
            );
            assert_eq!(
                vision.is_fishing_rod_active(&v_live),
                vision.is_fishing_rod_active(&v_rec),
                "is_fishing_rod_active mismatch at {raw_w}x{raw_h}"
            );
            assert_eq!(
                vision.is_sprinting(&v_live),
                vision.is_sprinting(&v_rec),
                "is_sprinting mismatch at {raw_w}x{raw_h}"
            );
            assert_eq!(vision.is_fishing_rod_equipped(&v_live), with_idle);
            assert_eq!(vision.is_fishing_rod_active(&v_live), with_active);
            assert_eq!(vision.is_sprinting(&v_live), with_sprint);
        }
    }
}

#[test]
fn r2_fish_det_small_n_layouts_and_truncated_or_unsupported_tensors() {
    use crate::vision::VisionError;

    let bgr = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [30, 80, 120]).unwrap();
    let (_, lb) = letterbox_bgr(&bgr, 640, 384, FISH_LETTERBOX_PAD_VAL).unwrap();
    let opts = FishDetOptions::default();

    // Base predictions (well-spaced in 720p, all above threshold):
    let pool: [[f32; 6]; 5] = [
        [300.0, 172.0, 30.0, 20.0, 0.85, 0.05], // (600, 320) fish
        [200.0, 172.0, 28.0, 18.0, 0.05, 0.80], // (400, 320) gold
        [400.0, 172.0, 26.0, 18.0, 0.75, 0.05], // (800, 320) fish
        [150.0, 212.0, 24.0, 18.0, 0.05, 0.70], // (300, 400) gold
        [450.0, 212.0, 24.0, 18.0, 0.65, 0.05], // (900, 400) fish
    ];

    for n in [1usize, 2, 5] {
        let slice = &pool[..n];
        // Layout [1, N, 6]
        let flat_n6: Vec<f32> = slice.iter().flat_map(|r| r.iter().copied()).collect();
        let out_n6 =
            TensorOutput::from_raw("fish_det", vec![1, n as i64, 6], flat_n6, Duration::ZERO)
                .unwrap();

        // Layout [1, 6, N]
        let mut flat_6n = vec![0.0_f32; 6 * n];
        for (r_idx, r) in slice.iter().enumerate() {
            for c in 0..6 {
                flat_6n[c * n + r_idx] = r[c];
            }
        }
        let out_6n =
            TensorOutput::from_raw("fish_det", vec![1, 6, n as i64], flat_6n, Duration::ZERO)
                .unwrap();

        let dets_n6 = decode_fish_det_output(&out_n6, lb, &opts).unwrap();
        let dets_6n = decode_fish_det_output(&out_6n, lb, &opts).unwrap();
        assert_eq!(
            dets_n6.len(),
            n,
            "expected {n} detections for [1, {n}, 6], got {dets_n6:?}"
        );
        assert_eq!(
            dets_n6, dets_6n,
            "[1, {n}, 6] and [1, 6, {n}] must decode identically"
        );
    }

    // Unsupported layouts where neither dimension is 6 must return VisionError::Ort.
    for bad_shape in [vec![1, 5, 4], vec![1, 3, 3], vec![1, 2, 5], vec![1, 7, 8]] {
        let len = (bad_shape[1] * bad_shape[2]) as usize;
        let out = TensorOutput {
            shape: bad_shape.clone(),
            data: vec![0.5; len],
            elapsed: Duration::ZERO,
        };
        assert!(
            matches!(
                decode_fish_det_output(&out, lb, &opts),
                Err(VisionError::Ort { model: "fish_det", .. })
            ),
            "expected VisionError::Ort for unsupported shape {bad_shape:?}"
        );
    }

    // Truncated / mismatched public TensorOutput data must return VisionError::Ort without panicking.
    for (shape, data_len) in [
        (vec![1, 6, 2], 11usize),
        (vec![1, 2, 6], 0usize),
        (vec![1, 6, 5], 31usize),
    ] {
        let out = TensorOutput {
            shape: shape.clone(),
            data: vec![0.5; data_len],
            elapsed: Duration::ZERO,
        };
        assert!(
            matches!(
                decode_fish_det_output(&out, lb, &opts),
                Err(VisionError::Ort { model: "fish_det", .. })
            ),
            "expected VisionError::Ort for mismatched data len {data_len} with shape {shape:?}"
        );
    }
}

#[test]
fn r3_reticle_cls_small_image_partial_edges_disjoint_and_extreme_coords() {
    use crate::vision::VisionError;

    // 1. Small images (< 32 on either dimension) must be rejected by preprocess_reticle_cls.
    for (w, h) in [(31u32, 64u32), (64, 31), (31, 31), (16, 16)] {
        let tiny = BgrImage::filled(w, h, [100, 110, 120]).unwrap();
        assert!(
            matches!(
                preprocess_reticle_cls(&tiny, 16, 16),
                Err(VisionError::InvalidImage(_))
            ),
            "expected InvalidImage for {w}x{h} input"
        );
    }
    let min_ok = BgrImage::filled(32, 32, [100, 110, 120]).unwrap();
    assert_eq!(preprocess_reticle_cls(&min_ok, 16, 16).unwrap().len(), 3 * 96 * 96);

    // 2. Four-side partial out-of-bounds crops replicate edge pixels accurately.
    let mut img = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [20, 30, 40]).unwrap();
    img.set_pixel(0, 360, [10, 20, 210]); // left edge
    img.set_pixel(REF_WIDTH - 1, 360, [20, 210, 10]); // right edge
    img.set_pixel(640, 0, [210, 10, 20]); // top edge
    img.set_pixel(640, REF_HEIGHT - 1, [200, 200, 10]); // bottom edge

    let left_crop = crop_bgr_replicate(&img, -95, 360, 192, 144).unwrap(); // x0=-191, x1=1 -> intersects x=0
    assert_eq!(left_crop.pixel(0, 72), Some([10, 20, 210]));
    let right_crop = crop_bgr_replicate(&img, REF_WIDTH as i32 + 95, 360, 192, 144).unwrap(); // x0=1279 -> intersects x=1279
    assert_eq!(right_crop.pixel(191, 72), Some([20, 210, 10]));
    let top_crop = crop_bgr_replicate(&img, 640, -71, 192, 144).unwrap(); // y0=-143, y1=1 -> intersects y=0
    assert_eq!(top_crop.pixel(96, 0), Some([210, 10, 20]));
    let bottom_crop = crop_bgr_replicate(&img, 640, REF_HEIGHT as i32 + 71, 192, 144).unwrap(); // y0=719 -> intersects y=719
    assert_eq!(bottom_crop.pixel(96, 143), Some([200, 200, 10]));

    // 3. Completely disjoint centers on all 4 sides + extreme i32::MIN / i32::MAX must return InvalidRoi without overflowing.
    for (cx, cy) in [
        (-96, 360),
        (REF_WIDTH as i32 + 96, 360),
        (640, -72),
        (640, REF_HEIGHT as i32 + 72),
        (i32::MIN, 360),
        (i32::MAX, 360),
        (640, i32::MIN),
        (640, i32::MAX),
        (i32::MIN, i32::MAX),
    ] {
        assert!(
            matches!(
                crop_bgr_replicate(&img, cx, cy, 192, 144),
                Err(VisionError::InvalidRoi(_))
            ),
            "expected InvalidRoi for disjoint center ({cx}, {cy})"
        );
        assert!(
            matches!(
                preprocess_reticle_cls(&img, cx, cy),
                Err(VisionError::InvalidRoi(_))
            ),
            "expected InvalidRoi from preprocess_reticle_cls for ({cx}, {cy})"
        );
    }
}

#[test]
fn r4_reticle_hint_and_bobber_ripple_oob_coords_never_panic() {
    let vision = FishingVision::new().unwrap();

    // 1. detect_cast_reticle_template_with_hint with OOB / u32::MAX hints must NOT panic
    //    and must fall back cleanly to full-frame search.
    let bobber_hit_tpl = load_template_gray_bytes(include_bytes!(
        "../../../../assets/templates/fishing/cast_bobber_hit.png"
    ))
    .unwrap();
    let mut sc = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [110, 95, 45]).unwrap();
    let cx = 560i32;
    let cy = 340i32;
    let ox = (cx - (bobber_hit_tpl.width() as i32) / 2) as u32;
    let oy = (cy - (bobber_hit_tpl.height() as i32) / 2) as u32;
    for y in 0..bobber_hit_tpl.height() {
        for x in 0..bobber_hit_tpl.width() {
            let g = bobber_hit_tpl.pixel(x, y).unwrap_or(0);
            if g > 10 {
                let b = (110u16 + u16::from(g) * 145 / 255).min(255) as u8;
                let gr = (95u16 + u16::from(g) * 160 / 255).min(255) as u8;
                let r = (45u16 + u16::from(g) * 210 / 255).min(255) as u8;
                sc.set_pixel(ox + x, oy + y, [b, gr, r]);
            }
        }
    }
    for deg in 0..360 {
        let th = (deg as f64).to_radians();
        for dr in [-1.0_f64, 0.0, 1.0] {
            let px = (cx as f64 + (56.0 + dr) * th.cos()).round() as u32;
            let py = ((cy + 8) as f64 + (36.0 + dr * 0.64) * th.sin()).round() as u32;
            sc.set_pixel(px, py, [245, 245, 245]);
        }
    }
    let sf = make_frame_720(&sc);
    let sv = FrameView::new(&sf).unwrap();

    for bad_hint in [
        RefPoint::new(1500, 360),
        RefPoint::new(640, 900),
        RefPoint::new(REF_WIDTH, REF_HEIGHT),
        RefPoint::new(u32::MAX, u32::MAX),
    ] {
        let hit = vision
            .detect_cast_reticle_template_with_hint(&sv, Some(bad_hint))
            .expect("OOB hint must fall back to full-frame search and still find reticle");
        assert_eq!(hit.kind, ReticleTemplateKind::Hit);
    }

    // 2. detect_inland_bobber_ripple with OOB / u32::MAX-wrapping coordinates must return false cleanly.
    let water_mask = vec![255u8; (REF_WIDTH * REF_HEIGHT) as usize];
    for bad_pt in [
        RefPoint::new(u32::MAX - 100, 360),
        RefPoint::new(360, u32::MAX - 10),
        RefPoint::new(u32::MAX, u32::MAX),
        RefPoint::new(REF_WIDTH, 360),
        RefPoint::new(360, REF_HEIGHT),
    ] {
        assert!(
            !vision.detect_inland_bobber_ripple(&sv, &water_mask, bad_pt),
            "OOB bobber coordinate {bad_pt:?} must return false without panicking"
        );
    }
}

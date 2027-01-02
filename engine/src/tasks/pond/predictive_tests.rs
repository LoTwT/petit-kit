//! Deterministic offline tests for Stage 2 PR-7b inland pond `predictive_flick`:
//! 1. `within_pond_cast_reach` 16:9 dual-bank perspective reach positive/negative/edge/abnormal tests.
//! 2. `PondPatrolTracker` stationary & moving camera (pure-Rust translation compensation, zero SIFT),
//!    velocity estimation, 1-to-1 association, stale pruning, jump/NaN rejection, and handoff.
//! 3. `PondResponseModel` latency & stepped gain curve updates, lock margin, outlier/NaN rejection.
//! 4. `PredictiveFlickAimStrategy` forward lead, 40 px quick-release, land/reach clamping,
//!    `Red` cancel + fail-closed retract, ripple/swim escape early exit, and `DirectFlick` fallback.
//! 5. Full `run_pond_fishing_with_backend` E2E closed loop (default `PredictiveFlick`):
//!    patrol velocity tracking -> handoff -> approach -> predictive 40 px quick-release ->
//!    wait bite -> Q5 red-line fast release -> catch dialogue -> `max_catches` exit, asserting
//!    0 `LShift`, 0 right-mouse presses, 0 `MoveAbs`, and 0 disk writes in `ReadOnly` mode.
//! 6. `PondFishingConfig` backward-compatible JSON deserialization (`aim_mode` defaults to
//!    `PredictiveFlick`, `deny_unknown_fields` preserved).

use super::*;
use crate::game::{LogicalKey, RefPoint, RefRect, REF_HEIGHT, REF_WIDTH};
use crate::platform::{
    Clock, Frame, FrameSource, InputAction, InputController, MockClock, MockInputController,
    PlatformError, RecordedInput, WindowState,
};
use crate::runtime::{DiagnosticWriter, RuntimeError, StopSignal, TaskContext};
use crate::tasks::fishing::ai::{
    FishDetOptions, FishDetection, InlandSegResult, ReticleClass, ReticleClassification,
};
use crate::tasks::fishing::calibration::{AdaptiveFlickTracker, CalibrationStore};
use crate::tasks::fishing::cast::{
    FlickCancelReason, FlickCastConfig, FlickCastOutcome, ReticleClassifier,
};
use crate::tasks::fishing::guard::{
    FishingStopGuard, FishingStopPolicy, FishingStopTrigger, TargetFishQuality,
};
use crate::tasks::fishing::reel::{wait_for_bite, BiteOutcome, WaitBiteConfig};
use crate::tasks::fishing::vision::{
    FishingVisionBundle, ARROW_ROI, BUBBLE_INTERIOR_ROI, QUOTE_ROI, ROD_ACTION_ACTIVE_ROI,
    ROD_ACTION_ROI, TOOL_TAB_ROI,
};
use crate::vision::cv::{
    load_template_bgr_bytes, load_template_gray_bytes, load_template_rgba_bytes, BgrImage,
    FrameView, GrayImage, RgbaTemplate,
};
use crate::vision::VisionError;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

// ===========================================================================
// Shared Synthetic Scene & Asset Helpers (Zero .onnx, Zero Real Sleep)
// ===========================================================================

struct PredTestAssets {
    rod_action: GrayImage,
    tool_tab: BgrImage,
    bite_icon: BgrImage,
    bobber_hit: GrayImage,
    quote: RgbaTemplate,
    continue_cream: RgbaTemplate,
}

impl PredTestAssets {
    fn shared() -> &'static Self {
        static ASSETS: OnceLock<PredTestAssets> = OnceLock::new();
        ASSETS.get_or_init(|| Self {
            rod_action: load_template_gray_bytes(include_bytes!(
                "../../../../assets/templates/fishing/rod_action_icon.png"
            ))
            .unwrap(),
            tool_tab: load_template_bgr_bytes(include_bytes!(
                "../../../../assets/templates/fishing/tool_tab.png"
            ))
            .unwrap(),
            bite_icon: load_template_bgr_bytes(include_bytes!(
                "../../../../assets/templates/fishing/bite_icon.png"
            ))
            .unwrap(),
            bobber_hit: load_template_gray_bytes(include_bytes!(
                "../../../../assets/templates/fishing/cast_bobber_hit.png"
            ))
            .unwrap(),
            quote: load_template_rgba_bytes(include_bytes!(
                "../../../../assets/templates/fishing/bubble_quote.png"
            ))
            .unwrap(),
            continue_cream: load_template_rgba_bytes(include_bytes!(
                "../../../../assets/templates/fishing/continue_cream.png"
            ))
            .unwrap(),
        })
    }
}

struct TempDirGuard(PathBuf);
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn make_temp_dir(tag: &str) -> TempDirGuard {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed) + 1;
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir = std::env::temp_dir().join(format!(
        "petit_pond_pred_test_{tag}_{}_{seq}_{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).expect("create temp test dir");
    TempDirGuard(dir)
}

fn textured_pond_scene(shift_x: i32, shift_y: i32) -> BgrImage {
    static BASE: OnceLock<BgrImage> = OnceLock::new();
    let base = BASE.get_or_init(|| {
        let mut img = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [110, 125, 70]).unwrap();
        for y in 0..REF_HEIGHT {
            for x in 0..REF_WIDTH {
                let c1 = (((x / 23) ^ (y / 19)) % 5) as u8 * 16;
                let c2 = (((x * 3 + y * 7) / 17) % 4) as u8 * 12;
                let c3 = if (x % 67 < 14) && (y % 53 < 14) { 45u8 } else { 0u8 };
                img.set_pixel(
                    x,
                    y,
                    [
                        75u8.saturating_add(c1).saturating_add(c3),
                        95u8.saturating_add(c2).saturating_add(c3 / 2),
                        42u8.saturating_add(c1 / 2),
                    ],
                );
            }
        }
        img
    });
    if shift_x == 0 && shift_y == 0 {
        return base.clone();
    }
    let w = REF_WIDTH as usize;
    let h = REF_HEIGHT as usize;
    let stride = w * 3;
    let src = base.data();
    let mut dst = vec![0u8; src.len()];
    for y in 0..h {
        let sy = (y as i32 - shift_y).rem_euclid(h as i32) as usize;
        let sx_start = (-shift_x).rem_euclid(w as i32) as usize;
        let split_cols = w - sx_start;
        let src_row = &src[sy * stride..(sy + 1) * stride];
        let dst_row = &mut dst[y * stride..(y + 1) * stride];
        dst_row[..split_cols * 3].copy_from_slice(&src_row[sx_start * 3..]);
        if sx_start > 0 {
            dst_row[split_cols * 3..].copy_from_slice(&src_row[..sx_start * 3]);
        }
    }
    BgrImage::new(REF_WIDTH, REF_HEIGHT, dst).unwrap()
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

fn paste_rgba(dst: &mut BgrImage, tpl: &RgbaTemplate, ox: u32, oy: u32) {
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

fn fill_rect(img: &mut BgrImage, rect: RefRect, color: [u8; 3]) {
    let x1 = rect.x.saturating_add(rect.w).min(img.width());
    let y1 = rect.y.saturating_add(rect.h).min(img.height());
    for y in rect.y..y1 {
        for x in rect.x..x1 {
            img.set_pixel(x, y, color);
        }
    }
}

fn draw_line(
    img: &mut BgrImage,
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
    color: [u8; 3],
    half_thick: i32,
) {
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

fn draw_idle_hud(img: &mut BgrImage) {
    let a = PredTestAssets::shared();
    fill_rect(img, TOOL_TAB_ROI, [28, 34, 42]);
    paste_bgr(img, &a.tool_tab, TOOL_TAB_ROI.x + 20, TOOL_TAB_ROI.y + 20);
    fill_rect(img, ROD_ACTION_ROI, [22, 26, 30]);
    let ox = ROD_ACTION_ROI.x + 24;
    let oy = ROD_ACTION_ROI.y + 20;
    for y in 0..a.rod_action.height() {
        for x in 0..a.rod_action.width() {
            if a.rod_action.pixel(x, y).unwrap_or(0) > 128 {
                img.set_pixel(ox + x, oy + y, [242, 242, 242]);
            }
        }
    }
}

fn draw_active_rod_hud(img: &mut BgrImage) {
    let a = PredTestAssets::shared();
    fill_rect(img, TOOL_TAB_ROI, [28, 34, 42]);
    fill_rect(img, ROD_ACTION_ROI, [22, 26, 30]);
    fill_rect(img, ROD_ACTION_ACTIVE_ROI, [22, 26, 30]);
    let ox = ROD_ACTION_ACTIVE_ROI.x + 24;
    let oy = ROD_ACTION_ACTIVE_ROI.y + 20;
    for y in 0..a.rod_action.height() {
        for x in 0..a.rod_action.width() {
            if a.rod_action.pixel(x, y).unwrap_or(0) > 128 {
                img.set_pixel(ox + x, oy + y, [242, 242, 242]);
            }
        }
    }
}

fn draw_cast_reticle(img: &mut BgrImage, center: RefPoint) {
    let a = PredTestAssets::shared();
    let cx = center.x as i32;
    let cy = center.y as i32;
    fill_rect(
        img,
        RefRect::new(
            center.x.saturating_sub(70),
            center.y.saturating_sub(55),
            140,
            110,
        ),
        [140, 105, 40],
    );
    let ox = (cx - (a.bobber_hit.width() as i32) / 2).max(0) as u32;
    let oy = (cy - (a.bobber_hit.height() as i32) / 2).max(0) as u32;
    for y in 0..a.bobber_hit.height() {
        for x in 0..a.bobber_hit.width() {
            let g = a.bobber_hit.pixel(x, y).unwrap_or(0);
            if g > 10 {
                let b = (110u16 + u16::from(g) * 145 / 255).min(255) as u8;
                let gr = (95u16 + u16::from(g) * 160 / 255).min(255) as u8;
                let r = (45u16 + u16::from(g) * 210 / 255).min(255) as u8;
                if ox + x < REF_WIDTH && oy + y < REF_HEIGHT {
                    img.set_pixel(ox + x, oy + y, [b, gr, r]);
                }
            }
        }
    }
    let rx = 56.0_f64;
    let ry = 36.0_f64;
    let rcy = (cy + 8) as f64;
    for deg in 0..360 {
        let th = (deg as f64).to_radians();
        for dr in [-1.0_f64, 0.0, 1.0] {
            let px = (cx as f64 + (rx + dr) * th.cos()).round() as i32;
            let py = (rcy + (ry + dr * 0.64) * th.sin()).round() as i32;
            if px >= 0 && py >= 0 && (px as u32) < REF_WIDTH && (py as u32) < REF_HEIGHT {
                img.set_pixel(px as u32, py as u32, [245, 245, 245]);
            }
        }
    }
}

fn draw_floating_bobber(img: &mut BgrImage, center: RefPoint) {
    // Radius-7 red-over-white floating bobber matching `detect_inland_bobber` geometry
    // (red cap area ~82 px in [35, 380], width 15, height 8, white underside ~67 px >= 40).
    for dy in -7i32..=7 {
        for dx in -7i32..=7 {
            if dx * dx + dy * dy <= 49 {
                let px = (center.x as i32 + dx).clamp(0, REF_WIDTH as i32 - 1) as u32;
                let py = (center.y as i32 + dy).clamp(0, REF_HEIGHT as i32 - 1) as u32;
                let color = if dy <= 0 { [20, 20, 235] } else { [245, 245, 245] };
                img.set_pixel(px, py, color);
            }
        }
    }
}

fn draw_bobber_ripple(img: &mut BgrImage, center: RefPoint) {
    for dy in -42i32..=42 {
        for dx in -42i32..=42 {
            let r = f64::from(dx).hypot(f64::from(dy));
            if (18.0..=36.0).contains(&r) {
                let px = (center.x as i32 + dx).clamp(0, REF_WIDTH as i32 - 1) as u32;
                let py = (center.y as i32 + dy).clamp(0, REF_HEIGHT as i32 - 1) as u32;
                img.set_pixel(px, py, [235, 235, 235]);
            }
        }
    }
}

fn draw_bite_icon(img: &mut BgrImage, x: u32, y: u32) {
    let a = PredTestAssets::shared();
    paste_bgr(img, &a.bite_icon, x, y);
}

fn draw_catch_dialogue(img: &mut BgrImage) {
    let a = PredTestAssets::shared();
    fill_rect(img, BUBBLE_INTERIOR_ROI, [215, 245, 248]);
    fill_rect(img, RefRect::new(420, 575, 240, 14), [52, 66, 86]);
    fill_rect(img, RefRect::new(420, 602, 180, 14), [52, 66, 86]);
    paste_rgba(img, &a.quote, QUOTE_ROI.x + 4, QUOTE_ROI.y + 4);
    paste_rgba(img, &a.continue_cream, ARROW_ROI.x + 4, ARROW_ROI.y + 4);
}

fn bgr_to_frame(img: &BgrImage, seq: u64, captured_at: Instant) -> Arc<Frame> {
    Arc::new(Frame {
        seq,
        width: img.width(),
        height: img.height(),
        bgr: img.data().to_vec(),
        captured_at,
        captured_at_reliable: true,
        system_relative_time_100ns: None,
        geometry_epoch: 1,
    })
}

fn fill_mask_rect(mask: &mut [u8], x0: u32, y0: u32, x1: u32, y1: u32) {
    let w = REF_WIDTH as usize;
    for y in y0.min(REF_HEIGHT)..y1.min(REF_HEIGHT) {
        let row = &mut mask[(y as usize) * w..((y as usize) + 1) * w];
        for x in x0.min(REF_WIDTH)..x1.min(REF_WIDTH) {
            row[x as usize] = 255;
        }
    }
}

fn make_seg(white_line_mask: Vec<u8>, water_mask: Vec<u8>) -> InlandSegResult {
    let white_line_px = white_line_mask.iter().filter(|&&v| v > 0).count();
    let water_px = water_mask.iter().filter(|&&v| v > 0).count();
    InlandSegResult {
        width: REF_WIDTH,
        height: REF_HEIGHT,
        white_line_mask,
        water_mask,
        soil_mask: None,
        white_line_px,
        water_px,
        soil_px: 0,
    }
}

fn make_fish(cx: f64, cy: f64, is_gold: bool) -> FishDetection {
    FishDetection {
        cx,
        cy,
        area_px: 1200,
        box_rect: [(cx - 25.0) as i32, (cy - 20.0) as i32, 50, 40],
        confidence: 0.90,
        is_gold,
        dist_to_player: (cx - 640.0).hypot(cy - 420.0),
    }
}

fn assert_strict_walk_only_zero_move_abs_zero_right_click(rec: &[RecordedInput]) {
    for ev in rec {
        match ev {
            RecordedInput::Action(InputAction::KeyDown(LogicalKey::Sprint))
            | RecordedInput::Action(InputAction::KeyUp(LogicalKey::Sprint)) => {
                panic!("Q6 VIOLATION: LShift/Sprint emitted: {ev:?}");
            }
            RecordedInput::SetHeldDiff { keys_down, .. }
                if keys_down.contains(&LogicalKey::Sprint) =>
            {
                panic!("Q6 VIOLATION: LShift/Sprint in SetHeldDiff: {ev:?}");
            }
            RecordedInput::Action(InputAction::MouseRightDown(_))
            | RecordedInput::Action(InputAction::MouseRightUp) => {
                panic!("Q6 VIOLATION: right-mouse button pressed/released: {ev:?}");
            }
            RecordedInput::SetHeldDiff {
                right_change: Some(true),
                ..
            } => {
                panic!("Q6 VIOLATION: right-mouse pressed in SetHeldDiff: {ev:?}");
            }
            RecordedInput::Action(InputAction::MoveAbs(_))
            | RecordedInput::Action(InputAction::MouseLeftDown(_)) => {
                panic!("3D ZERO-MoveAbs VIOLATION: absolute pointer event emitted: {ev:?}");
            }
            _ => {}
        }
    }
}

// ===========================================================================
// 1. `within_pond_cast_reach` 16:9 Dual-Bank Perspective Arc Tests
// ===========================================================================

#[test]
fn within_pond_cast_reach_positive_negative_diagonal_and_abnormal_coords() {
    // Positive cases well inside both bank-height perspective arcs (origin_y = 476, 536).
    assert!(within_pond_cast_reach(640.0, 320.0), "front center inside arc");
    assert!(within_pond_cast_reach(640.0, 220.0), "upper center inside arc (y > 208)");
    assert!(within_pond_cast_reach(240.0, 460.0), "left mid-lower side inside arc");
    assert!(within_pond_cast_reach(1040.0, 460.0), "right mid-lower side inside arc");
    assert!(within_pond_cast_reach(640.0, 620.0), "lower center inside arc");
    assert!(within_pond_cast_reach(300.0, 360.0), "left diagonal inside arc");
    assert!(within_pond_cast_reach(980.0, 360.0), "right diagonal inside arc");

    // Left/right symmetry on 16:9 canonical coordinates.
    for (dx, y) in [(180.0, 260.0), (350.0, 320.0), (500.0, 480.0), (570.0, 560.0)] {
        assert_eq!(
            within_pond_cast_reach(640.0 - dx, y),
            within_pond_cast_reach(640.0 + dx, y),
            "dual-bank reach must be left-right symmetric at dx={dx}, y={y}"
        );
    }

    // Negative cases: too far up, extreme upper diagonals, extreme side edges.
    assert!(!within_pond_cast_reach(640.0, 150.0), "far top outside arc");
    assert!(!within_pond_cast_reach(640.0, 200.0), "above origin_y=536 top cutoff (~207.8)");
    assert!(!within_pond_cast_reach(120.0, 250.0), "far upper-left diagonal outside arc");
    assert!(!within_pond_cast_reach(1160.0, 250.0), "far upper-right diagonal outside arc");
    assert!(!within_pond_cast_reach(20.0, 420.0), "extreme left margin outside arc");
    assert!(!within_pond_cast_reach(1260.0, 420.0), "extreme right margin outside arc");

    // Abnormal & non-finite coordinates MUST fail closed (`false`).
    for (x, y) in [
        (f64::NAN, 400.0),
        (640.0, f64::NAN),
        (f64::INFINITY, 400.0),
        (640.0, f64::NEG_INFINITY),
        (-10.0, 400.0),
        (1290.0, 400.0),
        (640.0, -5.0),
        (640.0, 740.0),
        (640.0, 900.0),
    ] {
        assert!(
            !within_pond_cast_reach(x, y),
            "abnormal coordinate ({x}, {y}) must be rejected"
        );
    }
    assert!(!within_pond_cast_reach_with_scale(640.0, 400.0, (0.0, 1.0)));
    assert!(!within_pond_cast_reach_with_scale(640.0, 400.0, (1.0, -1.0)));
    assert!(!within_pond_cast_reach_with_scale(640.0, 400.0, (f64::NAN, 1.0)));

    // Clamping pulls an out-of-reach prediction back strictly inside the dual-bank arc.
    let clamped = clamp_point_to_pond_cast_reach((640.0, 260.0), (640.0, 140.0));
    assert!(within_pond_cast_reach(clamped.0, clamped.1));
    assert!(clamped.1 >= 207.0 && clamped.1 <= 215.0);

    // `safe_lead_in_water` preserves open-water lead and clamps near dry shoreline.
    let mut water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    fill_mask_rect(&mut water, 200, 220, 500, 580);
    let open_lead = safe_lead_in_water(Some(&water), REF_WIDTH, REF_HEIGHT, 320.0, 380.0, (40.0, 0.0));
    assert!((open_lead.0 - 40.0).abs() < 1e-6);
    let shore_lead = safe_lead_in_water(Some(&water), REF_WIDTH, REF_HEIGHT, 470.0, 380.0, (50.0, 0.0));
    assert!(
        shore_lead.0 < 30.0 && 470.0 + shore_lead.0 <= 490.5,
        "lead approaching bank at x=500 must clamp with 10 px water margin, got {shore_lead:?}"
    );
    assert_eq!(
        safe_lead_in_water(Some(&water), REF_WIDTH, REF_HEIGHT, 320.0, 380.0, (f64::NAN, 0.0)),
        (0.0, 0.0)
    );

    // Predictive reach gating in `is_ready_to_cast_pond_for_aim` accepts mid-lower side fish
    // beyond PR-7a's circular cutoff while still rejecting out-of-reach far top fish.
    let wide_side_fish = make_fish(200.0, 410.0, false); // dist = 440 > 395 (old side cutoff)
    assert!(within_pond_cast_reach(wide_side_fish.cx, wide_side_fish.cy));
    assert!(!is_ready_to_cast_pond(&wide_side_fish, None, REF_WIDTH, REF_HEIGHT, true, 0.0, true));
    assert!(is_ready_to_cast_pond_for_aim(
        &wide_side_fish,
        None,
        REF_WIDTH,
        REF_HEIGHT,
        false,
        true,
        0.0,
        true,
        true,
        false,
    ));
    let too_far_top = make_fish(640.0, 175.0, false);
    assert!(!within_pond_cast_reach(too_far_top.cx, too_far_top.cy));
    assert!(!is_ready_to_cast_pond_for_aim(
        &too_far_top,
        None,
        REF_WIDTH,
        REF_HEIGHT,
        false,
        true,
        0.0,
        true,
        true,
        false,
    ));
}

// ===========================================================================
// 2. `PondPatrolTracker` Stationary & Moving Camera Compensation + Handoff
// ===========================================================================

#[test]
fn pond_patrol_tracker_stationary_and_moving_camera_velocity_and_handoff() {
    let t0 = Instant::now();
    let mut tracker = PondPatrolTracker::default();

    // 2A. Stationary textured camera: fish swims right at +100 px/s.
    let scene0 = textured_pond_scene(0, 0);
    tracker.observe(&scene0, &[make_fish(340.0, 360.0, false)], t0, false);
    tracker.observe(
        &scene0,
        &[make_fish(360.0, 360.0, false)],
        t0 + Duration::from_millis(200),
        false,
    );
    tracker.observe(
        &scene0,
        &[make_fish(380.0, 360.0, false)],
        t0 + Duration::from_millis(400),
        false,
    );
    assert_eq!(tracker.tracks().len(), 1);
    let tr = &tracker.tracks()[0];
    let (vx, vy) = tr.velocity.expect("swimming fish must have estimated velocity");
    assert!(
        (vx - 100.0).abs() <= 6.0 && vy.abs() <= 6.0,
        "expected stationary-camera velocity ~(100, 0), got ({vx:.2}, {vy:.2})"
    );
    assert!(tr.sample_count >= 2 && tr.confidence >= 0.70);

    // 2B. Moving textured camera: background shifts by (-24, +12) px per 200 ms step.
    //     Case i: world-stationary fish moves by (-24, +12) on screen -> estimated water speed ~ 0 (None).
    let mut moving_tracker = PondPatrolTracker::default();
    let s_a = textured_pond_scene(0, 0);
    let s_b = textured_pond_scene(-24, 12);
    let s_c = textured_pond_scene(-48, 24);
    moving_tracker.observe(&s_a, &[make_fish(420.0, 340.0, false)], t0, false);
    moving_tracker.observe(
        &s_b,
        &[make_fish(396.0, 352.0, false)],
        t0 + Duration::from_millis(200),
        false,
    );
    let cam_shift = moving_tracker
        .last_camera_shift_px()
        .expect("moving textured camera must produce compensated shift");
    assert!(
        (cam_shift.0 - (-24.0)).abs() <= 3.0 && (cam_shift.1 - 12.0).abs() <= 3.0,
        "expected camera shift ~(-24, +12), got {cam_shift:?}"
    );
    assert!(
        moving_tracker.tracks()[0].velocity.is_none(),
        "world-stationary fish under moving camera must NOT acquire bogus camera velocity: {:?}",
        moving_tracker.tracks()[0].velocity
    );

    //     Case ii: fish swims right at +80 px/s (+16 px per 200 ms) while camera pans -24 px X, +12 px Y.
    //     Screen displacement = (-24 + 16, +12) = (-8, +12), water displacement = (+16, 0) -> vx = +80 px/s.
    let mut swim_cam_tracker = PondPatrolTracker::default();
    swim_cam_tracker.observe(&s_a, &[make_fish(420.0, 340.0, true)], t0, false);
    swim_cam_tracker.observe(
        &s_b,
        &[make_fish(412.0, 352.0, true)],
        t0 + Duration::from_millis(200),
        false,
    );
    swim_cam_tracker.observe(
        &s_c,
        &[make_fish(404.0, 364.0, true)],
        t0 + Duration::from_millis(400),
        false,
    );
    let (svx, svy) = swim_cam_tracker.tracks()[0]
        .velocity
        .expect("swimming fish under moving camera must retain true water velocity");
    assert!(
        (svx - 80.0).abs() <= 10.0 && svy.abs() <= 10.0,
        "expected camera-compensated velocity ~(80, 0), got ({svx:.2}, {svy:.2})"
    );

    // 2C. Patrol -> Aim handoff with further motion + camera shift transfers positive lead.
    let s_aim = textured_pond_scene(-60, 30); // extra (-12, +6) camera shift over 160 ms
    let initial = make_fish(404.0, 364.0, true);
    // Fish swims +12.8 px right in water + (-12, +6) camera shift => screen (404.8, 370.0)
    let live = make_fish(404.8, 370.0, true);
    let mut predictor = PondMotionPredictor::default();
    let ho = swim_cam_tracker.handoff(
        &s_aim,
        &[live.clone()],
        &initial,
        &live,
        t0 + Duration::from_millis(560),
        55.0,
        Some(160.0),
        &mut predictor,
    );
    assert!(ho.matched, "handoff should match unique gold fish: {ho:?}");
    assert!(
        ho.ahead_px.0 > 6.0 && ho.ahead_px.1.abs() < 8.0,
        "handoff should produce forward +X lead, got {:?}",
        ho.ahead_px
    );

    // 2D. Non-finite coordinates, implausible jumps (>220 px/s), and stale expiry are rejected.
    let mut edge_tracker = PondPatrolTracker::default();
    edge_tracker.observe(&scene0, &[make_fish(f64::NAN, 300.0, false)], t0, false);
    assert!(edge_tracker.tracks().is_empty());

    edge_tracker.observe(&scene0, &[make_fish(300.0, 340.0, false)], t0, false);
    edge_tracker.observe(
        &scene0,
        &[make_fish(480.0, 340.0, false)], // 180 px in 0.2 s = 900 px/s > 220 px/s
        t0 + Duration::from_millis(200),
        false,
    );
    assert!(
        edge_tracker.tracks()[0].velocity.is_none(),
        "implausible >220 px/s jump must be filtered out"
    );

    edge_tracker.prune_stale(t0 + Duration::from_millis(1200));
    assert!(edge_tracker.tracks().is_empty(), "expired tracks must be pruned");
}

// ===========================================================================
// 3. `PondResponseModel` Latency, Lock Margin, Gain Curve & Outlier Rejection
// ===========================================================================

#[test]
fn pond_response_model_latency_gain_curve_and_outlier_rejection() {
    let mut model = PondResponseModel::new();
    assert!((model.response_delay_s(0.14) - 0.14).abs() < 1e-6);

    // Reject invalid / non-finite / out-of-range latencies.
    assert!(!model.observe_latency(f64::NAN));
    assert!(!model.observe_latency(f64::INFINITY));
    assert!(!model.observe_latency(-0.1));
    assert!(!model.observe_latency(0.01));
    assert!(!model.observe_latency(1.5));
    assert_eq!(model.latency_sample_count(), 0);

    // Valid latencies yield median.
    assert!(model.observe_latency(0.12));
    assert!(model.observe_latency(0.18));
    assert!(model.observe_latency(0.15));
    assert!((model.response_delay_s(0.10) - 0.15).abs() < 1e-6);

    // Lock margin shrinks when a miss occurs inside an earlier hit radius.
    assert!(!model.record_lock(f64::NAN, 0.0, true));
    assert!(!model.record_lock(300.0, 0.0, true));
    assert!(model.record_lock(32.0, 0.0, true));
    assert!(model.record_lock(22.0, 0.0, true));
    assert!((model.lock_margin_px() - 32.0).abs() < 1e-6);
    assert!(model.record_lock(26.0, 0.0, false)); // invalidates 32 px hit radius
    assert!((model.lock_margin_px() - 22.0).abs() < 1e-6);

    // Reject invalid / non-finite / wrong-sign / below-floor / out-of-bounds axis samples.
    assert!(!model.observe_axis(2, 120.0, 120, 30.0)); // bad axis
    assert!(!model.observe_axis(0, f64::NAN, 120, 30.0));
    assert!(!model.observe_axis(0, 120.0, 40, 20.0)); // |units| < 60
    assert!(!model.observe_axis(0, 120.0, 120, 8.0)); // |pixels| < 12
    assert!(!model.observe_axis(0, 120.0, 120, -30.0)); // opposite sign
    assert!(!model.observe_axis(0, 120.0, 120, 400.0)); // gain = 0.3 < 0.5
    assert!(!model.observe_axis(0, 120.0, 900, 15.0)); // gain = 60.0 > 40.0
    assert_eq!(model.axis_sample_count(0), 0);

    // Feed clearly separated slow packets (~4.0 mickeys/px) and fast packets (~2.2 mickeys/px).
    assert!(model.observe_axis(0, 100.0, 100, 25.0)); // gain = 4.0
    assert!(model.observe_axis(0, 120.0, 120, 30.0)); // gain = 4.0
    assert!(model.observe_axis(0, 340.0, 340, 150.0)); // gain = 2.267
    assert!(model.observe_axis(0, 380.0, 380, 175.0)); // gain = 2.171

    let curve = model.gain_curve(0).expect("separated slow/fast samples must fit curve");
    assert!(curve.slow_gain > curve.fast_gain);
    assert!(curve.lo_packet < curve.hi_packet);

    // Monotone inversion produces a smaller command than linear slow gain for large displacements.
    let (dx, _dy) = model
        .plan_command(160.0, 0.0, 3.2, 3.2, 3, 460, 260)
        .expect("curve must solve command");
    assert!(
        dx > 300 && dx < 460,
        "fast packet inversion for 160 px should use ~2.2 mickeys/px (~355), got dx={dx}"
    );

    // Overlapping bands refuse to fabricate a nonlinear curve (`None`).
    let mut noisy = PondResponseModel::new();
    assert!(noisy.observe_axis(0, 100.0, 100, 30.0)); // 3.33
    assert!(noisy.observe_axis(0, 120.0, 120, 50.0)); // 2.40
    assert!(noisy.observe_axis(0, 340.0, 340, 110.0)); // 3.09 (overlaps!)
    assert!(noisy.observe_axis(0, 380.0, 380, 120.0)); // 3.17
    assert!(noisy.gain_curve(0).is_none());
}

// ===========================================================================
// 4. `PredictiveFlickAimStrategy` Unit Scenarios
//    - Forward lead ahead of swimming fish
//    - 40 px quick-release in 0 extra steps
//    - Near-land clamping & Red cancel + fail-closed retract
//    - Ripple / swim escape early exit
//    - `DirectFlick` fallback path
// ===========================================================================

struct InteractiveAimWorld {
    clock: Arc<MockClock>,
    seq: u64,
    reticle_xy: (f64, f64),
    fish_xy: (f64, f64),
    fish_vx: f64,
    fish_start_at: Instant,
    keep_rod_active_after_cancel: bool,
    retract_always_fails: bool,
    lmb_pressed: bool,
    last_frame: Option<Arc<Frame>>,
}

struct InteractiveAimFrames {
    world: Arc<Mutex<InteractiveAimWorld>>,
    input: Arc<MockInputController>,
    last_processed_len: Mutex<usize>,
}

impl InteractiveAimFrames {
    fn apply_inputs(&self) {
        let rec = self.input.recorded();
        let mut idx = self.last_processed_len.lock().unwrap();
        let mut w = self.world.lock().unwrap();
        for ev in &rec[*idx..] {
            match ev {
                RecordedInput::Action(InputAction::MoveRel3d { dx, dy }) => {
                    // 3.2 mickeys per px (default gain)
                    w.reticle_xy.0 = (w.reticle_xy.0 + f64::from(*dx) / 3.2).clamp(20.0, 1260.0);
                    w.reticle_xy.1 = (w.reticle_xy.1 + f64::from(*dy) / 3.2).clamp(20.0, 700.0);
                }
                RecordedInput::SetHeldDiff {
                    left_change: Some(v),
                    ..
                } => {
                    w.lmb_pressed = *v;
                }
                _ => {}
            }
        }
        *idx = rec.len();
    }

    fn render_frame(&self) -> Arc<Frame> {
        self.apply_inputs();
        let mut w = self.world.lock().unwrap();
        w.seq += 1;
        let now = w.clock.now();
        let mut img = textured_pond_scene(0, 0);
        if w.lmb_pressed {
            draw_active_rod_hud(&mut img);
            draw_cast_reticle(
                &mut img,
                RefPoint::new(w.reticle_xy.0.round() as u32, w.reticle_xy.1.round() as u32),
            );
        } else if w.keep_rod_active_after_cancel || w.retract_always_fails {
            draw_active_rod_hud(&mut img);
        } else {
            draw_idle_hud(&mut img);
        }
        let frame = bgr_to_frame(&img, w.seq, now);
        w.last_frame = Some(Arc::clone(&frame));
        frame
    }
}

impl FrameSource for InteractiveAimFrames {
    fn latest_frame(&self) -> Option<Arc<Frame>> {
        self.world.lock().unwrap().last_frame.clone()
    }
    fn wait_frame_after_seq(
        &self,
        _prev_seq: u64,
        _timeout: Duration,
    ) -> Result<Arc<Frame>, PlatformError> {
        self.world.lock().unwrap().clock.advance(Duration::from_millis(20));
        Ok(self.render_frame())
    }
    fn capture_fresh_after(
        &self,
        min_captured_at: Instant,
        _timeout: Duration,
    ) -> Result<Arc<Frame>, PlatformError> {
        let now = self.world.lock().unwrap().clock.now();
        if now <= min_captured_at {
            let delta = min_captured_at.saturating_duration_since(now) + Duration::from_millis(10);
            self.world.lock().unwrap().clock.advance(delta);
        }
        Ok(self.render_frame())
    }
    fn close(&self) {}
}

struct WrappedBackend {
    world: Arc<Mutex<InteractiveAimWorld>>,
    water_mask: Vec<u8>,
    reticle: Box<dyn ReticleClassifier>,
}

impl PondAiBackend for WrappedBackend {
    fn segment_inland(&mut self, _: &BgrImage) -> Result<InlandSegResult, VisionError> {
        Ok(make_seg(
            vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize],
            self.water_mask.clone(),
        ))
    }
    fn detect_fish(
        &mut self,
        _: &BgrImage,
        _: &FishDetOptions<'_>,
    ) -> Result<Vec<FishDetection>, VisionError> {
        let w = self.world.lock().unwrap();
        let elapsed = w
            .clock
            .now()
            .saturating_duration_since(w.fish_start_at)
            .as_secs_f64();
        let fx = (w.fish_xy.0 + w.fish_vx * elapsed).clamp(40.0, 1240.0);
        Ok(vec![make_fish(fx, w.fish_xy.1, false)])
    }
    fn reticle_classifier(&mut self) -> &mut dyn ReticleClassifier {
        self.reticle.as_mut()
    }
}

fn make_test_ctx(
    clock: Arc<MockClock>,
    frames: Arc<dyn FrameSource>,
    input: Arc<MockInputController>,
    tag: &str,
) -> (TaskContext, TempDirGuard) {
    let tmp = make_temp_dir(tag);
    let ctx = TaskContext::new(
        1,
        frames,
        input as Arc<dyn InputController>,
        Arc::new(StopSignal::new()),
        clock as Arc<dyn Clock>,
        Arc::new(DiagnosticWriter::with_defaults(tmp.0.clone())),
        None,
    );
    (ctx, tmp)
}

#[test]
fn predictive_flick_produces_forward_lead_and_40px_quick_release() {
    let bundle = FishingVisionBundle::new().unwrap();
    let mut water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    fill_mask_rect(&mut water, 220, 220, 1060, 620);
    let seg = make_seg(vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize], water.clone());

    // 4A. Forward lead on swimming fish (+110 px/s right): predicted target leads significantly
    //     ahead of the live fish position (not lagging behind).
    {
        let clock = Arc::new(MockClock::new());
        let input = Arc::new(MockInputController::with_window(WindowState {
            hwnd: 1,
            client_origin: [0, 0],
            client_size: [REF_WIDTH, REF_HEIGHT],
            is_foreground: true,
            is_minimized: false,
            geometry_epoch: 1,
        }));
        input.arm(1).unwrap();

        let t0 = clock.now();
        let scene = textured_pond_scene(0, 0);
        let mut strategy = PredictiveFlickAimStrategy::default();
        // Feed 3 patrol observations of fish swimming right at +110 px/s.
        strategy.observe_patrol_frame(&scene, &[make_fish(460.0, 380.0, false)], t0, false);
        clock.advance(Duration::from_millis(200));
        strategy.observe_patrol_frame(
            &scene,
            &[make_fish(482.0, 380.0, false)],
            clock.now(),
            false,
        );
        clock.advance(Duration::from_millis(200));
        let patrol_last_t = clock.now();
        let initial_target = make_fish(504.0, 380.0, false);
        strategy.observe_patrol_frame(&scene, &[initial_target.clone()], patrol_last_t, false);
        // Seed response latency to 0.22 s so forward lead (~24 px) is clearly observable.
        assert!(strategy.response_model_mut().observe_latency(0.22));

        let world = Arc::new(Mutex::new(InteractiveAimWorld {
            clock: Arc::clone(&clock),
            seq: 0,
            // Start reticle far left of fish so steering must move right toward predicted point.
            reticle_xy: (400.0, 380.0),
            fish_xy: (504.0, 380.0),
            fish_vx: 110.0,
            fish_start_at: patrol_last_t,
            keep_rod_active_after_cancel: false,
            retract_always_fails: false,
            lmb_pressed: false,
            last_frame: None,
        }));
        let frames: Arc<dyn FrameSource> = Arc::new(InteractiveAimFrames {
            world: Arc::clone(&world),
            input: Arc::clone(&input),
            last_processed_len: Mutex::new(0),
        });
        let (ctx, _tmp) = make_test_ctx(Arc::clone(&clock), frames, Arc::clone(&input), "pred_lead");

        let mut backend = WrappedBackend {
            world: Arc::clone(&world),
            water_mask: water.clone(),
            reticle: Box::new(|_: &BgrImage, cx: i32, _cy: i32| {
                // Classify `Solid` once reticle gets near/ahead of fish (`cx >= 515`).
                let label = if cx >= 515 {
                    ReticleClass::Solid
                } else {
                    ReticleClass::Miss
                };
                Ok(ReticleClassification {
                    label,
                    confidence: 0.94,
                    probs: [0.02, 0.02, 0.94, 0.02],
                })
            }),
        };
        let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
        let mut tracker = AdaptiveFlickTracker::new(CalibrationStore::memory_only());
        let cast_cfg = FlickCastConfig {
            initial_appear_wait_ms: 100,
            step_settle_ms: 60,
            timeout_ms: 3000,
            ..FlickCastConfig::default()
        };

        let outcome = strategy
            .aim_and_cast_with_backend(
                &ctx,
                &bundle.fishing,
                &bundle.stamina,
                &mut guard,
                &mut backend,
                &mut tracker,
                &initial_target,
                &seg,
                &cast_cfg,
                TargetFishQuality::All,
                &scene,
            )
            .expect("predictive aim should succeed");

        match outcome {
            FlickCastOutcome::CastReleased { drop_xy, .. } => {
                let summary = strategy
                    .last_summary()
                    .expect("summary recorded after predictive cast");
                assert!(
                    summary.safe_lead_px.0 > 12.0,
                    "expected significant forward +X lead (>12 px), got {:?}",
                    summary.safe_lead_px
                );
                let live_fish_x = strategy.last_cast_escape_context().unwrap().last_fish_xy.0;
                assert!(
                    summary.predicted_target_xy.0 > live_fish_x + 12.0,
                    "predicted_target_x ({:.1}) must lead live_fish_x ({:.1})",
                    summary.predicted_target_xy.0,
                    live_fish_x
                );
                assert!(
                    f64::from(drop_xy.x) > live_fish_x,
                    "drop_xy.x ({}) should land ahead of live fish ({:.1}), not lag behind",
                    drop_xy.x,
                    live_fish_x
                );
                assert!(summary.quick_released);
            }
            other => panic!("expected CastReleased, got {other:?}"),
        }
        assert_strict_walk_only_zero_move_abs_zero_right_click(&input.recorded());
    }

    // 4B. 40 px Quick-Release: reticle starts Solid at 35 px from predicted target (outside PR-7a's
    //     28 px tolerance, inside PR-7b's 40 px quick-release radius) -> releases IMMEDIATELY
    //     with 0 extra micro-adjust steps!
    {
        let clock = Arc::new(MockClock::new());
        let input = Arc::new(MockInputController::with_window(WindowState {
            hwnd: 1,
            client_origin: [0, 0],
            client_size: [REF_WIDTH, REF_HEIGHT],
            is_foreground: true,
            is_minimized: false,
            geometry_epoch: 1,
        }));
        input.arm(1).unwrap();

        let target = make_fish(600.0, 400.0, false);
        let world = Arc::new(Mutex::new(InteractiveAimWorld {
            clock: Arc::clone(&clock),
            seq: 0,
            reticle_xy: (565.0, 400.0), // exactly 35 px away (28 < 35 <= 40)
            fish_xy: (600.0, 400.0),
            fish_vx: 0.0,
            fish_start_at: clock.now(),
            keep_rod_active_after_cancel: false,
            retract_always_fails: false,
            lmb_pressed: false,
            last_frame: None,
        }));
        let frames: Arc<dyn FrameSource> = Arc::new(InteractiveAimFrames {
            world: Arc::clone(&world),
            input: Arc::clone(&input),
            last_processed_len: Mutex::new(0),
        });
        let (ctx, _tmp) = make_test_ctx(Arc::clone(&clock), frames, Arc::clone(&input), "pred_qr40");

        let mut strategy = PredictiveFlickAimStrategy::default();
        let mut backend = WrappedBackend {
            world: Arc::clone(&world),
            water_mask: water.clone(),
            reticle: Box::new(|_: &BgrImage, _cx: i32, _cy: i32| {
                Ok(ReticleClassification {
                    label: ReticleClass::Solid,
                    confidence: 0.96,
                    probs: [0.01, 0.01, 0.96, 0.02],
                })
            }),
        };
        let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
        let mut tracker = AdaptiveFlickTracker::new(CalibrationStore::memory_only());
        let cast_cfg = FlickCastConfig {
            tolerance_px: 28.0, // tighter PR-7a tolerance, overridden by 40 px quick release
            initial_appear_wait_ms: 40,
            step_settle_ms: 40,
            ..FlickCastConfig::default()
        };

        let outcome = strategy
            .aim_and_cast_with_backend(
                &ctx,
                &bundle.fishing,
                &bundle.stamina,
                &mut guard,
                &mut backend,
                &mut tracker,
                &target,
                &seg,
                &cast_cfg,
                TargetFishQuality::All,
                &textured_pond_scene(0, 0),
            )
            .expect("40 px quick release should succeed");

        match outcome {
            FlickCastOutcome::CastReleased { steps, drop_xy, .. } => {
                assert_eq!(steps, 0, "35 px Solid reticle must quick-release with 0 micro steps");
                assert!((f64::from(drop_xy.x) - 565.0).abs() <= 4.0);
                assert!(strategy.last_summary().unwrap().quick_released);
            }
            other => panic!("expected CastReleased, got {other:?}"),
        }
        let rel_moves = input
            .recorded()
            .iter()
            .filter(|ev| matches!(ev, RecordedInput::Action(InputAction::MoveRel3d { .. })))
            .count();
        assert_eq!(rel_moves, 0, "40 px quick-release must emit zero extra MoveRel3d steps");
        assert_strict_walk_only_zero_move_abs_zero_right_click(&input.recorded());
    }
}

#[test]
fn predictive_flick_clamps_near_land_cancels_on_red_and_fails_closed_when_retract_fails() {
    let bundle = FishingVisionBundle::new().unwrap();
    // Water stops at x = 500; dry land lies to the right (x >= 500).
    let mut water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    fill_mask_rect(&mut water, 220, 240, 500, 560);
    let seg = make_seg(vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize], water.clone());

    // 4C-1. Near-bank lead is strictly clamped inside water + reach (never crosses onto dry land).
    let ((tx, ty), safe_lead) =
        compute_safe_predicted_target((476.0, 380.0), (50.0, 0.0), &seg, true)
            .expect("fish inside water near shore must yield safe clamped target");
    assert!(
        tx <= 490.5 && safe_lead.0 < 20.0 && within_pond_cast_reach(tx, ty),
        "predicted target near dry bank must stay inside water & reach, got ({tx:.1}, {ty:.1}) lead={safe_lead:?}"
    );

    // 4C-2. Consecutive Red cancels cleanly, discards working calibration/response, writes 0 disk
    //       in ReadOnly mode, and verifies idle HUD.
    let tmp_cal = make_temp_dir("pred_red_ro");
    let ro_path = tmp_cal.0.join("fishing_calibration.json");
    {
        let clock = Arc::new(MockClock::new());
        let input = Arc::new(MockInputController::with_window(WindowState {
            hwnd: 1,
            client_origin: [0, 0],
            client_size: [REF_WIDTH, REF_HEIGHT],
            is_foreground: true,
            is_minimized: false,
            geometry_epoch: 1,
        }));
        input.arm(1).unwrap();

        let world = Arc::new(Mutex::new(InteractiveAimWorld {
            clock: Arc::clone(&clock),
            seq: 0,
            reticle_xy: (520.0, 380.0),
            fish_xy: (480.0, 380.0),
            fish_vx: 0.0,
            fish_start_at: clock.now(),
            keep_rod_active_after_cancel: false,
            retract_always_fails: false,
            lmb_pressed: false,
            last_frame: None,
        }));
        let frames: Arc<dyn FrameSource> = Arc::new(InteractiveAimFrames {
            world: Arc::clone(&world),
            input: Arc::clone(&input),
            last_processed_len: Mutex::new(0),
        });
        let (ctx, _tmp) = make_test_ctx(Arc::clone(&clock), frames, Arc::clone(&input), "pred_red");
        let mut strategy = PredictiveFlickAimStrategy::default();
        let mut backend = WrappedBackend {
            world: Arc::clone(&world),
            water_mask: water.clone(),
            reticle: Box::new(|_: &BgrImage, _cx: i32, _cy: i32| {
                Ok(ReticleClassification {
                    label: ReticleClass::Red,
                    confidence: 0.95,
                    probs: [0.01, 0.02, 0.02, 0.95],
                })
            }),
        };
        let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
        let mut tracker =
            AdaptiveFlickTracker::new(CalibrationStore::read_only(Some(ro_path.clone())));
        let cast_cfg = FlickCastConfig {
            red_cancel_streak: 2,
            initial_appear_wait_ms: 40,
            step_settle_ms: 40,
            cancel_settle_ms: 60,
            ..FlickCastConfig::default()
        };

        let res = strategy
            .aim_and_cast_with_backend(
                &ctx,
                &bundle.fishing,
                &bundle.stamina,
                &mut guard,
                &mut backend,
                &mut tracker,
                &make_fish(480.0, 380.0, false),
                &seg,
                &cast_cfg,
                TargetFishQuality::All,
                &textured_pond_scene(0, 0),
            )
            .expect("Red cancel with idle HUD confirmation must return Cancelled");
        assert!(
            matches!(
                res,
                FlickCastOutcome::Cancelled {
                    reason: FlickCancelReason::OutOfRangeRed,
                    on_red: true,
                    ..
                }
            ),
            "expected OutOfRangeRed on_red=true cancel, got {res:?}"
        );
        assert!(strategy.last_cast_escape_context().is_none());
        assert!(!ro_path.exists(), "ReadOnly mode must NEVER write calibration file");
        assert_strict_walk_only_zero_move_abs_zero_right_click(&input.recorded());
    }

    // 4C-3. Fail-closed retract: when post-cancel rod stays active and retract fails, MUST return Err!
    {
        let clock = Arc::new(MockClock::new());
        let input = Arc::new(MockInputController::with_window(WindowState {
            hwnd: 1,
            client_origin: [0, 0],
            client_size: [REF_WIDTH, REF_HEIGHT],
            is_foreground: true,
            is_minimized: false,
            geometry_epoch: 1,
        }));
        input.arm(1).unwrap();

        let world = Arc::new(Mutex::new(InteractiveAimWorld {
            clock: Arc::clone(&clock),
            seq: 0,
            reticle_xy: (520.0, 380.0),
            fish_xy: (480.0, 380.0),
            fish_vx: 0.0,
            fish_start_at: clock.now(),
            keep_rod_active_after_cancel: true,
            retract_always_fails: true,
            lmb_pressed: false,
            last_frame: None,
        }));
        let frames: Arc<dyn FrameSource> = Arc::new(InteractiveAimFrames {
            world: Arc::clone(&world),
            input: Arc::clone(&input),
            last_processed_len: Mutex::new(0),
        });
        let (ctx, _tmp) =
            make_test_ctx(Arc::clone(&clock), frames, Arc::clone(&input), "pred_fail_closed");
        let mut strategy = PredictiveFlickAimStrategy::default();
        let mut backend = WrappedBackend {
            world: Arc::clone(&world),
            water_mask: water,
            reticle: Box::new(|_: &BgrImage, _cx: i32, _cy: i32| {
                Ok(ReticleClassification {
                    label: ReticleClass::Red,
                    confidence: 0.95,
                    probs: [0.01, 0.02, 0.02, 0.95],
                })
            }),
        };
        let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
        let mut tracker = AdaptiveFlickTracker::new(CalibrationStore::memory_only());
        let cast_cfg = FlickCastConfig {
            red_cancel_streak: 2,
            initial_appear_wait_ms: 40,
            step_settle_ms: 40,
            cancel_settle_ms: 60,
            retract_timeout_ms: 200,
            ..FlickCastConfig::default()
        };

        let err = strategy
            .aim_and_cast_with_backend(
                &ctx,
                &bundle.fishing,
                &bundle.stamina,
                &mut guard,
                &mut backend,
                &mut tracker,
                &make_fish(480.0, 380.0, false),
                &seg,
                &cast_cfg,
                TargetFishQuality::All,
                &textured_pond_scene(0, 0),
            )
            .expect_err("failed post-cancel retraction MUST fail closed with Err");
        assert!(
            matches!(err, RuntimeError::Other(ref msg) if msg.contains("retract")),
            "expected fail-closed retract error, got {err:?}"
        );
        assert_strict_walk_only_zero_move_abs_zero_right_click(&input.recorded());
    }
}

#[test]
fn predictive_escape_monitor_retracts_early_after_ripple_fades_and_fish_swims_away() {
    let bundle = FishingVisionBundle::new().unwrap();
    let mut water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    fill_mask_rect(&mut water, 200, 200, 1080, 620);
    let seg = make_seg(vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize], water.clone());

    let clock = Arc::new(MockClock::new());
    let input = Arc::new(MockInputController::with_window(WindowState {
        hwnd: 1,
        client_origin: [0, 0],
        client_size: [REF_WIDTH, REF_HEIGHT],
        is_foreground: true,
        is_minimized: false,
        geometry_epoch: 1,
    }));
    input.arm(1).unwrap();

    struct EscapeWorld {
        clock: Arc<MockClock>,
        started_at: Instant,
        seq: u64,
        retracted: bool,
        last_frame: Option<Arc<Frame>>,
    }
    struct EscapeFrames {
        world: Arc<Mutex<EscapeWorld>>,
        input: Arc<MockInputController>,
        seen_inputs: Mutex<usize>,
    }
    impl FrameSource for EscapeFrames {
        fn latest_frame(&self) -> Option<Arc<Frame>> {
            self.world.lock().unwrap().last_frame.clone()
        }
        fn wait_frame_after_seq(
            &self,
            _prev_seq: u64,
            _timeout: Duration,
        ) -> Result<Arc<Frame>, PlatformError> {
            let rec = self.input.recorded();
            let mut idx = self.seen_inputs.lock().unwrap();
            let mut w = self.world.lock().unwrap();
            for ev in &rec[*idx..] {
                if matches!(
                    ev,
                    RecordedInput::SetHeldDiff {
                        left_change: Some(true),
                        ..
                    }
                ) {
                    w.retracted = true;
                }
            }
            *idx = rec.len();
            w.clock.advance(Duration::from_millis(250));
            w.seq += 1;
            let now = w.clock.now();
            let elapsed_ms = now.saturating_duration_since(w.started_at).as_millis() as u64;
            let mut img = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [145, 110, 45]).unwrap();
            if w.retracted {
                draw_idle_hud(&mut img);
            } else {
                draw_active_rod_hud(&mut img);
                let bobber = RefPoint::new(500, 380);
                draw_floating_bobber(&mut img, bobber);
                // Show contact ripple at 1.6s..2.6s, then fade away.
                if (1600..=2600).contains(&elapsed_ms) {
                    draw_bobber_ripple(&mut img, bobber);
                }
            }
            let f = bgr_to_frame(&img, w.seq, now);
            w.last_frame = Some(Arc::clone(&f));
            Ok(f)
        }
        fn capture_fresh_after(
            &self,
            min_captured_at: Instant,
            timeout: Duration,
        ) -> Result<Arc<Frame>, PlatformError> {
            let now = self.world.lock().unwrap().clock.now();
            if now <= min_captured_at {
                self.world
                    .lock()
                    .unwrap()
                    .clock
                    .advance(min_captured_at.saturating_duration_since(now) + Duration::from_millis(10));
            }
            self.wait_frame_after_seq(0, timeout)
        }
        fn close(&self) {}
    }

    let started_at = clock.now();
    let world = Arc::new(Mutex::new(EscapeWorld {
        clock: Arc::clone(&clock),
        started_at,
        seq: 0,
        retracted: false,
        last_frame: None,
    }));
    let frames: Arc<dyn FrameSource> = Arc::new(EscapeFrames {
        world: Arc::clone(&world),
        input: Arc::clone(&input),
        seen_inputs: Mutex::new(0),
    });
    let (ctx, _tmp) = make_test_ctx(Arc::clone(&clock), frames, Arc::clone(&input), "pred_escape");

    struct SwamAwayBackend {
        world: Arc<Mutex<EscapeWorld>>,
        water: Vec<u8>,
        reticle: DummyReticle,
    }
    struct DummyReticle;
    impl ReticleClassifier for DummyReticle {
        fn classify(&mut self, _: &BgrImage, _: i32, _: i32) -> Result<ReticleClassification, VisionError> {
            Ok(ReticleClassification {
                label: ReticleClass::None,
                confidence: 0.9,
                probs: [0.9, 0.04, 0.03, 0.03],
            })
        }
    }
    impl PondAiBackend for SwamAwayBackend {
        fn segment_inland(&mut self, _: &BgrImage) -> Result<InlandSegResult, VisionError> {
            Ok(make_seg(vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize], self.water.clone()))
        }
        fn detect_fish(
            &mut self,
            _: &BgrImage,
            _: &FishDetOptions<'_>,
        ) -> Result<Vec<FishDetection>, VisionError> {
            let w = self.world.lock().unwrap();
            let elapsed_ms = w.clock.now().saturating_duration_since(w.started_at).as_millis() as u64;
            if elapsed_ms < 2600 {
                Ok(vec![make_fish(510.0, 380.0, false)])
            } else {
                // Fish swam >200 px away from bobber at (500, 380).
                Ok(vec![make_fish(760.0, 380.0, false)])
            }
        }
        fn reticle_classifier(&mut self) -> &mut dyn ReticleClassifier {
            &mut self.reticle
        }
    }

    let mut backend = SwamAwayBackend {
        world: Arc::clone(&world),
        water,
        reticle: DummyReticle,
    };
    let escape_ctx = CastEscapeContext {
        drop_xy: RefPoint::new(500, 380),
        predicted_target_xy: (500.0, 380.0),
        last_fish_xy: (500.0, 380.0),
        fish_velocity: Some((90.0, 0.0)),
        target_is_gold: false,
        resume_after_ripple: true,
    };
    let mut monitor = InlandPredictiveEscapeMonitor::new(
        &bundle.fishing,
        &seg,
        escape_ctx,
        TargetFishQuality::All,
        2_600,
        3,
    );
    let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
    let wait_cfg = WaitBiteConfig {
        timeout_ms: 25_000,
        poll_interval_ms: 50,
        retract_timeout_ms: 1_500,
        ..WaitBiteConfig::default()
    };

    let outcome = wait_for_bite(
        &ctx,
        &bundle.fishing,
        &bundle.dialogue,
        &bundle.stamina,
        &mut guard,
        &wait_cfg,
        Some(|v: &FrameView<'_>, now, start| monitor.check_escaped(v, now, start, &mut backend)),
    )
    .expect("wait_for_bite should complete cleanly on escape");

    assert!(
        matches!(outcome, BiteOutcome::Escaped { retracted: true }),
        "expected early Escaped(retracted=true), got {outcome:?}"
    );
    assert!(
        clock.now().saturating_duration_since(started_at) < Duration::from_secs(12),
        "predictive escape monitor must retract well before full 25 s bite timeout"
    );
    assert_strict_walk_only_zero_move_abs_zero_right_click(&input.recorded());
}

#[test]
fn direct_flick_mode_fallback_works_with_zero_predictive_reach() {
    let bundle = FishingVisionBundle::new().unwrap();
    let clock = Arc::new(MockClock::new());
    let input = Arc::new(MockInputController::with_window(WindowState {
        hwnd: 1,
        client_origin: [0, 0],
        client_size: [REF_WIDTH, REF_HEIGHT],
        is_foreground: true,
        is_minimized: false,
        geometry_epoch: 1,
    }));
    input.arm(1).unwrap();

    let world = Arc::new(Mutex::new(InteractiveAimWorld {
        clock: Arc::clone(&clock),
        seq: 0,
        reticle_xy: (505.0, 380.0), // 5 px away -> within PR-7a 28 px tolerance
        fish_xy: (500.0, 380.0),
        fish_vx: 0.0,
        fish_start_at: clock.now(),
        keep_rod_active_after_cancel: false,
        retract_always_fails: false,
        lmb_pressed: false,
        last_frame: None,
    }));
    let frames: Arc<dyn FrameSource> = Arc::new(InteractiveAimFrames {
        world: Arc::clone(&world),
        input: Arc::clone(&input),
        last_processed_len: Mutex::new(0),
    });
    let (ctx, _tmp) = make_test_ctx(Arc::clone(&clock), frames, Arc::clone(&input), "direct_fb");

    let mut strategy = DirectFlickAimStrategy;
    assert!(!strategy.uses_predictive_reach());
    assert!(strategy.last_cast_escape_context().is_none());

    let mut water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    fill_mask_rect(&mut water, 220, 220, 1060, 620);
    let seg = make_seg(vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize], water.clone());
    let mut backend = WrappedBackend {
        world,
        water_mask: water,
        reticle: Box::new(|_: &BgrImage, _cx: i32, _cy: i32| {
            Ok(ReticleClassification {
                label: ReticleClass::Solid,
                confidence: 0.95,
                probs: [0.01, 0.02, 0.95, 0.02],
            })
        }),
    };
    let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
    let mut tracker = AdaptiveFlickTracker::new(CalibrationStore::memory_only());
    let cast_cfg = FlickCastConfig {
        initial_appear_wait_ms: 40,
        step_settle_ms: 40,
        ..FlickCastConfig::default()
    };

    let res = strategy
        .aim_and_cast_with_backend(
            &ctx,
            &bundle.fishing,
            &bundle.stamina,
            &mut guard,
            &mut backend,
            &mut tracker,
            &make_fish(500.0, 380.0, false),
            &seg,
            &cast_cfg,
            TargetFishQuality::All,
            &textured_pond_scene(0, 0),
        )
        .expect("DirectFlickAimStrategy fallback must succeed");
    assert!(matches!(res, FlickCastOutcome::CastReleased { steps: 0, .. }));
    assert_strict_walk_only_zero_move_abs_zero_right_click(&input.recorded());
}

// ===========================================================================
// 5. Full `run_pond_fishing_with_backend` E2E Closed Loop (Default `PredictiveFlick`)
// ===========================================================================

#[test]
fn pond_e2e_closed_loop_default_predictive_flick_swimming_fish_40px_quick_release_q5_red_line() {
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum E2eStage {
        PatrolTrack1,
        PatrolTrack2,
        ApproachMove,
        Aiming,
        WaitBite,
        Reeling,
        CatchDialogue,
        Done,
    }

    struct E2eWorld {
        clock: Arc<MockClock>,
        seq: u64,
        stage: E2eStage,
        camera_shift_x: i32,
        camera_shift_y: i32,
        fish_xy: (f64, f64),
        reticle_xy: (f64, f64),
        reel_frames: usize,
        red_release_seen: bool,
        dialogue_dismissed: bool,
        lmb_held: bool,
        last_frame: Option<Arc<Frame>>,
    }

    struct E2eFrames {
        world: Arc<Mutex<E2eWorld>>,
        input: Arc<MockInputController>,
        seen_len: Mutex<usize>,
    }

    impl E2eFrames {
        fn process_inputs(&self) {
            let rec = self.input.recorded();
            let mut seen = self.seen_len.lock().unwrap();
            let mut w = self.world.lock().unwrap();
            for ev in &rec[*seen..] {
                match ev {
                    RecordedInput::SetHeldDiff {
                        keys_down,
                        left_change,
                        ..
                    } => {
                        if !keys_down.is_empty() {
                            match w.stage {
                                E2eStage::PatrolTrack1 => {
                                    // Patrol walk shifts background down (+24 px) while fish swims right.
                                    w.camera_shift_y += 24;
                                    w.fish_xy = (380.0, 290.0);
                                    w.stage = E2eStage::PatrolTrack2;
                                }
                                E2eStage::PatrolTrack2 => {
                                    w.camera_shift_y += 24;
                                    w.fish_xy = (402.0, 314.0);
                                    w.stage = E2eStage::ApproachMove;
                                }
                                E2eStage::ApproachMove => {
                                    // Shore approach steps left -> background shifts right (+36 px),
                                    // bringing fish comfortably inside water and within dual-bank reach.
                                    w.camera_shift_x += 36;
                                    w.fish_xy = (460.0, 360.0);
                                }
                                _ => {}
                            }
                        }
                        if let Some(pressed) = left_change {
                            let prev_lmb = w.lmb_held;
                            w.lmb_held = *pressed;
                            if *pressed && matches!(w.stage, E2eStage::ApproachMove | E2eStage::PatrolTrack2) {
                                w.stage = E2eStage::Aiming;
                                // Start reticle 34 px behind predicted spot so 40 px quick release fires!
                                w.reticle_xy = (456.0, 360.0);
                            } else if !*pressed && prev_lmb && w.stage == E2eStage::Aiming {
                                // Cast released -> enter WaitBite!
                                w.stage = E2eStage::WaitBite;
                            } else if *pressed && w.stage == E2eStage::WaitBite {
                                // Hookset / start reeling.
                                w.stage = E2eStage::Reeling;
                                w.reel_frames = 0;
                            } else if !*pressed && prev_lmb && w.stage == E2eStage::Reeling {
                                // Q5 red-line fast release observed!
                                w.red_release_seen = true;
                            }
                        }
                    }
                    RecordedInput::Action(InputAction::MoveRel3d { dx, dy }) => {
                        if w.stage == E2eStage::Aiming {
                            w.reticle_xy.0 =
                                (w.reticle_xy.0 + f64::from(*dx) / 3.2).clamp(40.0, 1240.0);
                            w.reticle_xy.1 =
                                (w.reticle_xy.1 + f64::from(*dy) / 3.2).clamp(40.0, 680.0);
                        }
                    }
                    RecordedInput::Action(InputAction::KeyDown(LogicalKey::Interact)) => {
                        if w.stage == E2eStage::CatchDialogue {
                            w.dialogue_dismissed = true;
                            w.stage = E2eStage::Done;
                        }
                    }
                    _ => {}
                }
            }
            *seen = rec.len();
        }

        fn next_frame(&self) -> Arc<Frame> {
            self.process_inputs();
            let mut w = self.world.lock().unwrap();
            w.seq += 1;
            let now = w.clock.now();
            let mut img = textured_pond_scene(w.camera_shift_x, w.camera_shift_y);

            match w.stage {
                E2eStage::PatrolTrack1 | E2eStage::PatrolTrack2 | E2eStage::ApproachMove => {
                    draw_idle_hud(&mut img);
                }
                E2eStage::Aiming => {
                    draw_active_rod_hud(&mut img);
                    draw_cast_reticle(
                        &mut img,
                        RefPoint::new(w.reticle_xy.0.round() as u32, w.reticle_xy.1.round() as u32),
                    );
                }
                E2eStage::WaitBite => {
                    draw_active_rod_hud(&mut img);
                    draw_floating_bobber(&mut img, RefPoint::new(470, 360));
                    draw_bite_icon(&mut img, 610, 260);
                }
                E2eStage::Reeling => {
                    w.reel_frames += 1;
                    if w.red_release_seen && w.lmb_held && w.reel_frames >= 6 {
                        w.stage = E2eStage::CatchDialogue;
                        draw_catch_dialogue(&mut img);
                    } else {
                        for y in 120..560u32 {
                            for x in 240..1040u32 {
                                let wave = (((x / 19 + y / 13) % 6) as u8) * 7;
                                let ripple = (((x * 3 + y * 5) % 17) as u8) * 2;
                                img.set_pixel(
                                    x,
                                    y,
                                    [
                                        118u8.saturating_add(wave),
                                        88u8.saturating_add(ripple),
                                        32u8.saturating_add(wave / 2),
                                    ],
                                );
                            }
                        }
                        draw_active_rod_hud(&mut img);
                        // Frames 2..=3 show taut red tension line -> triggers Q5 45 ms pure LMB release!
                        if (2..=3).contains(&w.reel_frames) {
                            draw_line(&mut img, 540, 210, 740, 360, [30, 35, 250], 1);
                        }
                    }
                }
                E2eStage::CatchDialogue => {
                    draw_active_rod_hud(&mut img);
                    draw_catch_dialogue(&mut img);
                }
                E2eStage::Done => {
                    draw_idle_hud(&mut img);
                }
            }

            let frame = bgr_to_frame(&img, w.seq, now);
            w.last_frame = Some(Arc::clone(&frame));
            frame
        }
    }

    impl FrameSource for E2eFrames {
        fn latest_frame(&self) -> Option<Arc<Frame>> {
            self.world.lock().unwrap().last_frame.clone()
        }
        fn wait_frame_after_seq(
            &self,
            _prev_seq: u64,
            _timeout: Duration,
        ) -> Result<Arc<Frame>, PlatformError> {
            self.world
                .lock()
                .unwrap()
                .clock
                .advance(Duration::from_millis(30));
            Ok(self.next_frame())
        }
        fn capture_fresh_after(
            &self,
            min_captured_at: Instant,
            _timeout: Duration,
        ) -> Result<Arc<Frame>, PlatformError> {
            let now = self.world.lock().unwrap().clock.now();
            if now <= min_captured_at {
                self.world.lock().unwrap().clock.advance(
                    min_captured_at.saturating_duration_since(now) + Duration::from_millis(15),
                );
            }
            Ok(self.next_frame())
        }
        fn close(&self) {}
    }

    struct E2eReticle;
    impl ReticleClassifier for E2eReticle {
        fn classify(
            &mut self,
            _: &BgrImage,
            _cx: i32,
            _cy: i32,
        ) -> Result<ReticleClassification, VisionError> {
            Ok(ReticleClassification {
                label: ReticleClass::Solid,
                confidence: 0.96,
                probs: [0.01, 0.01, 0.96, 0.02],
            })
        }
    }

    struct E2eBackend {
        world: Arc<Mutex<E2eWorld>>,
        reticle: E2eReticle,
    }

    impl PondAiBackend for E2eBackend {
        fn segment_inland(&mut self, _: &BgrImage) -> Result<InlandSegResult, VisionError> {
            let w = self.world.lock().unwrap();
            let mut wl = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
            let mut water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
            fill_mask_rect(&mut wl, 634, 120, 646, 640);
            // Before approach, shore is >120 px left of player; after approach step, water shifts
            // close to player (`<= 95 px`) so approach stops and enters Aim.
            let water_right_x = if w.camera_shift_x > 0 { 570 } else { 490 };
            fill_mask_rect(&mut water, 160, 180, water_right_x, 620);
            Ok(make_seg(wl, water))
        }

        fn detect_fish(
            &mut self,
            _: &BgrImage,
            _: &FishDetOptions<'_>,
        ) -> Result<Vec<FishDetection>, VisionError> {
            let w = self.world.lock().unwrap();
            match w.stage {
                // First patrol tick: fish above cast-ready band (`y = 190`, outside reach) -> patrol walks.
                E2eStage::PatrolTrack1 => Ok(vec![make_fish(360.0, 190.0, false)]),
                // Second patrol tick: fish now visible at `(380, 290)` while far from shore -> enters Approach.
                E2eStage::PatrolTrack2 => Ok(vec![make_fish(w.fish_xy.0, w.fish_xy.1, false)]),
                // Approach & Aim: fish continues swimming right (+X) in water.
                E2eStage::ApproachMove => Ok(vec![make_fish(w.fish_xy.0, w.fish_xy.1, false)]),
                E2eStage::Aiming => Ok(vec![make_fish(w.fish_xy.0 + 18.0, w.fish_xy.1, false)]),
                _ => Ok(vec![]),
            }
        }

        fn reticle_classifier(&mut self) -> &mut dyn ReticleClassifier {
            &mut self.reticle
        }
    }

    let clock = Arc::new(MockClock::new());
    let input = Arc::new(MockInputController::with_window(WindowState {
        hwnd: 1,
        client_origin: [0, 0],
        client_size: [REF_WIDTH, REF_HEIGHT],
        is_foreground: true,
        is_minimized: false,
        geometry_epoch: 1,
    }));
    input.arm(1).unwrap();

    let world = Arc::new(Mutex::new(E2eWorld {
        clock: Arc::clone(&clock),
        seq: 0,
        stage: E2eStage::PatrolTrack1,
        camera_shift_x: 0,
        camera_shift_y: 0,
        fish_xy: (360.0, 190.0),
        reticle_xy: (456.0, 360.0),
        reel_frames: 0,
        red_release_seen: false,
        dialogue_dismissed: false,
        lmb_held: false,
        last_frame: None,
    }));
    let frames: Arc<dyn FrameSource> = Arc::new(E2eFrames {
        world: Arc::clone(&world),
        input: Arc::clone(&input),
        seen_len: Mutex::new(0),
    });
    let (ctx, _tmp_diag) = make_test_ctx(Arc::clone(&clock), frames, Arc::clone(&input), "pred_e2e");

    let cfg = PondFishingConfig {
        max_catches: 1,
        no_catch_timeout_min: 5,
        ..Default::default()
    };
    assert_eq!(
        cfg.aim_mode,
        PondAimMode::PredictiveFlick,
        "PondFishingConfig::default() must default to PredictiveFlick"
    );

    let mut runtime_cfg = PondRuntimeConfig::from_pond_config(&cfg);
    runtime_cfg.pitch.steps = 1;
    runtime_cfg.pitch.step_delay_ms = 0;
    runtime_cfg.pitch.settle_ms = 0;
    runtime_cfg.cast.initial_appear_wait_ms = 50;
    runtime_cfg.cast.step_settle_ms = 40;
    runtime_cfg.cast.timeout_ms = 1_500;
    runtime_cfg.wait_bite.timeout_ms = 2_000;
    runtime_cfg.wait_bite.poll_interval_ms = 20;
    runtime_cfg.reel.timeout_ms = 2_000;
    runtime_cfg.reel.poll_interval_ms = 25;
    runtime_cfg.reel.red_cooldown_ms = 45;
    runtime_cfg.reel.dialogue.timeout_ms = 1_500;
    runtime_cfg.reel.dialogue.advance_settle_ms = 20;
    runtime_cfg.reel.dialogue.clear_confirm_ms = 20;
    runtime_cfg.save_safety_diagnostics = false;

    let tmp_cal = make_temp_dir("pred_e2e_ro_cal");
    let ro_cal_path = tmp_cal.0.join("fishing_calibration.json");
    let store = CalibrationStore::read_only(Some(ro_cal_path.clone()));

    let mut backend = E2eBackend {
        world: Arc::clone(&world),
        reticle: E2eReticle,
    };
    let mut strategy = PredictiveFlickAimStrategy::default();

    let summary =
        run_pond_fishing_with_backend(&cfg, &ctx, &mut backend, &mut strategy, store, &runtime_cfg)
            .expect("PR-7b default PredictiveFlick E2E closed loop must succeed");

    assert_eq!(summary.core.stats.catches, 1);
    assert_eq!(summary.core.stats.casts, 1);
    assert_eq!(
        summary.core.stop_trigger,
        Some(FishingStopTrigger::MaxCatches(1))
    );
    assert!(summary.phases_visited.contains(&PondPhase::Patrol));
    assert!(summary.phases_visited.contains(&PondPhase::Approach));
    assert!(summary.phases_visited.contains(&PondPhase::Aim));
    assert!(summary.phases_visited.contains(&PondPhase::WaitBite));
    assert!(summary.phases_visited.contains(&PondPhase::Reel));
    assert!(
        world.lock().unwrap().red_release_seen,
        "Q5 red-line fast release must have fired during Reel"
    );
    assert!(
        world.lock().unwrap().dialogue_dismissed,
        "catch dialogue must have been dismissed via Interact"
    );
    assert!(
        strategy.last_summary().is_some_and(|s| s.quick_released),
        "predictive aim must have executed 40 px quick release"
    );
    assert!(
        !ro_cal_path.exists(),
        "ReadOnly calibration store must guarantee ZERO disk writes"
    );
    assert_strict_walk_only_zero_move_abs_zero_right_click(&input.recorded());
}

// ===========================================================================
// 6. `PondFishingConfig` Backward-Compatible JSON (`aim_mode`)
// ===========================================================================

#[test]
fn pond_fishing_config_old_json_defaults_to_predictive_flick_and_rejects_unknown() {
    // Minimal legacy JSON without `aim_mode`, `patrol_mode`, or `route_mode`.
    let legacy_json = r#"{
        "intra_threads": 4,
        "inter_threads": 1,
        "use_directml": false,
        "max_catches": 10
    }"#;
    let parsed_legacy: PondFishingConfig =
        serde_json::from_str(legacy_json).expect("legacy pond JSON must deserialize cleanly");
    assert_eq!(parsed_legacy.aim_mode, PondAimMode::PredictiveFlick);
    assert_eq!(parsed_legacy.patrol_mode, PondPatrolMode::Auto);
    assert_eq!(parsed_legacy.route_mode, PondRouteMode::Loop);
    assert_eq!(parsed_legacy.max_catches, 10);

    // PR-7a JSON without `aim_mode` defaults to `PredictiveFlick`.
    let pr7a_json = r#"{
        "max_catches": 5,
        "patrol_mode": "water_edge",
        "route_mode": "turnaround"
    }"#;
    let parsed_pr7a: PondFishingConfig =
        serde_json::from_str(pr7a_json).expect("PR-7a JSON must deserialize cleanly");
    assert_eq!(parsed_pr7a.aim_mode, PondAimMode::PredictiveFlick);
    assert_eq!(parsed_pr7a.patrol_mode, PondPatrolMode::WaterEdge);
    assert_eq!(parsed_pr7a.route_mode, PondRouteMode::Turnaround);

    // Explicit `direct_flick` and `predictive_flick` round-trip.
    let direct_json = r#"{"max_catches": 2, "aim_mode": "direct_flick"}"#;
    let parsed_direct: PondFishingConfig =
        serde_json::from_str(direct_json).expect("direct_flick JSON must deserialize");
    assert_eq!(parsed_direct.aim_mode, PondAimMode::DirectFlick);
    let roundtrip = serde_json::to_string(&parsed_direct).unwrap();
    assert!(roundtrip.contains("\"direct_flick\""));

    // Unknown field still fails closed (`deny_unknown_fields`).
    assert!(serde_json::from_str::<PondFishingConfig>(r#"{"aim_mode":"predictive_flick","extra":1}"#).is_err());
    assert!(serde_json::from_str::<PondFishingConfig>(r#"{"aim_mode":"independent_reticle"}"#).is_err());
}

// ===========================================================================
// 7. Round 1 Review Regression Tests (R1–R10)
// ===========================================================================

#[test]
fn r1_all_land_invalid_mask_and_dry_reticle_fail_closed() {
    let bundle = FishingVisionBundle::new().unwrap();
    let scene = textured_pond_scene(0, 0);

    // R1-A: All-land mask (water_px == 0) MUST fail closed (never CastReleased even on Solid).
    {
        let clock = Arc::new(MockClock::new());
        let input = Arc::new(MockInputController::with_window(WindowState {
            hwnd: 1,
            client_origin: [0, 0],
            client_size: [REF_WIDTH, REF_HEIGHT],
            is_foreground: true,
            is_minimized: false,
            geometry_epoch: 1,
        }));
        input.arm(1).unwrap();
        let all_land_seg = make_seg(
            vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize],
            vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize],
        );
        assert!(compute_safe_predicted_target((500.0, 380.0), (0.0, 0.0), &all_land_seg, true).is_none());

        let world = Arc::new(Mutex::new(InteractiveAimWorld {
            clock: Arc::clone(&clock),
            seq: 0,
            reticle_xy: (500.0, 380.0),
            fish_xy: (500.0, 380.0),
            fish_vx: 0.0,
            fish_start_at: clock.now(),
            keep_rod_active_after_cancel: false,
            retract_always_fails: false,
            lmb_pressed: false,
            last_frame: None,
        }));
        let frames: Arc<dyn FrameSource> = Arc::new(InteractiveAimFrames {
            world: Arc::clone(&world),
            input: Arc::clone(&input),
            last_processed_len: Mutex::new(0),
        });
        let (ctx, _tmp) = make_test_ctx(Arc::clone(&clock), frames, Arc::clone(&input), "r1_land");
        let mut backend = WrappedBackend {
            world,
            water_mask: all_land_seg.water_mask.clone(),
            reticle: Box::new(|_: &BgrImage, _cx: i32, _cy: i32| {
                Ok(ReticleClassification {
                    label: ReticleClass::Solid,
                    confidence: 0.99,
                    probs: [0.0, 0.01, 0.99, 0.0],
                })
            }),
        };
        let mut strategy = PredictiveFlickAimStrategy::default();
        let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
        let mut tracker = AdaptiveFlickTracker::new(CalibrationStore::memory_only());
        let res = strategy
            .aim_and_cast_with_backend(
                &ctx,
                &bundle.fishing,
                &bundle.stamina,
                &mut guard,
                &mut backend,
                &mut tracker,
                &make_fish(500.0, 380.0, false),
                &all_land_seg,
                &FlickCastConfig::default(),
                TargetFishQuality::All,
                &scene,
            )
            .expect("all-land mask must cancel cleanly");
        assert!(matches!(res, FlickCastOutcome::Cancelled { .. }));
        assert_strict_walk_only_zero_move_abs_zero_right_click(&input.recorded());
    }

    // R1-B: Malformed water_mask length MUST fail closed.
    let malformed_seg = InlandSegResult {
        width: REF_WIDTH,
        height: REF_HEIGHT,
        white_line_mask: vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize],
        water_mask: vec![255u8; 16], // wrong length
        soil_mask: None,
        white_line_px: 0,
        water_px: 16,
        soil_px: 0,
    };
    assert!(compute_safe_predicted_target((500.0, 380.0), (0.0, 0.0), &malformed_seg, true).is_none());

    // R1-C: Astra counterexample — water x < 500, fish at (489, 380), Solid reticle starts on dry
    //       land at (505, 380) (only 16 px away). Must NOT quick-release on dry land; must steer
    //       left into verified safe water (x < 498) before releasing!
    {
        let clock = Arc::new(MockClock::new());
        let input = Arc::new(MockInputController::with_window(WindowState {
            hwnd: 1,
            client_origin: [0, 0],
            client_size: [REF_WIDTH, REF_HEIGHT],
            is_foreground: true,
            is_minimized: false,
            geometry_epoch: 1,
        }));
        input.arm(1).unwrap();
        let mut water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
        fill_mask_rect(&mut water, 200, 220, 500, 560);
        let seg = make_seg(vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize], water.clone());

        let world = Arc::new(Mutex::new(InteractiveAimWorld {
            clock: Arc::clone(&clock),
            seq: 0,
            reticle_xy: (505.0, 380.0), // dry land center, 16 px from (489, 380)
            fish_xy: (489.0, 380.0),
            fish_vx: 0.0,
            fish_start_at: clock.now(),
            keep_rod_active_after_cancel: false,
            retract_always_fails: false,
            lmb_pressed: false,
            last_frame: None,
        }));
        let frames: Arc<dyn FrameSource> = Arc::new(InteractiveAimFrames {
            world: Arc::clone(&world),
            input: Arc::clone(&input),
            last_processed_len: Mutex::new(0),
        });
        let (ctx, _tmp) = make_test_ctx(Arc::clone(&clock), frames, Arc::clone(&input), "r1_dry");
        let mut backend = WrappedBackend {
            world,
            water_mask: water,
            reticle: Box::new(|_: &BgrImage, _cx: i32, _cy: i32| {
                Ok(ReticleClassification {
                    label: ReticleClass::Solid,
                    confidence: 0.96,
                    probs: [0.01, 0.02, 0.96, 0.01],
                })
            }),
        };
        let mut strategy = PredictiveFlickAimStrategy::default();
        let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
        let mut tracker = AdaptiveFlickTracker::new(CalibrationStore::memory_only());
        let cast_cfg = FlickCastConfig {
            initial_appear_wait_ms: 40,
            step_settle_ms: 40,
            ..FlickCastConfig::default()
        };
        let res = strategy
            .aim_and_cast_with_backend(
                &ctx,
                &bundle.fishing,
                &bundle.stamina,
                &mut guard,
                &mut backend,
                &mut tracker,
                &make_fish(489.0, 380.0, false),
                &seg,
                &cast_cfg,
                TargetFishQuality::All,
                &scene,
            )
            .expect("reticle should steer off dry shore into water before releasing");
        match res {
            FlickCastOutcome::CastReleased { drop_xy, steps, .. } => {
                assert!(
                    steps >= 1 && drop_xy.x <= 497,
                    "must NOT quick-release on dry (505,380); expected steered water drop, got drop={drop_xy:?} steps={steps}"
                );
            }
            other => panic!("expected steered water CastReleased, got {other:?}"),
        }
    }

    // R1-D: Unsafe fish center sitting on dry land (530, 380) when water is x < 500 -> cancels!
    {
        let clock = Arc::new(MockClock::new());
        let input = Arc::new(MockInputController::with_window(WindowState {
            hwnd: 1,
            client_origin: [0, 0],
            client_size: [REF_WIDTH, REF_HEIGHT],
            is_foreground: true,
            is_minimized: false,
            geometry_epoch: 1,
        }));
        input.arm(1).unwrap();
        let mut water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
        fill_mask_rect(&mut water, 200, 220, 500, 560);
        let seg = make_seg(vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize], water.clone());
        assert!(compute_safe_predicted_target((530.0, 380.0), (0.0, 0.0), &seg, true).is_none());

        let world = Arc::new(Mutex::new(InteractiveAimWorld {
            clock: Arc::clone(&clock),
            seq: 0,
            reticle_xy: (530.0, 380.0),
            fish_xy: (530.0, 380.0),
            fish_vx: 0.0,
            fish_start_at: clock.now(),
            keep_rod_active_after_cancel: false,
            retract_always_fails: false,
            lmb_pressed: false,
            last_frame: None,
        }));
        let frames: Arc<dyn FrameSource> = Arc::new(InteractiveAimFrames {
            world: Arc::clone(&world),
            input: Arc::clone(&input),
            last_processed_len: Mutex::new(0),
        });
        let (ctx, _tmp) = make_test_ctx(Arc::clone(&clock), frames, Arc::clone(&input), "r1_dry_fish");
        let mut backend = WrappedBackend {
            world,
            water_mask: water,
            reticle: Box::new(|_: &BgrImage, _cx: i32, _cy: i32| {
                Ok(ReticleClassification {
                    label: ReticleClass::Solid,
                    confidence: 0.96,
                    probs: [0.01, 0.02, 0.96, 0.01],
                })
            }),
        };
        let mut strategy = PredictiveFlickAimStrategy::default();
        let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
        let mut tracker = AdaptiveFlickTracker::new(CalibrationStore::memory_only());
        let cast_cfg = FlickCastConfig {
            red_cancel_streak: 2,
            initial_appear_wait_ms: 40,
            step_settle_ms: 40,
            cancel_settle_ms: 50,
            water_cancel_settle_ms: 150,
            ..FlickCastConfig::default()
        };
        let res = strategy
            .aim_and_cast_with_backend(
                &ctx,
                &bundle.fishing,
                &bundle.stamina,
                &mut guard,
                &mut backend,
                &mut tracker,
                &make_fish(530.0, 380.0, false),
                &seg,
                &cast_cfg,
                TargetFishQuality::All,
                &scene,
            )
            .expect("dry fish center must cancel cleanly");
        assert!(matches!(res, FlickCastOutcome::Cancelled { .. }));
    }
}

#[test]
fn r2_stale_solid_frame_after_slow_inference_does_not_release() {
    let bundle = FishingVisionBundle::new().unwrap();
    let clock = Arc::new(MockClock::new());
    let input = Arc::new(MockInputController::with_window(WindowState {
        hwnd: 1,
        client_origin: [0, 0],
        client_size: [REF_WIDTH, REF_HEIGHT],
        is_foreground: true,
        is_minimized: false,
        geometry_epoch: 1,
    }));
    input.arm(1).unwrap();

    let mut water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    fill_mask_rect(&mut water, 220, 220, 1060, 620);
    let seg = make_seg(vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize], water.clone());

    let world = Arc::new(Mutex::new(InteractiveAimWorld {
        clock: Arc::clone(&clock),
        seq: 0,
        reticle_xy: (580.0, 380.0), // 20 px from fish -> would quick-release if fresh
        fish_xy: (600.0, 380.0),
        fish_vx: 0.0,
        fish_start_at: clock.now(),
        keep_rod_active_after_cancel: false,
        retract_always_fails: false,
        lmb_pressed: false,
        last_frame: None,
    }));
    let frames: Arc<dyn FrameSource> = Arc::new(InteractiveAimFrames {
        world: Arc::clone(&world),
        input: Arc::clone(&input),
        last_processed_len: Mutex::new(0),
    });
    let (ctx, _tmp) = make_test_ctx(Arc::clone(&clock), frames, Arc::clone(&input), "r2_stale");

    let cls_clock = Arc::clone(&clock);
    let mut call_idx = 0usize;
    let mut backend = WrappedBackend {
        world,
        water_mask: water,
        reticle: Box::new(move |_: &BgrImage, _cx: i32, _cy: i32| {
            call_idx += 1;
            if call_idx == 1 {
                // Slow 500 ms inference makes this Solid observation stale (> 250 ms),
                // even though the 3500 ms aim deadline has NOT expired.
                cls_clock.advance(Duration::from_millis(500));
                Ok(ReticleClassification {
                    label: ReticleClass::Solid,
                    confidence: 0.98,
                    probs: [0.0, 0.01, 0.98, 0.01],
                })
            } else {
                // By the time a fresh frame is captured, reticle is now Red!
                Ok(ReticleClassification {
                    label: ReticleClass::Red,
                    confidence: 0.95,
                    probs: [0.01, 0.02, 0.02, 0.95],
                })
            }
        }),
    };
    let mut strategy = PredictiveFlickAimStrategy::default();
    let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
    let mut tracker = AdaptiveFlickTracker::new(CalibrationStore::memory_only());
    let cast_cfg = FlickCastConfig {
        timeout_ms: 3_500,
        red_cancel_streak: 2,
        initial_appear_wait_ms: 40,
        step_settle_ms: 40,
        cancel_settle_ms: 50,
        ..FlickCastConfig::default()
    };

    let res = strategy
        .aim_and_cast_with_backend(
            &ctx,
            &bundle.fishing,
            &bundle.stamina,
            &mut guard,
            &mut backend,
            &mut tracker,
            &make_fish(600.0, 380.0, false),
            &seg,
            &cast_cfg,
            TargetFishQuality::All,
            &textured_pond_scene(0, 0),
        )
        .expect("stale Solid followed by Red must cancel cleanly");
    assert!(
        matches!(
            res,
            FlickCastOutcome::Cancelled {
                reason: FlickCancelReason::OutOfRangeRed,
                on_red: true,
                ..
            }
        ),
        "expected OutOfRangeRed on_red=true cancel, got {res:?}"
    );
    assert_eq!(guard.stats().casts, 0, "stale Solid must NOT commit a cast");
    assert_strict_walk_only_zero_move_abs_zero_right_click(&input.recorded());
}

#[test]
fn r3_failed_and_expired_live_handoff_clears_stale_velocity_and_allows_fresh_aim_tracking() {
    let bundle = FishingVisionBundle::new().unwrap();
    let scene = textured_pond_scene(0, 0);
    let mut water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    fill_mask_rect(&mut water, 220, 220, 1060, 620);
    let seg = make_seg(vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize], water.clone());

    // R3-A: Patrol tracks Fish A swimming right (+110 px/s). On Aim frame 1, Fish B enters
    //       the same association gate -> `handoff` fails (`live_match_not_unique`) -> MUST clear
    //       Fish A's pre-seeded velocity/lead so zero stale lead is applied!
    {
        let clock = Arc::new(MockClock::new());
        let input = Arc::new(MockInputController::with_window(WindowState {
            hwnd: 1,
            client_origin: [0, 0],
            client_size: [REF_WIDTH, REF_HEIGHT],
            is_foreground: true,
            is_minimized: false,
            geometry_epoch: 1,
        }));
        input.arm(1).unwrap();

        let t0 = clock.now();
        let mut strategy = PredictiveFlickAimStrategy::default();
        strategy.observe_patrol_frame(&scene, &[make_fish(460.0, 380.0, false)], t0, false);
        clock.advance(Duration::from_millis(200));
        strategy.observe_patrol_frame(&scene, &[make_fish(482.0, 380.0, false)], clock.now(), false);
        clock.advance(Duration::from_millis(200));
        let initial = make_fish(504.0, 380.0, false);
        strategy.observe_patrol_frame(&scene, &[initial.clone()], clock.now(), false);

        struct AmbiguousBackend {
            water: Vec<u8>,
            reticle: Box<dyn ReticleClassifier>,
        }
        impl PondAiBackend for AmbiguousBackend {
            fn segment_inland(&mut self, _: &BgrImage) -> Result<InlandSegResult, VisionError> {
                Ok(make_seg(vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize], self.water.clone()))
            }
            fn detect_fish(&mut self, _: &BgrImage, _: &FishDetOptions<'_>) -> Result<Vec<FishDetection>, VisionError> {
                // Two fishes right inside the gate: triggers `live_match_not_unique`!
                Ok(vec![make_fish(512.0, 380.0, false), make_fish(520.0, 384.0, false)])
            }
            fn reticle_classifier(&mut self) -> &mut dyn ReticleClassifier {
                self.reticle.as_mut()
            }
        }

        let world = Arc::new(Mutex::new(InteractiveAimWorld {
            clock: Arc::clone(&clock),
            seq: 0,
            reticle_xy: (512.0, 380.0),
            fish_xy: (512.0, 380.0),
            fish_vx: 0.0,
            fish_start_at: clock.now(),
            keep_rod_active_after_cancel: false,
            retract_always_fails: false,
            lmb_pressed: false,
            last_frame: None,
        }));
        let frames: Arc<dyn FrameSource> = Arc::new(InteractiveAimFrames {
            world,
            input: Arc::clone(&input),
            last_processed_len: Mutex::new(0),
        });
        let (ctx, _tmp) = make_test_ctx(Arc::clone(&clock), frames, Arc::clone(&input), "r3_ambig");
        let mut backend = AmbiguousBackend {
            water: water.clone(),
            reticle: Box::new(|_: &BgrImage, _cx: i32, _cy: i32| {
                Ok(ReticleClassification {
                    label: ReticleClass::Solid,
                    confidence: 0.96,
                    probs: [0.01, 0.01, 0.96, 0.02],
                })
            }),
        };
        let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
        let mut tracker = AdaptiveFlickTracker::new(CalibrationStore::memory_only());
        let cast_cfg = FlickCastConfig {
            initial_appear_wait_ms: 80,
            step_settle_ms: 40,
            ..FlickCastConfig::default()
        };
        let res = strategy
            .aim_and_cast_with_backend(
                &ctx,
                &bundle.fishing,
                &bundle.stamina,
                &mut guard,
                &mut backend,
                &mut tracker,
                &initial,
                &seg,
                &cast_cfg,
                TargetFishQuality::All,
                &scene,
            )
            .expect("ambiguous handoff cast should still release cleanly with zero stale lead");
        assert!(matches!(res, FlickCastOutcome::CastReleased { .. }));
        let summary = strategy.last_summary().unwrap();
        assert!(
            !summary.handoff.as_ref().unwrap().matched,
            "handoff must report unmatched on ambiguous multi-fish"
        );
        assert_eq!(
            summary.raw_lead_px,
            (0.0, 0.0),
            "failed live handoff MUST wipe pre-seeded patrol velocity/lead"
        );
        assert_eq!(summary.safe_lead_px, (0.0, 0.0));
    }

    // R3-B: Expired patrol observation (> 600 ms) must stop retrying patrol handoff so subsequent
    //       Aim frames independently establish fresh velocity (-100 px/s left!).
    {
        let clock = Arc::new(MockClock::new());
        let input = Arc::new(MockInputController::with_window(WindowState {
            hwnd: 1,
            client_origin: [0, 0],
            client_size: [REF_WIDTH, REF_HEIGHT],
            is_foreground: true,
            is_minimized: false,
            geometry_epoch: 1,
        }));
        input.arm(1).unwrap();

        let t0 = clock.now();
        let mut strategy = PredictiveFlickAimStrategy::default();
        strategy.observe_patrol_frame(&scene, &[make_fish(580.0, 380.0, false)], t0, false);
        clock.advance(Duration::from_millis(200));
        let initial = make_fish(600.0, 380.0, false); // old +100 px/s right
        strategy.observe_patrol_frame(&scene, &[initial.clone()], clock.now(), false);
        // Expire patrol observation (> 600 ms).
        clock.advance(Duration::from_millis(800));

        let aim_start = clock.now();
        let world = Arc::new(Mutex::new(InteractiveAimWorld {
            clock: Arc::clone(&clock),
            seq: 0,
            reticle_xy: (760.0, 380.0), // far right so Aim takes >=2 steps before Solid
            fish_xy: (600.0, 380.0),
            fish_vx: -100.0, // NOW swimming LEFT!
            fish_start_at: aim_start,
            keep_rod_active_after_cancel: false,
            retract_always_fails: false,
            lmb_pressed: false,
            last_frame: None,
        }));
        let frames: Arc<dyn FrameSource> = Arc::new(InteractiveAimFrames {
            world: Arc::clone(&world),
            input: Arc::clone(&input),
            last_processed_len: Mutex::new(0),
        });
        let (ctx, _tmp) = make_test_ctx(Arc::clone(&clock), frames, Arc::clone(&input), "r3_expired");
        let mut polls = 0usize;
        let mut backend = WrappedBackend {
            world,
            water_mask: water,
            reticle: Box::new(move |_: &BgrImage, _cx: i32, _cy: i32| {
                polls += 1;
                let label = if polls >= 3 {
                    ReticleClass::Solid
                } else {
                    ReticleClass::Miss
                };
                Ok(ReticleClassification {
                    label,
                    confidence: 0.95,
                    probs: [0.01, 0.02, 0.95, 0.02],
                })
            }),
        };
        let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
        let mut tracker = AdaptiveFlickTracker::new(CalibrationStore::memory_only());
        let cast_cfg = FlickCastConfig {
            initial_appear_wait_ms: 60,
            step_settle_ms: 100,
            ..FlickCastConfig::default()
        };
        let res = strategy
            .aim_and_cast_with_backend(
                &ctx,
                &bundle.fishing,
                &bundle.stamina,
                &mut guard,
                &mut backend,
                &mut tracker,
                &initial,
                &seg,
                &cast_cfg,
                TargetFishQuality::All,
                &scene,
            )
            .expect("expired handoff should recover via independent Aim velocity tracking");
        assert!(matches!(res, FlickCastOutcome::CastReleased { .. }));
        let summary = strategy.last_summary().unwrap();
        assert!(
            summary.safe_lead_px.0 < -5.0,
            "after expired patrol handoff, consecutive Aim frames must learn new -X lead, got {:?}",
            summary.safe_lead_px
        );
    }
}

#[test]
fn r4_unified_capture_timestamps_under_inference_jitter_and_e2e_response_latency() {
    let bundle = FishingVisionBundle::new().unwrap();
    let scene = textured_pond_scene(0, 0);
    let mut water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    fill_mask_rect(&mut water, 220, 220, 1060, 620);
    let seg = make_seg(vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize], water.clone());

    // R4-A: Runner passes `cur_frame.captured_at` (not post-inference `ctx.now()`), so inference
    //       duration jitter (20 ms vs 120 ms) on two frames captured 200 ms apart preserves exact
    //       100 px/s speed instead of degrading to ~66.7 px/s.
    {
        let clock = Arc::new(MockClock::new());
        let input = Arc::new(MockInputController::with_window(WindowState {
            hwnd: 1,
            client_origin: [0, 0],
            client_size: [REF_WIDTH, REF_HEIGHT],
            is_foreground: true,
            is_minimized: false,
            geometry_epoch: 1,
        }));
        input.arm(1).unwrap();

        struct JitterFrames {
            clock: Arc<MockClock>,
            t0: Instant,
            seq: Mutex<u64>,
            last: Mutex<Option<Arc<Frame>>>,
        }
        impl JitterFrames {
            fn make(&self, captured_at: Instant) -> Arc<Frame> {
                let mut s = self.seq.lock().unwrap();
                *s += 1;
                let mut img = textured_pond_scene(0, 0);
                draw_idle_hud(&mut img);
                let f = bgr_to_frame(&img, *s, captured_at);
                *self.last.lock().unwrap() = Some(Arc::clone(&f));
                f
            }
        }
        impl FrameSource for JitterFrames {
            fn latest_frame(&self) -> Option<Arc<Frame>> {
                self.last.lock().unwrap().clone()
            }
            fn wait_frame_after_seq(&self, _p: u64, _t: Duration) -> Result<Arc<Frame>, PlatformError> {
                let s = *self.seq.lock().unwrap();
                let cap = if s <= 1 {
                    self.t0
                } else {
                    self.t0 + Duration::from_millis(200)
                };
                if self.clock.now() < cap {
                    self.clock.advance(cap.saturating_duration_since(self.clock.now()));
                }
                Ok(self.make(cap))
            }
            fn capture_fresh_after(&self, min_at: Instant, _t: Duration) -> Result<Arc<Frame>, PlatformError> {
                // Force patrol tick 2 capture timestamp to exact t0 + 200 ms.
                let cap = (self.t0 + Duration::from_millis(200)).max(min_at + Duration::from_millis(1));
                if self.clock.now() < cap {
                    self.clock.advance(cap.saturating_duration_since(self.clock.now()));
                }
                Ok(self.make(cap))
            }
            fn close(&self) {}
        }

        struct JitterBackend {
            clock: Arc<MockClock>,
            water: Vec<u8>,
            calls: usize,
            reticle: Box<dyn ReticleClassifier>,
        }
        impl PondAiBackend for JitterBackend {
            fn segment_inland(&mut self, _: &BgrImage) -> Result<InlandSegResult, VisionError> {
                let mut wl = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
                fill_mask_rect(&mut wl, 634, 120, 646, 640);
                Ok(make_seg(wl, self.water.clone()))
            }
            fn detect_fish(&mut self, _: &BgrImage, _: &FishDetOptions<'_>) -> Result<Vec<FishDetection>, VisionError> {
                self.calls += 1;
                if self.calls == 1 {
                    self.clock.advance(Duration::from_millis(20)); // fast 20 ms inference
                    Ok(vec![make_fish(360.0, 110.0, false)]) // y=110 < INLAND_FISH_MIN_Y -> stays in Patrol
                } else {
                    self.clock.advance(Duration::from_millis(120)); // slow 120 ms inference
                    Ok(vec![make_fish(380.0, 110.0, false)]) // +20 px over 200 ms = 100 px/s
                }
            }
            fn reticle_classifier(&mut self) -> &mut dyn ReticleClassifier {
                self.reticle.as_mut()
            }
        }

        let t0 = clock.now();
        let frames: Arc<dyn FrameSource> = Arc::new(JitterFrames {
            clock: Arc::clone(&clock),
            t0,
            seq: Mutex::new(0),
            last: Mutex::new(None),
        });
        let (ctx, _tmp) = make_test_ctx(Arc::clone(&clock), frames, Arc::clone(&input), "r4_jitter");
        let mut side_water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
        // Keep pond water strictly to the left of the white line (`x < 520`) so patrol walks
        // straight forward (`yaw_dx == 0`) rather than pivoting away from water ahead.
        fill_mask_rect(&mut side_water, 200, 140, 520, 620);
        let mut backend = JitterBackend {
            clock: Arc::clone(&clock),
            water: side_water,
            calls: 0,
            reticle: Box::new(|_: &BgrImage, _: i32, _: i32| {
                Ok(ReticleClassification {
                    label: ReticleClass::None,
                    confidence: 0.9,
                    probs: [0.9, 0.04, 0.03, 0.03],
                })
            }),
        };
        let mut strategy = PredictiveFlickAimStrategy::default();
        let cfg = PondFishingConfig {
            max_catches: 1,
            no_catch_timeout_min: 5,
            ..Default::default()
        };
        let mut rcfg = PondRuntimeConfig::from_pond_config(&cfg);
        rcfg.pitch.steps = 0;
        rcfg.pitch.settle_ms = 0;
        rcfg.patrol.walk_pulse_ms = 50;
        rcfg.move_settle_ms = 10;
        rcfg.max_patrol_ticks = Some(2);
        rcfg.save_safety_diagnostics = false;

        let _ = run_pond_fishing_with_backend(
            &cfg,
            &ctx,
            &mut backend,
            &mut strategy,
            CalibrationStore::memory_only(),
            &rcfg,
        )
        .expect("patrol jitter test should exit cleanly");

        let tracks = strategy.patrol_tracker().tracks();
        assert_eq!(tracks.len(), 1);
        let (vx, _) = tracks[0].velocity.expect("fish velocity must be estimated");
        assert!(
            (vx - 100.0).abs() <= 5.0,
            "capture-timestamp base must recover ~100 px/s despite 20 ms vs 120 ms inference jitter, got {vx:.2}"
        );
    }

    // R4-B: Response latency records end-to-end capture-to-release time (including inference).
    {
        let clock = Arc::new(MockClock::new());
        let input = Arc::new(MockInputController::with_window(WindowState {
            hwnd: 1,
            client_origin: [0, 0],
            client_size: [REF_WIDTH, REF_HEIGHT],
            is_foreground: true,
            is_minimized: false,
            geometry_epoch: 1,
        }));
        input.arm(1).unwrap();

        let world = Arc::new(Mutex::new(InteractiveAimWorld {
            clock: Arc::clone(&clock),
            seq: 0,
            reticle_xy: (450.0, 380.0), // 150 px left of fish -> takes 1 steering push
            fish_xy: (600.0, 380.0),
            fish_vx: 0.0,
            fish_start_at: clock.now(),
            keep_rod_active_after_cancel: false,
            retract_always_fails: false,
            lmb_pressed: false,
            last_frame: None,
        }));
        let frames: Arc<dyn FrameSource> = Arc::new(InteractiveAimFrames {
            world: Arc::clone(&world),
            input: Arc::clone(&input),
            last_processed_len: Mutex::new(0),
        });
        let (ctx, _tmp) = make_test_ctx(Arc::clone(&clock), frames, Arc::clone(&input), "r4_e2e_lat");

        let cls_clock = Arc::clone(&clock);
        let mut backend = WrappedBackend {
            world,
            water_mask: water,
            reticle: Box::new(move |_: &BgrImage, cx: i32, _cy: i32| {
                // Simulate 80 ms inference per frame (within 250 ms freshness budget).
                cls_clock.advance(Duration::from_millis(80));
                let label = if cx >= 560 {
                    ReticleClass::Solid
                } else {
                    ReticleClass::Miss
                };
                Ok(ReticleClassification {
                    label,
                    confidence: 0.95,
                    probs: [0.01, 0.02, 0.95, 0.02],
                })
            }),
        };
        let mut strategy = PredictiveFlickAimStrategy::default();
        let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
        let mut tracker = AdaptiveFlickTracker::new(CalibrationStore::memory_only());
        let cast_cfg = FlickCastConfig {
            initial_appear_wait_ms: 40,
            step_settle_ms: 60,
            ..FlickCastConfig::default()
        };
        let res = strategy
            .aim_and_cast_with_backend(
                &ctx,
                &bundle.fishing,
                &bundle.stamina,
                &mut guard,
                &mut backend,
                &mut tracker,
                &make_fish(600.0, 380.0, false),
                &seg,
                &cast_cfg,
                TargetFishQuality::All,
                &scene,
            )
            .expect("1-step cast should succeed");
        assert!(matches!(res, FlickCastOutcome::CastReleased { steps: 1, .. }));
        assert_eq!(strategy.response_model().latency_sample_count(), 1);
        let delay = strategy.response_model().response_delay_s(0.14);
        // 80 ms inference(f0) + 60 ms settle + 10 ms fresh capture + 80 ms inference(f1) = ~0.23 s
        assert!(
            delay >= 0.20,
            "end-to-end response latency must include inference (~0.23 s), got {delay:.3} s"
        );
    }
}

#[test]
fn r5_missed_aim_fish_accumulates_camera_shift_and_registration_failure_resets_baseline() {
    let bundle = FishingVisionBundle::new().unwrap();
    let mut water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    fill_mask_rect(&mut water, 220, 220, 1060, 620);
    let seg = make_seg(vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize], water.clone());

    // R5-A: Astra counterexample — stationary fish at x=500, camera shifts +10 px every 100 ms,
    //       frame 2 misses fish, frame 3 detects fish at x=520 -> accumulated +20 px shift
    //       cancels screen displacement -> ZERO false velocity!
    for (label, fail_registration_on_mid_frame) in [
        ("accumulated shift across missed detection", false),
        ("flat frame registration failure resets baseline", true),
    ] {
        let clock = Arc::new(MockClock::new());
        let input = Arc::new(MockInputController::with_window(WindowState {
            hwnd: 1,
            client_origin: [0, 0],
            client_size: [REF_WIDTH, REF_HEIGHT],
            is_foreground: true,
            is_minimized: false,
            geometry_epoch: 1,
        }));
        input.arm(1).unwrap();

        struct PanAimFrames {
            clock: Arc<MockClock>,
            seq: Mutex<u64>,
            last: Mutex<Option<Arc<Frame>>>,
            flat_mid: bool,
        }
        impl FrameSource for PanAimFrames {
            fn latest_frame(&self) -> Option<Arc<Frame>> {
                self.last.lock().unwrap().clone()
            }
            fn wait_frame_after_seq(&self, _p: u64, _t: Duration) -> Result<Arc<Frame>, PlatformError> {
                self.clock.advance(Duration::from_millis(10));
                let mut s = self.seq.lock().unwrap();
                *s += 1;
                let mut img = textured_pond_scene(0, 0);
                draw_idle_hud(&mut img);
                let f = bgr_to_frame(&img, *s, self.clock.now());
                *self.last.lock().unwrap() = Some(Arc::clone(&f));
                Ok(f)
            }
            fn capture_fresh_after(&self, min_at: Instant, _t: Duration) -> Result<Arc<Frame>, PlatformError> {
                if self.clock.now() <= min_at {
                    self.clock.advance(min_at.saturating_duration_since(self.clock.now()) + Duration::from_millis(20));
                }
                let mut s = self.seq.lock().unwrap();
                *s += 1;
                let aim_idx = (*s).saturating_sub(1); // 1, 2, 3...
                let shift_x = ((aim_idx.saturating_sub(1)) as i32) * 10;
                let mut img = if self.flat_mid && aim_idx == 2 {
                    // Untextured flat scene causes background registration failure (`None`).
                    BgrImage::filled(REF_WIDTH, REF_HEIGHT, [80, 90, 100]).unwrap()
                } else {
                    textured_pond_scene(shift_x, 0)
                };
                draw_active_rod_hud(&mut img);
                let ret_x = if aim_idx <= 2 { 380 } else { 520 };
                draw_cast_reticle(&mut img, RefPoint::new(ret_x, 380));
                let f = bgr_to_frame(&img, *s, self.clock.now());
                *self.last.lock().unwrap() = Some(Arc::clone(&f));
                Ok(f)
            }
            fn close(&self) {}
        }

        struct PanBackend {
            water: Vec<u8>,
            det_calls: usize,
            reticle: Box<dyn ReticleClassifier>,
        }
        impl PondAiBackend for PanBackend {
            fn segment_inland(&mut self, _: &BgrImage) -> Result<InlandSegResult, VisionError> {
                Ok(make_seg(vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize], self.water.clone()))
            }
            fn detect_fish(&mut self, _: &BgrImage, _: &FishDetOptions<'_>) -> Result<Vec<FishDetection>, VisionError> {
                self.det_calls += 1;
                match self.det_calls {
                    1 => Ok(vec![make_fish(500.0, 380.0, false)]),
                    2 => Ok(vec![]), // missed detection on frame 2!
                    _ => Ok(vec![make_fish(520.0, 380.0, false)]), // stationary fish shifted +20 px with camera
                }
            }
            fn reticle_classifier(&mut self) -> &mut dyn ReticleClassifier {
                self.reticle.as_mut()
            }
        }

        let frames: Arc<dyn FrameSource> = Arc::new(PanAimFrames {
            clock: Arc::clone(&clock),
            seq: Mutex::new(0),
            last: Mutex::new(None),
            flat_mid: fail_registration_on_mid_frame,
        });
        let (ctx, _tmp) = make_test_ctx(Arc::clone(&clock), frames, Arc::clone(&input), "r5_pan");
        let mut cls_calls = 0usize;
        let mut backend = PanBackend {
            water: water.clone(),
            det_calls: 0,
            reticle: Box::new(move |_: &BgrImage, _cx: i32, _cy: i32| {
                cls_calls += 1;
                let label = if cls_calls >= 3 {
                    ReticleClass::Solid
                } else {
                    ReticleClass::Miss
                };
                Ok(ReticleClassification {
                    label,
                    confidence: 0.96,
                    probs: [0.01, 0.01, 0.96, 0.02],
                })
            }),
        };
        let mut strategy = PredictiveFlickAimStrategy::default();
        let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
        let mut tracker = AdaptiveFlickTracker::new(CalibrationStore::memory_only());
        let cast_cfg = FlickCastConfig {
            initial_appear_wait_ms: 40,
            step_settle_ms: 80,
            ..FlickCastConfig::default()
        };
        let res = strategy
            .aim_and_cast_with_backend(
                &ctx,
                &bundle.fishing,
                &bundle.stamina,
                &mut guard,
                &mut backend,
                &mut tracker,
                &make_fish(500.0, 380.0, false),
                &seg,
                &cast_cfg,
                TargetFishQuality::All,
                &textured_pond_scene(0, 0),
            )
            .expect("R5 pan test should release cleanly");
        assert!(matches!(res, FlickCastOutcome::CastReleased { .. }));
        let summary = strategy.last_summary().unwrap();
        let escape_ctx = strategy.last_cast_escape_context().unwrap();
        assert!(
            escape_ctx.fish_velocity.is_none(),
            "R5 ({label}): stationary fish must NOT acquire bogus speed, got {:?}",
            escape_ctx.fish_velocity
        );
        assert_eq!(
            summary.safe_lead_px,
            (0.0, 0.0),
            "R5 ({label}): stationary fish must have zero lead"
        );
    }
}

#[test]
fn r6_pivot_and_search_sweep_clear_patrol_tracks_while_preserving_response_model() {
    let clock = Arc::new(MockClock::new());
    let input = Arc::new(MockInputController::with_window(WindowState {
        hwnd: 1,
        client_origin: [0, 0],
        client_size: [REF_WIDTH, REF_HEIGHT],
        is_foreground: true,
        is_minimized: false,
        geometry_epoch: 1,
    }));
    input.arm(1).unwrap();

    struct SweepFrames {
        clock: Arc<MockClock>,
        seq: Mutex<u64>,
        last: Mutex<Option<Arc<Frame>>>,
    }
    impl FrameSource for SweepFrames {
        fn latest_frame(&self) -> Option<Arc<Frame>> {
            self.last.lock().unwrap().clone()
        }
        fn wait_frame_after_seq(&self, _p: u64, _t: Duration) -> Result<Arc<Frame>, PlatformError> {
            self.clock.advance(Duration::from_millis(80));
            let mut s = self.seq.lock().unwrap();
            *s += 1;
            let mut img = textured_pond_scene(0, 0);
            draw_idle_hud(&mut img);
            let f = bgr_to_frame(&img, *s, self.clock.now());
            *self.last.lock().unwrap() = Some(Arc::clone(&f));
            Ok(f)
        }
        fn capture_fresh_after(&self, min_at: Instant, t: Duration) -> Result<Arc<Frame>, PlatformError> {
            if self.clock.now() <= min_at {
                self.clock.advance(min_at.saturating_duration_since(self.clock.now()) + Duration::from_millis(10));
            }
            self.wait_frame_after_seq(0, t)
        }
        fn close(&self) {}
    }

    struct SweepBackend {
        tick: usize,
        reticle: Box<dyn ReticleClassifier>,
    }
    impl PondAiBackend for SweepBackend {
        fn segment_inland(&mut self, _: &BgrImage) -> Result<InlandSegResult, VisionError> {
            // Empty white line & water triggers `PatrolCommand::SearchSweep`!
            Ok(make_seg(
                vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize],
                vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize],
            ))
        }
        fn detect_fish(&mut self, _: &BgrImage, _: &FishDetOptions<'_>) -> Result<Vec<FishDetection>, VisionError> {
            self.tick += 1;
            // Tick 1: Fish A at (400, 180) (not castable due to empty water/top y).
            // Tick 2 (after SearchSweep!): Fish B at (412, 180) — within 220 * dt gate!
            // Because SearchSweep clears transient tracks, Fish B MUST NOT inherit a false
            // cross-view velocity from Fish A.
            if self.tick == 1 {
                Ok(vec![make_fish(400.0, 180.0, false)])
            } else {
                Ok(vec![make_fish(412.0, 180.0, false)])
            }
        }
        fn reticle_classifier(&mut self) -> &mut dyn ReticleClassifier {
            self.reticle.as_mut()
        }
    }

    let frames: Arc<dyn FrameSource> = Arc::new(SweepFrames {
        clock: Arc::clone(&clock),
        seq: Mutex::new(0),
        last: Mutex::new(None),
    });
    let (ctx, _tmp) = make_test_ctx(Arc::clone(&clock), frames, Arc::clone(&input), "r6_sweep");
    let mut backend = SweepBackend {
        tick: 0,
        reticle: Box::new(|_: &BgrImage, _: i32, _: i32| {
            Ok(ReticleClassification {
                label: ReticleClass::None,
                confidence: 0.9,
                probs: [0.9, 0.04, 0.03, 0.03],
            })
        }),
    };
    let mut strategy = PredictiveFlickAimStrategy::default();
    // Pre-seed session PondResponseModel latency to confirm reset_patrol_tracking preserves it.
    assert!(strategy.response_model_mut().observe_latency(0.22));

    let cfg = PondFishingConfig {
        max_catches: 1,
        no_catch_timeout_min: 5,
        ..Default::default()
    };
    let mut rcfg = PondRuntimeConfig::from_pond_config(&cfg);
    rcfg.pitch.steps = 0;
    rcfg.pitch.settle_ms = 0;
    rcfg.patrol.pivot_settle_ms = 20;
    rcfg.max_patrol_ticks = Some(2);
    rcfg.save_safety_diagnostics = false;

    let _ = run_pond_fishing_with_backend(
        &cfg,
        &ctx,
        &mut backend,
        &mut strategy,
        CalibrationStore::memory_only(),
        &rcfg,
    )
    .expect("R6 sweep run should exit cleanly");

    // After tick 2's SearchSweep, tracks are cleared AND tick 2 could never link to tick 1's fish.
    assert!(
        strategy.patrol_tracker().tracks().is_empty(),
        "SearchSweep must clear transient patrol tracks"
    );
    assert_eq!(
        strategy.response_model().latency_sample_count(),
        1,
        "clearing patrol tracks must preserve session PondResponseModel"
    );
    assert!((strategy.response_model().response_delay_s(0.14) - 0.22).abs() < 1e-6);
}

#[test]
fn r7_persistent_ripple_past_stale_window_resumes_fish_escape_check() {
    let bundle = FishingVisionBundle::new().unwrap();
    let mut water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    fill_mask_rect(&mut water, 200, 200, 1080, 620);
    let seg = make_seg(vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize], water.clone());

    let started = Instant::now();
    let bobber = RefPoint::new(500, 380);
    let mut frame_img = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [145, 110, 45]).unwrap();
    draw_floating_bobber(&mut frame_img, bobber);
    draw_bobber_ripple(&mut frame_img, bobber); // persistent ripple across the entire wait!

    struct FarFishBackend {
        water: Vec<u8>,
        reticle: Box<dyn ReticleClassifier>,
    }
    impl PondAiBackend for FarFishBackend {
        fn segment_inland(&mut self, _: &BgrImage) -> Result<InlandSegResult, VisionError> {
            Ok(make_seg(vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize], self.water.clone()))
        }
        fn detect_fish(&mut self, _: &BgrImage, _: &FishDetOptions<'_>) -> Result<Vec<FishDetection>, VisionError> {
            // Fish swam far away (> 250 px) from bobber!
            Ok(vec![make_fish(780.0, 380.0, false)])
        }
        fn reticle_classifier(&mut self) -> &mut dyn ReticleClassifier {
            self.reticle.as_mut()
        }
    }

    let mut backend = FarFishBackend {
        water,
        reticle: Box::new(|_: &BgrImage, _: i32, _: i32| {
            Ok(ReticleClassification {
                label: ReticleClass::None,
                confidence: 0.9,
                probs: [0.9, 0.04, 0.03, 0.03],
            })
        }),
    };
    let escape_ctx = CastEscapeContext {
        drop_xy: bobber,
        predicted_target_xy: (500.0, 380.0),
        last_fish_xy: (500.0, 380.0),
        fish_velocity: None,
        target_is_gold: false,
        resume_after_ripple: true,
    };
    let mut mon = InlandPredictiveEscapeMonitor::new(
        &bundle.fishing,
        &seg,
        escape_ctx,
        TargetFishQuality::All,
        2_600,
        3,
    );

    // Contact ripple at t=2.0 s..7.0 s protects the cast (`false`).
    for ms in [2_000u64, 4_000, 6_000, 7_000] {
        let now = started + Duration::from_millis(ms);
        let frame = bgr_to_frame(&frame_img, ms, now);
        let view = FrameView::new(&frame).unwrap();
        assert!(
            !mon.check_escaped(&view, now, started, &mut backend),
            "contact ripple before 7.5 s should still protect at t={ms} ms"
        );
    }

    // Past 7.5 s (`ESCAPE_STALE_CHECK_AFTER_MS`), persistent old ripple MUST NOT endlessly re-arm;
    // fish checks resume and detect the escaped fish within a few intervals!
    let mut escaped = false;
    for ms in [7_600u64, 8_000, 8_400, 8_800, 9_200] {
        let now = started + Duration::from_millis(ms);
        let frame = bgr_to_frame(&frame_img, ms, now);
        let view = FrameView::new(&frame).unwrap();
        if mon.check_escaped(&view, now, started, &mut backend) {
            escaped = true;
            break;
        }
    }
    assert!(
        escaped,
        "persistent old ripple past 7.5 s must resume fish escape check and trigger early retract"
    );
}

#[test]
fn r8_unlocalized_side_bobber_uses_fish_evidence_and_rejects_distant_anchor() {
    let bundle = FishingVisionBundle::new().unwrap();
    let mut water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    fill_mask_rect(&mut water, 80, 200, 1180, 620);
    let seg = make_seg(vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize], water.clone());
    let started = Instant::now();

    // R8-A: Astra counterexample — valid dual-bank landing at (130, 500) where `detect_inland_bobber`
    //       masks `x < 160` (bobber can never be localized), while fish stays right at (135, 500).
    assert!(within_pond_cast_reach(130.0, 500.0));
    struct ToggleFishBackend {
        water: Vec<u8>,
        fish_pos: (f64, f64),
        reticle: Box<dyn ReticleClassifier>,
    }
    impl PondAiBackend for ToggleFishBackend {
        fn segment_inland(&mut self, _: &BgrImage) -> Result<InlandSegResult, VisionError> {
            Ok(make_seg(vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize], self.water.clone()))
        }
        fn detect_fish(&mut self, _: &BgrImage, _: &FishDetOptions<'_>) -> Result<Vec<FishDetection>, VisionError> {
            Ok(vec![make_fish(self.fish_pos.0, self.fish_pos.1, false)])
        }
        fn reticle_classifier(&mut self) -> &mut dyn ReticleClassifier {
            self.reticle.as_mut()
        }
    }

    let mut backend = ToggleFishBackend {
        water: water.clone(),
        fish_pos: (135.0, 500.0),
        reticle: Box::new(|_: &BgrImage, _: i32, _: i32| {
            Ok(ReticleClassification {
                label: ReticleClass::None,
                confidence: 0.9,
                probs: [0.9, 0.04, 0.03, 0.03],
            })
        }),
    };
    let mut mon = InlandPredictiveEscapeMonitor::new(
        &bundle.fishing,
        &seg,
        CastEscapeContext {
            drop_xy: RefPoint::new(130, 500),
            predicted_target_xy: (130.0, 500.0),
            last_fish_xy: (135.0, 500.0),
            fish_velocity: None,
            target_is_gold: false,
            resume_after_ripple: true,
        },
        TargetFishQuality::All,
        2_600,
        3,
    );

    let plain_water = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [145, 110, 45]).unwrap();
    for i in 0..8u64 {
        let now = started + Duration::from_millis(2_800 + i * 400);
        let frame = bgr_to_frame(&plain_water, i + 1, now);
        let view = FrameView::new(&frame).unwrap();
        assert!(
            !mon.check_escaped(&view, now, started, &mut backend),
            "never-localized side bobber with fish still nearby must NOT false-retract (iter {i})"
        );
    }
    assert!(mon.anchored_bobber().is_none());

    // Once the fish actually swims away from (130, 500), fish evidence triggers early retract!
    backend.fish_pos = (450.0, 500.0);
    let mut escaped = false;
    for i in 0..5u64 {
        let now = started + Duration::from_millis(6_400 + i * 400);
        let frame = bgr_to_frame(&plain_water, 20 + i, now);
        let view = FrameView::new(&frame).unwrap();
        if mon.check_escaped(&view, now, started, &mut backend) {
            escaped = true;
            break;
        }
    }
    assert!(escaped, "when unlocalized-bobber fish swims away, fish evidence must trigger escape");

    // R8-B: Distant red bobber candidate (> 65 px from drop_xy) MUST NOT hijack `anchored_bobber`.
    let mut distant_img = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [145, 110, 45]).unwrap();
    draw_floating_bobber(&mut distant_img, RefPoint::new(720, 380)); // 320 px away from drop (400, 380)
    let mut mon_dist = InlandPredictiveEscapeMonitor::new(
        &bundle.fishing,
        &seg,
        CastEscapeContext {
            drop_xy: RefPoint::new(400, 380),
            predicted_target_xy: (400.0, 380.0),
            last_fish_xy: (400.0, 380.0),
            fish_velocity: None,
            target_is_gold: false,
            resume_after_ripple: true,
        },
        TargetFishQuality::All,
        2_600,
        3,
    );
    let now = started + Duration::from_millis(1_500);
    let frame = bgr_to_frame(&distant_img, 1, now);
    let view = FrameView::new(&frame).unwrap();
    let _ = mon_dist.check_escaped(&view, now, started, &mut backend);
    assert!(
        mon_dist.anchored_bobber().is_none(),
        "distant candidate > 65 px from drop_xy must be rejected, got {:?}",
        mon_dist.anchored_bobber()
    );
}

#[test]
fn r9_within_pond_cast_reach_half_open_screen_bounds() {
    assert!(
        !within_pond_cast_reach(640.0, f64::from(REF_HEIGHT)),
        "cy == 720.0 (outside [0, 720)) must be rejected"
    );
    assert!(
        !within_pond_cast_reach(f64::from(REF_WIDTH), 420.0),
        "cx == 1280.0 (outside [0, 1280)) must be rejected"
    );
    assert!(
        within_pond_cast_reach(640.0, f64::from(REF_HEIGHT - 1)),
        "cy == 719.0 inside arc must remain accepted"
    );
}

#[test]
fn r10_default_response_delay_config_scales_cold_prediction_lead() {
    let bundle = FishingVisionBundle::new().unwrap();
    let scene = textured_pond_scene(0, 0);
    let mut water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    fill_mask_rect(&mut water, 220, 220, 1060, 620);
    let seg = make_seg(vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize], water.clone());

    let run_with_default_delay = |delay_s: f64| -> f64 {
        let clock = Arc::new(MockClock::new());
        let input = Arc::new(MockInputController::with_window(WindowState {
            hwnd: 1,
            client_origin: [0, 0],
            client_size: [REF_WIDTH, REF_HEIGHT],
            is_foreground: true,
            is_minimized: false,
            geometry_epoch: 1,
        }));
        input.arm(1).unwrap();

        let t0 = clock.now();
        let mut strategy = PredictiveFlickAimStrategy::new(PredictiveFlickConfig {
            default_response_delay_s: delay_s,
            ..PredictiveFlickConfig::default()
        });
        // Identical swimming fish observations (+100 px/s right), ZERO live latency samples.
        strategy.observe_patrol_frame(&scene, &[make_fish(460.0, 380.0, false)], t0, false);
        clock.advance(Duration::from_millis(200));
        strategy.observe_patrol_frame(&scene, &[make_fish(480.0, 380.0, false)], clock.now(), false);
        clock.advance(Duration::from_millis(200));
        let initial = make_fish(500.0, 380.0, false);
        strategy.observe_patrol_frame(&scene, &[initial.clone()], clock.now(), false);

        let world = Arc::new(Mutex::new(InteractiveAimWorld {
            clock: Arc::clone(&clock),
            seq: 0,
            reticle_xy: (520.0, 380.0),
            fish_xy: (500.0, 380.0),
            fish_vx: 100.0,
            fish_start_at: clock.now(),
            keep_rod_active_after_cancel: false,
            retract_always_fails: false,
            lmb_pressed: false,
            last_frame: None,
        }));
        let frames: Arc<dyn FrameSource> = Arc::new(InteractiveAimFrames {
            world: Arc::clone(&world),
            input: Arc::clone(&input),
            last_processed_len: Mutex::new(0),
        });
        let (ctx, _tmp) = make_test_ctx(Arc::clone(&clock), frames, Arc::clone(&input), "r10_delay");
        let mut backend = WrappedBackend {
            world,
            water_mask: water.clone(),
            reticle: Box::new(|_: &BgrImage, _cx: i32, _cy: i32| {
                Ok(ReticleClassification {
                    label: ReticleClass::Solid,
                    confidence: 0.96,
                    probs: [0.01, 0.01, 0.96, 0.02],
                })
            }),
        };
        let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
        let mut tracker = AdaptiveFlickTracker::new(CalibrationStore::memory_only());
        let cast_cfg = FlickCastConfig {
            initial_appear_wait_ms: 80,
            step_settle_ms: 40,
            ..FlickCastConfig::default()
        };
        let res = strategy
            .aim_and_cast_with_backend(
                &ctx,
                &bundle.fishing,
                &bundle.stamina,
                &mut guard,
                &mut backend,
                &mut tracker,
                &initial,
                &seg,
                &cast_cfg,
                TargetFishQuality::All,
                &scene,
            )
            .expect("R10 cast should succeed");
        assert!(matches!(res, FlickCastOutcome::CastReleased { .. }));
        strategy.last_summary().unwrap().safe_lead_px.0
    };

    let lead_140 = run_with_default_delay(0.14);
    let lead_350 = run_with_default_delay(0.35);
    assert!(
        lead_350 > lead_140 + 10.0,
        "default_response_delay_s=0.35 must produce significantly larger cold lead than 0.14: lead_140={lead_140:.2}, lead_350={lead_350:.2}"
    );
}

// ===========================================================================
// 8. Round 2 Review Regression Tests (RR1–RR4)
// ===========================================================================

#[test]
fn rr1_shoreline_shift_during_aim_blocks_stale_water_quick_release_and_enforces_margins() {
    let bundle = FishingVisionBundle::new().unwrap();
    let scene = textured_pond_scene(0, 0);

    // RR1-A: Astra counterexample — pre-aim water covers x < 550, but after raising the rod
    //        (zoom/shift) live decision-frame segmentation shows shoreline moved to x < 490.
    //        Fish is at (480, 380); Solid reticle at (505, 380) (error 25 px <= 40 px) lies in
    //        old water but on DRY LAND in live frame. Must NOT quick-release on dry (505, 380);
    //        must steer into verified live water (x <= 486, honoring 4 px release margin).
    {
        let clock = Arc::new(MockClock::new());
        let input = Arc::new(MockInputController::with_window(WindowState {
            hwnd: 1,
            client_origin: [0, 0],
            client_size: [REF_WIDTH, REF_HEIGHT],
            is_foreground: true,
            is_minimized: false,
            geometry_epoch: 1,
        }));
        input.arm(1).unwrap();

        let mut pre_aim_water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
        fill_mask_rect(&mut pre_aim_water, 200, 220, 550, 560);
        let pre_aim_seg = make_seg(vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize], pre_aim_water);

        let mut live_aim_water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
        fill_mask_rect(&mut live_aim_water, 200, 220, 490, 560);

        let world = Arc::new(Mutex::new(InteractiveAimWorld {
            clock: Arc::clone(&clock),
            seq: 0,
            reticle_xy: (505.0, 380.0), // wet in pre_aim (<550), DRY in live (<490)
            fish_xy: (480.0, 380.0),
            fish_vx: 0.0,
            fish_start_at: clock.now(),
            keep_rod_active_after_cancel: false,
            retract_always_fails: false,
            lmb_pressed: false,
            last_frame: None,
        }));
        let frames: Arc<dyn FrameSource> = Arc::new(InteractiveAimFrames {
            world: Arc::clone(&world),
            input: Arc::clone(&input),
            last_processed_len: Mutex::new(0),
        });
        let (ctx, _tmp) = make_test_ctx(Arc::clone(&clock), frames, Arc::clone(&input), "rr1_shift");
        let mut backend = WrappedBackend {
            world,
            water_mask: live_aim_water,
            reticle: Box::new(|_: &BgrImage, _cx: i32, _cy: i32| {
                Ok(ReticleClassification {
                    label: ReticleClass::Solid,
                    confidence: 0.97,
                    probs: [0.01, 0.01, 0.97, 0.01],
                })
            }),
        };
        let mut strategy = PredictiveFlickAimStrategy::default();
        let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
        let mut tracker = AdaptiveFlickTracker::new(CalibrationStore::memory_only());
        let cast_cfg = FlickCastConfig {
            initial_appear_wait_ms: 40,
            step_settle_ms: 40,
            ..FlickCastConfig::default()
        };

        let res = strategy
            .aim_and_cast_with_backend(
                &ctx,
                &bundle.fishing,
                &bundle.stamina,
                &mut guard,
                &mut backend,
                &mut tracker,
                &make_fish(480.0, 380.0, false),
                &pre_aim_seg,
                &cast_cfg,
                TargetFishQuality::All,
                &scene,
            )
            .expect("steered release into live water should succeed");
        match res {
            FlickCastOutcome::CastReleased { drop_xy, steps, .. } => {
                assert!(
                    steps >= 1 && drop_xy.x <= 485,
                    "RR1: stale pre-aim mask must NOT allow quick-release on dry (505,380); got drop={drop_xy:?}, steps={steps}"
                );
            }
            other => panic!("expected steered live-water CastReleased, got {other:?}"),
        }
        assert_strict_walk_only_zero_move_abs_zero_right_click(&input.recorded());
    }

    // RR1-B: Negative shoreline shift — live Aim segmentation shifts shoreline to x < 440 so BOTH
    //        fish (480, 380) and Solid reticle (480, 380) now sit on dry land -> MUST cancel!
    {
        let clock = Arc::new(MockClock::new());
        let input = Arc::new(MockInputController::with_window(WindowState {
            hwnd: 1,
            client_origin: [0, 0],
            client_size: [REF_WIDTH, REF_HEIGHT],
            is_foreground: true,
            is_minimized: false,
            geometry_epoch: 1,
        }));
        input.arm(1).unwrap();

        let mut pre_aim_water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
        fill_mask_rect(&mut pre_aim_water, 200, 220, 550, 560);
        let pre_aim_seg = make_seg(vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize], pre_aim_water);

        let mut live_aim_water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
        fill_mask_rect(&mut live_aim_water, 200, 220, 440, 560);

        let world = Arc::new(Mutex::new(InteractiveAimWorld {
            clock: Arc::clone(&clock),
            seq: 0,
            reticle_xy: (480.0, 380.0),
            fish_xy: (480.0, 380.0),
            fish_vx: 0.0,
            fish_start_at: clock.now(),
            keep_rod_active_after_cancel: false,
            retract_always_fails: false,
            lmb_pressed: false,
            last_frame: None,
        }));
        let frames: Arc<dyn FrameSource> = Arc::new(InteractiveAimFrames {
            world: Arc::clone(&world),
            input: Arc::clone(&input),
            last_processed_len: Mutex::new(0),
        });
        let (ctx, _tmp) = make_test_ctx(Arc::clone(&clock), frames, Arc::clone(&input), "rr1_neg");
        let mut backend = WrappedBackend {
            world,
            water_mask: live_aim_water,
            reticle: Box::new(|_: &BgrImage, _cx: i32, _cy: i32| {
                Ok(ReticleClassification {
                    label: ReticleClass::Solid,
                    confidence: 0.99,
                    probs: [0.0, 0.01, 0.99, 0.0],
                })
            }),
        };
        let mut strategy = PredictiveFlickAimStrategy::default();
        let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
        let mut tracker = AdaptiveFlickTracker::new(CalibrationStore::memory_only());
        let cast_cfg = FlickCastConfig {
            red_cancel_streak: 2,
            initial_appear_wait_ms: 40,
            step_settle_ms: 40,
            cancel_settle_ms: 50,
            water_cancel_settle_ms: 150,
            ..FlickCastConfig::default()
        };

        let res = strategy
            .aim_and_cast_with_backend(
                &ctx,
                &bundle.fishing,
                &bundle.stamina,
                &mut guard,
                &mut backend,
                &mut tracker,
                &make_fish(480.0, 380.0, false),
                &pre_aim_seg,
                &cast_cfg,
                TargetFishQuality::All,
                &scene,
            )
            .expect("live shoreline shift onto dry land must cancel cleanly");
        assert!(
            matches!(res, FlickCastOutcome::Cancelled { .. }),
            "RR1 negative test: shifted shoreline putting target on dry land MUST cancel, got {res:?}"
        );
    }

    // RR1-C: Unified safety margin verification:
    //        - Led predicted target enforces full PREDICTED_LEAD_WATER_MARGIN_PX (10 px).
    //        - Unled target inside 3 px of shoreline (< 4 px RELEASE_WATER_MARGIN_PX) without a
    //          valid bank_offset nudge fails closed (`None`).
    let mut thin_water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    fill_mask_rect(&mut thin_water, 480, 370, 500, 390); // narrow 20x20 puddle (bank_offset = None)
    let thin_seg = make_seg(vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize], thin_water);
    assert!(
        compute_safe_predicted_target((497.0, 380.0), (0.0, 0.0), &thin_seg, true).is_none(),
        "unled point only 3 px from dry edge (< 4 px RELEASE_WATER_MARGIN_PX) must fail closed"
    );
    let mut wide_water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    fill_mask_rect(&mut wide_water, 200, 220, 500, 560);
    let wide_seg = make_seg(vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize], wide_water);
    let ((led_x, _), led_vec) =
        compute_safe_predicted_target((475.0, 380.0), (22.0, 0.0), &wide_seg, true)
            .expect("led target near shore should clamp cleanly with 10 px margin");
    assert!(
        led_x <= 489.5 && led_vec.0 > 0.0,
        "led target must retain full 10 px water margin (x <= 489), got led_x={led_x:.2}, lead={led_vec:?}"
    );
}

#[test]
fn rr2_missed_fish_with_camera_pan_or_reg_failure_blocks_quick_release_and_lock_sample() {
    let bundle = FishingVisionBundle::new().unwrap();
    let scene0 = textured_pond_scene(0, 0);
    let mut water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    fill_mask_rect(&mut water, 200, 220, 1080, 620);
    let seg = make_seg(vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize], water.clone());

    for (label, use_flat_reg_failure) in [
        ("missed fish after +60 px camera pan", false),
        ("missed fish with background registration failure", true),
    ] {
        let clock = Arc::new(MockClock::new());
        let input = Arc::new(MockInputController::with_window(WindowState {
            hwnd: 1,
            client_origin: [0, 0],
            client_size: [REF_WIDTH, REF_HEIGHT],
            is_foreground: true,
            is_minimized: false,
            geometry_epoch: 1,
        }));
        input.arm(1).unwrap();

        let t0 = clock.now();
        let mut strategy = PredictiveFlickAimStrategy::default();
        // Seed patrol velocity (+120 px/s right -> ~+20 px lead).
        strategy.observe_patrol_frame(&scene0, &[make_fish(452.0, 380.0, false)], t0, false);
        clock.advance(Duration::from_millis(200));
        strategy.observe_patrol_frame(&scene0, &[make_fish(476.0, 380.0, false)], clock.now(), false);
        clock.advance(Duration::from_millis(200));
        let initial = make_fish(500.0, 380.0, false);
        strategy.observe_patrol_frame(&scene0, &[initial.clone()], clock.now(), false);

        struct MissSolidFrames {
            clock: Arc<MockClock>,
            seq: Mutex<u64>,
            last: Mutex<Option<Arc<Frame>>>,
            flat_after_first: bool,
        }
        impl FrameSource for MissSolidFrames {
            fn latest_frame(&self) -> Option<Arc<Frame>> {
                self.last.lock().unwrap().clone()
            }
            fn wait_frame_after_seq(&self, _p: u64, _t: Duration) -> Result<Arc<Frame>, PlatformError> {
                self.clock.advance(Duration::from_millis(10));
                let mut s = self.seq.lock().unwrap();
                *s += 1;
                let mut img = textured_pond_scene(0, 0);
                draw_idle_hud(&mut img);
                let f = bgr_to_frame(&img, *s, self.clock.now());
                *self.last.lock().unwrap() = Some(Arc::clone(&f));
                Ok(f)
            }
            fn capture_fresh_after(&self, min_at: Instant, _t: Duration) -> Result<Arc<Frame>, PlatformError> {
                if self.clock.now() <= min_at {
                    self.clock.advance(min_at.saturating_duration_since(self.clock.now()) + Duration::from_millis(15));
                }
                let mut s = self.seq.lock().unwrap();
                *s += 1;
                let aim_idx = (*s).saturating_sub(1);
                let mut img = if aim_idx <= 1 {
                    textured_pond_scene(0, 0)
                } else if self.flat_after_first {
                    BgrImage::filled(REF_WIDTH, REF_HEIGHT, [80, 95, 110]).unwrap()
                } else {
                    textured_pond_scene(60, 0) // +60 px camera pan
                };
                if aim_idx <= 4 {
                    draw_active_rod_hud(&mut img);
                    // Frame 1: reticle far left (`Miss`). Frame 2+: reticle at stale predicted (520, 380) (`Solid`).
                    let rx = if aim_idx == 1 { 360 } else { 520 };
                    draw_cast_reticle(&mut img, RefPoint::new(rx, 380));
                } else {
                    draw_idle_hud(&mut img);
                }
                let f = bgr_to_frame(&img, *s, self.clock.now());
                *self.last.lock().unwrap() = Some(Arc::clone(&f));
                Ok(f)
            }
            fn close(&self) {}
        }

        struct MissSolidBackend {
            water: Vec<u8>,
            det_calls: usize,
            reticle: Box<dyn ReticleClassifier>,
        }
        impl PondAiBackend for MissSolidBackend {
            fn segment_inland(&mut self, _: &BgrImage) -> Result<InlandSegResult, VisionError> {
                Ok(make_seg(vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize], self.water.clone()))
            }
            fn detect_fish(&mut self, _: &BgrImage, _: &FishDetOptions<'_>) -> Result<Vec<FishDetection>, VisionError> {
                self.det_calls += 1;
                if self.det_calls == 1 {
                    Ok(vec![make_fish(500.0, 380.0, false)])
                } else {
                    // Fish MISSED on frame 2+ while reticle classifies Solid at stale (520, 380)!
                    Ok(vec![])
                }
            }
            fn reticle_classifier(&mut self) -> &mut dyn ReticleClassifier {
                self.reticle.as_mut()
            }
        }

        let frames: Arc<dyn FrameSource> = Arc::new(MissSolidFrames {
            clock: Arc::clone(&clock),
            seq: Mutex::new(0),
            last: Mutex::new(None),
            flat_after_first: use_flat_reg_failure,
        });
        let (ctx, _tmp) = make_test_ctx(Arc::clone(&clock), frames, Arc::clone(&input), "rr2_miss");
        let mut cls_calls = 0usize;
        let mut backend = MissSolidBackend {
            water: water.clone(),
            det_calls: 0,
            reticle: Box::new(move |_: &BgrImage, _cx: i32, _cy: i32| {
                cls_calls += 1;
                let label = if cls_calls == 1 {
                    ReticleClass::Miss
                } else {
                    ReticleClass::Solid
                };
                Ok(ReticleClassification {
                    label,
                    confidence: 0.96,
                    probs: [0.01, 0.01, 0.96, 0.02],
                })
            }),
        };
        let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
        let mut tracker = AdaptiveFlickTracker::new(CalibrationStore::memory_only());
        let cast_cfg = FlickCastConfig {
            missing_cancel_streak: 3,
            initial_appear_wait_ms: 40,
            step_settle_ms: 40,
            cancel_settle_ms: 50,
            water_cancel_settle_ms: 150,
            ..FlickCastConfig::default()
        };

        let res = strategy
            .aim_and_cast_with_backend(
                &ctx,
                &bundle.fishing,
                &bundle.stamina,
                &mut guard,
                &mut backend,
                &mut tracker,
                &initial,
                &seg,
                &cast_cfg,
                TargetFishQuality::All,
                &scene0,
            )
            .expect("missed-fish Solid scenario must cancel cleanly");
        assert!(
            matches!(res, FlickCastOutcome::Cancelled { .. }),
            "RR2 ({label}): missed fish on Solid frame MUST NOT quick-release, got {res:?}"
        );
        assert!(
            strategy.last_cast_escape_context().is_none(),
            "RR2 ({label}): must NOT publish stale fish position/velocity into CastEscapeContext"
        );
        assert_eq!(
            strategy.response_model().lock_sample_count(),
            0,
            "RR2 ({label}): cancelled/unassociated frames must NOT commit lock-radius samples"
        );
        assert_eq!(
            strategy.last_summary().unwrap().raw_lead_px,
            (0.0, 0.0),
            "RR2 ({label}): stale predictive lead must be cleared on large pan / registration failure"
        );
    }
}

#[test]
fn rr3_lost_first_move_feedback_invalidates_latency_sample_across_multi_step_cast() {
    let bundle = FishingVisionBundle::new().unwrap();
    let scene = textured_pond_scene(0, 0);
    let mut water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    fill_mask_rect(&mut water, 220, 220, 1060, 620);
    let seg = make_seg(vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize], water.clone());

    let clock = Arc::new(MockClock::new());
    let input = Arc::new(MockInputController::with_window(WindowState {
        hwnd: 1,
        client_origin: [0, 0],
        client_size: [REF_WIDTH, REF_HEIGHT],
        is_foreground: true,
        is_minimized: false,
        geometry_epoch: 1,
    }));
    input.arm(1).unwrap();

    // Astra's exact RR3 timeline:
    //   Frame 1 (0 ms):   Miss  -> Move #1 emitted (reticle starts at 380 -> moves right)
    //   Frame 2 (100 ms): None  -> Move #1 feedback LOST (last_sent cleared, latency invalidated)
    //   Frame 3 (200 ms): Miss  -> Move #2 emitted
    //   Frame 4 (300 ms): Solid -> Move #2 consumed & released (steps == 2)
    let world = Arc::new(Mutex::new(InteractiveAimWorld {
        clock: Arc::clone(&clock),
        seq: 0,
        reticle_xy: (380.0, 380.0),
        fish_xy: (600.0, 380.0),
        fish_vx: 0.0,
        fish_start_at: clock.now(),
        keep_rod_active_after_cancel: false,
        retract_always_fails: false,
        lmb_pressed: false,
        last_frame: None,
    }));
    let frames: Arc<dyn FrameSource> = Arc::new(InteractiveAimFrames {
        world: Arc::clone(&world),
        input: Arc::clone(&input),
        last_processed_len: Mutex::new(0),
    });
    let (ctx, _tmp) = make_test_ctx(Arc::clone(&clock), frames, Arc::clone(&input), "rr3_lat");

    let mut call = 0usize;
    let mut backend = WrappedBackend {
        world,
        water_mask: water,
        reticle: Box::new(move |_: &BgrImage, _cx: i32, _cy: i32| {
            call += 1;
            let label = match call {
                1 => ReticleClass::Miss,  // triggers Move #1
                2 => ReticleClass::None,  // drops Move #1 feedback!
                3 => ReticleClass::Miss,  // triggers Move #2
                _ => ReticleClass::Solid, // consumes Move #2 & releases
            };
            Ok(ReticleClassification {
                label,
                confidence: 0.95,
                probs: [0.01, 0.02, 0.95, 0.02],
            })
        }),
    };
    let mut strategy = PredictiveFlickAimStrategy::default();
    let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
    let mut tracker = AdaptiveFlickTracker::new(CalibrationStore::memory_only());
    let cast_cfg = FlickCastConfig {
        max_dx_per_step: 260, // ensures reticle still needs Move #2 after Move #1
        initial_appear_wait_ms: 40,
        step_settle_ms: 80,
        ..FlickCastConfig::default()
    };

    let res = strategy
        .aim_and_cast_with_backend(
            &ctx,
            &bundle.fishing,
            &bundle.stamina,
            &mut guard,
            &mut backend,
            &mut tracker,
            &make_fish(600.0, 380.0, false),
            &seg,
            &cast_cfg,
            TargetFishQuality::All,
            &scene,
        )
        .expect("multi-step cast after lost first feedback should still succeed");
    match res {
        FlickCastOutcome::CastReleased { steps, .. } => {
            assert!(steps >= 2, "expected multi-step cast (steps >= 2), got {steps}");
        }
        other => panic!("expected CastReleased, got {other:?}"),
    }
    assert_eq!(
        strategy.response_model().latency_sample_count(),
        0,
        "RR3: when Move #1 feedback is lost, Move #2's feedback MUST NOT backfill a bogus latency sample"
    );
}

#[test]
fn rr4_bobber_reanchor_conflict_preserves_anchor_and_defers_to_fish_evidence() {
    let bundle = FishingVisionBundle::new().unwrap();
    let mut water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    fill_mask_rect(&mut water, 200, 200, 1080, 620);
    let seg = make_seg(vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize], water.clone());
    let started = Instant::now();

    struct FishPosBackend {
        water: Vec<u8>,
        fish_xy: (f64, f64),
        reticle: Box<dyn ReticleClassifier>,
    }
    impl PondAiBackend for FishPosBackend {
        fn segment_inland(&mut self, _: &BgrImage) -> Result<InlandSegResult, VisionError> {
            Ok(make_seg(vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize], self.water.clone()))
        }
        fn detect_fish(&mut self, _: &BgrImage, _: &FishDetOptions<'_>) -> Result<Vec<FishDetection>, VisionError> {
            Ok(vec![make_fish(self.fish_xy.0, self.fish_xy.1, false)])
        }
        fn reticle_classifier(&mut self) -> &mut dyn ReticleClassifier {
            self.reticle.as_mut()
        }
    }

    let mut backend = FishPosBackend {
        water,
        fish_xy: (500.0, 380.0), // fish stays right next to drop (500, 380)
        reticle: Box::new(|_: &BgrImage, _: i32, _: i32| {
            Ok(ReticleClassification {
                label: ReticleClass::None,
                confidence: 0.9,
                probs: [0.9, 0.04, 0.03, 0.03],
            })
        }),
    };
    let mut mon = InlandPredictiveEscapeMonitor::new(
        &bundle.fishing,
        &seg,
        CastEscapeContext {
            drop_xy: RefPoint::new(500, 380),
            predicted_target_xy: (500.0, 380.0),
            last_fish_xy: (500.0, 380.0),
            fish_velocity: None,
            target_is_gold: false,
            resume_after_ripple: true,
        },
        TargetFishQuality::All,
        2_600,
        3,
    );

    // Step 1: Initial bobber localized at (475, 380) (dist to drop = 25 <= 65).
    let mut img_init = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [145, 110, 45]).unwrap();
    draw_floating_bobber(&mut img_init, RefPoint::new(475, 380));
    let t1 = started + Duration::from_millis(1_000);
    let f1 = bgr_to_frame(&img_init, 1, t1);
    let v1 = FrameView::new(&f1).unwrap();
    assert!(!mon.check_escaped(&v1, t1, started, &mut backend));
    let initial_anchor = mon
        .anchored_bobber()
        .expect("bobber at (475, 380) must be anchored");
    assert!((f64::from(initial_anchor.x) - 475.0).abs() <= 4.0);

    // Step 2: Astra counterexample — conflicting candidate at (530, 380) (dist to drop = 30 <= 65,
    //         but dist to anchor (475, 380) = 55 > 45) for 6 frames after 2.6 s grace while fish
    //         stays near (500, 380). Must preserve anchor AND must NOT false-retract!
    let mut img_conflict = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [145, 110, 45]).unwrap();
    draw_floating_bobber(&mut img_conflict, RefPoint::new(530, 380));
    {
        let f_chk = bgr_to_frame(&img_conflict, 99, t1);
        let v_chk = FrameView::new(&f_chk).unwrap();
        let det = bundle
            .fishing
            .detect_inland_bobber(&v_chk, &seg.water_mask)
            .expect("conflicting candidate at (530, 380) must be genuinely detected by bobber detector");
        assert!(
            (f64::from(det.x) - 530.0).abs() <= 4.0 && (f64::from(det.y) - 380.0).abs() <= 5.0,
            "unexpected conflict bobber centroid: {det:?}"
        );
    }
    for i in 0..6u64 {
        let now = started + Duration::from_millis(2_800 + i * 400);
        let f = bgr_to_frame(&img_conflict, 2 + i, now);
        let v = FrameView::new(&f).unwrap();
        assert!(
            !mon.check_escaped(&v, now, started, &mut backend),
            "RR4: re-anchor conflict while fish is still nearby must NOT retract (frame {i})"
        );
        assert_eq!(
            mon.anchored_bobber(),
            Some(initial_anchor),
            "RR4: original bobber anchor must be preserved during re-anchor conflict"
        );
    }

    // Step 3: Once the fish actually swims away from anchor/drop, fish evidence triggers escape!
    backend.fish_xy = (760.0, 380.0);
    let mut escaped = false;
    for i in 0..5u64 {
        let now = started + Duration::from_millis(5_400 + i * 400);
        let f = bgr_to_frame(&img_conflict, 10 + i, now);
        let v = FrameView::new(&f).unwrap();
        if mon.check_escaped(&v, now, started, &mut backend) {
            escaped = true;
            break;
        }
    }
    assert!(
        escaped,
        "RR4: fish swimming away during bobber re-anchor conflict must trigger fish-evidence escape"
    );
}

// ===========================================================================
// 9. Round 3 Regression Tests (RRR1–RRR2)
// ===========================================================================

/// Helper mirroring `run_fish_det_with_lighting_norm`'s water proximity filter (`max_water_dist_px`)
/// so RRR1 tests genuinely filter out fish whose distance to `opts.water_mask` exceeds the limit.
fn filter_fishes_by_water_mask(fishes: Vec<FishDetection>, opts: &FishDetOptions<'_>) -> Vec<FishDetection> {
    let (Some(mask), Some(max_dist)) = (opts.water_mask, opts.max_water_dist_px) else {
        return fishes;
    };
    let w = REF_WIDTH as usize;
    let h = REF_HEIGHT as usize;
    if mask.len() != w * h {
        return fishes;
    }
    let max_dist_f64 = f64::from(max_dist);
    let r = max_dist_f64.ceil() as i32;
    let r2 = max_dist_f64 * max_dist_f64;
    fishes
        .into_iter()
        .filter(|f| {
            let cx = f.cx.round() as i32;
            let cy = f.cy.round() as i32;
            let y0 = (cy - r).max(0);
            let y1 = (cy + r).min(h as i32 - 1);
            let x0 = (cx - r).max(0);
            let x1 = (cx + r).min(w as i32 - 1);
            for y in y0..=y1 {
                let dy = f64::from(y) - f.cy;
                let row = (y as usize) * w;
                for x in x0..=x1 {
                    if mask[row + (x as usize)] > 0 {
                        let dx = f64::from(x) - f.cx;
                        if dx * dx + dy * dy <= r2 {
                            return true;
                        }
                    }
                }
            }
            false
        })
        .collect()
}

#[test]
fn rrr1_wait_bite_syncs_expanded_release_water_and_resegments_on_view_shift() {
    // Part A (Astra exact RRR1 counterexample via full `run_pond_fishing_with_backend`):
    // 1. Pre-aim Patrol water is `x < 490`, fish initially at `(470, 380)` (inside reach & water).
    // 2. After LMB hold (Aim), water expands outward to `x < 550`; live fish & reticle sit at
    //    `(530, 380)` (40 px outside pre-aim water, > 28 px `max_water_dist_px`, safely inside
    //    new `x < 550` water) -> Aim succeeds and releases at `(530, 380)`.
    // 3. During WaitBite, shoreline stays at `x < 550`, fish stays at `(530, 380)`, and bite does
    //    NOT appear until 4.5 s (well past 2.6 s grace + > 5 fish checks at 350 ms interval).
    //    Because WaitBite receives Aim's release-frame water mask (`x < 550`), fish detection keeps
    //    seeing the fish at `(530, 380)` and bobber stays inside water -> NO false early retract,
    //    bite succeeds, catch completes cleanly!
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Rrr1Stage {
        Patrol,
        Aiming,
        WaitBite,
        Reeling,
        CatchDialogue,
        Done,
    }

    struct Rrr1World {
        clock: Arc<MockClock>,
        seq: u64,
        stage: Rrr1Stage,
        lmb_held: bool,
        wait_bite_started_at: Option<Instant>,
        reel_frames: u32,
        last_frame: Option<Arc<Frame>>,
        wait_bite_checks_past_grace: u32,
    }

    let clock = Arc::new(MockClock::new());
    let input = Arc::new(MockInputController::new());
    input.arm(1).unwrap();
    let world = Arc::new(Mutex::new(Rrr1World {
        clock: Arc::clone(&clock),
        seq: 0,
        stage: Rrr1Stage::Patrol,
        lmb_held: false,
        wait_bite_started_at: None,
        reel_frames: 0,
        last_frame: None,
        wait_bite_checks_past_grace: 0,
    }));

    struct Rrr1Frames {
        world: Arc<Mutex<Rrr1World>>,
        input: Arc<MockInputController>,
        seen_inputs: Mutex<usize>,
    }

    impl Rrr1Frames {
        fn process_inputs(&self) {
            let rec = self.input.recorded();
            let mut seen = self.seen_inputs.lock().unwrap();
            let mut w = self.world.lock().unwrap();
            for item in &rec[*seen..] {
                match item {
                    RecordedInput::SetHeldDiff { left_change, .. } => {
                        if let Some(pressed) = left_change {
                            let prev_lmb = w.lmb_held;
                            w.lmb_held = *pressed;
                            if *pressed && w.stage == Rrr1Stage::Patrol {
                                w.stage = Rrr1Stage::Aiming;
                            } else if !*pressed && prev_lmb && w.stage == Rrr1Stage::Aiming {
                                w.stage = Rrr1Stage::WaitBite;
                                w.wait_bite_started_at = Some(w.clock.now());
                            } else if *pressed && w.stage == Rrr1Stage::WaitBite {
                                w.stage = Rrr1Stage::Reeling;
                                w.reel_frames = 0;
                            }
                        }
                    }
                    RecordedInput::Action(InputAction::KeyDown(LogicalKey::Interact)) => {
                        if w.stage == Rrr1Stage::CatchDialogue {
                            w.stage = Rrr1Stage::Done;
                        }
                    }
                    _ => {}
                }
            }
            *seen = rec.len();
        }

        fn next_frame(&self) -> Arc<Frame> {
            self.process_inputs();
            let mut w = self.world.lock().unwrap();
            w.seq += 1;
            let now = w.clock.now();
            let mut img = textured_pond_scene(0, 0);
            match w.stage {
                Rrr1Stage::Patrol => {
                    draw_idle_hud(&mut img);
                }
                Rrr1Stage::Aiming => {
                    draw_active_rod_hud(&mut img);
                    draw_cast_reticle(&mut img, RefPoint::new(530, 380));
                }
                Rrr1Stage::WaitBite => {
                    draw_active_rod_hud(&mut img);
                    draw_floating_bobber(&mut img, RefPoint::new(530, 380));
                    let waited = w
                        .wait_bite_started_at
                        .map(|t0| now.saturating_duration_since(t0))
                        .unwrap_or_default();
                    if waited >= Duration::from_millis(2_600) {
                        w.wait_bite_checks_past_grace += 1;
                    }
                    // Delay bite until 4.6 s so WaitBite runs well past grace + multiple 350 ms
                    // fish-proximity checks (which would falsely retract if stale `x < 490` mask
                    // were still in use).
                    if waited >= Duration::from_millis(4_600) {
                        draw_bite_icon(&mut img, 610, 260);
                    }
                }
                Rrr1Stage::Reeling => {
                    w.reel_frames += 1;
                    draw_active_rod_hud(&mut img);
                    if w.reel_frames >= 3 {
                        w.stage = Rrr1Stage::CatchDialogue;
                        draw_catch_dialogue(&mut img);
                    }
                }
                Rrr1Stage::CatchDialogue => {
                    draw_active_rod_hud(&mut img);
                    draw_catch_dialogue(&mut img);
                }
                Rrr1Stage::Done => {
                    draw_idle_hud(&mut img);
                }
            }
            let f = bgr_to_frame(&img, w.seq, now);
            w.last_frame = Some(Arc::clone(&f));
            f
        }
    }

    impl FrameSource for Rrr1Frames {
        fn latest_frame(&self) -> Option<Arc<Frame>> {
            self.world.lock().unwrap().last_frame.clone()
        }
        fn wait_frame_after_seq(
            &self,
            _prev_seq: u64,
            _timeout: Duration,
        ) -> Result<Arc<Frame>, PlatformError> {
            self.world
                .lock()
                .unwrap()
                .clock
                .advance(Duration::from_millis(120));
            Ok(self.next_frame())
        }
        fn capture_fresh_after(
            &self,
            min_captured_at: Instant,
            _timeout: Duration,
        ) -> Result<Arc<Frame>, PlatformError> {
            let now = self.world.lock().unwrap().clock.now();
            if now <= min_captured_at {
                self.world.lock().unwrap().clock.advance(
                    min_captured_at.saturating_duration_since(now) + Duration::from_millis(20),
                );
            }
            Ok(self.next_frame())
        }
        fn close(&self) {}
    }

    struct Rrr1Backend {
        world: Arc<Mutex<Rrr1World>>,
        reticle: Box<dyn ReticleClassifier>,
    }

    impl PondAiBackend for Rrr1Backend {
        fn segment_inland(&mut self, _: &BgrImage) -> Result<InlandSegResult, VisionError> {
            let stage = self.world.lock().unwrap().stage;
            let mut line = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
            fill_mask_rect(&mut line, 636, 150, 644, 600);
            let mut water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
            if stage == Rrr1Stage::Patrol {
                // Pre-aim shoreline: `x < 490`.
                fill_mask_rect(&mut water, 200, 200, 490, 620);
            } else {
                // Aim & WaitBite expanded shoreline: `x < 550`.
                fill_mask_rect(&mut water, 200, 200, 550, 620);
            }
            Ok(make_seg(line, water))
        }

        fn detect_fish(
            &mut self,
            _: &BgrImage,
            opts: &FishDetOptions<'_>,
        ) -> Result<Vec<FishDetection>, VisionError> {
            let stage = self.world.lock().unwrap().stage;
            let raw = match stage {
                Rrr1Stage::Patrol => vec![make_fish(470.0, 380.0, false)],
                Rrr1Stage::Aiming | Rrr1Stage::WaitBite => vec![make_fish(530.0, 380.0, false)],
                _ => Vec::new(),
            };
            // Enforce real `opts.water_mask` + `max_water_dist_px` filtering!
            Ok(filter_fishes_by_water_mask(raw, opts))
        }

        fn reticle_classifier(&mut self) -> &mut dyn ReticleClassifier {
            self.reticle.as_mut()
        }
    }

    let frames: Arc<dyn FrameSource> = Arc::new(Rrr1Frames {
        world: Arc::clone(&world),
        input: Arc::clone(&input),
        seen_inputs: Mutex::new(0),
    });

    let (ctx, _tmp_diag) = make_test_ctx(Arc::clone(&clock), frames, Arc::clone(&input), "rrr1_e2e");
    let cfg = PondFishingConfig {
        max_catches: 1,
        no_catch_timeout_min: 5,
        ..Default::default()
    };
    let mut rt = PondRuntimeConfig::from_pond_config(&cfg);
    rt.pitch.steps = 0;
    rt.pitch.settle_ms = 0;
    rt.cast.initial_appear_wait_ms = 40;
    rt.cast.step_settle_ms = 40;
    rt.cast.timeout_ms = 2_000;
    rt.wait_bite.timeout_ms = 12_000;
    rt.wait_bite.poll_interval_ms = 200;
    rt.bobber_escape_grace_ms = 2_600;
    rt.bobber_escape_missing_frames = 3;
    rt.reel.timeout_ms = 2_000;
    rt.reel.poll_interval_ms = 25;
    rt.reel.dialogue.timeout_ms = 1_500;
    rt.reel.dialogue.advance_settle_ms = 20;
    rt.reel.dialogue.clear_confirm_ms = 20;
    rt.save_safety_diagnostics = false;

    let mut backend = Rrr1Backend {
        world: Arc::clone(&world),
        reticle: Box::new(|_: &BgrImage, _: i32, _: i32| {
            Ok(ReticleClassification {
                label: ReticleClass::Solid,
                confidence: 0.96,
                probs: [0.01, 0.01, 0.96, 0.02],
            })
        }),
    };

    let tmp_cal = make_temp_dir("rrr1_ro_cal");
    let ro_cal_path = tmp_cal.0.join("fishing_calibration.json");
    let cal_store = CalibrationStore::read_only(Some(ro_cal_path.clone()));
    let mut strategy = PredictiveFlickAimStrategy::default();

    let summary =
        run_pond_fishing_with_backend(&cfg, &ctx, &mut backend, &mut strategy, cal_store, &rt)
            .expect("RRR1 E2E must complete catch without false early retract");
    assert_eq!(summary.core.stats.catches, 1);
    assert_eq!(
        summary.skip_zones_recorded, 0,
        "RRR1: WaitBite with expanded Aim water mask must NOT falsely retract and record skip zone"
    );
    assert!(
        world.lock().unwrap().wait_bite_checks_past_grace >= 6,
        "test must exercise multiple post-grace WaitBite checks before bite"
    );
    assert!(
        !ro_cal_path.exists(),
        "ReadOnly calibration store must perform zero disk writes"
    );
    assert_strict_walk_only_zero_move_abs_zero_right_click(&input.recorded());

    // Part B (WaitBite viewpoint-change re-segmentation):
    // Seed `InlandPredictiveEscapeMonitor` with release-frame mask `x < 550` and reference scene,
    // then shift the WaitBite camera view by +60 px so the live water expands to `x < 610` and
    // fish sits at `(590, 380)` (40 px outside old `x < 550`). Monitor must detect the viewpoint
    // shift, call `backend.segment_inland` to refresh `active_seg`, keep seeing the fish under
    // `max_water_dist_px = 28`, and NOT false-retract.
    let bundle = FishingVisionBundle::new().unwrap();
    let mut old_water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    fill_mask_rect(&mut old_water, 200, 200, 550, 620);
    let old_seg = make_seg(vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize], old_water);

    let mut new_water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    fill_mask_rect(&mut new_water, 200, 200, 610, 620);

    let release_img = textured_pond_scene(0, 0);
    let release_scene = HalfGrayScene::from_bgr_720(&release_img);
    let mut shifted_img = textured_pond_scene(60, 0);
    draw_floating_bobber(&mut shifted_img, RefPoint::new(590, 380));

    struct ShiftWaitBiteBackend {
        new_water: Vec<u8>,
        reseg_calls: usize,
        reticle: Box<dyn ReticleClassifier>,
    }
    impl PondAiBackend for ShiftWaitBiteBackend {
        fn segment_inland(&mut self, _: &BgrImage) -> Result<InlandSegResult, VisionError> {
            self.reseg_calls += 1;
            Ok(make_seg(
                vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize],
                self.new_water.clone(),
            ))
        }
        fn detect_fish(
            &mut self,
            _: &BgrImage,
            opts: &FishDetOptions<'_>,
        ) -> Result<Vec<FishDetection>, VisionError> {
            Ok(filter_fishes_by_water_mask(
                vec![make_fish(590.0, 380.0, false)],
                opts,
            ))
        }
        fn reticle_classifier(&mut self) -> &mut dyn ReticleClassifier {
            self.reticle.as_mut()
        }
    }

    let mut shift_backend = ShiftWaitBiteBackend {
        new_water: new_water.clone(),
        reseg_calls: 0,
        reticle: Box::new(|_: &BgrImage, _: i32, _: i32| {
            Ok(ReticleClassification {
                label: ReticleClass::None,
                confidence: 0.9,
                probs: [0.9, 0.04, 0.03, 0.03],
            })
        }),
    };

    let started = Instant::now();
    let mut mon = InlandPredictiveEscapeMonitor::new(
        &bundle.fishing,
        &old_seg,
        CastEscapeContext {
            drop_xy: RefPoint::new(560, 380),
            predicted_target_xy: (560.0, 380.0),
            last_fish_xy: (560.0, 380.0),
            fish_velocity: None,
            target_is_gold: false,
            resume_after_ripple: true,
        },
        TargetFishQuality::All,
        2_600,
        3,
    )
    .with_reference_scene(Some(release_scene));

    for i in 0..6u64 {
        let now = started + Duration::from_millis(2_800 + i * 400);
        let f = bgr_to_frame(&shifted_img, i + 1, now);
        let v = FrameView::new(&f).unwrap();
        assert!(
            !mon.check_escaped(&v, now, started, &mut shift_backend),
            "RRR1: viewpoint shift during WaitBite must refresh water mask and NOT false-retract (frame {i})"
        );
    }
    assert_eq!(
        shift_backend.reseg_calls, 1,
        "RRR1: WaitBite monitor should re-segment once upon viewpoint shift and stay cached afterward"
    );
    assert_eq!(
        mon.active_seg().water_mask[(380 * REF_WIDTH + 590) as usize],
        255,
        "RRR1: active_seg must now mark expanded (590, 380) as water"
    );
}

#[test]
fn rrr2_reanchor_conflict_resets_missing_streak_on_alternating_sequence() {
    let bundle = FishingVisionBundle::new().unwrap();
    let mut water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    fill_mask_rect(&mut water, 200, 200, 1080, 620);
    let seg = make_seg(vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize], water.clone());
    let started = Instant::now();

    struct NearbyFishBackend {
        water: Vec<u8>,
        reticle: Box<dyn ReticleClassifier>,
    }
    impl PondAiBackend for NearbyFishBackend {
        fn segment_inland(&mut self, _: &BgrImage) -> Result<InlandSegResult, VisionError> {
            Ok(make_seg(vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize], self.water.clone()))
        }
        fn detect_fish(
            &mut self,
            _: &BgrImage,
            _: &FishDetOptions<'_>,
        ) -> Result<Vec<FishDetection>, VisionError> {
            Ok(vec![make_fish(500.0, 380.0, false)])
        }
        fn reticle_classifier(&mut self) -> &mut dyn ReticleClassifier {
            self.reticle.as_mut()
        }
    }

    let mut backend = NearbyFishBackend {
        water,
        reticle: Box::new(|_: &BgrImage, _: i32, _: i32| {
            Ok(ReticleClassification {
                label: ReticleClass::None,
                confidence: 0.9,
                probs: [0.9, 0.04, 0.03, 0.03],
            })
        }),
    };
    let mut mon = InlandPredictiveEscapeMonitor::new(
        &bundle.fishing,
        &seg,
        CastEscapeContext {
            drop_xy: RefPoint::new(500, 380),
            predicted_target_xy: (500.0, 380.0),
            last_fish_xy: (500.0, 380.0),
            fish_velocity: None,
            target_is_gold: false,
            resume_after_ripple: true,
        },
        TargetFishQuality::All,
        2_600,
        3, // missing_confirm_frames = 3
    );

    // Anchor bobber statically across 2 frames at (475, 380) (`bobber_confirm_hits >= 2`).
    let mut img_init = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [145, 110, 45]).unwrap();
    draw_floating_bobber(&mut img_init, RefPoint::new(475, 380));
    let t0 = started + Duration::from_millis(1_000);
    let f0 = bgr_to_frame(&img_init, 1, t0);
    let v0 = FrameView::new(&f0).unwrap();
    assert!(!mon.check_escaped(&v0, t0, started, &mut backend));
    let t1 = started + Duration::from_millis(1_300);
    let f1 = bgr_to_frame(&img_init, 2, t1);
    let v1 = FrameView::new(&f1).unwrap();
    assert!(!mon.check_escaped(&v1, t1, started, &mut backend));
    let initial_anchor = mon
        .anchored_bobber()
        .expect("bobber at (475, 380) must be anchored");

    let img_missing = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [145, 110, 45]).unwrap();
    let mut img_conflict = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [145, 110, 45]).unwrap();
    draw_floating_bobber(&mut img_conflict, RefPoint::new(530, 380)); // 55 px > 45 px reanchor jump

    // Astra RRR2 counterexample:
    // NotDetected (1) -> NotDetected (2) -> ConflictRejected (resets streak to 0, keeps anchor)
    // -> NotDetected (1) -> NotDetected (2) -> ConflictRejected (resets streak to 0) -> NotDetected (1).
    // Longest consecutive NotDetected run is only 2 (< 3), so MUST NOT retract!
    let sequence = [
        (&img_missing, "NotDetected #1"),
        (&img_missing, "NotDetected #2"),
        (&img_conflict, "ConflictRejected #1 (resets streak)"),
        (&img_missing, "NotDetected #3 (post-conflict, streak=1)"),
        (&img_missing, "NotDetected #4 (post-conflict, streak=2)"),
        (&img_conflict, "ConflictRejected #2 (resets streak)"),
        (&img_missing, "NotDetected #5 (post-conflict, streak=1)"),
    ];
    for (idx, (img, label)) in sequence.iter().enumerate() {
        let now = started + Duration::from_millis(2_800 + (idx as u64) * 350);
        let f = bgr_to_frame(img, 10 + idx as u64, now);
        let v = FrameView::new(&f).unwrap();
        assert!(
            !mon.check_escaped(&v, now, started, &mut backend),
            "RRR2: alternating missing/conflict sequence must NOT false-retract at step {idx} ({label})"
        );
        assert_eq!(
            mon.anchored_bobber(),
            Some(initial_anchor),
            "RRR2: original bobber anchor must remain preserved at step {idx} ({label})"
        );
    }

    // Two more consecutive NotDetected frames after step 6 (which had streak=1) reach 3 consecutive
    // NotDetected frames and SHOULD cleanly retract!
    let t_miss2 = started + Duration::from_millis(2_800 + 7 * 350);
    let f_miss2 = bgr_to_frame(&img_missing, 30, t_miss2);
    let v_miss2 = FrameView::new(&f_miss2).unwrap();
    assert!(
        !mon.check_escaped(&v_miss2, t_miss2, started, &mut backend),
        "2nd consecutive NotDetected must not retract yet"
    );

    let t_miss3 = started + Duration::from_millis(2_800 + 8 * 350);
    let f_miss3 = bgr_to_frame(&img_missing, 31, t_miss3);
    let v_miss3 = FrameView::new(&f_miss3).unwrap();
    assert!(
        mon.check_escaped(&v_miss3, t_miss3, started, &mut backend),
        "3rd genuinely consecutive NotDetected must trigger early retraction"
    );
}

// ===========================================================================
// Stage 2 Follow-up Hardening Regression Tests (PR-9: Astra R4-1 & R4-2)
// ===========================================================================

/// Deterministic aperiodic textured pond scene shifted by `(shift_x, shift_y)` in 720p pixels.
/// Uses an integer coordinate hash rather than short-period modulo patterns so large camera
/// translations (`>= 120 px`) have a unique, non-aliasing Hann phase-correlation peak.
fn aperiodic_pond_scene(shift_x: i32, shift_y: i32) -> BgrImage {
    let mut img = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [110, 125, 70]).unwrap();
    for y in 0..REF_HEIGHT {
        let wy = y as i32 - shift_y;
        let ty = wy.div_euclid(12) as u32;
        for x in 0..REF_WIDTH {
            let wx = x as i32 - shift_x;
            let tx = wx.div_euclid(12) as u32;
            let mut h = tx.wrapping_mul(0x9E37_79B1) ^ ty.wrapping_mul(0x85EB_CA77);
            h ^= h >> 15;
            h = h.wrapping_mul(0x2C1B_3C6D);
            h ^= h >> 12;
            let n0 = (h & 0x3F) as u8;
            let n1 = ((h >> 8) & 0x3F) as u8;
            let n2 = ((h >> 16) & 0x1F) as u8;
            img.set_pixel(
                x,
                y,
                [
                    75u8.saturating_add(n0),
                    90u8.saturating_add(n1),
                    38u8.saturating_add(n2),
                ],
            );
        }
    }
    img
}

/// PR-9 (Astra R4-1): When the WaitBite camera translates by `>= 120 px` (exceeding both the
/// 65 px bobber re-anchor radius and 105 px fish escape radius) while the bobber and fish shift
/// synchronously, `InlandPredictiveEscapeMonitor` MUST synchronize `drop_xy` and `anchored_bobber`
/// using the estimated `(dx, dy)` translation without false retraction, and then cleanly retract
/// once the fish genuinely swims away from the synchronized anchor.
///
/// Also verifies that a drastic viewpoint change without a reliable translation mapping clears
/// the untrusted old anchor instead of accumulating false escape counts from stale coordinates.
#[test]
fn r4_1_wait_bite_large_translation_syncs_drop_and_anchor_then_detects_real_escape() {
    let bundle = FishingVisionBundle::new().unwrap();

    // Part A: Large +130 px camera translation (exceeds 65 px reanchor and 105 px fish radius).
    // Keep bobber well clear of player sprite exclusion (`x in 607..679`, 78 px circle at (640, 450)):
    // start at (330, 320), shift +130 px to (460, 320).
    let mut water_before = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    fill_mask_rect(&mut water_before, 180, 160, 560, 560);
    let seg_before = make_seg(vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize], water_before);

    let mut water_after = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    fill_mask_rect(&mut water_after, 310, 160, 1020, 560);

    let mut img_before = aperiodic_pond_scene(0, 0);
    draw_floating_bobber(&mut img_before, RefPoint::new(330, 320));

    let shift_x = 130i32;
    let shifted_bobber = RefPoint::new(330 + shift_x as u32, 320); // (460, 320)
    let mut img_shifted = aperiodic_pond_scene(shift_x, 0);
    draw_floating_bobber(&mut img_shifted, shifted_bobber);

    struct SyncShiftBackend {
        water_after: Vec<u8>,
        fish_pos: (f64, f64),
        reseg_calls: usize,
        reticle: Box<dyn ReticleClassifier>,
    }
    impl PondAiBackend for SyncShiftBackend {
        fn segment_inland(&mut self, _: &BgrImage) -> Result<InlandSegResult, VisionError> {
            self.reseg_calls += 1;
            Ok(make_seg(
                vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize],
                self.water_after.clone(),
            ))
        }
        fn detect_fish(
            &mut self,
            _: &BgrImage,
            opts: &FishDetOptions<'_>,
        ) -> Result<Vec<FishDetection>, VisionError> {
            Ok(filter_fishes_by_water_mask(
                vec![make_fish(self.fish_pos.0, self.fish_pos.1, false)],
                opts,
            ))
        }
        fn reticle_classifier(&mut self) -> &mut dyn ReticleClassifier {
            self.reticle.as_mut()
        }
    }

    let mut backend = SyncShiftBackend {
        water_after,
        fish_pos: (330.0, 320.0),
        reseg_calls: 0,
        reticle: Box::new(|_: &BgrImage, _: i32, _: i32| {
            Ok(ReticleClassification {
                label: ReticleClass::None,
                confidence: 0.9,
                probs: [0.9, 0.04, 0.03, 0.03],
            })
        }),
    };

    let started = Instant::now();
    let mut mon = InlandPredictiveEscapeMonitor::new(
        &bundle.fishing,
        &seg_before,
        CastEscapeContext {
            drop_xy: RefPoint::new(330, 320),
            predicted_target_xy: (330.0, 320.0),
            last_fish_xy: (330.0, 320.0),
            fish_velocity: None,
            target_is_gold: false,
            resume_after_ripple: true,
        },
        TargetFishQuality::All,
        2_600,
        3,
    )
    .with_reference_scene(Some(HalfGrayScene::from_bgr_720(&img_before)));

    // Step 1 (within grace): anchor initial bobber at (330, 320).
    let t0 = started + Duration::from_millis(900);
    let f0 = bgr_to_frame(&img_before, 1, t0);
    let v0 = FrameView::new(&f0).unwrap();
    assert!(!mon.check_escaped(&v0, t0, started, &mut backend));
    assert!(
        mon.anchored_bobber().is_some(),
        "initial bobber must anchor before camera translation"
    );

    // Step 2 (past grace): camera, bobber, and fish translate synchronously by +130 px.
    backend.fish_pos = (f64::from(shifted_bobber.x), f64::from(shifted_bobber.y));
    for i in 0..6u64 {
        let now = started + Duration::from_millis(2_800 + i * 400);
        let f = bgr_to_frame(&img_shifted, 10 + i, now);
        let v = FrameView::new(&f).unwrap();
        assert!(
            !mon.check_escaped(&v, now, started, &mut backend),
            "R4-1: +130 px synchronous shift must NOT trigger false retract (frame {i})"
        );
    }
    assert_eq!(backend.reseg_calls, 1, "should re-segment once on shift");
    let synced_drop = mon.drop_xy();
    assert!(
        (f64::from(synced_drop.x) - f64::from(shifted_bobber.x)).abs() <= 10.0
            && (f64::from(synced_drop.y) - f64::from(shifted_bobber.y)).abs() <= 10.0,
        "R4-1: drop_xy must translate synchronously to ~{shifted_bobber:?}, got {synced_drop:?}"
    );
    let synced_anchor = mon
        .anchored_bobber()
        .expect("anchored_bobber must remain localized after +130 px translation");
    assert!(
        (f64::from(synced_anchor.x) - f64::from(shifted_bobber.x)).abs() <= 10.0
            && (f64::from(synced_anchor.y) - f64::from(shifted_bobber.y)).abs() <= 10.0,
        "R4-1: anchored_bobber must synchronize to ~{shifted_bobber:?}, got {synced_anchor:?}"
    );

    // Step 3: Fish genuinely swims away (> 105 px from new anchor (460, 320)) -> must early retract.
    backend.fish_pos = (880.0, 320.0);
    let mut escaped = false;
    for i in 0..4u64 {
        let now = started + Duration::from_millis(5_600 + i * 400);
        let f = bgr_to_frame(&img_shifted, 30 + i, now);
        let v = FrameView::new(&f).unwrap();
        if mon.check_escaped(&v, now, started, &mut backend) {
            escaped = true;
            break;
        }
    }
    assert!(
        escaped,
        "R4-1: after fish genuinely swims away from synchronized anchor, monitor must early-retract"
    );

    // Part B: Drastic viewpoint change without reliable translation mapping (solid color switch,
    // no phase-correlation texture) clears untrusted old anchor and never false-retracts using
    // stale coordinates before localization is rebuilt.
    let mut water_full = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    fill_mask_rect(&mut water_full, 180, 180, 1080, 600);
    let seg_full = make_seg(vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize], water_full.clone());
    let mut solid_a = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [145, 110, 45]).unwrap();
    draw_floating_bobber(&mut solid_a, RefPoint::new(460, 380));
    let solid_b_no_bobber = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [40, 175, 190]).unwrap();
    let mut backend_unmapped = SyncShiftBackend {
        water_after: water_full,
        fish_pos: (900.0, 380.0), // far from stale (460, 380)
        reseg_calls: 0,
        reticle: Box::new(|_: &BgrImage, _: i32, _: i32| {
            Ok(ReticleClassification {
                label: ReticleClass::None,
                confidence: 0.9,
                probs: [0.9, 0.04, 0.03, 0.03],
            })
        }),
    };
    let mut mon_unmapped = InlandPredictiveEscapeMonitor::new(
        &bundle.fishing,
        &seg_full,
        CastEscapeContext {
            drop_xy: RefPoint::new(460, 380),
            predicted_target_xy: (460.0, 380.0),
            last_fish_xy: (460.0, 380.0),
            fish_velocity: None,
            target_is_gold: false,
            resume_after_ripple: true,
        },
        TargetFishQuality::All,
        2_600,
        3,
    )
    .with_reference_scene(Some(HalfGrayScene::from_bgr_720(&solid_a)));

    let f_a = bgr_to_frame(&solid_a, 1, started + Duration::from_millis(800));
    assert!(!mon_unmapped.check_escaped(
        &FrameView::new(&f_a).unwrap(),
        started + Duration::from_millis(800),
        started,
        &mut backend_unmapped
    ));
    assert!(mon_unmapped.anchored_bobber().is_some());

    for i in 0..4u64 {
        let now = started + Duration::from_millis(2_800 + i * 400);
        let f = bgr_to_frame(&solid_b_no_bobber, 10 + i, now);
        assert!(
            !mon_unmapped.check_escaped(
                &FrameView::new(&f).unwrap(),
                now,
                started,
                &mut backend_unmapped
            ),
            "R4-1: unmapped drastic viewpoint change must clear old anchor and NOT accumulate escape from stale coordinates (frame {i})"
        );
        assert!(
            mon_unmapped.anchored_bobber().is_none(),
            "R4-1: untrusted old anchor must be cleared on unmapped drastic change"
        );
    }
}

/// PR-9 (Astra R4-2): When `segment_inland()` fails 3 consecutive times after a WaitBite
/// viewpoint shift, `InlandPredictiveEscapeMonitor` MUST set `seg_aligned = false`, pause
/// mask-dependent escape counting (returning `false` without false retract), keep retrying on
/// subsequent frames, and resume normal monitoring once frame 4 succeeds.
#[test]
fn r4_2_wait_bite_resegment_failure_pauses_escape_counting_until_recovery() {
    let bundle = FishingVisionBundle::new().unwrap();

    let mut water_before = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    fill_mask_rect(&mut water_before, 180, 160, 420, 560);
    let seg_before = make_seg(vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize], water_before);

    let mut water_after = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    fill_mask_rect(&mut water_after, 310, 160, 1020, 560);

    let mut img_before = aperiodic_pond_scene(0, 0);
    draw_floating_bobber(&mut img_before, RefPoint::new(330, 320));

    let shift_x = 130i32;
    let shifted_bobber = RefPoint::new(330 + shift_x as u32, 320); // (460, 320)
    let mut img_shifted = aperiodic_pond_scene(shift_x, 0);
    draw_floating_bobber(&mut img_shifted, shifted_bobber);

    struct FlakyResegBackend {
        fail_remaining: usize,
        reseg_attempts: usize,
        water_after: Vec<u8>,
        fish_pos: (f64, f64),
        reticle: Box<dyn ReticleClassifier>,
    }
    impl PondAiBackend for FlakyResegBackend {
        fn segment_inland(&mut self, _: &BgrImage) -> Result<InlandSegResult, VisionError> {
            self.reseg_attempts += 1;
            if self.fail_remaining > 0 {
                self.fail_remaining -= 1;
                return Err(VisionError::Ort {
                    model: "inland_seg",
                    message: "simulated transient re-segmentation failure".into(),
                });
            }
            Ok(make_seg(
                vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize],
                self.water_after.clone(),
            ))
        }
        fn detect_fish(
            &mut self,
            _: &BgrImage,
            opts: &FishDetOptions<'_>,
        ) -> Result<Vec<FishDetection>, VisionError> {
            Ok(filter_fishes_by_water_mask(
                vec![make_fish(self.fish_pos.0, self.fish_pos.1, false)],
                opts,
            ))
        }
        fn reticle_classifier(&mut self) -> &mut dyn ReticleClassifier {
            self.reticle.as_mut()
        }
    }

    let mut backend = FlakyResegBackend {
        fail_remaining: 3,
        reseg_attempts: 0,
        water_after,
        fish_pos: (330.0, 320.0),
        reticle: Box::new(|_: &BgrImage, _: i32, _: i32| {
            Ok(ReticleClassification {
                label: ReticleClass::None,
                confidence: 0.9,
                probs: [0.9, 0.04, 0.03, 0.03],
            })
        }),
    };

    let started = Instant::now();
    let mut mon = InlandPredictiveEscapeMonitor::new(
        &bundle.fishing,
        &seg_before,
        CastEscapeContext {
            drop_xy: RefPoint::new(330, 320),
            predicted_target_xy: (330.0, 320.0),
            last_fish_xy: (330.0, 320.0),
            fish_velocity: None,
            target_is_gold: false,
            resume_after_ripple: true,
        },
        TargetFishQuality::All,
        2_600,
        3,
    )
    .with_reference_scene(Some(HalfGrayScene::from_bgr_720(&img_before)));

    // Anchor initial bobber before shift.
    let t0 = started + Duration::from_millis(900);
    let f0 = bgr_to_frame(&img_before, 1, t0);
    assert!(!mon.check_escaped(&FrameView::new(&f0).unwrap(), t0, started, &mut backend));
    assert!(mon.seg_aligned());
    assert!(mon.anchored_bobber().is_some());

    // Viewpoint shifts +130 px; frames 1..=3 all fail `segment_inland()`.
    // Must pause escape counting (return false) and keep retrying without false retract!
    backend.fish_pos = (f64::from(shifted_bobber.x), f64::from(shifted_bobber.y));
    for fail_idx in 0..3u64 {
        let now = started + Duration::from_millis(2_800 + fail_idx * 400);
        let f = bgr_to_frame(&img_shifted, 10 + fail_idx, now);
        assert!(
            !mon.check_escaped(&FrameView::new(&f).unwrap(), now, started, &mut backend),
            "R4-2: failed re-segmentation #{fail_idx} must pause escape counting and return false"
        );
        assert!(
            !mon.seg_aligned(),
            "R4-2: seg_aligned must be false while re-segmentation is failing"
        );
    }
    assert_eq!(backend.reseg_attempts, 3);

    // Frame 4: `segment_inland()` recovers -> alignment restored, coordinates synced, stays false
    // while fish is still near the shifted bobber.
    let t_recover = started + Duration::from_millis(4_000);
    let f_recover = bgr_to_frame(&img_shifted, 20, t_recover);
    assert!(
        !mon.check_escaped(
            &FrameView::new(&f_recover).unwrap(),
            t_recover,
            started,
            &mut backend
        ),
        "R4-2: recovery frame with nearby fish must not false-retract"
    );
    assert_eq!(backend.reseg_attempts, 4);
    assert!(mon.seg_aligned(), "R4-2: seg_aligned must recover to true on frame 4");
    assert!(
        (f64::from(mon.drop_xy().x) - f64::from(shifted_bobber.x)).abs() <= 10.0,
        "R4-2: preserved seg_scene must still sync drop_xy upon frame 4 recovery, got {:?}",
        mon.drop_xy()
    );

    // Normal monitoring resumed: once fish truly leaves, early retract triggers as expected.
    backend.fish_pos = (920.0, 320.0);
    let mut escaped = false;
    for i in 0..4u64 {
        let now = started + Duration::from_millis(4_500 + i * 400);
        let f = bgr_to_frame(&img_shifted, 30 + i, now);
        if mon.check_escaped(&FrameView::new(&f).unwrap(), now, started, &mut backend) {
            escaped = true;
            break;
        }
    }
    assert!(
        escaped,
        "R4-2: after alignment recovers on frame 4, real fish departure must trigger early retract"
    );
}

// ===========================================================================
// PR-9 Astra Round 1 Regression Tests (R1-1, R1-2, R1-3)
// ===========================================================================

/// PR-9 (Astra R1-1): After an unmapped viewpoint switch (`coords_unmapped = true`) where view A's
/// `drop_xy = (330, 320)` is invalidated and view B's real bobber at `(800, 320)` is temporarily
/// hidden, a subsequent reliable relative shift (`+40 px`, view B -> C) MUST NOT apply `+40 px` to
/// stale `(330, 320)` or clear `coords_unmapped`. When view C reveals the real bobber & fish at
/// `(840, 320)`, the monitor must adopt `(840, 320)` as the new absolute anchor and NOT retract.
#[test]
fn pr9_r1_1_unmapped_viewpoint_ignores_relative_shift_until_absolute_bobber_relocalized() {
    let bundle = FishingVisionBundle::new().unwrap();
    let mut water_full = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    fill_mask_rect(&mut water_full, 180, 160, 1080, 560);
    let seg_full = make_seg(vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize], water_full.clone());

    struct SimpleBackend {
        water: Vec<u8>,
        fishes: Vec<FishDetection>,
        reticle: Box<dyn ReticleClassifier>,
    }
    impl PondAiBackend for SimpleBackend {
        fn segment_inland(&mut self, _: &BgrImage) -> Result<InlandSegResult, VisionError> {
            Ok(make_seg(
                vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize],
                self.water.clone(),
            ))
        }
        fn detect_fish(
            &mut self,
            _: &BgrImage,
            opts: &FishDetOptions<'_>,
        ) -> Result<Vec<FishDetection>, VisionError> {
            Ok(filter_fishes_by_water_mask(self.fishes.clone(), opts))
        }
        fn reticle_classifier(&mut self) -> &mut dyn ReticleClassifier {
            self.reticle.as_mut()
        }
    }

    let mut backend = SimpleBackend {
        water: water_full,
        fishes: vec![make_fish(330.0, 320.0, false)],
        reticle: Box::new(|_: &BgrImage, _: i32, _: i32| {
            Ok(ReticleClassification {
                label: ReticleClass::None,
                confidence: 0.9,
                probs: [0.9, 0.04, 0.03, 0.03],
            })
        }),
    };

    // View A: solid scene with bobber at (330, 320).
    let mut view_a = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [145, 110, 45]).unwrap();
    draw_floating_bobber(&mut view_a, RefPoint::new(330, 320));

    // View B: drastic unmapped switch to aperiodic textured scene (estimate_scene_translation_px
    // from solid View A -> textured View B returns None), real bobber temporarily hidden.
    let view_b = aperiodic_pond_scene(0, 0);

    // View C: reliable +40 px shift relative to View B, with real bobber & fish at (840, 320).
    let mut view_c_hidden = aperiodic_pond_scene(40, 0);
    let mut view_c_visible = aperiodic_pond_scene(40, 0);
    draw_floating_bobber(&mut view_c_visible, RefPoint::new(840, 320));
    // Keep view_c_hidden cleanly without bobber to verify relative shift alone does NOT clear
    // `coords_unmapped` even before bobber reappears.
    let _ = &mut view_c_hidden;

    let started = Instant::now();
    let mut mon = InlandPredictiveEscapeMonitor::new(
        &bundle.fishing,
        &seg_full,
        CastEscapeContext {
            drop_xy: RefPoint::new(330, 320),
            predicted_target_xy: (330.0, 320.0),
            last_fish_xy: (330.0, 320.0),
            fish_velocity: None,
            target_is_gold: false,
            resume_after_ripple: true,
        },
        TargetFishQuality::All,
        2_600,
        3,
    )
    .with_reference_scene(Some(HalfGrayScene::from_bgr_720(&view_a)));

    // Step 1: Anchor in View A at (330, 320).
    let t0 = started + Duration::from_millis(800);
    let f0 = bgr_to_frame(&view_a, 1, t0);
    assert!(!mon.check_escaped(&FrameView::new(&f0).unwrap(), t0, started, &mut backend));
    assert!(!mon.coords_unmapped());
    assert!(mon.anchored_bobber().is_some());

    // Step 2: Drastic unmapped change to View B (no bobber visible yet) -> `coords_unmapped = true`.
    backend.fishes = vec![make_fish(800.0, 320.0, false)];
    let t1 = started + Duration::from_millis(2_800);
    let f1 = bgr_to_frame(&view_b, 2, t1);
    assert!(!mon.check_escaped(&FrameView::new(&f1).unwrap(), t1, started, &mut backend));
    assert!(
        mon.coords_unmapped(),
        "R1-1: unmapped View A -> B switch must enter coords_unmapped state"
    );
    assert!(mon.anchored_bobber().is_none());

    // Step 3: View B -> C reliable +40 px shift with bobber STILL hidden -> MUST stay unmapped,
    // MUST NOT shift stale (330, 320) -> (370, 320), MUST NOT false-retract.
    backend.fishes = vec![make_fish(840.0, 320.0, false)];
    for i in 0..4u64 {
        let now = started + Duration::from_millis(3_200 + i * 400);
        let f = bgr_to_frame(&view_c_hidden, 10 + i, now);
        assert!(
            !mon.check_escaped(&FrameView::new(&f).unwrap(), now, started, &mut backend),
            "R1-1: relative shift while unmapped must NOT false-retract (frame {i})"
        );
        assert!(
            mon.coords_unmapped(),
            "R1-1: relative shift without absolute bobber localization must keep coords_unmapped = true"
        );
        assert_eq!(
            mon.drop_xy(),
            RefPoint::new(330, 320),
            "R1-1: stale pre-switch drop_xy must not be shifted to (370, 320)"
        );
    }

    // Step 4: Real bobber becomes visible at (840, 320) in View C -> absolute re-localization
    // adopts (840, 320) as both `drop_xy` and `anchored_bobber` and clears `coords_unmapped`!
    for i in 0..4u64 {
        let now = started + Duration::from_millis(5_000 + i * 400);
        let f = bgr_to_frame(&view_c_visible, 20 + i, now);
        assert!(
            !mon.check_escaped(&FrameView::new(&f).unwrap(), now, started, &mut backend),
            "R1-1: re-localized bobber and nearby fish at (840, 320) must NOT retract (frame {i})"
        );
    }
    assert!(!mon.coords_unmapped());
    assert!(
        (f64::from(mon.drop_xy().x) - 840.0).abs() <= 4.0
            && (f64::from(mon.drop_xy().y) - 320.0).abs() <= 4.0,
        "R1-1: absolute re-localization must update drop_xy to (840, 320), got {:?}",
        mon.drop_xy()
    );
    let anc = mon.anchored_bobber().expect("anchored bobber must be restored at (840, 320)");
    assert!((f64::from(anc.x) - 840.0).abs() <= 4.0 && (f64::from(anc.y) - 320.0).abs() <= 4.0);
}

/// PR-9 (Astra R1-2): 30 consecutive small `+4 px` textured shifts (`< 6 px` per step, each
/// triggering re-segmentation via `scene_changed >= 0.015`, total `+120 px`) MUST accumulate
/// continuously into `drop_xy` and `anchored_bobber` without losing sub-6-px translations.
#[test]
fn pr9_r1_2_consecutive_small_4px_shifts_accumulate_without_coordinate_drift() {
    let bundle = FishingVisionBundle::new().unwrap();
    let mut water_full = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    fill_mask_rect(&mut water_full, 180, 160, 1080, 560);
    let seg_full = make_seg(vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize], water_full.clone());

    struct SmallShiftBackend {
        water: Vec<u8>,
        fish_x: f64,
        reseg_calls: usize,
        reticle: Box<dyn ReticleClassifier>,
    }
    impl PondAiBackend for SmallShiftBackend {
        fn segment_inland(&mut self, _: &BgrImage) -> Result<InlandSegResult, VisionError> {
            self.reseg_calls += 1;
            Ok(make_seg(
                vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize],
                self.water.clone(),
            ))
        }
        fn detect_fish(
            &mut self,
            _: &BgrImage,
            opts: &FishDetOptions<'_>,
        ) -> Result<Vec<FishDetection>, VisionError> {
            Ok(filter_fishes_by_water_mask(
                vec![make_fish(self.fish_x, 320.0, false)],
                opts,
            ))
        }
        fn reticle_classifier(&mut self) -> &mut dyn ReticleClassifier {
            self.reticle.as_mut()
        }
    }

    let start_x = 320i32;
    let mut img0 = aperiodic_pond_scene(0, 0);
    draw_floating_bobber(&mut img0, RefPoint::new(start_x as u32, 320));

    let mut backend = SmallShiftBackend {
        water: water_full,
        fish_x: f64::from(start_x),
        reseg_calls: 0,
        reticle: Box::new(|_: &BgrImage, _: i32, _: i32| {
            Ok(ReticleClassification {
                label: ReticleClass::None,
                confidence: 0.9,
                probs: [0.9, 0.04, 0.03, 0.03],
            })
        }),
    };

    let started = Instant::now();
    let mut mon = InlandPredictiveEscapeMonitor::new(
        &bundle.fishing,
        &seg_full,
        CastEscapeContext {
            drop_xy: RefPoint::new(start_x as u32, 320),
            predicted_target_xy: (f64::from(start_x), 320.0),
            last_fish_xy: (f64::from(start_x), 320.0),
            fish_velocity: None,
            target_is_gold: false,
            resume_after_ripple: true,
        },
        TargetFishQuality::All,
        2_600,
        3,
    )
    .with_reference_scene(Some(HalfGrayScene::from_bgr_720(&img0)));

    let t0 = started + Duration::from_millis(800);
    let f0 = bgr_to_frame(&img0, 1, t0);
    assert!(!mon.check_escaped(&FrameView::new(&f0).unwrap(), t0, started, &mut backend));

    // 30 consecutive +4 px steps = +120 px total (exceeds both 65 px bobber offset and 105 px fish radius).
    for step in 1..=30i32 {
        let total_shift = step * 4;
        let cur_x = (start_x + total_shift) as u32;
        backend.fish_x = f64::from(cur_x);
        let mut img = aperiodic_pond_scene(total_shift, 0);
        draw_floating_bobber(&mut img, RefPoint::new(cur_x, 320));
        let now = started + Duration::from_millis(2_800 + (step as u64) * 380);
        let f = bgr_to_frame(&img, 10 + step as u64, now);
        assert!(
            !mon.check_escaped(&FrameView::new(&f).unwrap(), now, started, &mut backend),
            "R1-2: cumulative +4 px step {step} (total +{total_shift} px) must not false-retract"
        );
    }

    assert!(
        backend.reseg_calls >= 10,
        "test must exercise repeated small-shift re-segmentations, got {}",
        backend.reseg_calls
    );
    let final_expected_x = f64::from(start_x + 120);
    assert!(
        (f64::from(mon.drop_xy().x) - final_expected_x).abs() <= 10.0,
        "R1-2: drop_xy.x must track cumulative +120 px drift to ~{final_expected_x}, got {:?}",
        mon.drop_xy()
    );
    let anc = mon.anchored_bobber().expect("anchored bobber must remain confirmed");
    assert!(
        (f64::from(anc.x) - final_expected_x).abs() <= 6.0,
        "R1-2: anchored_bobber.x must track cumulative +120 px to ~{final_expected_x}, got {anc:?}"
    );
}

/// PR-9 (Astra R1-3): Alternating reliable `±10 px` camera translations after grace while the
/// bobber is genuinely absent and no fish remain MUST NOT reset `bobber_missing_streak` /
/// `fish_away_streak`, allowing early escape detection to trigger promptly.
#[test]
fn pr9_r1_3_alternating_reliable_translations_preserve_real_escape_streaks() {
    let bundle = FishingVisionBundle::new().unwrap();
    let mut water_full = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    fill_mask_rect(&mut water_full, 180, 160, 1080, 560);
    let seg_full = make_seg(vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize], water_full.clone());

    struct EmptyFishBackend {
        water: Vec<u8>,
        reseg_calls: usize,
        reticle: Box<dyn ReticleClassifier>,
    }
    impl PondAiBackend for EmptyFishBackend {
        fn segment_inland(&mut self, _: &BgrImage) -> Result<InlandSegResult, VisionError> {
            self.reseg_calls += 1;
            Ok(make_seg(
                vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize],
                self.water.clone(),
            ))
        }
        fn detect_fish(
            &mut self,
            _: &BgrImage,
            _: &FishDetOptions<'_>,
        ) -> Result<Vec<FishDetection>, VisionError> {
            Ok(Vec::new())
        }
        fn reticle_classifier(&mut self) -> &mut dyn ReticleClassifier {
            self.reticle.as_mut()
        }
    }

    let mut img_init = aperiodic_pond_scene(0, 0);
    draw_floating_bobber(&mut img_init, RefPoint::new(360, 320));
    // Two alternating ±10 px scenes with NO bobber and NO fish.
    let img_pos10 = aperiodic_pond_scene(10, 0);
    let img_zero = aperiodic_pond_scene(0, 0);

    let mut backend = EmptyFishBackend {
        water: water_full,
        reseg_calls: 0,
        reticle: Box::new(|_: &BgrImage, _: i32, _: i32| {
            Ok(ReticleClassification {
                label: ReticleClass::None,
                confidence: 0.9,
                probs: [0.9, 0.04, 0.03, 0.03],
            })
        }),
    };

    let started = Instant::now();
    let mut mon = InlandPredictiveEscapeMonitor::new(
        &bundle.fishing,
        &seg_full,
        CastEscapeContext {
            drop_xy: RefPoint::new(360, 320),
            predicted_target_xy: (360.0, 320.0),
            last_fish_xy: (360.0, 320.0),
            fish_velocity: None,
            target_is_gold: false,
            resume_after_ripple: true,
        },
        TargetFishQuality::All,
        2_600,
        3, // missing_confirm_frames = 3
    )
    .with_reference_scene(Some(HalfGrayScene::from_bgr_720(&img_init)));

    // Anchor bobber during grace period.
    let t0 = started + Duration::from_millis(800);
    let f0 = bgr_to_frame(&img_init, 1, t0);
    assert!(!mon.check_escaped(&FrameView::new(&f0).unwrap(), t0, started, &mut backend));
    assert!(mon.anchored_bobber().is_some());

    // After grace: alternate between shift=10 and shift=0 every frame (every frame has a reliable
    // 10 px translation + re-segmentation) with bobber missing and zero fish.
    let mut triggered_at: Option<u64> = None;
    for i in 0..8u64 {
        let img = if i % 2 == 0 { &img_pos10 } else { &img_zero };
        let now = started + Duration::from_millis(2_800 + i * 400);
        let f = bgr_to_frame(img, 10 + i, now);
        if mon.check_escaped(&FrameView::new(&f).unwrap(), now, started, &mut backend) {
            triggered_at = Some(i);
            break;
        }
    }
    assert_eq!(
        triggered_at,
        Some(2),
        "R1-3: 3 consecutive bobber-missing/empty-fish frames across alternating ±10 px shifts must trigger early escape on frame index 2"
    );
    assert_eq!(
        backend.reseg_calls, 3,
        "each alternating ±10 px frame must have re-segmented and preserved escape streak"
    );
}

fn draw_hollow_red_ring_pred(img: &mut BgrImage, center: RefPoint) {
    let cx = center.x as f64;
    let cy = center.y as f64;
    let rx = 34.0_f64;
    let ry = 26.0_f64;
    let red = [20u8, 25u8, 240u8];
    for deg in 0..360 {
        let th = (deg as f64).to_radians();
        let x0 = (cx + rx * th.cos()).round() as i32;
        let y0 = (cy + ry * th.sin()).round() as i32;
        for dy in -1..=1 {
            for dx in -1..=1 {
                let px = x0 + dx;
                let py = y0 + dy;
                if px >= 0 && px < REF_WIDTH as i32 && py >= 0 && py < REF_HEIGHT as i32 {
                    img.set_pixel(px as u32, py as u32, red);
                }
            }
        }
    }
    for dy in -2..=2 {
        for dx in -2..=2 {
            let px = (center.x as i32) + dx;
            let py = (center.y as i32) + dy;
            if px >= 0 && px < REF_WIDTH as i32 && py >= 0 && py < REF_HEIGHT as i32 {
                img.set_pixel(px as u32, py as u32, red);
            }
        }
    }
}

#[test]
fn predictive_aim_pushes_red_land_reticle_into_water_and_cancels_when_stalled() {
    let bundle = FishingVisionBundle::new().unwrap();
    let mut water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    fill_mask_rect(&mut water, 220, 200, 1060, 440);
    let seg = make_seg(vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize], water.clone());

    struct RedAwareFrames {
        clock: Arc<MockClock>,
        input: Arc<MockInputController>,
        reticle_xy: Arc<Mutex<(f64, f64)>>,
        stalled: bool,
        seq: Mutex<u64>,
        processed: Mutex<usize>,
        last_frame: Mutex<Option<Arc<Frame>>>,
    }

    impl RedAwareFrames {
        fn build_frame(&self, min_time: Option<Instant>) -> Arc<Frame> {
            let rec = self.input.recorded();
            let mut proc = self.processed.lock().unwrap();
            let lmb = self.input.held_inputs().left_mouse;
            if !self.stalled {
                for item in &rec[*proc..] {
                    if let RecordedInput::Action(InputAction::MoveRel3d { dx, dy }) = item {
                        let mut pos = self.reticle_xy.lock().unwrap();
                        pos.0 = (pos.0 + f64::from(*dx) / 1.8).clamp(80.0, 1200.0);
                        pos.1 = (pos.1 + f64::from(*dy) / 1.8).clamp(110.0, 620.0);
                    }
                }
            }
            *proc = rec.len();

            if let Some(after) = min_time {
                if self.clock.now() <= after {
                    let gap = after.saturating_duration_since(self.clock.now())
                        + Duration::from_millis(5);
                    self.clock.advance(gap);
                }
            } else {
                self.clock.advance(Duration::from_millis(5));
            }
            let mut img = textured_pond_scene(0, 0);
            if lmb {
                let (rx, ry) = *self.reticle_xy.lock().unwrap();
                let pt = RefPoint::new(rx.round() as u32, ry.round() as u32);
                if ry > 440.0 {
                    draw_hollow_red_ring_pred(&mut img, pt);
                } else {
                    draw_cast_reticle(&mut img, pt);
                }
            } else {
                draw_idle_hud(&mut img);
            }
            let mut seq_g = self.seq.lock().unwrap();
            *seq_g += 1;
            let frame = bgr_to_frame(&img, *seq_g, self.clock.now());
            *self.last_frame.lock().unwrap() = Some(Arc::clone(&frame));
            frame
        }
    }

    impl FrameSource for RedAwareFrames {
        fn latest_frame(&self) -> Option<Arc<Frame>> {
            self.last_frame.lock().unwrap().clone()
        }
        fn wait_frame_after_seq(
            &self,
            _prev_seq: u64,
            _timeout: Duration,
        ) -> Result<Arc<Frame>, PlatformError> {
            Ok(self.build_frame(None))
        }
        fn capture_fresh_after(
            &self,
            after: Instant,
            _timeout: Duration,
        ) -> Result<Arc<Frame>, PlatformError> {
            Ok(self.build_frame(Some(after)))
        }
    }

    // Case A: Starts on Red dry land (640, 520), fish in water at (640, 340) -> pushes into water
    // (Red -> Miss -> Solid) and releases cleanly with ZERO MoveAbs!
    {
        let clock = Arc::new(MockClock::new());
        let input = Arc::new(MockInputController::with_window(WindowState {
            hwnd: 1,
            client_origin: [0, 0],
            client_size: [REF_WIDTH, REF_HEIGHT],
            is_foreground: true,
            is_minimized: false,
            geometry_epoch: 1,
        }));
        input.arm(1).unwrap();
        let reticle_xy = Arc::new(Mutex::new((640.0_f64, 520.0_f64)));
        let frames: Arc<dyn FrameSource> = Arc::new(RedAwareFrames {
            clock: Arc::clone(&clock),
            input: Arc::clone(&input),
            reticle_xy: Arc::clone(&reticle_xy),
            stalled: false,
            seq: Mutex::new(0),
            processed: Mutex::new(0),
            last_frame: Mutex::new(None),
        });
        let (ctx, _tmp) =
            make_test_ctx(Arc::clone(&clock), frames, Arc::clone(&input), "pred_red_push");
        let mut strategy = PredictiveFlickAimStrategy::default();
        let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
        let mut tracker = AdaptiveFlickTracker::new(CalibrationStore::memory_only());
        let r_cls = Arc::clone(&reticle_xy);
        let mut cls = move |_: &BgrImage, cx: i32, cy: i32| {
            let (rx, ry) = *r_cls.lock().unwrap();
            if (f64::from(cx) - rx).hypot(f64::from(cy) - ry) > 25.0 {
                return Ok(ReticleClassification {
                    label: ReticleClass::None,
                    confidence: 0.9,
                    probs: [0.9, 0.04, 0.03, 0.03],
                });
            }
            if ry > 440.0 {
                Ok(ReticleClassification {
                    label: ReticleClass::Red,
                    confidence: 0.95,
                    probs: [0.01, 0.02, 0.02, 0.95],
                })
            } else if (rx - 640.0).hypot(ry - 340.0) <= 35.0 {
                Ok(ReticleClassification {
                    label: ReticleClass::Solid,
                    confidence: 0.95,
                    probs: [0.01, 0.02, 0.95, 0.02],
                })
            } else {
                Ok(ReticleClassification {
                    label: ReticleClass::Miss,
                    confidence: 0.95,
                    probs: [0.01, 0.95, 0.02, 0.02],
                })
            }
        };
        let cast_cfg = FlickCastConfig {
            initial_hint: None,
            initial_appear_wait_ms: 40,
            step_settle_ms: 40,
            ..FlickCastConfig::default()
        };
        let out = strategy
            .aim_and_cast(
                &ctx,
                &bundle.fishing,
                &bundle.stamina,
                &mut guard,
                &mut cls,
                &mut tracker,
                &make_fish(640.0, 340.0, false),
                &seg,
                &cast_cfg,
            )
            .expect("predictive aim must push Red land reticle into water and cast");
        assert!(
            matches!(out, FlickCastOutcome::CastReleased { steps, .. } if steps >= 1),
            "expected CastReleased after pushing from Red land ring, got {out:?}"
        );
        assert_eq!(guard.stats().casts, 1);
        assert_strict_walk_only_zero_move_abs_zero_right_click(&input.recorded());
    }

    // Case B: Hollow red ring stuck on dry land (stalled=true) -> cancels cleanly with OutOfRangeRed.
    {
        let clock = Arc::new(MockClock::new());
        let input = Arc::new(MockInputController::with_window(WindowState {
            hwnd: 1,
            client_origin: [0, 0],
            client_size: [REF_WIDTH, REF_HEIGHT],
            is_foreground: true,
            is_minimized: false,
            geometry_epoch: 1,
        }));
        input.arm(1).unwrap();
        let reticle_xy = Arc::new(Mutex::new((640.0_f64, 520.0_f64)));
        let frames: Arc<dyn FrameSource> = Arc::new(RedAwareFrames {
            clock: Arc::clone(&clock),
            input: Arc::clone(&input),
            reticle_xy: Arc::clone(&reticle_xy),
            stalled: true,
            seq: Mutex::new(0),
            processed: Mutex::new(0),
            last_frame: Mutex::new(None),
        });
        let (ctx, _tmp) = make_test_ctx(
            Arc::clone(&clock),
            frames,
            Arc::clone(&input),
            "pred_red_stall",
        );
        let mut strategy = PredictiveFlickAimStrategy::default();
        let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
        let mut tracker = AdaptiveFlickTracker::new(CalibrationStore::memory_only());
        let mut cls = |_: &BgrImage, cx: i32, cy: i32| {
            if (f64::from(cx) - 640.0).hypot(f64::from(cy) - 520.0) <= 25.0 {
                Ok(ReticleClassification {
                    label: ReticleClass::Red,
                    confidence: 0.95,
                    probs: [0.01, 0.02, 0.02, 0.95],
                })
            } else {
                Ok(ReticleClassification {
                    label: ReticleClass::None,
                    confidence: 0.9,
                    probs: [0.9, 0.04, 0.03, 0.03],
                })
            }
        };
        let cast_cfg = FlickCastConfig {
            initial_hint: None,
            red_cancel_streak: 2,
            initial_appear_wait_ms: 40,
            step_settle_ms: 40,
            ..FlickCastConfig::default()
        };
        let out = strategy
            .aim_and_cast(
                &ctx,
                &bundle.fishing,
                &bundle.stamina,
                &mut guard,
                &mut cls,
                &mut tracker,
                &make_fish(640.0, 340.0, false),
                &seg,
                &cast_cfg,
            )
            .expect("stalled Red ring must cancel safely");
        assert!(
            matches!(
                out,
                FlickCastOutcome::Cancelled {
                    reason: FlickCancelReason::OutOfRangeRed,
                    on_red: true,
                    steps,
                } if steps >= 1
            ),
            "expected OutOfRangeRed cancel for stalled hollow red ring, got {out:?}"
        );
        assert_eq!(guard.stats().cancelled, 1);
        assert_strict_walk_only_zero_move_abs_zero_right_click(&input.recorded());
    }
}

#[test]
fn r2_red_push_stalled_accounts_for_bg_shift_counterexamples_a_and_b() {
    use crate::tasks::fishing::cast::red_push_stalled;

    // Direct Counterexample A: world-stuck at (640, 500) with bg_shift = (0, -10) -> screen (640, 490),
    // fish (640, 300) -> (640, 290). Aligned prev_red = (640, 490) -> moved=0, progress=0 -> STALLED!
    assert!(
        red_push_stalled((640.0 + 0.0, 500.0 - 10.0), RefPoint::new(640, 490), (640.0, 290.0)),
        "world-stuck reticle drifting only with bg_shift must be classified as stalled"
    );

    // Direct Counterexample B: world progress 8 px toward water with bg_shift = (0, +7) ->
    // screen (640, 499), fish (640, 307). Aligned prev_red = (640, 507) -> moved=8, progress=8 -> NOT stalled!
    assert!(
        !red_push_stalled((640.0 + 0.0, 500.0 + 7.0), RefPoint::new(640, 499), (640.0, 307.0)),
        "reticle making real 8px world progress masked by opposite bg_shift must NOT be classified as stalled"
    );

    // End-to-end PredictiveFlickAimStrategy with real phase-correlation camera background translation!
    let bundle = FishingVisionBundle::new().unwrap();
    let mut water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    fill_mask_rect(&mut water, 220, 180, 1060, 420);
    let seg = make_seg(vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize], water.clone());

    struct BgShiftRedWorld {
        clock: Arc<MockClock>,
        input: Arc<MockInputController>,
        /// World-space coordinates (before cumulative bg shift).
        world_reticle_xy: Mutex<(f64, f64)>,
        world_fish_xy: (f64, f64),
        bg_offset_y: Mutex<i32>,
        bg_step_dy: i32,
        world_push_dy_per_move: f64,
        seq: Mutex<u64>,
        processed: Mutex<usize>,
        last_frame: Mutex<Option<Arc<Frame>>>,
    }

    impl BgShiftRedWorld {
        fn screen_reticle_xy(&self) -> (f64, f64) {
            let (wx, wy) = *self.world_reticle_xy.lock().unwrap();
            let off_y = *self.bg_offset_y.lock().unwrap();
            (wx, (wy + f64::from(off_y)).clamp(110.0, 620.0))
        }

        fn screen_fish_xy(&self) -> (f64, f64) {
            let off_y = *self.bg_offset_y.lock().unwrap();
            (
                self.world_fish_xy.0,
                (self.world_fish_xy.1 + f64::from(off_y)).clamp(120.0, 600.0),
            )
        }

        fn build_frame(&self, min_time: Option<Instant>) -> Arc<Frame> {
            let rec = self.input.recorded();
            let mut proc = self.processed.lock().unwrap();
            let lmb = self.input.held_inputs().left_mouse;
            let mut saw_move = false;
            for item in &rec[*proc..] {
                if let RecordedInput::Action(InputAction::MoveRel3d { .. }) = item {
                    saw_move = true;
                }
            }
            *proc = rec.len();

            if lmb && saw_move {
                *self.bg_offset_y.lock().unwrap() += self.bg_step_dy;
                let mut pos = self.world_reticle_xy.lock().unwrap();
                pos.1 = (pos.1 + self.world_push_dy_per_move).clamp(150.0, 600.0);
            }

            if let Some(after) = min_time {
                if self.clock.now() <= after {
                    let gap = after.saturating_duration_since(self.clock.now())
                        + Duration::from_millis(5);
                    self.clock.advance(gap);
                }
            } else {
                self.clock.advance(Duration::from_millis(5));
            }

            let off_y = *self.bg_offset_y.lock().unwrap();
            let mut img = aperiodic_pond_scene(0, off_y);
            if lmb {
                let (rx, ry) = self.screen_reticle_xy();
                let (_, wy) = *self.world_reticle_xy.lock().unwrap();
                let pt = RefPoint::new(rx.round() as u32, ry.round() as u32);
                if wy > 410.0 {
                    draw_hollow_red_ring_pred(&mut img, pt);
                } else {
                    draw_cast_reticle(&mut img, pt);
                }
            } else {
                draw_idle_hud(&mut img);
            }
            let mut seq_g = self.seq.lock().unwrap();
            *seq_g += 1;
            let frame = bgr_to_frame(&img, *seq_g, self.clock.now());
            *self.last_frame.lock().unwrap() = Some(Arc::clone(&frame));
            frame
        }
    }

    impl FrameSource for BgShiftRedWorld {
        fn latest_frame(&self) -> Option<Arc<Frame>> {
            self.last_frame.lock().unwrap().clone()
        }
        fn wait_frame_after_seq(
            &self,
            _prev_seq: u64,
            _timeout: Duration,
        ) -> Result<Arc<Frame>, PlatformError> {
            Ok(self.build_frame(None))
        }
        fn capture_fresh_after(
            &self,
            after: Instant,
            _timeout: Duration,
        ) -> Result<Arc<Frame>, PlatformError> {
            Ok(self.build_frame(Some(after)))
        }
    }

    struct BgShiftBackend {
        world: Arc<BgShiftRedWorld>,
        reticle: Box<dyn ReticleClassifier>,
    }

    impl PondAiBackend for BgShiftBackend {
        fn segment_inland(&mut self, _bgr_720: &BgrImage) -> Result<InlandSegResult, VisionError> {
            let off_y = *self.world.bg_offset_y.lock().unwrap();
            let y0 = (180 + off_y).clamp(0, REF_HEIGHT as i32) as u32;
            let y1 = (420 + off_y).clamp(0, REF_HEIGHT as i32) as u32;
            let mut shifted_water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
            if y1 > y0 {
                fill_mask_rect(&mut shifted_water, 220, y0, 1060, y1);
            }
            Ok(make_seg(
                vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize],
                shifted_water,
            ))
        }
        fn detect_fish(
            &mut self,
            _bgr_720: &BgrImage,
            _opts: &FishDetOptions<'_>,
        ) -> Result<Vec<FishDetection>, VisionError> {
            let (fx, fy) = self.world.screen_fish_xy();
            Ok(vec![make_fish(fx, fy, false)])
        }
        fn reticle_classifier(&mut self) -> &mut dyn ReticleClassifier {
            self.reticle.as_mut()
        }
    }

    // E2E Counterexample A: world-stuck (`world_push_dy_per_move = 0.0`) while camera shifts
    // `bg_step_dy = -10` per move -> must detect stall after 2 pushes and cancel as OutOfRangeRed
    // (NOT burn all max_steps = 10!).
    {
        let clock = Arc::new(MockClock::new());
        let input = Arc::new(MockInputController::with_window(WindowState {
            hwnd: 1,
            client_origin: [0, 0],
            client_size: [REF_WIDTH, REF_HEIGHT],
            is_foreground: true,
            is_minimized: false,
            geometry_epoch: 1,
        }));
        input.arm(1).unwrap();
        let world = Arc::new(BgShiftRedWorld {
            clock: Arc::clone(&clock),
            input: Arc::clone(&input),
            world_reticle_xy: Mutex::new((640.0, 500.0)),
            world_fish_xy: (640.0, 300.0),
            bg_offset_y: Mutex::new(0),
            bg_step_dy: -10,
            world_push_dy_per_move: 0.0,
            seq: Mutex::new(0),
            processed: Mutex::new(0),
            last_frame: Mutex::new(None),
        });
        let frames: Arc<dyn FrameSource> = Arc::clone(&world) as Arc<dyn FrameSource>;
        let (ctx, _tmp) =
            make_test_ctx(Arc::clone(&clock), frames, Arc::clone(&input), "r2_bg_stall");
        let mut strategy = PredictiveFlickAimStrategy::default();
        let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
        let mut tracker = AdaptiveFlickTracker::new(CalibrationStore::memory_only());
        let w_cls = Arc::clone(&world);
        let mut backend = BgShiftBackend {
            world: Arc::clone(&world),
            reticle: Box::new(move |_: &BgrImage, cx: i32, cy: i32| {
                let (rx, ry) = w_cls.screen_reticle_xy();
                if (f64::from(cx) - rx).hypot(f64::from(cy) - ry) <= 25.0 {
                    Ok(ReticleClassification {
                        label: ReticleClass::Red,
                        confidence: 0.95,
                        probs: [0.01, 0.02, 0.02, 0.95],
                    })
                } else {
                    Ok(ReticleClassification {
                        label: ReticleClass::None,
                        confidence: 0.9,
                        probs: [0.9, 0.04, 0.03, 0.03],
                    })
                }
            }),
        };
        let cast_cfg = FlickCastConfig {
            max_steps: 10,
            red_cancel_streak: 2,
            initial_hint: None,
            initial_appear_wait_ms: 40,
            step_settle_ms: 40,
            ..FlickCastConfig::default()
        };
        let out = strategy
            .aim_and_cast_with_backend(
                &ctx,
                &bundle.fishing,
                &bundle.stamina,
                &mut guard,
                &mut backend,
                &mut tracker,
                &make_fish(640.0, 300.0, false),
                &seg,
                &cast_cfg,
                TargetFishQuality::All,
                &aperiodic_pond_scene(0, 0),
            )
            .expect("world-stuck Red with bg_shift must cancel safely");
        assert!(
            matches!(
                out,
                FlickCastOutcome::Cancelled {
                    reason: FlickCancelReason::OutOfRangeRed,
                    on_red: true,
                    steps,
                } if steps <= 3
            ),
            "world-stuck Red drifting with bg_shift must cancel early as OutOfRangeRed (<= 3 steps), got {out:?}"
        );
    }

    // E2E Counterexample B: world advances -8 px/move toward water while camera shifts +7 px/move
    // (screen-space delta is only -1 px/move) -> must NOT false-stall, pushes into water and casts!
    {
        let clock = Arc::new(MockClock::new());
        let input = Arc::new(MockInputController::with_window(WindowState {
            hwnd: 1,
            client_origin: [0, 0],
            client_size: [REF_WIDTH, REF_HEIGHT],
            is_foreground: true,
            is_minimized: false,
            geometry_epoch: 1,
        }));
        input.arm(1).unwrap();
        let world = Arc::new(BgShiftRedWorld {
            clock: Arc::clone(&clock),
            input: Arc::clone(&input),
            world_reticle_xy: Mutex::new((640.0, 444.0)), // 3 moves * -8 px -> 420 px (enters water!)
            world_fish_xy: (640.0, 385.0),
            bg_offset_y: Mutex::new(0),
            bg_step_dy: 7,
            world_push_dy_per_move: -8.0,
            seq: Mutex::new(0),
            processed: Mutex::new(0),
            last_frame: Mutex::new(None),
        });
        let frames: Arc<dyn FrameSource> = Arc::clone(&world) as Arc<dyn FrameSource>;
        let (ctx, _tmp) =
            make_test_ctx(Arc::clone(&clock), frames, Arc::clone(&input), "r2_bg_push");
        let mut strategy = PredictiveFlickAimStrategy::default();
        let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
        let mut tracker = AdaptiveFlickTracker::new(CalibrationStore::memory_only());
        let w_cls = Arc::clone(&world);
        let mut backend = BgShiftBackend {
            world: Arc::clone(&world),
            reticle: Box::new(move |_: &BgrImage, cx: i32, cy: i32| {
                let (rx, ry) = w_cls.screen_reticle_xy();
                if (f64::from(cx) - rx).hypot(f64::from(cy) - ry) > 25.0 {
                    return Ok(ReticleClassification {
                        label: ReticleClass::None,
                        confidence: 0.9,
                        probs: [0.9, 0.04, 0.03, 0.03],
                    });
                }
                let (_, wy) = *w_cls.world_reticle_xy.lock().unwrap();
                let (fx, fy) = w_cls.screen_fish_xy();
                if wy > 410.0 {
                    Ok(ReticleClassification {
                        label: ReticleClass::Red,
                        confidence: 0.95,
                        probs: [0.01, 0.02, 0.02, 0.95],
                    })
                } else if (rx - fx).hypot(ry - fy) <= 40.0 {
                    Ok(ReticleClassification {
                        label: ReticleClass::Solid,
                        confidence: 0.95,
                        probs: [0.01, 0.02, 0.95, 0.02],
                    })
                } else {
                    Ok(ReticleClassification {
                        label: ReticleClass::Miss,
                        confidence: 0.95,
                        probs: [0.01, 0.95, 0.02, 0.02],
                    })
                }
            }),
        };
        let cast_cfg = FlickCastConfig {
            max_steps: 20,
            red_cancel_streak: 2,
            initial_hint: None,
            initial_appear_wait_ms: 40,
            step_settle_ms: 40,
            ..FlickCastConfig::default()
        };
        let out = strategy
            .aim_and_cast_with_backend(
                &ctx,
                &bundle.fishing,
                &bundle.stamina,
                &mut guard,
                &mut backend,
                &mut tracker,
                &make_fish(640.0, 385.0, false),
                &seg,
                &cast_cfg,
                TargetFishQuality::All,
                &aperiodic_pond_scene(0, 0),
            )
            .expect("real world push masked by opposite bg_shift must NOT false-stall");
        assert!(
            matches!(out, FlickCastOutcome::CastReleased { steps, .. } if steps >= 3),
            "expected CastReleased after pushing through opposite bg_shift, got {out:?}"
        );
    }
}

// ===========================================================================
// 10. P0 MaaPetit Parity Regression Tests
// ===========================================================================

#[test]
fn p0_first_frame_lmb_camera_pan_compensated_and_locks_without_reticle_lost() {
    let bundle = FishingVisionBundle::new().unwrap();
    let mut water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    fill_mask_rect(&mut water, 220, 200, 1080, 620);
    let seg = make_seg(vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize], water.clone());

    let clock = Arc::new(MockClock::new());
    let input = Arc::new(MockInputController::with_window(WindowState {
        hwnd: 1,
        client_origin: [0, 0],
        client_size: [REF_WIDTH, REF_HEIGHT],
        is_foreground: true,
        is_minimized: false,
        geometry_epoch: 1,
    }));
    input.arm(1).unwrap();

    // Pressing LMB causes a +145 px camera pan right: pre-aim fish at (460, 380) shifts to
    // (605, 380) in Aim view. Previously `prev_aim_scene` started as `None`, causing bg_shift=None
    // on poll 1 and deadlocking into `ReticleLost` with 0 steps.
    struct PanOnHoldFrames {
        clock: Arc<MockClock>,
        seq: Mutex<u64>,
        last: Mutex<Option<Arc<Frame>>>,
    }
    impl FrameSource for PanOnHoldFrames {
        fn latest_frame(&self) -> Option<Arc<Frame>> {
            self.last.lock().unwrap().clone()
        }
        fn wait_frame_after_seq(&self, _p: u64, _t: Duration) -> Result<Arc<Frame>, PlatformError> {
            self.clock.advance(Duration::from_millis(10));
            let mut s = self.seq.lock().unwrap();
            *s += 1;
            let mut img = aperiodic_pond_scene(0, 0);
            draw_idle_hud(&mut img);
            let f = bgr_to_frame(&img, *s, self.clock.now());
            *self.last.lock().unwrap() = Some(Arc::clone(&f));
            Ok(f)
        }
        fn capture_fresh_after(&self, min_at: Instant, _t: Duration) -> Result<Arc<Frame>, PlatformError> {
            if self.clock.now() <= min_at {
                self.clock.advance(
                    min_at.saturating_duration_since(self.clock.now()) + Duration::from_millis(15),
                );
            }
            let mut s = self.seq.lock().unwrap();
            *s += 1;
            // Shift background by +145 px in screen space (`aperiodic_pond_scene(145, 0)` shifts
            // world texture rightward by +145 px, matching fish shift 460 -> 605).
            let mut img = aperiodic_pond_scene(145, 0);
            draw_active_rod_hud(&mut img);
            draw_cast_reticle(&mut img, RefPoint::new(605, 380));
            let f = bgr_to_frame(&img, *s, self.clock.now());
            *self.last.lock().unwrap() = Some(Arc::clone(&f));
            Ok(f)
        }
        fn close(&self) {}
    }

    struct PanBackend {
        water: Vec<u8>,
        reticle: Box<dyn ReticleClassifier>,
    }
    impl PondAiBackend for PanBackend {
        fn segment_inland(&mut self, _: &BgrImage) -> Result<InlandSegResult, VisionError> {
            Ok(make_seg(vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize], self.water.clone()))
        }
        fn detect_fish(&mut self, _: &BgrImage, _: &FishDetOptions<'_>) -> Result<Vec<FishDetection>, VisionError> {
            Ok(vec![make_fish(605.0, 380.0, false)])
        }
        fn reticle_classifier(&mut self) -> &mut dyn ReticleClassifier {
            self.reticle.as_mut()
        }
    }

    let frames: Arc<dyn FrameSource> = Arc::new(PanOnHoldFrames {
        clock: Arc::clone(&clock),
        seq: Mutex::new(0),
        last: Mutex::new(None),
    });
    let (ctx, _tmp) = make_test_ctx(Arc::clone(&clock), frames, Arc::clone(&input), "p0_lmb_pan");
    let mut backend = PanBackend {
        water,
        reticle: Box::new(|_: &BgrImage, _cx: i32, _cy: i32| {
            Ok(ReticleClassification {
                label: ReticleClass::Solid,
                confidence: 0.96,
                probs: [0.01, 0.01, 0.96, 0.02],
            })
        }),
    };
    let mut strategy = PredictiveFlickAimStrategy::default();
    let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
    let mut tracker = AdaptiveFlickTracker::new(CalibrationStore::memory_only());
    let cast_cfg = FlickCastConfig {
        initial_appear_wait_ms: 40,
        step_settle_ms: 40,
        ..FlickCastConfig::default()
    };

    let res = strategy
        .aim_and_cast_with_backend(
            &ctx,
            &bundle.fishing,
            &bundle.stamina,
            &mut guard,
            &mut backend,
            &mut tracker,
            &make_fish(460.0, 380.0, false),
            &seg,
            &cast_cfg,
            TargetFishQuality::All,
            &aperiodic_pond_scene(0, 0),
        )
        .expect("LMB first-frame camera pan must be compensated cleanly");
    assert!(
        matches!(res, FlickCastOutcome::CastReleased { drop_xy, .. } if drop_xy.x.abs_diff(605) <= 20),
        "P0: expected CastReleased near panned fish (605, 380), got {res:?}"
    );
}

#[test]
fn p0_hidden_lock_exempts_solid_reticle_occluding_fish_and_passes_exclude_xy() {
    let bundle = FishingVisionBundle::new().unwrap();
    let mut water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    fill_mask_rect(&mut water, 220, 200, 1080, 620);
    let seg = make_seg(vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize], water.clone());

    let clock = Arc::new(MockClock::new());
    let input = Arc::new(MockInputController::with_window(WindowState {
        hwnd: 1,
        client_origin: [0, 0],
        client_size: [REF_WIDTH, REF_HEIGHT],
        is_foreground: true,
        is_minimized: false,
        geometry_epoch: 1,
    }));
    input.arm(1).unwrap();

    struct OccludedFrames {
        clock: Arc<MockClock>,
        seq: Mutex<u64>,
        last: Mutex<Option<Arc<Frame>>>,
    }
    impl FrameSource for OccludedFrames {
        fn latest_frame(&self) -> Option<Arc<Frame>> {
            self.last.lock().unwrap().clone()
        }
        fn wait_frame_after_seq(&self, _p: u64, _t: Duration) -> Result<Arc<Frame>, PlatformError> {
            self.clock.advance(Duration::from_millis(10));
            let mut s = self.seq.lock().unwrap();
            *s += 1;
            let mut img = aperiodic_pond_scene(0, 0);
            draw_idle_hud(&mut img);
            let f = bgr_to_frame(&img, *s, self.clock.now());
            *self.last.lock().unwrap() = Some(Arc::clone(&f));
            Ok(f)
        }
        fn capture_fresh_after(&self, min_at: Instant, _t: Duration) -> Result<Arc<Frame>, PlatformError> {
            if self.clock.now() <= min_at {
                self.clock.advance(
                    min_at.saturating_duration_since(self.clock.now()) + Duration::from_millis(15),
                );
            }
            let mut s = self.seq.lock().unwrap();
            *s += 1;
            let mut img = aperiodic_pond_scene(0, 0);
            draw_active_rod_hud(&mut img);
            // Bright white bobber sits directly on top of fish (540, 380).
            draw_cast_reticle(&mut img, RefPoint::new(540, 380));
            let f = bgr_to_frame(&img, *s, self.clock.now());
            *self.last.lock().unwrap() = Some(Arc::clone(&f));
            Ok(f)
        }
        fn close(&self) {}
    }

    let seen_exclude_xy = Arc::new(Mutex::new(None::<(f64, f64)>));
    struct HiddenLockBackend {
        water: Vec<u8>,
        seen_exclude_xy: Arc<Mutex<Option<(f64, f64)>>>,
        reticle: Box<dyn ReticleClassifier>,
    }
    impl PondAiBackend for HiddenLockBackend {
        fn segment_inland(&mut self, _: &BgrImage) -> Result<InlandSegResult, VisionError> {
            Ok(make_seg(vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize], self.water.clone()))
        }
        fn detect_fish(&mut self, _: &BgrImage, opts: &FishDetOptions<'_>) -> Result<Vec<FishDetection>, VisionError> {
            *self.seen_exclude_xy.lock().unwrap() = opts.exclude_xy;
            // Bright reticle glow completely occludes the dark fish shadow!
            Ok(vec![])
        }
        fn reticle_classifier(&mut self) -> &mut dyn ReticleClassifier {
            self.reticle.as_mut()
        }
    }

    let frames: Arc<dyn FrameSource> = Arc::new(OccludedFrames {
        clock: Arc::clone(&clock),
        seq: Mutex::new(0),
        last: Mutex::new(None),
    });
    let (ctx, _tmp) = make_test_ctx(Arc::clone(&clock), frames, Arc::clone(&input), "p0_hidden_lock");
    let mut backend = HiddenLockBackend {
        water,
        seen_exclude_xy: Arc::clone(&seen_exclude_xy),
        reticle: Box::new(|_: &BgrImage, _cx: i32, _cy: i32| {
            Ok(ReticleClassification {
                label: ReticleClass::Solid,
                confidence: 0.96,
                probs: [0.01, 0.01, 0.96, 0.02],
            })
        }),
    };
    let mut strategy = PredictiveFlickAimStrategy::default();
    let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
    let mut tracker = AdaptiveFlickTracker::new(CalibrationStore::memory_only());
    let cast_cfg = FlickCastConfig {
        initial_appear_wait_ms: 40,
        step_settle_ms: 40,
        ..FlickCastConfig::default()
    };

    let res = strategy
        .aim_and_cast_with_backend(
            &ctx,
            &bundle.fishing,
            &bundle.stamina,
            &mut guard,
            &mut backend,
            &mut tracker,
            &make_fish(540.0, 380.0, false),
            &seg,
            &cast_cfg,
            TargetFishQuality::All,
            &aperiodic_pond_scene(0, 0),
        )
        .expect("HiddenLock must release cleanly when white bobber covers fish");
    assert!(
        matches!(res, FlickCastOutcome::CastReleased { .. }),
        "P0: Solid reticle directly covering fish must release via HiddenLock, got {res:?}"
    );
    let excl = seen_exclude_xy
        .lock()
        .unwrap()
        .expect("P0: detect_aim_fishes must receive exclude_xy from pre-probed white reticle");
    assert!(
        (excl.0 - 540.0).hypot(excl.1 - 380.0) <= 20.0,
        "exclude_xy must be centered near detected white reticle (540, 380), got {excl:?}"
    );
}

#[test]
fn p0_slow_320ms_aim_frame_steers_and_fast_reconfirms_release_and_caches_water_mask() {
    let bundle = FishingVisionBundle::new().unwrap();
    let mut water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    fill_mask_rect(&mut water, 200, 180, 1080, 620);
    let seg = make_seg(vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize], water.clone());

    let clock = Arc::new(MockClock::new());
    let input = Arc::new(MockInputController::with_window(WindowState {
        hwnd: 1,
        client_origin: [0, 0],
        client_size: [REF_WIDTH, REF_HEIGHT],
        is_foreground: true,
        is_minimized: false,
        geometry_epoch: 1,
    }));
    input.arm(1).unwrap();

    let world = Arc::new(Mutex::new(InteractiveAimWorld {
        clock: Arc::clone(&clock),
        seq: 0,
        reticle_xy: (420.0, 380.0),
        fish_xy: (540.0, 380.0),
        fish_vx: 0.0,
        fish_start_at: clock.now(),
        keep_rod_active_after_cancel: false,
        retract_always_fails: false,
        lmb_pressed: false,
        last_frame: None,
    }));
    let frames: Arc<dyn FrameSource> = Arc::new(InteractiveAimFrames {
        world: Arc::clone(&world),
        input: Arc::clone(&input),
        last_processed_len: Mutex::new(0),
    });
    let (ctx, _tmp) = make_test_ctx(Arc::clone(&clock), frames, Arc::clone(&input), "p0_slow_frame");

    let seg_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let det_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    struct SlowCpuBackend {
        world: Arc<Mutex<InteractiveAimWorld>>,
        clock: Arc<MockClock>,
        water: Vec<u8>,
        seg_calls: Arc<std::sync::atomic::AtomicUsize>,
        det_calls: Arc<std::sync::atomic::AtomicUsize>,
        reticle: Box<dyn ReticleClassifier>,
    }
    impl PondAiBackend for SlowCpuBackend {
        fn segment_inland(&mut self, _: &BgrImage) -> Result<InlandSegResult, VisionError> {
            self.seg_calls.fetch_add(1, Ordering::SeqCst);
            Ok(make_seg(vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize], self.water.clone()))
        }
        fn detect_fish(&mut self, _: &BgrImage, _: &FishDetOptions<'_>) -> Result<Vec<FishDetection>, VisionError> {
            self.det_calls.fetch_add(1, Ordering::SeqCst);
            // Simulate a 320 ms CPU inference spike (> 250 ms release gate, <= 600 ms steer gate).
            self.clock.advance(Duration::from_millis(320));
            let w = self.world.lock().unwrap();
            Ok(vec![make_fish(w.fish_xy.0, w.fish_xy.1, false)])
        }
        fn reticle_classifier(&mut self) -> &mut dyn ReticleClassifier {
            self.reticle.as_mut()
        }
    }

    let w_cls = Arc::clone(&world);
    let mut backend = SlowCpuBackend {
        world: Arc::clone(&world),
        clock: Arc::clone(&clock),
        water,
        seg_calls: Arc::clone(&seg_calls),
        det_calls: Arc::clone(&det_calls),
        reticle: Box::new(move |_: &BgrImage, cx: i32, cy: i32| {
            let w = w_cls.lock().unwrap();
            let dist = (f64::from(cx) - w.fish_xy.0).hypot(f64::from(cy) - w.fish_xy.1);
            if dist <= 40.0 {
                Ok(ReticleClassification {
                    label: ReticleClass::Solid,
                    confidence: 0.96,
                    probs: [0.01, 0.01, 0.96, 0.02],
                })
            } else {
                Ok(ReticleClassification {
                    label: ReticleClass::Miss,
                    confidence: 0.95,
                    probs: [0.01, 0.95, 0.02, 0.02],
                })
            }
        }),
    };
    let mut strategy = PredictiveFlickAimStrategy::default();
    let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
    let mut tracker = AdaptiveFlickTracker::new(CalibrationStore::memory_only());
    let cast_cfg = FlickCastConfig {
        timeout_ms: 4_000,
        initial_appear_wait_ms: 40,
        step_settle_ms: 40,
        ..FlickCastConfig::default()
    };

    let res = strategy
        .aim_and_cast_with_backend(
            &ctx,
            &bundle.fishing,
            &bundle.stamina,
            &mut guard,
            &mut backend,
            &mut tracker,
            &make_fish(540.0, 380.0, false),
            &seg,
            &cast_cfg,
            TargetFishQuality::All,
            &textured_pond_scene(0, 0),
        )
        .expect("320 ms slow-inference steering + fresh local re-capture must succeed");
    assert!(
        matches!(res, FlickCastOutcome::CastReleased { steps, .. } if steps >= 1),
        "P0: 320 ms frame should steer and re-confirm CastReleased instead of 0-step Timeout, got {res:?}"
    );
    let segs = seg_calls.load(Ordering::SeqCst);
    let dets = det_calls.load(Ordering::SeqCst);
    assert!(
        segs >= 1 && segs < dets,
        "P0: AimWaterMaskCache must reuse cached mask while locked (< 450 ms) and refresh on R2 cache expiry (seg_calls={segs}, det_calls={dets})"
    );
}

#[test]
fn p0_r1_hidden_lock_rejects_broken_registration_chain_and_large_initial_pan() {
    let bundle = FishingVisionBundle::new().unwrap();
    let mut water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    fill_mask_rect(&mut water, 220, 200, 1080, 620);
    let seg = make_seg(vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize], water.clone());

    let clock = Arc::new(MockClock::new());
    let input = Arc::new(MockInputController::with_window(WindowState {
        hwnd: 1,
        client_origin: [0, 0],
        client_size: [REF_WIDTH, REF_HEIGHT],
        is_foreground: true,
        is_minimized: false,
        geometry_epoch: 1,
    }));
    input.arm(1).unwrap();

    // Poll 1: fish confirmed at (540, 380), reticle Miss at (400, 380).
    // Poll 2: registration breaks (flat featureless frame -> bg_shift = None) & fish missed.
    // Poll 3: camera stabilizes on new textured view (bg_shift = Some((0,0))) & reticle Solid
    //         at stale (540, 380). Broken registration chain (`cum_bg_since_confirmed_fish == None`)
    //         MUST reject HiddenLock and cancel cleanly instead of releasing.
    struct BrokenRegFrames {
        clock: Arc<MockClock>,
        seq: Mutex<u64>,
        last: Mutex<Option<Arc<Frame>>>,
    }
    impl FrameSource for BrokenRegFrames {
        fn latest_frame(&self) -> Option<Arc<Frame>> {
            self.last.lock().unwrap().clone()
        }
        fn wait_frame_after_seq(&self, _p: u64, _t: Duration) -> Result<Arc<Frame>, PlatformError> {
            self.clock.advance(Duration::from_millis(10));
            let mut s = self.seq.lock().unwrap();
            *s += 1;
            let mut img = aperiodic_pond_scene(0, 0);
            draw_idle_hud(&mut img);
            let f = bgr_to_frame(&img, *s, self.clock.now());
            *self.last.lock().unwrap() = Some(Arc::clone(&f));
            Ok(f)
        }
        fn capture_fresh_after(&self, min_at: Instant, _t: Duration) -> Result<Arc<Frame>, PlatformError> {
            if self.clock.now() <= min_at {
                self.clock.advance(
                    min_at.saturating_duration_since(self.clock.now()) + Duration::from_millis(15),
                );
            }
            let mut s = self.seq.lock().unwrap();
            *s += 1;
            let poll = (*s).saturating_sub(1);
            let img = match poll {
                1 => {
                    let mut i = aperiodic_pond_scene(0, 0);
                    draw_active_rod_hud(&mut i);
                    draw_cast_reticle(&mut i, RefPoint::new(400, 380));
                    i
                }
                2 => {
                    // Flat frame breaks `bg_shift` chain (`None`).
                    let mut i = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [80, 95, 110]).unwrap();
                    draw_active_rod_hud(&mut i);
                    i
                }
                3..=6 => {
                    // New textured scene (so poll 3->4 has bg_shift=(0,0)), reticle Solid at stale (540, 380).
                    let mut i = aperiodic_pond_scene(120, 0);
                    draw_active_rod_hud(&mut i);
                    draw_cast_reticle(&mut i, RefPoint::new(540, 380));
                    i
                }
                _ => {
                    let mut i = aperiodic_pond_scene(120, 0);
                    draw_idle_hud(&mut i);
                    i
                }
            };
            let f = bgr_to_frame(&img, *s, self.clock.now());
            *self.last.lock().unwrap() = Some(Arc::clone(&f));
            Ok(f)
        }
        fn close(&self) {}
    }

    struct BrokenRegBackend {
        water: Vec<u8>,
        det_calls: usize,
        reticle: Box<dyn ReticleClassifier>,
    }
    impl PondAiBackend for BrokenRegBackend {
        fn segment_inland(&mut self, _: &BgrImage) -> Result<InlandSegResult, VisionError> {
            Ok(make_seg(vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize], self.water.clone()))
        }
        fn detect_fish(&mut self, _: &BgrImage, _: &FishDetOptions<'_>) -> Result<Vec<FishDetection>, VisionError> {
            self.det_calls += 1;
            if self.det_calls == 1 {
                Ok(vec![make_fish(540.0, 380.0, false)])
            } else {
                Ok(vec![])
            }
        }
        fn reticle_classifier(&mut self) -> &mut dyn ReticleClassifier {
            self.reticle.as_mut()
        }
    }

    let frames: Arc<dyn FrameSource> = Arc::new(BrokenRegFrames {
        clock: Arc::clone(&clock),
        seq: Mutex::new(0),
        last: Mutex::new(None),
    });
    let (ctx, _tmp) = make_test_ctx(Arc::clone(&clock), frames, Arc::clone(&input), "p0_r1_broken");
    let mut cls_calls = 0usize;
    let mut backend = BrokenRegBackend {
        water,
        det_calls: 0,
        reticle: Box::new(move |_: &BgrImage, _cx: i32, _cy: i32| {
            cls_calls += 1;
            let label = if cls_calls == 1 {
                ReticleClass::Miss
            } else {
                ReticleClass::Solid
            };
            Ok(ReticleClassification {
                label,
                confidence: 0.96,
                probs: [0.01, 0.01, 0.96, 0.02],
            })
        }),
    };
    let mut strategy = PredictiveFlickAimStrategy::default();
    let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
    let mut tracker = AdaptiveFlickTracker::new(CalibrationStore::memory_only());
    let cast_cfg = FlickCastConfig {
        missing_cancel_streak: 3,
        initial_appear_wait_ms: 20,
        step_settle_ms: 20,
        cancel_pull_steps: 0,
        cancel_settle_ms: 30,
        water_cancel_settle_ms: 60,
        ..FlickCastConfig::default()
    };

    let res = strategy
        .aim_and_cast_with_backend(
            &ctx,
            &bundle.fishing,
            &bundle.stamina,
            &mut guard,
            &mut backend,
            &mut tracker,
            &make_fish(540.0, 380.0, false),
            &seg,
            &cast_cfg,
            TargetFishQuality::All,
            &aperiodic_pond_scene(0, 0),
        )
        .expect("broken registration chain must cancel cleanly");
    assert!(
        matches!(res, FlickCastOutcome::Cancelled { .. }),
        "R1: broken registration chain MUST reject HiddenLock and cancel, got {res:?}"
    );
}

#[test]
fn p0_r2_slow_frame_confirm_deadline_frozen_converts_to_timeout_cancel() {
    let bundle = FishingVisionBundle::new().unwrap();
    let mut water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    fill_mask_rect(&mut water, 200, 180, 1080, 620);
    let seg = make_seg(vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize], water.clone());

    let clock = Arc::new(MockClock::new());
    let input = Arc::new(MockInputController::with_window(WindowState {
        hwnd: 1,
        client_origin: [0, 0],
        client_size: [REF_WIDTH, REF_HEIGHT],
        is_foreground: true,
        is_minimized: false,
        geometry_epoch: 1,
    }));
    input.arm(1).unwrap();

    // Poll 1: Solid at (540, 380) after 320 ms slow inference (`> 250 ms`), leaving only ~30 ms
    // before `timeout_ms = 360 ms`. Confirm capture hits `FrozenFrame` at deadline -> MUST convert
    // to `FlickCastOutcome::Cancelled { reason: Timeout }` instead of bubbling `Err(FrozenFrame)`.
    struct DeadlineFreezeFrames {
        clock: Arc<MockClock>,
        seq: Mutex<u64>,
        last: Mutex<Option<Arc<Frame>>>,
        aim_calls: Mutex<usize>,
    }
    impl FrameSource for DeadlineFreezeFrames {
        fn latest_frame(&self) -> Option<Arc<Frame>> {
            self.last.lock().unwrap().clone()
        }
        fn wait_frame_after_seq(&self, _p: u64, _t: Duration) -> Result<Arc<Frame>, PlatformError> {
            self.clock.advance(Duration::from_millis(5));
            let mut s = self.seq.lock().unwrap();
            *s += 1;
            let mut img = aperiodic_pond_scene(0, 0);
            draw_idle_hud(&mut img);
            let f = bgr_to_frame(&img, *s, self.clock.now());
            *self.last.lock().unwrap() = Some(Arc::clone(&f));
            Ok(f)
        }
        fn capture_fresh_after(&self, min_at: Instant, wait_budget: Duration) -> Result<Arc<Frame>, PlatformError> {
            let mut calls = self.aim_calls.lock().unwrap();
            *calls += 1;
            let call_idx = *calls;
            drop(calls);

            if call_idx == 2 {
                // Confirm re-capture exceeds remaining deadline budget -> FrozenFrame!
                self.clock.advance(wait_budget + Duration::from_millis(20));
                return Err(PlatformError::FrozenFrame(wait_budget));
            }
            if self.clock.now() <= min_at {
                self.clock.advance(
                    min_at.saturating_duration_since(self.clock.now()) + Duration::from_millis(5),
                );
            }
            let mut s = self.seq.lock().unwrap();
            *s += 1;
            let mut img = aperiodic_pond_scene(0, 0);
            if call_idx == 1 {
                draw_active_rod_hud(&mut img);
                draw_cast_reticle(&mut img, RefPoint::new(540, 380));
            } else {
                draw_idle_hud(&mut img);
            }
            let f = bgr_to_frame(&img, *s, self.clock.now());
            *self.last.lock().unwrap() = Some(Arc::clone(&f));
            Ok(f)
        }
        fn close(&self) {}
    }

    struct SlowSingleBackend {
        clock: Arc<MockClock>,
        water: Vec<u8>,
        reticle: Box<dyn ReticleClassifier>,
    }
    impl PondAiBackend for SlowSingleBackend {
        fn segment_inland(&mut self, _: &BgrImage) -> Result<InlandSegResult, VisionError> {
            Ok(make_seg(vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize], self.water.clone()))
        }
        fn detect_fish(&mut self, _: &BgrImage, _: &FishDetOptions<'_>) -> Result<Vec<FishDetection>, VisionError> {
            self.clock.advance(Duration::from_millis(300));
            Ok(vec![make_fish(540.0, 380.0, false)])
        }
        fn reticle_classifier(&mut self) -> &mut dyn ReticleClassifier {
            self.reticle.as_mut()
        }
    }

    let frames: Arc<dyn FrameSource> = Arc::new(DeadlineFreezeFrames {
        clock: Arc::clone(&clock),
        seq: Mutex::new(0),
        last: Mutex::new(None),
        aim_calls: Mutex::new(0),
    });
    let (ctx, _tmp) = make_test_ctx(Arc::clone(&clock), frames, Arc::clone(&input), "p0_r2_deadline");
    let mut backend = SlowSingleBackend {
        clock: Arc::clone(&clock),
        water,
        reticle: Box::new(|_: &BgrImage, _: i32, _: i32| {
            Ok(ReticleClassification {
                label: ReticleClass::Solid,
                confidence: 0.96,
                probs: [0.01, 0.01, 0.96, 0.02],
            })
        }),
    };
    let mut strategy = PredictiveFlickAimStrategy::default();
    let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
    let mut tracker = AdaptiveFlickTracker::new(CalibrationStore::memory_only());
    let cast_cfg = FlickCastConfig {
        timeout_ms: 340,
        initial_appear_wait_ms: 10,
        step_settle_ms: 20,
        cancel_pull_steps: 0,
        cancel_settle_ms: 20,
        water_cancel_settle_ms: 40,
        ..FlickCastConfig::default()
    };

    let res = strategy
        .aim_and_cast_with_backend(
            &ctx,
            &bundle.fishing,
            &bundle.stamina,
            &mut guard,
            &mut backend,
            &mut tracker,
            &make_fish(540.0, 380.0, false),
            &seg,
            &cast_cfg,
            TargetFishQuality::All,
            &aperiodic_pond_scene(0, 0),
        )
        .expect("R2: deadline FrozenFrame during confirm re-capture must convert to Timeout cancel");
    assert!(
        matches!(
            res,
            FlickCastOutcome::Cancelled {
                reason: FlickCancelReason::Timeout,
                ..
            }
        ),
        "expected Timeout cancel on confirm deadline FrozenFrame, got {res:?}"
    );
}

#[test]
fn p1_weak_shadow_escape_veto_holds_until_11_5s_and_retracts_after_grace() {
    let bundle = FishingVisionBundle::new().unwrap();
    let mut water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    fill_mask_rect(&mut water, 200, 180, 1080, 620);
    let seg = make_seg(vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize], water.clone());

    let started = Instant::now();
    let escape_ctx = CastEscapeContext {
        drop_xy: RefPoint::new(560, 380),
        predicted_target_xy: (560.0, 380.0),
        last_fish_xy: (560.0, 380.0),
        fish_velocity: None,
        target_is_gold: false,
        resume_after_ripple: true,
    };
    let mut mon = InlandPredictiveEscapeMonitor::new(
        &bundle.fishing,
        &seg,
        escape_ctx,
        TargetFishQuality::All,
        2_600,
        3,
    );

    struct WeakShadowBackend {
        water: Vec<u8>,
        weak_conf: f32,
        reticle: Box<dyn ReticleClassifier>,
    }
    impl PondAiBackend for WeakShadowBackend {
        fn segment_inland(&mut self, _: &BgrImage) -> Result<InlandSegResult, VisionError> {
            Ok(make_seg(vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize], self.water.clone()))
        }
        fn detect_fish(&mut self, _: &BgrImage, opts: &FishDetOptions<'_>) -> Result<Vec<FishDetection>, VisionError> {
            let mut f = make_fish(560.0, 380.0, false);
            f.confidence = self.weak_conf;
            if f.confidence >= opts.conf_fish {
                Ok(vec![f])
            } else {
                Ok(vec![])
            }
        }
        fn reticle_classifier(&mut self) -> &mut dyn ReticleClassifier {
            self.reticle.as_mut()
        }
    }

    let mut backend = WeakShadowBackend {
        water,
        weak_conf: 0.22, // weak shadow (0.16 <= 0.22 < 0.35)
        reticle: Box::new(|_: &BgrImage, _: i32, _: i32| {
            Ok(ReticleClassification {
                label: ReticleClass::None,
                confidence: 0.9,
                probs: [0.9, 0.04, 0.03, 0.03],
            })
        }),
    };

    let scene = aperiodic_pond_scene(0, 0);
    // At t = 3.0 s..5.0 s (< 11.5 s), weak shadow at 0.22 MUST veto escape across >= 5 checks.
    for i in 0..5u64 {
        let now = started + Duration::from_millis(3_000 + i * 400);
        let f = bgr_to_frame(&scene, i + 1, now);
        let view = FrameView::new(&f).unwrap();
        assert!(
            !mon.check_escaped(&view, now, started, &mut backend),
            "weak 0.22 shadow near bobber must veto escape before 11.5 s (step {i})"
        );
    }

    // Past 11.5 s (`12.0 s`), weak shadow veto expires and consecutive missing-strong checks retract.
    let mut retracted = false;
    for i in 0..4u64 {
        let now = started + Duration::from_millis(12_000 + i * 400);
        let f = bgr_to_frame(&scene, 20 + i, now);
        let view = FrameView::new(&f).unwrap();
        if mon.check_escaped(&view, now, started, &mut backend) {
            retracted = true;
            break;
        }
    }
    assert!(
        retracted,
        "weak shadow veto must expire after 11.5 s and allow early retract"
    );
}

#[test]
fn p1_r1_bobber_two_frame_confirmation_and_predictive_water_safe_micro_probing() {
    let bundle = FishingVisionBundle::new().unwrap();
    let mut water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    fill_mask_rect(&mut water, 200, 180, 1080, 620);
    let seg = make_seg(vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize], water.clone());

    struct WeakShadowBackend {
        water: Vec<u8>,
        reticle: Box<dyn ReticleClassifier>,
    }
    impl PondAiBackend for WeakShadowBackend {
        fn segment_inland(&mut self, _: &BgrImage) -> Result<InlandSegResult, VisionError> {
            Ok(make_seg(vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize], self.water.clone()))
        }
        fn detect_fish(
            &mut self,
            _: &BgrImage,
            opts: &FishDetOptions<'_>,
        ) -> Result<Vec<FishDetection>, VisionError> {
            let mut f = make_fish(560.0, 380.0, false);
            f.confidence = 0.22;
            if f.confidence >= opts.conf_fish {
                Ok(vec![f])
            } else {
                Ok(vec![])
            }
        }
        fn reticle_classifier(&mut self) -> &mut dyn ReticleClassifier {
            self.reticle.as_mut()
        }
    }

    let make_backend = || WeakShadowBackend {
        water: water.clone(),
        reticle: Box::new(|_: &BgrImage, _: i32, _: i32| {
            Ok(ReticleClassification {
                label: ReticleClass::None,
                confidence: 0.9,
                probs: [0.9, 0.04, 0.03, 0.03],
            })
        }),
    };

    let started = Instant::now();
    let drop_pt = RefPoint::new(560, 380);
    let escape_ctx = CastEscapeContext {
        drop_xy: drop_pt,
        predicted_target_xy: (560.0, 380.0),
        last_fish_xy: (560.0, 380.0),
        fish_velocity: None,
        target_is_gold: false,
        resume_after_ripple: true,
    };

    let scene_empty = aperiodic_pond_scene(0, 0);
    let mut scene_bobber = aperiodic_pond_scene(0, 0);
    draw_floating_bobber(&mut scene_bobber, drop_pt);

    // Sanity: verify our synthetic bobber is genuinely detected by `detect_inland_bobber`.
    let probe_f = bgr_to_frame(&scene_bobber, 99, started);
    let probe_v = FrameView::new(&probe_f).unwrap();
    assert!(
        bundle.fishing.detect_inland_bobber(&probe_v, &water).is_some(),
        "synthetic inland bobber must be detected"
    );

    // Part A1 (R1): Single-frame splash/bobber noise (`bobber_confirm_hits == 1`) must NOT arm
    // bobber-disappearance early exit after 2.6 s grace (weak shadow veto stays in charge).
    {
        let mut mon = InlandPredictiveEscapeMonitor::new(
            &bundle.fishing,
            &seg,
            escape_ctx.clone(),
            TargetFishQuality::All,
            2_600,
            2,
        );
        let mut backend = make_backend();
        let f1 = bgr_to_frame(&scene_bobber, 1, started + Duration::from_millis(600));
        assert!(!mon.check_escaped(
            &FrameView::new(&f1).unwrap(),
            started + Duration::from_millis(600),
            started,
            &mut backend,
        ));
        for i in 0..4u64 {
            let t = started + Duration::from_millis(3_000 + i * 300);
            let f = bgr_to_frame(&scene_empty, 2 + i, t);
            assert!(
                !mon.check_escaped(&FrameView::new(&f).unwrap(), t, started, &mut backend),
                "single-frame bobber noise must NOT trigger bobber-disappearance early exit (step {i})"
            );
        }
    }

    // Part A2 (R1): Two static bobber frames (`bobber_confirm_hits >= 2`) followed by disappearance
    // past grace MUST trigger bobber-disappearance early exit.
    {
        let mut mon = InlandPredictiveEscapeMonitor::new(
            &bundle.fishing,
            &seg,
            escape_ctx,
            TargetFishQuality::All,
            2_600,
            2,
        );
        let mut backend = make_backend();
        for (idx, ms) in [(1u64, 600u64), (2, 1_000)] {
            let t = started + Duration::from_millis(ms);
            let f = bgr_to_frame(&scene_bobber, idx, t);
            assert!(!mon.check_escaped(
                &FrameView::new(&f).unwrap(),
                t,
                started,
                &mut backend,
            ));
        }
        let mut early_exit = false;
        for i in 0..3u64 {
            let t = started + Duration::from_millis(3_000 + i * 250);
            let f = bgr_to_frame(&scene_empty, 10 + i, t);
            if mon.check_escaped(&FrameView::new(&f).unwrap(), t, started, &mut backend) {
                early_exit = true;
                break;
            }
        }
        assert!(
            early_exit,
            "2-frame statically confirmed bobber vanishing past grace must trigger early exit"
        );
    }

    // Part B (R4): PredictiveFlickAimStrategy water-safe 6-direction MicroProbing on residual
    // `dist = 5 px` Miss skips unsafe shore-side offsets (`+16, 0`) and finds the water-safe
    // `(-16, 0)` Solid hitbox.
    {
        let clock = Arc::new(MockClock::new());
        let input = Arc::new(MockInputController::with_window(WindowState {
            hwnd: 1,
            client_origin: [0, 0],
            client_size: [REF_WIDTH, REF_HEIGHT],
            is_foreground: true,
            is_minimized: false,
            geometry_epoch: 1,
        }));
        input.arm(1).unwrap();
        // Open pond water (`200..1080`) with a small dry rock at `(568..588, 310..330)` right at
        // `(+16, 0)` from `target = (560, 320)`: `(+16, 0) -> 576` is DRY ROCK (must be skipped!),
        // while `(-16, 0) -> 544` is safe open water where the Solid hitbox resides!
        let mut half_water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
        fill_mask_rect(&mut half_water, 200, 180, 1080, 620);
        for y in 310..330usize {
            for x in 568..588usize {
                half_water[y * (REF_WIDTH as usize) + x] = 0;
            }
        }
        let half_seg = make_seg(vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize], half_water);

        let reticle_xy = Arc::new(Mutex::new((556.0_f64, 320.0_f64)));

        struct MicroProbeFrames {
            clock: Arc<MockClock>,
            input: Arc<MockInputController>,
            reticle_xy: Arc<Mutex<(f64, f64)>>,
            processed: Mutex<usize>,
            seq: Mutex<u64>,
            last: Mutex<Option<Arc<Frame>>>,
        }
        impl MicroProbeFrames {
            fn sync_and_render(&self, now: Instant) -> Arc<Frame> {
                let rec = self.input.recorded();
                let mut proc_n = self.processed.lock().unwrap();
                let prev = *proc_n;
                *proc_n = rec.len();
                drop(proc_n);
                let mut pos = self.reticle_xy.lock().unwrap();
                for item in &rec[prev..] {
                    if let RecordedInput::Action(InputAction::MoveRel3d { dx, dy }) = item {
                        pos.0 += f64::from(*dx) / 3.2;
                        pos.1 += f64::from(*dy) / 3.2;
                    }
                }
                let (rx, ry) = *pos;
                drop(pos);
                let mut img = aperiodic_pond_scene(0, 0);
                if self.input.held_inputs().left_mouse {
                    draw_active_rod_hud(&mut img);
                    draw_cast_reticle(
                        &mut img,
                        RefPoint::new(rx.round() as u32, ry.round() as u32),
                    );
                } else {
                    draw_idle_hud(&mut img);
                }
                let mut s = self.seq.lock().unwrap();
                *s += 1;
                let f = bgr_to_frame(&img, *s, now);
                *self.last.lock().unwrap() = Some(Arc::clone(&f));
                f
            }
        }
        impl FrameSource for MicroProbeFrames {
            fn latest_frame(&self) -> Option<Arc<Frame>> {
                self.last.lock().unwrap().clone()
            }
            fn wait_frame_after_seq(&self, _: u64, _: Duration) -> Result<Arc<Frame>, PlatformError> {
                self.clock.advance(Duration::from_millis(5));
                Ok(self.sync_and_render(self.clock.now()))
            }
            fn capture_fresh_after(&self, min_at: Instant, _: Duration) -> Result<Arc<Frame>, PlatformError> {
                if self.clock.now() <= min_at {
                    self.clock.advance(
                        min_at.saturating_duration_since(self.clock.now())
                            + Duration::from_millis(5),
                    );
                }
                Ok(self.sync_and_render(self.clock.now()))
            }
            fn close(&self) {}
        }

        let frames: Arc<dyn FrameSource> = Arc::new(MicroProbeFrames {
            clock: Arc::clone(&clock),
            input: Arc::clone(&input),
            reticle_xy: Arc::clone(&reticle_xy),
            processed: Mutex::new(0),
            seq: Mutex::new(0),
            last: Mutex::new(None),
        });
        let (ctx, _tmp) = make_test_ctx(Arc::clone(&clock), frames, Arc::clone(&input), "p1_r4_micro");

        struct ProbeBackend {
            seg: InlandSegResult,
            fish_polls: usize,
            reticle: Box<dyn ReticleClassifier>,
        }
        impl PondAiBackend for ProbeBackend {
            fn segment_inland(&mut self, _: &BgrImage) -> Result<InlandSegResult, VisionError> {
                Ok(self.seg.clone())
            }
            fn detect_fish(&mut self, _: &BgrImage, _: &FishDetOptions<'_>) -> Result<Vec<FishDetection>, VisionError> {
                self.fish_polls += 1;
                Ok(vec![make_fish(560.0, 320.0, false)])
            }
            fn reticle_classifier(&mut self) -> &mut dyn ReticleClassifier {
                self.reticle.as_mut()
            }
        }

        let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
        let mut tracker = AdaptiveFlickTracker::new(CalibrationStore::memory_only());
        let mut backend = ProbeBackend {
            seg: half_seg.clone(),
            fish_polls: 0,
            reticle: Box::new(move |_: &BgrImage, cx: i32, cy: i32| {
                if (f64::from(cx) - 544.0).hypot(f64::from(cy) - 320.0) <= 6.0 {
                    Ok(ReticleClassification {
                        label: ReticleClass::Solid,
                        confidence: 0.94,
                        probs: [0.01, 0.03, 0.94, 0.02],
                    })
                } else {
                    Ok(ReticleClassification {
                        label: ReticleClass::Miss,
                        confidence: 0.90,
                        probs: [0.02, 0.90, 0.05, 0.03],
                    })
                }
            }),
        };
        let mut strategy = PredictiveFlickAimStrategy::new(PredictiveFlickConfig {
            require_water_safe_lead: true,
            require_reach_on_release: true,
            ..Default::default()
        });
        let target = make_fish(560.0, 320.0, false);
        let pre_img = aperiodic_pond_scene(0, 0);
        let cast_cfg = FlickCastConfig {
            target: RefPoint::new(560, 320),
            tolerance_px: 28.0,
            max_steps: 10,
            timeout_ms: 4_000,
            initial_appear_wait_ms: 20,
            step_settle_ms: 20,
            ..Default::default()
        };
        let out = strategy
            .aim_and_cast_with_backend(
                &ctx,
                &bundle.fishing,
                &bundle.stamina,
                &mut guard,
                &mut backend,
                &mut tracker,
                &target,
                &half_seg,
                &cast_cfg,
                TargetFishQuality::All,
                &pre_img,
            )
            .unwrap();
        assert!(
            matches!(out, FlickCastOutcome::CastReleased { drop_xy, steps, .. } if (f64::from(drop_xy.x) - 544.0).abs() <= 6.0 && steps == 2),
            "predictive MicroProbing must skip dry-rock (+16,0) and lock water-safe (-16,0) hitbox in 2 steps, got {out:?}"
        );
    }
}

#[test]
fn batch2_r2_r3_hidden_lock_two_frame_grace_and_slow_cframe_confirm() {
    use crate::vision::cv::load_template_gray_bytes;

        let bundle = FishingVisionBundle::new().unwrap();
        let bobber_hit = load_template_gray_bytes(include_bytes!(
            "../../../../assets/templates/fishing/cast_bobber_hit.png"
        ))
        .unwrap();
        let bobber_miss = load_template_gray_bytes(include_bytes!(
            "../../../../assets/templates/fishing/cast_bobber_miss.png"
        ))
        .unwrap();

        // Textured bright pink-peach pond scene (bg_med ~= 201 so `relaxed_bright_water == true`,
        // with smooth multi-scale landmarks outside the center reticle area so
        // `estimate_scene_translation_px` succeeds deterministically with shift=(0,0)!).
        let make_bright_textured_scene = |with_reticle: Option<(u32, u32, bool)>| -> BgrImage {
            let mut img = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [161, 185, 227]).unwrap();
            for y in 0..REF_HEIGHT {
                for x in 0..REF_WIDTH {
                    let fx = f64::from(x);
                    let fy = f64::from(y);
                    // Smooth low-frequency ripples in the outer scene (keep center `(600,340)` clean
                    // pink-peach water so the white bobber high-pass stays crisp).
                    let dist_c = (fx - 600.0).hypot(fy - 348.0);
                    if dist_c > 120.0 {
                        let w = ((fx / 29.0).sin() * (fy / 23.0).cos()
                            + 0.7 * (fx / 67.0 + fy / 53.0).sin())
                            * 18.0;
                        let di = w.round() as i32;
                        let b = (161 + di).clamp(110, 210) as u8;
                        let g = (185 + di).clamp(130, 225) as u8;
                        let r = (227 + di / 2).clamp(180, 245) as u8;
                        img.set_pixel(x, y, [b, g, r]);
                    }
                }
            }
            // Add asymmetric shore/rock landmarks in corners for high-response phase correlation.
            for (lx, ly, rad) in [(160i32, 160i32, 34i32), (1080, 200, 28), (220, 560, 32), (980, 520, 36)] {
                for dy in -rad..=rad {
                    for dx in -rad..=rad {
                        if dx * dx + dy * dy <= rad * rad {
                            img.set_pixel((lx + dx) as u32, (ly + dy) as u32, [95, 115, 150]);
                        }
                    }
                }
            }
            if let Some((cx, cy, is_solid)) = with_reticle {
                let tpl = if is_solid { &bobber_hit } else { &bobber_miss };
                let bw = tpl.width();
                let bh = tpl.height();
                let x0 = cx.saturating_sub(bw / 2);
                let y0 = cy.saturating_sub(bh / 2);
                for dy in 0..bh {
                    for dx in 0..bw {
                        let g = tpl.pixel(dx, dy).unwrap_or(0);
                        if g >= 90 {
                            let blend = (f64::from(g) / 255.0).clamp(0.0, 1.0);
                            let cur = img.pixel(x0 + dx, y0 + dy).unwrap_or([161, 185, 227]);
                            let b = (f64::from(cur[0]) + blend * (255.0 - f64::from(cur[0]))).round() as u8;
                            let gr = (f64::from(cur[1]) + blend * (255.0 - f64::from(cur[1]))).round() as u8;
                            let r = (f64::from(cur[2]) + blend * (255.0 - f64::from(cur[2]))).round() as u8;
                            img.set_pixel(x0 + dx, y0 + dy, [b, gr, r]);
                        }
                    }
                }
                let rcy = cy + 8;
                let rx = 58.0_f64;
                let ry = rx * 0.64;
                for deg in 0..360 {
                    let th = (deg as f64).to_radians();
                    let in_dash = (deg % 36) < 18;
                    let px_color = if is_solid {
                        [248u8, 248u8, 250u8]
                    } else if in_dash {
                        [252u8, 252u8, 255u8]
                    } else {
                        [200u8, 212u8, 234u8]
                    };
                    for dr in -1..=1 {
                        let x = (f64::from(cx) + (rx + f64::from(dr)) * th.cos()).round() as i32;
                        let y = (f64::from(rcy) + (ry + f64::from(dr) * 0.64) * th.sin()).round() as i32;
                        if x >= 0 && x < REF_WIDTH as i32 && y >= 0 && y < REF_HEIGHT as i32 {
                            img.set_pixel(x as u32, y as u32, px_color);
                        }
                    }
                }
            }
            img
        };

        let mut water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
        fill_mask_rect(&mut water, 220, 180, 1060, 620);
        let seg = make_seg(vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize], water);
        let mut pre_img = make_bright_textured_scene(None);
        draw_idle_hud(&mut pre_img);
        let solid_img = make_bright_textured_scene(Some((600, 340, true)));
        let miss_img = make_bright_textured_scene(Some((600, 340, false)));

        struct HiddenLockFrames {
            clock: Arc<MockClock>,
            input: Arc<MockInputController>,
            pre_img: BgrImage,
            solid_img: BgrImage,
            miss_img: BgrImage,
            solid_schedule: Vec<bool>,
            step_ms: u64,
            aim_idx: Mutex<usize>,
            seq: Mutex<u64>,
            last: Mutex<Option<Arc<Frame>>>,
        }
        impl FrameSource for HiddenLockFrames {
            fn latest_frame(&self) -> Option<Arc<Frame>> {
                self.last.lock().unwrap().clone()
            }
            fn wait_frame_after_seq(
                &self,
                _prev_seq: u64,
                _timeout: Duration,
            ) -> Result<Arc<Frame>, PlatformError> {
                self.capture_fresh_after(self.clock.now(), _timeout)
            }
            fn capture_fresh_after(
                &self,
                after: Instant,
                _timeout: Duration,
            ) -> Result<Arc<Frame>, PlatformError> {
                if self.clock.now() <= after {
                    self.clock.advance(Duration::from_millis(self.step_ms));
                }
                let mut s = self.seq.lock().unwrap();
                *s += 1;
                let lmb = self.input.held_inputs().left_mouse;
                let img = if !lmb {
                    &self.pre_img
                } else {
                    let mut idx = self.aim_idx.lock().unwrap();
                    let is_s = self.solid_schedule.get(*idx).copied().unwrap_or(false);
                    *idx += 1;
                    if is_s {
                        &self.solid_img
                    } else {
                        &self.miss_img
                    }
                };
                let f = bgr_to_frame(img, *s, self.clock.now());
                *self.last.lock().unwrap() = Some(Arc::clone(&f));
                Ok(f)
            }
            fn close(&self) {}
        }

        struct HiddenLockBackend {
            seg: InlandSegResult,
            clock: Arc<MockClock>,
            slow_first_poll_ms: u64,
            cls_calls: usize,
            reticle: Box<dyn ReticleClassifier>,
        }
        impl PondAiBackend for HiddenLockBackend {
            fn segment_inland(&mut self, _: &BgrImage) -> Result<InlandSegResult, VisionError> {
                Ok(self.seg.clone())
            }
            fn detect_fish(
                &mut self,
                _: &BgrImage,
                opts: &FishDetOptions<'_>,
            ) -> Result<Vec<FishDetection>, VisionError> {
                // Simulate real `ai.rs` `exclude_xy`: whenever white reticle is over the fish
                // `(600, 348)`, fish detection is occluded and returns empty -> forces `HiddenLock`!
                if opts.exclude_xy.is_some() {
                    return Ok(Vec::new());
                }
                Ok(vec![make_fish(600.0, 348.0, false)])
            }
            fn reticle_classifier(&mut self) -> &mut dyn ReticleClassifier {
                self.cls_calls += 1;
                if self.cls_calls == 1 && self.slow_first_poll_ms > 0 {
                    self.clock.advance(Duration::from_millis(self.slow_first_poll_ms));
                }
                self.reticle.as_mut()
            }
        }

        let run_hidden_lock_case =
            |schedule: Vec<bool>, slow_first_poll_ms: u64, step_ms: u64, settle_ms: u64| {
                let clock = Arc::new(MockClock::new());
                let input = Arc::new(MockInputController::with_window(WindowState {
                    hwnd: 1,
                    client_origin: [0, 0],
                    client_size: [REF_WIDTH, REF_HEIGHT],
                    is_foreground: true,
                    is_minimized: false,
                    geometry_epoch: 1,
                }));
                input.arm(1).unwrap();
                let frames: Arc<dyn FrameSource> = Arc::new(HiddenLockFrames {
                    clock: Arc::clone(&clock),
                    input: Arc::clone(&input),
                    pre_img: pre_img.clone(),
                    solid_img: solid_img.clone(),
                    miss_img: miss_img.clone(),
                    solid_schedule: schedule,
                    step_ms,
                    aim_idx: Mutex::new(0),
                    seq: Mutex::new(0),
                    last: Mutex::new(None),
                });
                let (ctx, _tmp) =
                    make_test_ctx(Arc::clone(&clock), frames, Arc::clone(&input), "b2_hl");
                let mut backend = HiddenLockBackend {
                    seg: seg.clone(),
                    clock: Arc::clone(&clock),
                    slow_first_poll_ms,
                    cls_calls: 0,
                    reticle: Box::new(|_: &BgrImage, _: i32, _: i32| {
                        Ok(ReticleClassification {
                            label: ReticleClass::None,
                            confidence: 0.95,
                            probs: [0.95, 0.02, 0.02, 0.01],
                        })
                    }),
                };
                let mut strategy = PredictiveFlickAimStrategy::new(PredictiveFlickConfig {
                    require_water_safe_lead: true,
                    require_reach_on_release: true,
                    ..Default::default()
                });
                let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
                let mut tracker = AdaptiveFlickTracker::new(CalibrationStore::memory_only());
                let cast_cfg = FlickCastConfig {
                    target: RefPoint::new(600, 348),
                    tolerance_px: 36.0,
                    max_steps: 2,
                    timeout_ms: 2_500,
                    initial_appear_wait_ms: 140, // frame 1 sits at T=140ms <= 250ms
                    step_settle_ms: settle_ms,
                    cancel_pull_steps: 0,
                    cancel_settle_ms: 10,
                    water_cancel_settle_ms: 10,
                    retract_timeout_ms: 50,
                    ..Default::default()
                };
                strategy
                    .aim_and_cast_with_backend(
                        &ctx,
                        &bundle.fishing,
                        &bundle.stamina,
                        &mut guard,
                        &mut backend,
                        &mut tracker,
                        &make_fish(600.0, 348.0, false),
                        &seg,
                        &cast_cfg,
                        TargetFishQuality::All,
                        &pre_img,
                    )
                    .unwrap()
            };

        // 1. Fresh 2-frame HiddenLock crossing 250 ms on frame 2:
        //    Frame 1 at T=140 ms (<= 250 ms) enters R2 wait, settles 130 ms -> Frame 2 at T=290 ms
        //    (> 250 ms since last_confirmed_fish_at, <= 350 ms since confirm anchor) -> MUST release!
        let fresh_out = run_hidden_lock_case(vec![true, true], 0, 20, 130);
        assert!(
            matches!(fresh_out, FlickCastOutcome::CastReleased { .. }),
            "fresh 2-frame HiddenLock crossing 250 ms on frame 2 must release, got {fresh_out:?}"
        );

        // 2. Slow-frame (310 ms) `cframe` under HiddenLock:
        //    Frame 1 captured at T=140 ms (<= 250 ms), inference adds 310 ms -> triggers `cframe`
        //    at T=470 ms (`c_age <= 250 ms`) -> MUST confirm and release!
        let slow_out = run_hidden_lock_case(vec![true, true], 310, 20, 70);
        assert!(
            matches!(slow_out, FlickCastOutcome::CastReleased { .. }),
            "slow-frame cframe under HiddenLock must confirm and release, got {slow_out:?}"
        );

        // 3. Slow-frame `cframe` rejection clears `relaxed_solid_confirm`:
        //    Frame 1 slow Solid -> cframe Miss -> Frame 3 single Solid -> Frame 4+ Miss -> MUST NOT release!
        let slow_reject_out = run_hidden_lock_case(vec![true, false, true, false, false], 310, 20, 70);
        assert!(
            matches!(slow_reject_out, FlickCastOutcome::Cancelled { .. }),
            "rejected cframe must clear relaxed_solid_confirm so non-consecutive #1 + #3 cannot release, got {slow_reject_out:?}"
        );
}

#[test]
fn live_fix_post_red_push_tight_exclude_and_ordinary_solid_respects_gold_only() {
    let bundle = FishingVisionBundle::new().unwrap();
    let mut water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    fill_mask_rect(&mut water, 200, 160, 1080, 620);
    let seg = make_seg(vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize], water);

    let mut pre_img = aperiodic_pond_scene(0, 0);
    draw_idle_hud(&mut pre_img);

    let mut red_img = aperiodic_pond_scene(0, 0);
    draw_active_rod_hud(&mut red_img);
    // Draw a clear hollow red reticle at (656, 242).
    for deg in 0..360 {
        let th = (deg as f64).to_radians();
        for dr in -2..=2 {
            let x = (656.0 + (32.0 + f64::from(dr)) * th.cos()).round() as i32;
            let y = (242.0 + (22.0 + f64::from(dr)) * th.sin()).round() as i32;
            if x >= 0 && x < REF_WIDTH as i32 && y >= 0 && y < REF_HEIGHT as i32 {
                red_img.set_pixel(x as u32, y as u32, [60, 80, 235]);
            }
        }
    }
    for dy in -5_i32..=5 {
        for dx in -5_i32..=5 {
            if dx.abs() + dy.abs() <= 6 {
                red_img.set_pixel((656 + dx) as u32, (242 + dy) as u32, [60, 80, 235]);
            }
        }
    }

    let mut solid_img = aperiodic_pond_scene(0, 0);
    draw_active_rod_hud(&mut solid_img);
    draw_cast_reticle(&mut solid_img, RefPoint::new(752, 295));

    struct PostRedFrames {
        clock: Arc<MockClock>,
        input: Arc<MockInputController>,
        pre_img: BgrImage,
        red_img: BgrImage,
        solid_img: BgrImage,
        aim_idx: Mutex<usize>,
        seq: Mutex<u64>,
        last: Mutex<Option<Arc<Frame>>>,
    }
    impl FrameSource for PostRedFrames {
        fn latest_frame(&self) -> Option<Arc<Frame>> {
            self.last.lock().unwrap().clone()
        }
        fn wait_frame_after_seq(&self, _p: u64, _t: Duration) -> Result<Arc<Frame>, PlatformError> {
            self.clock.advance(Duration::from_millis(10));
            let mut s = self.seq.lock().unwrap();
            *s += 1;
            let f = bgr_to_frame(&self.pre_img, *s, self.clock.now());
            *self.last.lock().unwrap() = Some(Arc::clone(&f));
            Ok(f)
        }
        fn capture_fresh_after(&self, min_at: Instant, _t: Duration) -> Result<Arc<Frame>, PlatformError> {
            if self.clock.now() <= min_at {
                self.clock.advance(
                    min_at.saturating_duration_since(self.clock.now()) + Duration::from_millis(15),
                );
            }
            let mut s = self.seq.lock().unwrap();
            *s += 1;
            let img = if !self.input.held_inputs().left_mouse {
                &self.pre_img
            } else {
                let mut idx = self.aim_idx.lock().unwrap();
                *idx += 1;
                if *idx == 1 {
                    &self.red_img
                } else {
                    &self.solid_img
                }
            };
            let f = bgr_to_frame(img, *s, self.clock.now());
            *self.last.lock().unwrap() = Some(Arc::clone(&f));
            Ok(f)
        }
        fn close(&self) {}
    }

    struct PostRedBackend {
        seg: InlandSegResult,
        seen_exclude_radii: Arc<Mutex<Option<(f64, f64)>>>,
        return_fish_at_786: bool,
        reticle: Box<dyn ReticleClassifier>,
    }
    impl PondAiBackend for PostRedBackend {
        fn segment_inland(&mut self, _: &BgrImage) -> Result<InlandSegResult, VisionError> {
            Ok(self.seg.clone())
        }
        fn detect_fish(
            &mut self,
            _: &BgrImage,
            opts: &FishDetOptions<'_>,
        ) -> Result<Vec<FishDetection>, VisionError> {
            if opts.exclude_xy.is_some() {
                *self.seen_exclude_radii.lock().unwrap() = Some((opts.exclude_rx, opts.exclude_ry));
            }
            if self.return_fish_at_786 {
                // Real fish sits at (786, 297), 34 px from reticle (752, 295) and 92 px from
                // stale pre-aim target (867, 335). Tight 28x24 exclusion keeps it alive!
                if let Some((ex, ey)) = opts.exclude_xy {
                    let dx = (786.0 - ex) / opts.exclude_rx;
                    let dy = (297.0 - ey) / opts.exclude_ry;
                    if dx * dx + dy * dy <= 1.0 {
                        return Ok(Vec::new());
                    }
                }
                Ok(vec![make_fish(786.0, 297.0, false)])
            } else {
                // Simulate fish completely occluded underneath the solid bobber icon.
                Ok(Vec::new())
            }
        }
        fn reticle_classifier(&mut self) -> &mut dyn ReticleClassifier {
            self.reticle.as_mut()
        }
    }

    let run_case = |quality: TargetFishQuality, return_fish_at_786: bool, single_solid_then_miss: bool| {
        let clock = Arc::new(MockClock::new());
        let input = Arc::new(MockInputController::with_window(WindowState {
            hwnd: 1,
            client_origin: [0, 0],
            client_size: [REF_WIDTH, REF_HEIGHT],
            is_foreground: true,
            is_minimized: false,
            geometry_epoch: 1,
        }));
        input.arm(1).unwrap();
        let frames: Arc<dyn FrameSource> = Arc::new(PostRedFrames {
            clock: Arc::clone(&clock),
            input: Arc::clone(&input),
            pre_img: pre_img.clone(),
            red_img: red_img.clone(),
            solid_img: solid_img.clone(),
            aim_idx: Mutex::new(0),
            seq: Mutex::new(0),
            last: Mutex::new(None),
        });
        let (ctx, _tmp) =
            make_test_ctx(Arc::clone(&clock), frames, Arc::clone(&input), "live_post_red");
        let seen_radii = Arc::new(Mutex::new(None));
        let mut white_cls_calls = 0usize;
        let mut backend = PostRedBackend {
            seg: seg.clone(),
            seen_exclude_radii: Arc::clone(&seen_radii),
            return_fish_at_786,
            reticle: Box::new(move |_: &BgrImage, cx: i32, _cy: i32| {
                if cx < 700 {
                    Ok(ReticleClassification {
                        label: ReticleClass::Red,
                        confidence: 0.96,
                        probs: [0.01, 0.01, 0.02, 0.96],
                    })
                } else {
                    white_cls_calls += 1;
                    if single_solid_then_miss && white_cls_calls >= 2 {
                        Ok(ReticleClassification {
                            label: ReticleClass::Miss,
                            confidence: 0.96,
                            probs: [0.01, 0.96, 0.02, 0.01],
                        })
                    } else {
                        Ok(ReticleClassification {
                            label: ReticleClass::Solid,
                            confidence: 0.96,
                            probs: [0.01, 0.01, 0.96, 0.02],
                        })
                    }
                }
            }),
        };
        let mut strategy = PredictiveFlickAimStrategy::new(PredictiveFlickConfig {
            require_water_safe_lead: true,
            require_reach_on_release: true,
            ..Default::default()
        });
        let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
        let mut tracker = AdaptiveFlickTracker::new(CalibrationStore::memory_only());
        let cast_cfg = FlickCastConfig {
            target: RefPoint::new(867, 335),
            tolerance_px: 40.0,
            max_steps: 4,
            timeout_ms: 2_000,
            initial_appear_wait_ms: 20,
            step_settle_ms: 20,
            cancel_pull_steps: 0,
            cancel_settle_ms: 10,
            water_cancel_settle_ms: 10,
            retract_timeout_ms: 50,
            ..Default::default()
        };
        let is_gold = quality == TargetFishQuality::GoldOnly;
        let out = strategy
            .aim_and_cast_with_backend(
                &ctx,
                &bundle.fishing,
                &bundle.stamina,
                &mut guard,
                &mut backend,
                &mut tracker,
                &make_fish(867.0, 335.0, is_gold),
                &seg,
                &cast_cfg,
                quality,
                &pre_img,
            )
            .unwrap();
        let radii = *seen_radii.lock().unwrap();
        (out, radii)
    };

    // Case 1: Real fish at (786, 297) (34 px from reticle (752, 295), 92 px from pre-aim (867, 335)).
    // Tight 28x24 exclusion + `!did_live_handoff` 230 px snap radius re-acquires and casts cleanly!
    let (out_reacq, radii) = run_case(TargetFishQuality::All, true, false);
    assert_eq!(radii, Some((28.0, 24.0)));
    assert!(
        matches!(out_reacq, FlickCastOutcome::CastReleased { .. }),
        "tight 28x24 exclude + wide !did_live_handoff snap must re-acquire fish at 34 px and cast, got {out_reacq:?}"
    );

    // Case 2: Post-red-push occluded fish under Solid ring for `TargetFishQuality::All` ->
    // `ordinary_post_move_solid` confirms across 2 frames and releases cleanly!
    let (out_ordinary, _) = run_case(TargetFishQuality::All, false, false);
    assert!(
        matches!(out_ordinary, FlickCastOutcome::CastReleased { .. }),
        "TargetFishQuality::All post-move verified Solid must release via ordinary_post_move_solid, got {out_ordinary:?}"
    );

    // Case 3: Single-frame AI `Solid(0.96)` followed by `Miss` under `ordinary_post_move_solid`
    // MUST NOT release (proves `effective_needs_two_frame = true` even for high-conf AI Solid!).
    let (out_single_flash, _) = run_case(TargetFishQuality::All, false, true);
    assert!(
        matches!(out_single_flash, FlickCastOutcome::Cancelled { .. }),
        "single-frame Solid -> Miss must NOT release via ordinary_post_move_solid, got {out_single_flash:?}"
    );

    // Case 4 & 5: Same occluded Solid ring under `GoldOnly` and `NormalOnly` ->
    // MUST NOT release on unverified fish!
    let (out_gold, _) = run_case(TargetFishQuality::GoldOnly, false, false);
    assert!(
        matches!(out_gold, FlickCastOutcome::Cancelled { .. }),
        "TargetFishQuality::GoldOnly must NEVER release via ordinary_post_move_solid, got {out_gold:?}"
    );
    let (out_normal, _) = run_case(TargetFishQuality::NormalOnly, false, false);
    assert!(
        matches!(out_normal, FlickCastOutcome::Cancelled { .. }),
        "TargetFishQuality::NormalOnly must NEVER release via ordinary_post_move_solid, got {out_normal:?}"
    );
}

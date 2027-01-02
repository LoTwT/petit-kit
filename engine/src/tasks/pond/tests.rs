//! Comprehensive offline deterministic mock tests for Stage 2 PR-7a inland pond fishing.
//!
//! Strictly zero `.onnx` model files, zero real sleeps (`MockClock`), zero external paths,
//! and explicit hard-invariant checks:
//! - Walk-Only Q6: ZERO `LogicalKey::Sprint` (`LShift`) events anywhere in the recorded input log.
//! - 3D Zero `MoveAbs`: ZERO `InputAction::MoveAbs` / `MouseLeftDown` / `MouseRightDown` events.
//! - Zero stray `fishing_calibration.json` writes to the repository working directory.

use super::*;
use crate::game::{LogicalKey, RefPoint, RefRect, REF_HEIGHT, REF_WIDTH};
use crate::platform::{
    Clock, Frame, FrameSource, InputAction, InputController, MockClock, MockInputController,
    PlatformError, RecordedInput, WindowState,
};
use crate::runtime::{DiagnosticWriter, RuntimeError, StopReason, StopSignal, TaskContext};
use crate::tasks::fishing::ai::{
    FishDetOptions, FishDetection, InlandSegResult, ReticleClass, ReticleClassification,
};
use crate::tasks::fishing::calibration::{
    AdaptiveFlickTracker, CalibrationStore, CalibrationStoreMode,
};
use crate::tasks::fishing::cast::{
    FlickCancelReason, FlickCastConfig, FlickCastOutcome, ReticleClassifier,
};
use crate::tasks::fishing::guard::{FishingStopGuard, FishingStopTrigger, TargetFishQuality};
use crate::tasks::fishing::rod::PitchConfig;
use crate::tasks::fishing::vision::{
    FishingVision, StaminaVision, ARROW_ROI, BUBBLE_INTERIOR_ROI, LOW_STAMINA_TOAST_ROI, QUOTE_ROI,
    ROD_ACTION_ACTIVE_ROI, ROD_ACTION_ROI, TOOL_TAB_ROI,
};
use crate::vision::cv::{
    load_template_bgr_bytes, load_template_gray_bytes, load_template_rgba_bytes, BgrImage,
    GrayImage, RgbaTemplate,
};
use crate::vision::VisionError;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

// ===========================================================================
// Synthetic Scene & Template Helpers
// ===========================================================================

struct PondTestAssets {
    rod_action: GrayImage,
    tool_tab: BgrImage,
    wheel_rod: GrayImage,
    bite_icon: BgrImage,
    bobber_hit: GrayImage,
    quote: RgbaTemplate,
    continue_cream: RgbaTemplate,
    no_stamina: GrayImage,
}

impl PondTestAssets {
    fn shared() -> &'static Self {
        static ASSETS: OnceLock<PondTestAssets> = OnceLock::new();
        ASSETS.get_or_init(|| Self {
            rod_action: load_template_gray_bytes(include_bytes!(
                "../../../../assets/templates/fishing/rod_action_icon.png"
            ))
            .unwrap(),
            tool_tab: load_template_bgr_bytes(include_bytes!(
                "../../../../assets/templates/fishing/tool_tab.png"
            ))
            .unwrap(),
            wheel_rod: load_template_gray_bytes(include_bytes!(
                "../../../../assets/templates/fishing/wheel_rod_icon.png"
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
            no_stamina: load_template_gray_bytes(include_bytes!(
                "../../../../assets/templates/fishing/food_no_stamina.png"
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
        "petit_pond_test_{tag}_{}_{seq}_{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).expect("create temp test dir");
    TempDirGuard(dir)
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

/// Cached textured base scene + fast row/column shift so `measure_ground_shift_px`
/// (`phase_correlate_hann`) measures exact ground motion in < 1 ms even in debug builds.
fn textured_scene(shift_x: i32, shift_y: i32) -> BgrImage {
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
    let sx = (-shift_x).rem_euclid(REF_WIDTH as i32) as usize;
    let sy = (-shift_y).rem_euclid(REF_HEIGHT as i32) as usize;
    let src = base.data();
    let mut dst = vec![0u8; src.len()];
    let row_bytes = w * 3;
    let split = (w - sx) * 3;
    for y in 0..h {
        let src_y = (y + sy) % h;
        let src_row = &src[src_y * row_bytes..(src_y + 1) * row_bytes];
        let dst_row = &mut dst[y * row_bytes..(y + 1) * row_bytes];
        dst_row[..split].copy_from_slice(&src_row[sx * 3..]);
        if split < row_bytes {
            dst_row[split..].copy_from_slice(&src_row[..sx * 3]);
        }
    }
    BgrImage::new(REF_WIDTH, REF_HEIGHT, dst).unwrap()
}

fn draw_tool_tab(img: &mut BgrImage) {
    let assets = PondTestAssets::shared();
    paste_bgr(img, &assets.tool_tab, TOOL_TAB_ROI.x + 20, TOOL_TAB_ROI.y + 20);
}

fn draw_white_rod_icon(img: &mut BgrImage, roi: RefRect) {
    let assets = PondTestAssets::shared();
    let ox = roi.x + 24;
    let oy = roi.y + 20;
    for y in 0..assets.rod_action.height() {
        for x in 0..assets.rod_action.width() {
            if assets.rod_action.pixel(x, y).unwrap_or(0) > 128 {
                img.set_pixel(ox + x, oy + y, [242, 242, 242]);
            }
        }
    }
}

fn draw_wheel_rod(img: &mut BgrImage, center: RefPoint, highlighted: bool) {
    let assets = PondTestAssets::shared();
    let wedge_color = if highlighted {
        [30, 210, 245] // bright golden highlight (H in 14..=36, S >= 95, V >= 185)
    } else {
        [205, 215, 220] // light cream unselected wheel wedge
    };
    fill_rect(
        img,
        RefRect::new(
            center.x.saturating_sub(45),
            center.y.saturating_sub(45),
            90,
            90,
        ),
        wedge_color,
    );
    let ox = center.x.saturating_sub(assets.wheel_rod.width() / 2);
    let oy = center.y.saturating_sub(assets.wheel_rod.height() / 2);
    for y in 0..assets.wheel_rod.height() {
        for x in 0..assets.wheel_rod.width() {
            if assets.wheel_rod.pixel(x, y).unwrap_or(0) > 128 {
                img.set_pixel(ox + x, oy + y, [40, 45, 50]);
            }
        }
    }
}

fn draw_reticle_template(img: &mut BgrImage, center: RefPoint) {
    let assets = PondTestAssets::shared();
    let cx = center.x as i32;
    let cy = center.y as i32;
    // Calm pond water patch behind the reticle so ZNCC template matching locks cleanly.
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
    let ox = (cx - (assets.bobber_hit.width() as i32) / 2).max(0) as u32;
    let oy = (cy - (assets.bobber_hit.height() as i32) / 2).max(0) as u32;
    for y in 0..assets.bobber_hit.height() {
        for x in 0..assets.bobber_hit.width() {
            let g = assets.bobber_hit.pixel(x, y).unwrap_or(0);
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

fn draw_bite(img: &mut BgrImage) {
    let assets = PondTestAssets::shared();
    paste_bgr(img, &assets.bite_icon, 560, 260);
}

fn draw_red_tension_line(img: &mut BgrImage) {
    // Draw a crisp red taut fishing line inside `RED_LINE_ROI` (`x: 240..1040, y: 120..560`).
    draw_line(img, 540, 210, 740, 360, [30, 35, 250], 1);
}

fn draw_catch_dialogue_teardrop(img: &mut BgrImage) {
    let assets = PondTestAssets::shared();
    fill_rect(img, BUBBLE_INTERIOR_ROI, [212, 234, 236]);
    fill_rect(img, RefRect::new(420, 580, 260, 18), [60, 75, 95]);
    paste_rgba(img, &assets.quote, QUOTE_ROI.x + 8, QUOTE_ROI.y + 8);
    paste_rgba(
        img,
        &assets.continue_cream,
        ARROW_ROI.x + 10,
        ARROW_ROI.y + 8,
    );
}

fn draw_no_stamina_toast(img: &mut BgrImage) {
    let assets = PondTestAssets::shared();
    fill_rect(img, RefRect::new(410, 162, 462, 46), [42, 44, 48]);
    for y in 0..assets.no_stamina.height() {
        for x in 0..assets.no_stamina.width() {
            let v = assets.no_stamina.pixel(x, y).unwrap_or(0);
            img.set_pixel(LOW_STAMINA_TOAST_ROI.x + 52 + x, 173 + y, [v, v, v]);
        }
    }
}

fn make_seg(white_line: Vec<u8>, water: Vec<u8>) -> InlandSegResult {
    let white_line_px = white_line.iter().filter(|&&v| v > 0).count();
    let water_px = water.iter().filter(|&&v| v > 0).count();
    InlandSegResult {
        width: REF_WIDTH,
        height: REF_HEIGHT,
        white_line_mask: white_line,
        water_mask: water,
        white_line_px,
        water_px,
        soil_mask: None,
        soil_px: 0,
    }
}

fn fill_mask_rect(mask: &mut [u8], x0: u32, y0: u32, x1: u32, y1: u32) {
    let w = REF_WIDTH as usize;
    for y in y0.min(REF_HEIGHT)..y1.min(REF_HEIGHT) {
        let row = &mut mask[(y as usize) * w..(y as usize + 1) * w];
        row[(x0.min(REF_WIDTH) as usize)..(x1.min(REF_WIDTH) as usize)].fill(255);
    }
}

fn make_fish(cx: f64, cy: f64, is_gold: bool) -> FishDetection {
    let dist = (cx - 640.0).hypot(cy - 420.0);
    FishDetection {
        cx,
        cy,
        area_px: 1200,
        confidence: 0.85,
        box_rect: [(cx - 25.0) as i32, (cy - 20.0) as i32, 50, 40],
        dist_to_player: dist,
        is_gold,
    }
}

fn recorded_key_down_count(recorded: &[RecordedInput], key: LogicalKey) -> usize {
    recorded
        .iter()
        .filter(|r| match r {
            RecordedInput::Action(InputAction::KeyDown(k)) => *k == key,
            RecordedInput::SetHeldDiff { keys_down, .. } => keys_down.contains(&key),
            _ => false,
        })
        .count()
}

/// Hard-invariant auditor asserting ZERO `LShift` (`LogicalKey::Sprint`) and ZERO `MoveAbs` /
/// absolute-coordinate mouse press events across an entire recorded input stream.
fn assert_walk_only_and_zero_move_abs(recorded: &[RecordedInput]) {
    let mut sprint_events = 0usize;
    let mut move_abs_events = 0usize;
    for item in recorded {
        match item {
            RecordedInput::Action(InputAction::KeyDown(LogicalKey::Sprint))
            | RecordedInput::Action(InputAction::KeyUp(LogicalKey::Sprint)) => {
                sprint_events += 1;
            }
            RecordedInput::SetHeldDiff {
                keys_down, keys_up, ..
            } => {
                if keys_down.contains(&LogicalKey::Sprint) || keys_up.contains(&LogicalKey::Sprint)
                {
                    sprint_events += 1;
                }
            }
            RecordedInput::Action(InputAction::MoveAbs(_))
            | RecordedInput::Action(InputAction::MouseLeftDown(_))
            | RecordedInput::Action(InputAction::MouseRightDown(_)) => {
                move_abs_events += 1;
            }
            _ => {}
        }
    }
    assert_eq!(
        sprint_events, 0,
        "Q6 violation: recorded {sprint_events} LShift/Sprint event(s) in walk-only pond fishing!"
    );
    assert_eq!(
        move_abs_events, 0,
        "3D zero-MoveAbs violation: recorded {move_abs_events} absolute mouse event(s)!"
    );
}

// ===========================================================================
// 1. White-Line Loop & Turnaround Patrol Tests
// ===========================================================================

#[test]
fn white_line_patrol_loop_follows_straight_line_and_never_uses_sprint() {
    let mut wl = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    let mut water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    // Vertical white line straight ahead of player `(640, 450)`: x in 634..646, y in 120..620.
    fill_mask_rect(&mut wl, 634, 120, 646, 620);
    // Pond water on the left side.
    fill_mask_rect(&mut water, 180, 120, 560, 620);
    let seg = make_seg(wl, water);

    let mut ctrl = PondPatrolController::new(PatrolControllerConfig {
        patrol_mode: PondPatrolMode::WhiteLine,
        route_mode: PondRouteMode::Loop,
        ..Default::default()
    });
    let plan = ctrl.plan_frame(&seg);
    assert!(plan.found, "straight white line must be found");
    assert!(!plan.at_dead_end);
    assert!(plan.bearing_deg.abs() < 10.0, "bearing={}", plan.bearing_deg);
    assert_eq!(plan.water_side, -1, "pond water is on the left");

    let cmd = ctrl.decide_command(&plan);
    match cmd {
        PatrolCommand::Walk { keys, .. } => {
            assert!(keys.contains(&LogicalKey::MoveForward));
            assert!(!keys.contains(&LogicalKey::Sprint));
            let held = walk_only_held_inputs(&keys);
            assert!(!held.keys.contains(&LogicalKey::Sprint));
        }
        other => panic!("expected Walk command on straight white line, got {other:?}"),
    }
}

#[test]
fn white_line_patrol_turnaround_reverses_direction_at_dead_end_and_stall() {
    // Dead-end white line: only behind player feet (`y in 470..680`), none ahead.
    let mut wl = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    let water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    fill_mask_rect(&mut wl, 632, 470, 648, 680);
    let seg = make_seg(wl, water);

    // 1. In `Turnaround` mode, repeated dead-end observations emit bounded `Turnaround` without
    //    prematurely flipping direction until visual lock commits it (`commit_turnaround(true)`).
    let mut turnaround_ctrl = PondPatrolController::new(PatrolControllerConfig {
        patrol_mode: PondPatrolMode::WhiteLine,
        route_mode: PondRouteMode::Turnaround,
        dead_end_confirm_ticks: 2,
        ..Default::default()
    });
    let plan1 = turnaround_ctrl.plan_frame(&seg);
    assert!(plan1.at_dead_end, "must detect dead end when rear_px={}", plan1.rear_px);
    let cmd1 = turnaround_ctrl.decide_command(&plan1);
    assert!(matches!(cmd1, PatrolCommand::SearchSweep { .. }));
    let cmd2 = turnaround_ctrl.decide_command(&plan1);
    assert!(
        matches!(
            cmd2,
            PatrolCommand::Turnaround {
                min_total_dx: 900,
                max_total_dx: 3_800,
                ..
            }
        ),
        "expected bounded Turnaround command, got {cmd2:?}"
    );
    // Direction must NOT flip before visual lock confirmation.
    assert_eq!(turnaround_ctrl.direction_sign(), 1);
    assert_eq!(turnaround_ctrl.turnaround_count(), 0);
    turnaround_ctrl.commit_turnaround(true);
    assert_eq!(turnaround_ctrl.direction_sign(), -1);
    assert_eq!(turnaround_ctrl.turnaround_count(), 1);

    // 2. In `Loop` mode, the same dead end triggers `SearchSweep` instead of reversing.
    let mut loop_ctrl = PondPatrolController::new(PatrolControllerConfig {
        patrol_mode: PondPatrolMode::WhiteLine,
        route_mode: PondRouteMode::Loop,
        dead_end_confirm_ticks: 2,
        ..Default::default()
    });
    let _ = loop_ctrl.decide_command(&plan1);
    let loop_cmd = loop_ctrl.decide_command(&plan1);
    assert!(matches!(loop_cmd, PatrolCommand::SearchSweep { .. }));
    assert_eq!(loop_ctrl.turnaround_count(), 0);

    // 3. Persistent zero-motion stall in `Turnaround` mode also triggers bounded Turnaround.
    let mut stall_ctrl = PondPatrolController::new(PatrolControllerConfig {
        patrol_mode: PondPatrolMode::WhiteLine,
        route_mode: PondRouteMode::Turnaround,
        stall_confirm_ticks: 2,
        ..Default::default()
    });
    stall_ctrl.observe_walk_motion(Some((1.0, 0.5)));
    stall_ctrl.observe_walk_motion(Some((0.0, 2.0)));
    assert_eq!(stall_ctrl.stall_streak(), 2);
    let stall_cmd = stall_ctrl.decide_command(&plan1);
    assert!(matches!(stall_cmd, PatrolCommand::Turnaround { .. }));
    stall_ctrl.commit_turnaround(false);
    assert_eq!(stall_ctrl.turnaround_count(), 0, "unconfirmed turnaround must not increment count");
    assert_eq!(stall_ctrl.direction_sign(), 1);
}

// ===========================================================================
// 2. Auto Fallback to `water_edge` & Explicit `WaterEdge` Mode Tests
// ===========================================================================

#[test]
fn auto_patrol_falls_back_to_water_edge_when_white_line_missing_and_respects_locked_side() {
    let wl = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize]; // zero white line
    let mut water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    // Pond occupying left half up to x = 585; player at (640, 450) is 55 px landward of edge.
    fill_mask_rect(&mut water, 120, 120, 585, 650);
    let seg = make_seg(wl, water);

    let mut auto_ctrl = PondPatrolController::new(PatrolControllerConfig {
        patrol_mode: PondPatrolMode::Auto,
        route_mode: PondRouteMode::Loop,
        ..Default::default()
    });
    let plan = auto_ctrl.plan_frame(&seg);
    assert_eq!(auto_ctrl.active_mode(), ActivePatrolMode::WaterEdge);
    assert_eq!(plan.mode, ActivePatrolMode::WaterEdge);
    assert!(plan.found, "water-edge strip should be found beside left pond");
    assert_eq!(plan.water_side, -1);
    assert_eq!(auto_ctrl.locked_water_side(), -1);
    let cmd = auto_ctrl.decide_command(&plan);
    assert!(
        matches!(cmd, PatrolCommand::Walk { ref keys, .. } if keys.contains(&LogicalKey::MoveForward)),
        "expected forward walk along water edge, got {cmd:?}"
    );

    // Explicit `WaterEdge` mode when water flips to the RIGHT while locked to LEFT (-1)
    // must command a loop-preserving U-turn (~±176° -> Pivot) rather than silently reversing.
    let mut right_water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    fill_mask_rect(&mut right_water, 695, 120, 1140, 650);
    let seg_right = make_seg(vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize], right_water);
    let flipped = plan_water_edge_patrol(&seg_right, (640.0, 450.0), 0, -1);
    assert!(flipped.found);
    assert!(
        flipped.bearing_deg.abs() >= 150.0,
        "opposite water side must trigger U-turn bearing, got {}",
        flipped.bearing_deg
    );
}

// ===========================================================================
// 3. `bank_aware` Land-Barrier Filtering & Skip Zone TTL Tests
// ===========================================================================

#[test]
fn bank_aware_filter_rejects_land_bridge_and_peninsula_fish_and_respects_quality() {
    let mut water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    // Near pond directly beside/in front of player `(640, 450)`: y in 330..440, x in 360..660.
    fill_mask_rect(&mut water, 360, 330, 660, 440);
    // Dry land dike separating two ponds: y in 260..330 is dry (0).
    // Far pond across the dike: y in 140..260, x in 360..760.
    fill_mask_rect(&mut water, 360, 140, 760, 260);

    // Direct castable fish in near pond (continuous water from near bank).
    let near_normal = make_fish(460.0, 410.0, false);
    let near_gold = make_fish(490.0, 370.0, true);
    // Fish across the dry dike in far pond (ray crosses near water -> dry dike -> far water).
    let across_dike = make_fish(520.0, 210.0, true);
    // Fish across a wide dry peninsula (> 180 px dry span straight right).
    let mut pen_water = water.clone();
    fill_mask_rect(&mut pen_water, 900, 340, 1120, 500);
    let across_peninsula = make_fish(950.0, 410.0, false);

    assert!(!is_fish_separated_by_land_barrier(
        &near_normal,
        Some(&water),
        REF_WIDTH,
        REF_HEIGHT,
        (640.0, 450.0),
        true
    ));
    assert!(
        is_fish_separated_by_land_barrier(
            &across_dike,
            Some(&water),
            REF_WIDTH,
            REF_HEIGHT,
            (640.0, 450.0),
            true
        ),
        "fish across land bridge must be rejected"
    );
    assert!(
        is_fish_separated_by_land_barrier(
            &across_peninsula,
            Some(&pen_water),
            REF_WIDTH,
            REF_HEIGHT,
            (640.0, 450.0),
            true
        ),
        "fish across >180px land peninsula must be rejected"
    );

    let now = Instant::now();
    let skip = SkipZoneTracker::new();
    let all_fishes = vec![
        near_normal.clone(),
        near_gold.clone(),
        across_dike.clone(),
        across_peninsula.clone(),
    ];

    let all_filtered = filter_castable_pond_fishes(
        &all_fishes,
        TargetFishQuality::All,
        &skip,
        now,
        Some(&pen_water),
        REF_WIDTH,
        REF_HEIGHT,
        true,
    );
    assert_eq!(all_filtered.len(), 2, "only the 2 unblocked near-pond fish should pass");

    let gold_only = filter_castable_pond_fishes(
        &all_fishes,
        TargetFishQuality::GoldOnly,
        &skip,
        now,
        Some(&pen_water),
        REF_WIDTH,
        REF_HEIGHT,
        true,
    );
    assert_eq!(gold_only.len(), 1);
    assert!(gold_only[0].is_gold);

    let normal_only = filter_castable_pond_fishes(
        &all_fishes,
        TargetFishQuality::NormalOnly,
        &skip,
        now,
        Some(&pen_water),
        REF_WIDTH,
        REF_HEIGHT,
        true,
    );
    assert_eq!(normal_only.len(), 1);
    assert!(!normal_only[0].is_gold);
}

#[test]
fn skip_zone_suppresses_failed_target_and_expires_after_ttl() {
    let t0 = Instant::now();
    let mut tracker = SkipZoneTracker::new();
    let fish = make_fish(480.0, 390.0, false);

    tracker.record_target_failure(fish.cx, fish.cy, t0, SkipZoneReason::OutOfRangeRed);
    assert_eq!(tracker.active_count(t0), 1);
    assert!(tracker.is_skipped(fish.cx + 25.0, fish.cy - 20.0, t0 + Duration::from_secs(3)));
    assert!(!tracker.is_skipped(fish.cx + 260.0, fish.cy, t0 + Duration::from_secs(3)));

    // After TTL (8s for OutOfRangeRed), the zone expires automatically.
    let after_ttl = t0 + Duration::from_secs(9);
    assert!(!tracker.is_skipped(fish.cx, fish.cy, after_ttl));
    tracker.prune_expired(after_ttl);
    assert_eq!(tracker.active_count(after_ttl), 0);
}

// ===========================================================================
// 4. Responsive Mock World for Full State-Machine End-to-End Tests
// ===========================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SimStage {
    NeedEquipRod,
    PatrolClear,
    FishFarFromShore,
    Aiming,
    WaitingBite,
    Reeling,
    CatchDialogue,
    IdleAfterCatch,
    StaminaExhausted,
}

struct SimWorld {
    clock: Arc<MockClock>,
    input: Arc<MockInputController>,
    stop: Arc<StopSignal>,
    stage: SimStage,
    frame_seq: u64,
    last_frame: Option<Arc<Frame>>,
    world_shift_x: i32,
    world_shift_y: i32,
    patrol_walk_steps: usize,
    approach_steps: usize,
    /// When true, approach pulses produce zero visual shift (simulating an air wall).
    airwall_mode: bool,
    /// When true, patrol never spawns a fish (for `no_catch_timeout_min` test).
    never_spawn_fish: bool,
    /// When `Some(n)`, triggers `StopReason::Hotkey` on the `n`-th patrol walk step.
    hotkey_on_walk_step: Option<usize>,
    /// When true, patrol shows no-stamina toast after 1 step.
    stamina_fail_after_step: bool,
    reticle_xy: RefPoint,
    wait_bite_polls: usize,
    reel_polls: usize,
    red_release_observed: bool,
    dialogue_tapped: bool,
    wheel_nudged: bool,
}

impl SimWorld {
    fn new(clock: Arc<MockClock>, input: Arc<MockInputController>, stop: Arc<StopSignal>) -> Self {
        Self {
            clock,
            input,
            stop,
            stage: SimStage::PatrolClear,
            frame_seq: 0,
            last_frame: None,
            world_shift_x: 0,
            world_shift_y: 0,
            patrol_walk_steps: 0,
            approach_steps: 0,
            airwall_mode: false,
            never_spawn_fish: false,
            hotkey_on_walk_step: None,
            stamina_fail_after_step: false,
            reticle_xy: RefPoint::new(500, 390),
            wait_bite_polls: 0,
            reel_polls: 0,
            red_release_observed: false,
            dialogue_tapped: false,
            wheel_nudged: false,
        }
    }

    fn render_current_frame(&mut self) -> Arc<Frame> {
        self.frame_seq += 1;
        let held = self.input.held_inputs();
        let recorded = self.input.recorded();

        // Advance simulation stage reactively based on real inputs emitted by the state machine!
        match self.stage {
            SimStage::NeedEquipRod => {
                if held.keys.contains(&LogicalKey::ToolWheel) {
                    if recorded.iter().any(|r| {
                        matches!(r, RecordedInput::Action(InputAction::MoveRel3d { .. }))
                    }) {
                        self.wheel_nudged = true;
                    }
                } else if self.wheel_nudged {
                    self.stage = SimStage::PatrolClear;
                }
            }
            SimStage::PatrolClear => {
                let walk_downs = recorded_key_down_count(&recorded, LogicalKey::MoveForward);
                if walk_downs > self.patrol_walk_steps {
                    self.patrol_walk_steps = walk_downs;
                    self.world_shift_y += 28;
                    if self.hotkey_on_walk_step == Some(self.patrol_walk_steps) {
                        self.stop.trigger(StopReason::Hotkey);
                    } else if self.stamina_fail_after_step {
                        self.stage = SimStage::StaminaExhausted;
                    } else if !self.never_spawn_fish && self.patrol_walk_steps >= 1 {
                        self.stage = SimStage::FishFarFromShore;
                    }
                }
            }
            SimStage::FishFarFromShore => {
                let left_downs = recorded_key_down_count(&recorded, LogicalKey::MoveLeft);
                if left_downs > self.approach_steps {
                    self.approach_steps = left_downs;
                    if !self.airwall_mode {
                        // Moving left shifts the world right on screen (+36 px), bringing shoreline closer.
                        self.world_shift_x += 36;
                    }
                }
                if held.left_mouse {
                    self.stage = SimStage::Aiming;
                }
            }
            SimStage::Aiming => {
                if !held.left_mouse {
                    self.stage = SimStage::WaitingBite;
                    self.wait_bite_polls = 0;
                }
            }
            SimStage::WaitingBite => {
                self.wait_bite_polls += 1;
                if held.left_mouse {
                    self.stage = SimStage::Reeling;
                    self.reel_polls = 0;
                }
            }
            SimStage::Reeling => {
                self.reel_polls += 1;
                if self.reel_polls >= 2 && !held.left_mouse {
                    self.red_release_observed = true;
                }
                if self.red_release_observed && held.left_mouse && self.reel_polls >= 6 {
                    self.stage = SimStage::CatchDialogue;
                }
            }
            SimStage::CatchDialogue => {
                if recorded_key_down_count(&recorded, LogicalKey::Interact) > 0 {
                    self.dialogue_tapped = true;
                    self.stage = SimStage::IdleAfterCatch;
                }
            }
            SimStage::IdleAfterCatch | SimStage::StaminaExhausted => {}
        }

        let mut img = textured_scene(self.world_shift_x, self.world_shift_y);
        match self.stage {
            SimStage::NeedEquipRod => {
                if held.keys.contains(&LogicalKey::ToolWheel) {
                    draw_wheel_rod(
                        &mut img,
                        crate::tasks::fishing::WHEEL_ROD_DEFAULT_XY,
                        self.wheel_nudged,
                    );
                } else {
                    draw_tool_tab(&mut img);
                }
            }
            SimStage::PatrolClear | SimStage::FishFarFromShore | SimStage::IdleAfterCatch => {
                draw_tool_tab(&mut img);
                draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
            }
            SimStage::Aiming => {
                draw_white_rod_icon(&mut img, ROD_ACTION_ACTIVE_ROI);
                draw_reticle_template(&mut img, self.reticle_xy);
            }
            SimStage::WaitingBite => {
                draw_white_rod_icon(&mut img, ROD_ACTION_ACTIVE_ROI);
                if self.wait_bite_polls >= 2 {
                    draw_bite(&mut img);
                }
            }
            SimStage::Reeling => {
                // Smooth textured water background inside RED_LINE_ROI so ReelBackgroundModel
                // locks cleanly and detects the dynamic red tension line on frames 2..=3.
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
                draw_white_rod_icon(&mut img, ROD_ACTION_ACTIVE_ROI);
                // Frames 2..=3 show taut red tension line -> triggers Q5 45 ms pure LMB release!
                if (2..=3).contains(&self.reel_polls) {
                    draw_red_tension_line(&mut img);
                }
            }
            SimStage::CatchDialogue => {
                draw_catch_dialogue_teardrop(&mut img);
            }
            SimStage::StaminaExhausted => {
                draw_tool_tab(&mut img);
                draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                draw_no_stamina_toast(&mut img);
            }
        }

        let frame = Arc::new(Frame {
            seq: self.frame_seq,
            captured_at: self.clock.now(),
            captured_at_reliable: true,
            system_relative_time_100ns: Some((self.frame_seq as i64) * 333_333),
            geometry_epoch: 1,
            width: REF_WIDTH,
            height: REF_HEIGHT,
            bgr: img.data().to_vec(),
        });
        self.last_frame = Some(Arc::clone(&frame));
        frame
    }
}

struct ReactiveFrameSource {
    world: Arc<Mutex<SimWorld>>,
    clock: Arc<MockClock>,
    closed: AtomicBool,
}

impl FrameSource for ReactiveFrameSource {
    fn latest_frame(&self) -> Option<Arc<Frame>> {
        let mut w = self.world.lock().unwrap();
        if let Some(ref f) = w.last_frame {
            return Some(Arc::clone(f));
        }
        Some(w.render_current_frame())
    }

    fn wait_frame_after_seq(
        &self,
        _prev_seq: u64,
        _timeout: Duration,
    ) -> Result<Arc<Frame>, PlatformError> {
        if self.closed.load(Ordering::Acquire) {
            return Err(PlatformError::WindowClosed);
        }
        self.clock.advance(Duration::from_millis(25));
        let mut w = self.world.lock().unwrap();
        Ok(w.render_current_frame())
    }

    fn capture_fresh_after(
        &self,
        after: Instant,
        _timeout: Duration,
    ) -> Result<Arc<Frame>, PlatformError> {
        if self.closed.load(Ordering::Acquire) {
            return Err(PlatformError::WindowClosed);
        }
        if self.clock.now() <= after {
            let delta = after.saturating_duration_since(self.clock.now()) + Duration::from_millis(5);
            self.clock.advance(delta);
        } else {
            self.clock.advance(Duration::from_millis(20));
        }
        let mut w = self.world.lock().unwrap();
        Ok(w.render_current_frame())
    }

    fn close(&self) {
        self.closed.store(true, Ordering::Release);
    }
}

struct MockReticleClassifier {
    world: Arc<Mutex<SimWorld>>,
}

impl ReticleClassifier for MockReticleClassifier {
    fn classify(
        &mut self,
        _bgr_720: &BgrImage,
        _cx: i32,
        _cy: i32,
    ) -> Result<ReticleClassification, VisionError> {
        let _w = self.world.lock().unwrap();
        Ok(ReticleClassification {
            label: ReticleClass::Solid,
            confidence: 0.96,
            probs: [0.01, 0.02, 0.96, 0.01],
        })
    }
}

struct MockPondAiBackend {
    world: Arc<Mutex<SimWorld>>,
    reticle: MockReticleClassifier,
}

impl MockPondAiBackend {
    fn new(world: Arc<Mutex<SimWorld>>) -> Self {
        Self {
            reticle: MockReticleClassifier {
                world: Arc::clone(&world),
            },
            world,
        }
    }
}

impl PondAiBackend for MockPondAiBackend {
    fn segment_inland(&mut self, _bgr_720: &BgrImage) -> Result<InlandSegResult, VisionError> {
        let w = self.world.lock().unwrap();
        let mut wl = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
        let mut water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
        // White line shifts slightly with player lateral offset (`world_shift_x`).
        let line_x = (640 + w.world_shift_x).clamp(400, 900) as u32;
        fill_mask_rect(&mut wl, line_x.saturating_sub(6), 120, line_x + 6, 640);
        // Pond shoreline on the left moves closer as player approaches left (`world_shift_x > 0`).
        // In normal mode: start shore at x = 480 (160 px from player 640); after 2 left steps (+72 px) -> x = 552 (88 px <= 95 px!).
        // In airwall mode: shore at x = 530 (110 px from player 640, < 180 px peninsula limit, > 95 px approach threshold).
        let base_shore = if w.airwall_mode { 530 } else { 480 };
        let shore_x = (base_shore + w.world_shift_x).clamp(200, 590) as u32;
        fill_mask_rect(&mut water, 120, 140, shore_x, 620);
        Ok(make_seg(wl, water))
    }

    fn detect_fish(
        &mut self,
        _bgr_720: &BgrImage,
        _opts: &FishDetOptions<'_>,
    ) -> Result<Vec<FishDetection>, VisionError> {
        let w = self.world.lock().unwrap();
        if w.stage == SimStage::FishFarFromShore {
            if w.airwall_mode {
                // Far unready fish inside the outer reach envelope (`cy = 240`, `dist = 376 > 335`)
                // so hitting an air wall aborts approach and records `SkipZoneReason::ApproachBlocked`.
                return Ok(vec![make_fish(310.0, 240.0, false)]);
            }
            let fx = (430 + w.world_shift_x).min(540) as f64;
            let fy = 390.0;
            return Ok(vec![make_fish(fx, fy, false)]);
        }
        Ok(Vec::new())
    }

    fn reticle_classifier(&mut self) -> &mut dyn ReticleClassifier {
        &mut self.reticle
    }
}

fn build_test_harness(
    world_init: impl FnOnce(&mut SimWorld),
) -> (
    TaskContext,
    Arc<MockInputController>,
    Arc<MockClock>,
    Arc<StopSignal>,
    Arc<Mutex<SimWorld>>,
    TempDirGuard,
) {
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
    let stop = Arc::new(StopSignal::new());
    let world = Arc::new(Mutex::new(SimWorld::new(
        Arc::clone(&clock),
        Arc::clone(&input),
        Arc::clone(&stop),
    )));
    {
        let mut w = world.lock().unwrap();
        world_init(&mut w);
    }
    let frames: Arc<dyn FrameSource> = Arc::new(ReactiveFrameSource {
        world: Arc::clone(&world),
        clock: Arc::clone(&clock),
        closed: AtomicBool::new(false),
    });
    let tmp = make_temp_dir("diag");
    let diag = Arc::new(DiagnosticWriter::with_defaults(tmp.0.clone()));
    let ctx = TaskContext::new(
        1,
        frames,
        Arc::clone(&input) as Arc<dyn InputController>,
        Arc::clone(&stop),
        Arc::clone(&clock) as Arc<dyn Clock>,
        diag,
        None,
    );
    (ctx, input, clock, stop, world, tmp)
}

#[test]
fn pond_e2e_closed_loop_equip_patrol_approach_cast_bite_reel_red_release_dialogue_max_catches() {
    let (ctx, input, _clock, _stop, world, _tmp) = build_test_harness(|w| {
        w.stage = SimStage::NeedEquipRod;
        w.reticle_xy = RefPoint::new(502, 390);
    });
    let mut backend = MockPondAiBackend::new(Arc::clone(&world));
    let mut strategy = DirectFlickAimStrategy;
    let cfg = PondFishingConfig {
        max_catches: 1,
        no_catch_timeout_min: 5,
        patrol_mode: PondPatrolMode::Auto,
        route_mode: PondRouteMode::Loop,
        ..Default::default()
    };
    let mut rcfg = PondRuntimeConfig::from_pond_config(&cfg);
    rcfg.pitch.steps = 3;
    rcfg.pitch.step_delay_ms = 10;
    rcfg.pitch.settle_ms = 20;
    rcfg.rod.wheel_open_wait_ms = 20;
    rcfg.rod.wheel_nudge_settle_ms = 20;
    rcfg.rod.release_settle_ms = 20;
    rcfg.cast.initial_appear_wait_ms = 20;
    rcfg.cast.step_settle_ms = 20;
    rcfg.cast.timeout_ms = 1_500;
    rcfg.cast.tolerance_px = 40.0;
    rcfg.cast.initial_hint = Some(RefPoint::new(502, 390));
    rcfg.wait_bite.timeout_ms = 2_000;
    rcfg.wait_bite.poll_interval_ms = 10;
    rcfg.reel.timeout_ms = 2_000;
    rcfg.reel.poll_interval_ms = 10;
    rcfg.reel.red_cooldown_ms = 45;
    rcfg.reel.dialogue.timeout_ms = 1_500;
    rcfg.reel.dialogue.advance_settle_ms = 20;
    rcfg.reel.dialogue.clear_confirm_ms = 20;
    rcfg.max_patrol_ticks = Some(6);
    rcfg.save_safety_diagnostics = false;

    let cal_tmp = make_temp_dir("cal_e2e");
    let cal_path = cal_tmp.0.join("fishing_calibration.json");
    let store = CalibrationStore::new(CalibrationStoreMode::ReadWrite(cal_path.clone()));

    let summary = run_pond_fishing_with_backend(
        &cfg,
        &ctx,
        &mut backend,
        &mut strategy,
        store,
        &rcfg,
    )
    .expect("e2e pond fishing must complete cleanly");

    assert_eq!(summary.core.stats.catches, 1);
    assert_eq!(summary.core.stats.casts, 1);
    assert_eq!(
        summary.core.stop_trigger,
        Some(FishingStopTrigger::MaxCatches(1))
    );
    assert!(summary.core.stats.red_line_releases >= 1, "expected Q5 red-line fast release");
    assert!(summary.core.stats.dialogues_dismissed >= 1, "expected zero-OCR dialogue dismissal");
    assert!(summary.approach_attempts >= 1, "expected shore approach before casting");
    assert!(summary.phases_visited.contains(&PondPhase::Patrol));
    assert!(summary.phases_visited.contains(&PondPhase::Approach));
    assert!(summary.phases_visited.contains(&PondPhase::Aim));
    assert!(summary.phases_visited.contains(&PondPhase::WaitBite));
    assert!(summary.phases_visited.contains(&PondPhase::Reel));
    assert!(
        cal_path.is_file(),
        "ReadWrite calibration store should persist fishing_calibration.json in temp dir"
    );
    assert!(
        !PathBuf::from("fishing_calibration.json").exists(),
        "must NEVER leak fishing_calibration.json into repository working directory"
    );
    assert!(
        input.held_inputs().is_empty(),
        "all WASD and mouse inputs must be released on exit"
    );
    assert_walk_only_and_zero_move_abs(&input.recorded());
}

#[test]
fn pond_approach_detects_airwall_records_skip_zone_and_returns_cleanly() {
    let (ctx, input, _clock, _stop, world, _tmp) = build_test_harness(|w| {
        w.stage = SimStage::FishFarFromShore;
        w.airwall_mode = true; // Zero visual motion on every approach step!
    });
    let mut backend = MockPondAiBackend::new(Arc::clone(&world));
    let mut strategy = DirectFlickAimStrategy;
    let cfg = PondFishingConfig {
        max_catches: 1,
        no_catch_timeout_min: 5,
        ..Default::default()
    };
    let mut rcfg = PondRuntimeConfig::from_pond_config(&cfg);
    rcfg.pitch.steps = 1;
    rcfg.pitch.step_delay_ms = 0;
    rcfg.pitch.settle_ms = 0;
    rcfg.max_approach_pulses = 4;
    rcfg.airwall_confirm_streak = 2;
    rcfg.max_patrol_ticks = Some(1);
    rcfg.save_safety_diagnostics = false;

    let summary = run_pond_fishing_with_backend(
        &cfg,
        &ctx,
        &mut backend,
        &mut strategy,
        CalibrationStore::memory_only(),
        &rcfg,
    )
    .expect("airwall test run finishes cleanly");

    assert!(
        summary.airwall_aborts >= 1,
        "air-wall zero visual motion must abort shore approach"
    );
    assert!(
        summary.skip_zones_recorded >= 1,
        "unready fish blocked by air wall must be recorded into SkipZoneTracker"
    );
    assert!(input.held_inputs().is_empty());
    assert_walk_only_and_zero_move_abs(&input.recorded());
}

#[test]
fn pond_approach_moves_toward_shore_and_returns_in_reverse_after_cancel() {
    struct AlwaysCancelStrategy;
    impl PondAimStrategy for AlwaysCancelStrategy {
        fn aim_and_cast(
            &mut self,
            _ctx: &TaskContext,
            _vision: &FishingVision,
            _stamina: &StaminaVision,
            guard: &mut FishingStopGuard,
            _classifier: &mut dyn ReticleClassifier,
            _tracker: &mut AdaptiveFlickTracker,
            _target: &FishDetection,
            _seg: &InlandSegResult,
            _cast_cfg: &FlickCastConfig,
        ) -> Result<FlickCastOutcome, RuntimeError> {
            guard.note_cancelled();
            Ok(FlickCastOutcome::Cancelled {
                reason: crate::tasks::fishing::FlickCancelReason::OutOfRangeRed,
                on_red: true,
                steps: 1,
            })
        }
    }

    let (ctx, input, _clock, _stop, world, _tmp) = build_test_harness(|w| {
        w.stage = SimStage::FishFarFromShore;
        w.airwall_mode = false;
    });
    let mut backend = MockPondAiBackend::new(Arc::clone(&world));
    let mut strategy = AlwaysCancelStrategy;
    let cfg = PondFishingConfig {
        max_catches: 1,
        no_catch_timeout_min: 5,
        ..Default::default()
    };
    let mut rcfg = PondRuntimeConfig::from_pond_config(&cfg);
    rcfg.pitch.steps = 1;
    rcfg.pitch.step_delay_ms = 0;
    rcfg.pitch.settle_ms = 0;
    rcfg.max_approach_pulses = 3;
    rcfg.max_patrol_ticks = Some(1);
    rcfg.save_safety_diagnostics = false;

    let summary = run_pond_fishing_with_backend(
        &cfg,
        &ctx,
        &mut backend,
        &mut strategy,
        CalibrationStore::memory_only(),
        &rcfg,
    )
    .expect("cancelled cast with return-to-route should finish cleanly");

    assert!(summary.approach_attempts >= 1);
    assert!(summary.return_steps >= 1, "expected reverse return walk back to white line");
    assert!(summary.skip_zones_recorded >= 1, "cancelled red cast must record skip zone");
    let recorded = input.recorded();
    assert!(
        recorded_key_down_count(&recorded, LogicalKey::MoveLeft) > 0,
        "approach should walk left toward pond"
    );
    assert!(
        recorded_key_down_count(&recorded, LogicalKey::MoveRight) > 0,
        "return should walk right back to white line"
    );
    assert!(input.held_inputs().is_empty());
    assert_walk_only_and_zero_move_abs(&recorded);
}

#[test]
fn pond_stamina_exhaustion_triggers_safety_stop_and_releases_all_inputs() {
    let (ctx, input, _clock, _stop, world, _tmp) = build_test_harness(|w| {
        w.stage = SimStage::PatrolClear;
        w.stamina_fail_after_step = true;
    });
    let mut backend = MockPondAiBackend::new(Arc::clone(&world));
    let mut strategy = DirectFlickAimStrategy;
    let cfg = PondFishingConfig {
        max_catches: 5,
        no_catch_timeout_min: 5,
        ..Default::default()
    };
    let mut rcfg = PondRuntimeConfig::from_pond_config(&cfg);
    rcfg.pitch.steps = 1;
    rcfg.pitch.step_delay_ms = 0;
    rcfg.pitch.settle_ms = 0;
    rcfg.save_safety_diagnostics = false;

    let err = run_pond_fishing_with_backend(
        &cfg,
        &ctx,
        &mut backend,
        &mut strategy,
        CalibrationStore::memory_only(),
        &rcfg,
    )
    .expect_err("low stamina toast must trigger SafetyStop");

    assert!(
        matches!(err, RuntimeError::SafetyStop { ref code, .. } if code.starts_with("stamina_")),
        "expected stamina SafetyStop, got {err:?}"
    );
    assert!(input.held_inputs().is_empty());
    assert_walk_only_and_zero_move_abs(&input.recorded());
}

#[test]
fn pond_no_catch_timeout_stops_gracefully_with_zero_stuck_keys() {
    let (ctx, input, _clock, _stop, world, _tmp) = build_test_harness(|w| {
        w.stage = SimStage::PatrolClear;
        w.never_spawn_fish = true;
    });
    let mut backend = MockPondAiBackend::new(Arc::clone(&world));
    let mut strategy = DirectFlickAimStrategy;
    let cfg = PondFishingConfig {
        max_catches: 0,
        max_duration_min: 0,
        no_catch_timeout_min: 1,
        ..Default::default()
    };
    let mut rcfg = PondRuntimeConfig::from_pond_config(&cfg);
    rcfg.pitch.steps = 1;
    rcfg.pitch.step_delay_ms = 0;
    rcfg.pitch.settle_ms = 0;
    // Large simulated walk pulse advances MockClock fast without any real sleeping.
    rcfg.patrol.walk_pulse_ms = 20_000;
    rcfg.save_safety_diagnostics = false;

    let summary = run_pond_fishing_with_backend(
        &cfg,
        &ctx,
        &mut backend,
        &mut strategy,
        CalibrationStore::memory_only(),
        &rcfg,
    )
    .expect("no-catch timeout must exit gracefully");

    assert_eq!(
        summary.core.stop_trigger,
        Some(FishingStopTrigger::NoCatchTimeoutMin(1))
    );
    assert!(input.held_inputs().is_empty());
    assert_walk_only_and_zero_move_abs(&input.recorded());
}

#[test]
fn pond_hotkey_estop_mid_patrol_immediately_releases_all_wasd_keys() {
    let (ctx, input, _clock, _stop, world, _tmp) = build_test_harness(|w| {
        w.stage = SimStage::PatrolClear;
        w.never_spawn_fish = true;
        w.hotkey_on_walk_step = Some(1);
    });
    let mut backend = MockPondAiBackend::new(Arc::clone(&world));
    let mut strategy = DirectFlickAimStrategy;
    let cfg = PondFishingConfig {
        max_catches: 5,
        no_catch_timeout_min: 5,
        ..Default::default()
    };
    let mut rcfg = PondRuntimeConfig::from_pond_config(&cfg);
    rcfg.pitch.steps = 1;
    rcfg.pitch.step_delay_ms = 0;
    rcfg.pitch.settle_ms = 0;
    rcfg.save_safety_diagnostics = false;

    let err = run_pond_fishing_with_backend(
        &cfg,
        &ctx,
        &mut backend,
        &mut strategy,
        CalibrationStore::memory_only(),
        &rcfg,
    )
    .expect_err("hotkey stop must return Stopped(Hotkey)");

    assert!(
        matches!(err, RuntimeError::Stopped(Some(StopReason::Hotkey))),
        "expected Stopped(Hotkey), got {err:?}"
    );
    assert!(
        input.held_inputs().is_empty(),
        "hotkey emergency stop must leave zero held WASD/mouse keys"
    );
    assert_walk_only_and_zero_move_abs(&input.recorded());
}

// ===========================================================================
// 5. `PondFishingConfig` Backward Compatibility & Fail-Closed Tests
// ===========================================================================

#[test]
fn pond_config_legacy_json_compat_unknown_field_rejection_and_unbounded_fail_closed() {
    // Legacy JSON without `patrol_mode` / `route_mode` / `target_quality` loads with defaults.
    let legacy = r#"{
        "intra_threads": 4,
        "inter_threads": 1,
        "use_directml": false,
        "max_catches": 20,
        "max_duration_min": 0,
        "no_catch_timeout_min": 5
    }"#;
    let parsed: PondFishingConfig =
        serde_json::from_str(legacy).expect("legacy pond JSON must deserialize");
    assert_eq!(parsed.max_catches, 20);
    assert_eq!(parsed.target_quality, TargetFishQuality::All);
    assert_eq!(parsed.patrol_mode, PondPatrolMode::Auto);
    assert_eq!(parsed.route_mode, PondRouteMode::Loop);
    assert!(parsed.validate_prestart().is_ok());

    // Explicit new fields deserialize cleanly.
    let modern = r#"{
        "patrol_mode": "water_edge",
        "route_mode": "turnaround",
        "target_quality": "gold_only"
    }"#;
    let parsed_modern: PondFishingConfig =
        serde_json::from_str(modern).expect("modern pond JSON must deserialize");
    assert_eq!(parsed_modern.patrol_mode, PondPatrolMode::WaterEdge);
    assert_eq!(parsed_modern.route_mode, PondRouteMode::Turnaround);
    assert_eq!(parsed_modern.target_quality, TargetFishQuality::GoldOnly);

    // Unknown field MUST be rejected (`deny_unknown_fields`).
    let bad = r#"{"patrol_mode": "auto", "enable_sprint": true}"#;
    assert!(serde_json::from_str::<PondFishingConfig>(bad).is_err());

    // Unbounded configuration MUST fail-closed before any OS/backend side effects.
    let unbounded = PondFishingConfig {
        max_catches: 0,
        max_duration_min: 0,
        no_catch_timeout_min: 0,
        ..Default::default()
    };
    assert!(unbounded.validate_prestart().is_err());
}

// ===========================================================================
// 6. Round 1 Regression Tests (R1–R9)
// ===========================================================================

#[test]
fn r1_return_to_patrol_shifts_skip_zone_across_roundtrip_exceeding_radius() {
    use std::sync::atomic::AtomicUsize;

    struct CountingCancelStrategy(Arc<AtomicUsize>);
    impl PondAimStrategy for CountingCancelStrategy {
        fn aim_and_cast(
            &mut self,
            _ctx: &TaskContext,
            _vision: &FishingVision,
            _stamina: &StaminaVision,
            guard: &mut FishingStopGuard,
            _classifier: &mut dyn ReticleClassifier,
            _tracker: &mut AdaptiveFlickTracker,
            _target: &FishDetection,
            _seg: &InlandSegResult,
            _cast_cfg: &FlickCastConfig,
        ) -> Result<FlickCastOutcome, RuntimeError> {
            self.0.fetch_add(1, Ordering::SeqCst);
            guard.note_cancelled();
            Ok(FlickCastOutcome::Cancelled {
                reason: crate::tasks::fishing::FlickCancelReason::OutOfRangeRed,
                on_red: true,
                steps: 1,
            })
        }
    }

    // Track exact left/right roundtrip displacement: 4 steps × 36 px = 144 px (> 110 px skip radius!).
    struct RoundTripWorld {
        clock: Arc<MockClock>,
        input: Arc<MockInputController>,
        seq: u64,
        last_frame: Option<Arc<Frame>>,
        left_steps: usize,
        right_steps: usize,
        shift_x: i32,
    }
    impl RoundTripWorld {
        fn render(&mut self) -> Arc<Frame> {
            self.seq += 1;
            let rec = self.input.recorded();
            let l = recorded_key_down_count(&rec, LogicalKey::MoveLeft);
            let r = recorded_key_down_count(&rec, LogicalKey::MoveRight);
            if l > self.left_steps {
                self.shift_x += ((l - self.left_steps) as i32) * 60;
                self.left_steps = l;
            }
            if r > self.right_steps {
                self.shift_x -= ((r - self.right_steps) as i32) * 60;
                self.right_steps = r;
            }
            let mut img = textured_scene(self.shift_x, 0);
            draw_tool_tab(&mut img);
            draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
            let f = Arc::new(Frame {
                seq: self.seq,
                captured_at: self.clock.now(),
                captured_at_reliable: true,
                system_relative_time_100ns: Some((self.seq as i64) * 333_333),
                geometry_epoch: 1,
                width: REF_WIDTH,
                height: REF_HEIGHT,
                bgr: img.data().to_vec(),
            });
            self.last_frame = Some(Arc::clone(&f));
            f
        }
    }
    struct RoundTripFrames {
        world: Arc<Mutex<RoundTripWorld>>,
        clock: Arc<MockClock>,
    }
    impl FrameSource for RoundTripFrames {
        fn latest_frame(&self) -> Option<Arc<Frame>> {
            let mut w = self.world.lock().unwrap();
            if let Some(ref f) = w.last_frame {
                return Some(Arc::clone(f));
            }
            Some(w.render())
        }
        fn wait_frame_after_seq(&self, _: u64, _: Duration) -> Result<Arc<Frame>, PlatformError> {
            self.clock.advance(Duration::from_millis(25));
            Ok(self.world.lock().unwrap().render())
        }
        fn capture_fresh_after(&self, after: Instant, _: Duration) -> Result<Arc<Frame>, PlatformError> {
            if self.clock.now() <= after {
                self.clock
                    .advance(after.saturating_duration_since(self.clock.now()) + Duration::from_millis(5));
            }
            Ok(self.world.lock().unwrap().render())
        }
        fn close(&self) {}
    }
    struct DummyReticle;
    impl ReticleClassifier for DummyReticle {
        fn classify(&mut self, _: &BgrImage, _: i32, _: i32) -> Result<ReticleClassification, VisionError> {
            Ok(ReticleClassification {
                label: ReticleClass::Red,
                confidence: 0.95,
                probs: [0.01, 0.02, 0.02, 0.95],
            })
        }
    }
    struct RoundTripBackend {
        world: Arc<Mutex<RoundTripWorld>>,
        reticle: DummyReticle,
    }
    impl PondAiBackend for RoundTripBackend {
        fn segment_inland(&mut self, _: &BgrImage) -> Result<InlandSegResult, VisionError> {
            let shift_x = self.world.lock().unwrap().shift_x;
            let mut wl = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
            let mut water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
            // White line starts at x = 640 and moves right as player walks left.
            let line_x = (640 + shift_x).clamp(300, 1000) as u32;
            fill_mask_rect(&mut wl, line_x.saturating_sub(6), 120, line_x + 6, 640);
            // Shoreline starts at x = 480 (160 px <= 180 px peninsula limit; 2 steps of 60 px = 120 px > 110 px skip radius!).
            let shore_x = (480 + shift_x).clamp(200, 610) as u32;
            fill_mask_rect(&mut water, 80, 140, shore_x, 620);
            Ok(make_seg(wl, water))
        }
        fn detect_fish(&mut self, _: &BgrImage, _: &FishDetOptions<'_>) -> Result<Vec<FishDetection>, VisionError> {
            let shift_x = self.world.lock().unwrap().shift_x;
            // Same fish world-locked at base (350, 390): after +120 px approach -> (470, 390); after -120 px return -> (350, 390).
            Ok(vec![make_fish((350 + shift_x) as f64, 390.0, false)])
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
    let stop = Arc::new(StopSignal::new());
    let world = Arc::new(Mutex::new(RoundTripWorld {
        clock: Arc::clone(&clock),
        input: Arc::clone(&input),
        seq: 0,
        last_frame: None,
        left_steps: 0,
        right_steps: 0,
        shift_x: 0,
    }));
    let frames: Arc<dyn FrameSource> = Arc::new(RoundTripFrames {
        world: Arc::clone(&world),
        clock: Arc::clone(&clock),
    });
    let tmp = make_temp_dir("r1_skip_shift");
    let ctx = TaskContext::new(
        1,
        frames,
        Arc::clone(&input) as Arc<dyn InputController>,
        stop,
        Arc::clone(&clock) as Arc<dyn Clock>,
        Arc::new(DiagnosticWriter::with_defaults(tmp.0.clone())),
        None,
    );

    let aim_calls = Arc::new(AtomicUsize::new(0));
    let mut backend = RoundTripBackend {
        world: Arc::clone(&world),
        reticle: DummyReticle,
    };
    let mut strategy = CountingCancelStrategy(Arc::clone(&aim_calls));
    let cfg = PondFishingConfig {
        max_catches: 1,
        no_catch_timeout_min: 5,
        ..Default::default()
    };
    let mut rcfg = PondRuntimeConfig::from_pond_config(&cfg);
    rcfg.pitch.steps = 1;
    rcfg.pitch.step_delay_ms = 0;
    rcfg.pitch.settle_ms = 0;
    rcfg.max_approach_pulses = 4;
    rcfg.max_approach_displacement_px = 200.0;
    rcfg.max_patrol_ticks = Some(2);
    rcfg.save_safety_diagnostics = false;

    let summary = run_pond_fishing_with_backend(
        &cfg,
        &ctx,
        &mut backend,
        &mut strategy,
        CalibrationStore::memory_only(),
        &rcfg,
    )
    .expect("R1 roundtrip should complete cleanly");

    assert_eq!(
        aim_calls.load(Ordering::SeqCst),
        1,
        "R1: skip zone shifted during return must suppress the exact same fish at (350,390)"
    );
    assert!(summary.return_steps >= 2, "expected full multi-step return back to white line");
    assert_walk_only_and_zero_move_abs(&input.recorded());
}

#[test]
fn r2_failed_rod_retract_aborts_before_return_movement() {
    struct StuckCastStrategy;
    impl PondAimStrategy for StuckCastStrategy {
        fn aim_and_cast(
            &mut self,
            _ctx: &TaskContext,
            _vision: &FishingVision,
            _stamina: &StaminaVision,
            guard: &mut FishingStopGuard,
            _classifier: &mut dyn ReticleClassifier,
            _tracker: &mut AdaptiveFlickTracker,
            _target: &FishDetection,
            _seg: &InlandSegResult,
            _cast_cfg: &FlickCastConfig,
        ) -> Result<FlickCastOutcome, RuntimeError> {
            guard.note_cast();
            Ok(FlickCastOutcome::CastReleased {
                drop_xy: RefPoint::new(500, 390),
                steps: 1,
                calibration_saved: false,
            })
        }
    }

    struct StuckRodWorld {
        clock: Arc<MockClock>,
        input: Arc<MockInputController>,
        seq: u64,
        last_frame: Option<Arc<Frame>>,
        left_steps: usize,
        shift_x: i32,
        cast_started: Arc<AtomicBool>,
    }
    impl StuckRodWorld {
        fn render(&mut self) -> Arc<Frame> {
            self.seq += 1;
            let rec = self.input.recorded();
            let l = recorded_key_down_count(&rec, LogicalKey::MoveLeft);
            if l > self.left_steps {
                self.shift_x += ((l - self.left_steps) as i32) * 36;
                self.left_steps = l;
            }
            let mut img = textured_scene(self.shift_x, 0);
            if self.cast_started.load(Ordering::SeqCst) {
                // Permanently stuck in active cast state (never returns to idle HUD on retract!).
                draw_white_rod_icon(&mut img, ROD_ACTION_ACTIVE_ROI);
            } else {
                draw_tool_tab(&mut img);
                draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
            }
            let f = Arc::new(Frame {
                seq: self.seq,
                captured_at: self.clock.now(),
                captured_at_reliable: true,
                system_relative_time_100ns: Some((self.seq as i64) * 333_333),
                geometry_epoch: 1,
                width: REF_WIDTH,
                height: REF_HEIGHT,
                bgr: img.data().to_vec(),
            });
            self.last_frame = Some(Arc::clone(&f));
            f
        }
    }
    struct StuckFrames {
        world: Arc<Mutex<StuckRodWorld>>,
        clock: Arc<MockClock>,
    }
    impl FrameSource for StuckFrames {
        fn latest_frame(&self) -> Option<Arc<Frame>> {
            let mut w = self.world.lock().unwrap();
            if let Some(ref f) = w.last_frame {
                return Some(Arc::clone(f));
            }
            Some(w.render())
        }
        fn wait_frame_after_seq(&self, _: u64, _: Duration) -> Result<Arc<Frame>, PlatformError> {
            self.clock.advance(Duration::from_millis(60));
            Ok(self.world.lock().unwrap().render())
        }
        fn capture_fresh_after(&self, after: Instant, _: Duration) -> Result<Arc<Frame>, PlatformError> {
            if self.clock.now() <= after {
                self.clock
                    .advance(after.saturating_duration_since(self.clock.now()) + Duration::from_millis(5));
            }
            Ok(self.world.lock().unwrap().render())
        }
        fn close(&self) {}
    }
    struct FlaggingCastStrategy {
        flag: Arc<AtomicBool>,
        inner: StuckCastStrategy,
    }
    impl PondAimStrategy for FlaggingCastStrategy {
        fn aim_and_cast(
            &mut self,
            ctx: &TaskContext,
            vision: &FishingVision,
            stamina: &StaminaVision,
            guard: &mut FishingStopGuard,
            classifier: &mut dyn ReticleClassifier,
            tracker: &mut AdaptiveFlickTracker,
            target: &FishDetection,
            seg: &InlandSegResult,
            cast_cfg: &FlickCastConfig,
        ) -> Result<FlickCastOutcome, RuntimeError> {
            self.flag.store(true, Ordering::SeqCst);
            self.inner
                .aim_and_cast(ctx, vision, stamina, guard, classifier, tracker, target, seg, cast_cfg)
        }
    }
    struct DummyReticle;
    impl ReticleClassifier for DummyReticle {
        fn classify(&mut self, _: &BgrImage, _: i32, _: i32) -> Result<ReticleClassification, VisionError> {
            Ok(ReticleClassification {
                label: ReticleClass::Solid,
                confidence: 0.9,
                probs: [0.02, 0.04, 0.90, 0.04],
            })
        }
    }
    struct StuckBackend {
        world: Arc<Mutex<StuckRodWorld>>,
        reticle: DummyReticle,
    }
    impl PondAiBackend for StuckBackend {
        fn segment_inland(&mut self, _: &BgrImage) -> Result<InlandSegResult, VisionError> {
            let shift_x = self.world.lock().unwrap().shift_x;
            let mut wl = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
            let mut water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
            let line_x = (640 + shift_x) as u32;
            fill_mask_rect(&mut wl, line_x.saturating_sub(6), 120, line_x + 6, 640);
            let shore_x = (500 + shift_x).min(580) as u32;
            fill_mask_rect(&mut water, 120, 140, shore_x, 620);
            Ok(make_seg(wl, water))
        }
        fn detect_fish(&mut self, _: &BgrImage, _: &FishDetOptions<'_>) -> Result<Vec<FishDetection>, VisionError> {
            let shift_x = self.world.lock().unwrap().shift_x;
            Ok(vec![make_fish((450 + shift_x) as f64, 390.0, false)])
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
    let cast_started = Arc::new(AtomicBool::new(false));
    let world = Arc::new(Mutex::new(StuckRodWorld {
        clock: Arc::clone(&clock),
        input: Arc::clone(&input),
        seq: 0,
        last_frame: None,
        left_steps: 0,
        shift_x: 0,
        cast_started: Arc::clone(&cast_started),
    }));
    let frames: Arc<dyn FrameSource> = Arc::new(StuckFrames {
        world: Arc::clone(&world),
        clock: Arc::clone(&clock),
    });
    let tmp = make_temp_dir("r2_retract_fail");
    let ctx = TaskContext::new(
        1,
        frames,
        Arc::clone(&input) as Arc<dyn InputController>,
        Arc::new(StopSignal::new()),
        Arc::clone(&clock) as Arc<dyn Clock>,
        Arc::new(DiagnosticWriter::with_defaults(tmp.0.clone())),
        None,
    );

    let mut backend = StuckBackend {
        world: Arc::clone(&world),
        reticle: DummyReticle,
    };
    let mut strategy = FlaggingCastStrategy {
        flag: cast_started,
        inner: StuckCastStrategy,
    };
    let cfg = PondFishingConfig {
        max_catches: 1,
        no_catch_timeout_min: 5,
        ..Default::default()
    };
    let mut rcfg = PondRuntimeConfig::from_pond_config(&cfg);
    rcfg.pitch.steps = 1;
    rcfg.pitch.step_delay_ms = 0;
    rcfg.pitch.settle_ms = 0;
    rcfg.wait_bite.timeout_ms = 120;
    rcfg.wait_bite.poll_interval_ms = 20;
    rcfg.wait_bite.retract_timeout_ms = 200;
    rcfg.wait_bite.retract_retries = 1;
    rcfg.rod.retract_timeout_ms = 200;
    rcfg.rod.retract_retries = 1;
    rcfg.save_safety_diagnostics = false;

    let err = run_pond_fishing_with_backend(
        &cfg,
        &ctx,
        &mut backend,
        &mut strategy,
        CalibrationStore::memory_only(),
        &rcfg,
    )
    .expect_err("R2: repeated retract failure must return an explicit error");

    assert!(
        err.to_string().contains("idle fishing rod"),
        "expected clear idle-rod recovery failure error, got: {err}"
    );
    let rec = input.recorded();
    assert!(
        recorded_key_down_count(&rec, LogicalKey::MoveLeft) >= 1,
        "should have approached left before casting"
    );
    assert_eq!(
        recorded_key_down_count(&rec, LogicalKey::MoveRight),
        0,
        "R2: must NOT emit return movement keys after failed rod retraction"
    );
    assert!(input.held_inputs().is_empty());
    assert_walk_only_and_zero_move_abs(&rec);
}

#[test]
fn r3_calibration_path_conflict_rejects_same_and_case_insensitive_config() {
    use crate::runtime::config::{paths_conflict_for_calibration, AssetPaths};
    use std::path::Path;

    assert!(paths_conflict_for_calibration(
        Path::new("fishing_calibration.json"),
        Path::new("fishing_calibration.json")
    ));
    assert!(paths_conflict_for_calibration(
        Path::new("./FISHING_CALIBRATION.JSON"),
        Path::new("fishing_calibration.json")
    ));
    assert!(paths_conflict_for_calibration(
        Path::new("cfg/sub/../Fishing_Calibration.Json"),
        Path::new("cfg/fishing_calibration.json")
    ));
    assert!(!paths_conflict_for_calibration(
        Path::new("petit-kit.json"),
        Path::new("fishing_calibration.json")
    ));

    let err = AssetPaths::default()
        .try_with_config_path(Path::new("FISHING_CALIBRATION.JSON"))
        .expect_err("case-insensitive collision with fishing_calibration.json must be rejected");
    assert!(err.to_string().contains("conflicts with fishing calibration path"));

    let ok = AssetPaths::default()
        .try_with_config_path(Path::new("cfg/petit-kit.json"))
        .expect("normal config path must succeed");
    assert_eq!(
        ok.calibration_path,
        Some(PathBuf::from("cfg/fishing_calibration.json"))
    );
}

#[test]
fn r4_turnaround_requires_visual_lock_after_min_yaw_and_never_commits_early() {
    struct TurnaroundWorld {
        clock: Arc<MockClock>,
        input: Arc<MockInputController>,
        seq: u64,
        last_frame: Option<Arc<Frame>>,
        cum_yaw_dx: i32,
        /// Cumulative `|yaw_dx|` required before the reverse white line rotates into view (`None` = never locks).
        lock_at_yaw_dx: Option<i32>,
    }
    impl TurnaroundWorld {
        fn sync_yaw(&mut self) {
            let total: i32 = self
                .input
                .recorded()
                .iter()
                .filter_map(|r| match r {
                    RecordedInput::Action(InputAction::MoveRel3d { dx, .. }) => Some(dx.abs()),
                    _ => None,
                })
                .sum();
            self.cum_yaw_dx = total;
        }
        fn render(&mut self) -> Arc<Frame> {
            self.seq += 1;
            self.sync_yaw();
            let mut img = textured_scene(0, 0);
            draw_tool_tab(&mut img);
            draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
            let f = Arc::new(Frame {
                seq: self.seq,
                captured_at: self.clock.now(),
                captured_at_reliable: true,
                system_relative_time_100ns: Some((self.seq as i64) * 333_333),
                geometry_epoch: 1,
                width: REF_WIDTH,
                height: REF_HEIGHT,
                bgr: img.data().to_vec(),
            });
            self.last_frame = Some(Arc::clone(&f));
            f
        }
    }
    struct TurnFrames {
        world: Arc<Mutex<TurnaroundWorld>>,
        clock: Arc<MockClock>,
    }
    impl FrameSource for TurnFrames {
        fn latest_frame(&self) -> Option<Arc<Frame>> {
            let mut w = self.world.lock().unwrap();
            if let Some(ref f) = w.last_frame {
                return Some(Arc::clone(f));
            }
            Some(w.render())
        }
        fn wait_frame_after_seq(&self, _: u64, _: Duration) -> Result<Arc<Frame>, PlatformError> {
            self.clock.advance(Duration::from_millis(25));
            Ok(self.world.lock().unwrap().render())
        }
        fn capture_fresh_after(&self, after: Instant, _: Duration) -> Result<Arc<Frame>, PlatformError> {
            if self.clock.now() <= after {
                self.clock
                    .advance(after.saturating_duration_since(self.clock.now()) + Duration::from_millis(5));
            }
            Ok(self.world.lock().unwrap().render())
        }
        fn close(&self) {}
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
    struct TurnBackend {
        world: Arc<Mutex<TurnaroundWorld>>,
        reticle: DummyReticle,
    }
    impl PondAiBackend for TurnBackend {
        fn segment_inland(&mut self, _: &BgrImage) -> Result<InlandSegResult, VisionError> {
            let mut w = self.world.lock().unwrap();
            w.sync_yaw();
            let mut wl = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
            let water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
            let locked = w.lock_at_yaw_dx.is_some_and(|thr| w.cum_yaw_dx >= thr);
            if locked {
                // Reverse white line locked straight ahead (`reach_px > 200`, `|bearing| ~ 0°`).
                fill_mask_rect(&mut wl, 634, 140, 646, 440);
            } else {
                // Dead-end white line strictly behind player feet (`rear_px >= 650`).
                fill_mask_rect(&mut wl, 632, 470, 648, 680);
            }
            Ok(make_seg(wl, water))
        }
        fn detect_fish(&mut self, _: &BgrImage, _: &FishDetOptions<'_>) -> Result<Vec<FishDetection>, VisionError> {
            Ok(Vec::new())
        }
        fn reticle_classifier(&mut self) -> &mut dyn ReticleClassifier {
            &mut self.reticle
        }
    }

    // Subcase A: 5 dx/deg sensitivity -> reverse line appears only after >= 900 dx (180 deg).
    let run_case = |lock_at: Option<i32>| -> (PondRunSummary, i32) {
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
        let world = Arc::new(Mutex::new(TurnaroundWorld {
            clock: Arc::clone(&clock),
            input: Arc::clone(&input),
            seq: 0,
            last_frame: None,
            cum_yaw_dx: 0,
            lock_at_yaw_dx: lock_at,
        }));
        let frames: Arc<dyn FrameSource> = Arc::new(TurnFrames {
            world: Arc::clone(&world),
            clock: Arc::clone(&clock),
        });
        let tmp = make_temp_dir("r4_turnaround");
        let ctx = TaskContext::new(
            1,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(tmp.0.clone())),
            None,
        );
        let mut backend = TurnBackend {
            world: Arc::clone(&world),
            reticle: DummyReticle,
        };
        let mut strategy = DirectFlickAimStrategy;
        let cfg = PondFishingConfig {
            max_catches: 1,
            no_catch_timeout_min: 5,
            patrol_mode: PondPatrolMode::WhiteLine,
            route_mode: PondRouteMode::Turnaround,
            ..Default::default()
        };
        let mut rcfg = PondRuntimeConfig::from_pond_config(&cfg);
        rcfg.pitch.steps = 1;
        rcfg.pitch.step_delay_ms = 0;
        rcfg.pitch.settle_ms = 0;
        rcfg.patrol.dead_end_confirm_ticks = 1;
        rcfg.patrol.pivot_settle_ms = 10;
        rcfg.max_patrol_ticks = Some(2);
        rcfg.save_safety_diagnostics = false;

        let summary = run_pond_fishing_with_backend(
            &cfg,
            &ctx,
            &mut backend,
            &mut strategy,
            CalibrationStore::memory_only(),
            &rcfg,
        )
        .expect("turnaround test run succeeds");
        assert_walk_only_and_zero_move_abs(&input.recorded());
        let total_yaw = world.lock().unwrap().cum_yaw_dx;
        (summary, total_yaw)
    };

    let (ok_summary, ok_yaw) = run_case(Some(900));
    assert!(
        ok_yaw >= 900,
        "R4: turnaround must rotate at least TURNAROUND_MIN_DX (900), got {ok_yaw}"
    );
    assert_eq!(
        ok_summary.turnarounds, 1,
        "R4: turnaround must commit once reverse line visually locks"
    );

    let (fail_summary, fail_yaw) = run_case(None);
    assert!(
        fail_yaw >= 3_800,
        "R4: unconfirmed turnaround must sweep up to max budget before aborting, got {fail_yaw}"
    );
    assert!(
        fail_yaw <= 2 * 3_800,
        "R4: two unconfirmed turnaround ticks must never exceed 2 * max_total_dx (7600), got {fail_yaw}"
    );
    assert_eq!(
        fail_summary.turnarounds, 0,
        "R4: must NOT commit turnaround when reverse white line never locks"
    );

    // PR-9 (Group 3): Single unconfirmed turnaround with default budget (step_dx=180,
    // max_total_dx=3800) MUST clip the final step to remaining budget (20 dx) so total yaw
    // equals 3800 dx and NEVER overshoots to 3960 dx.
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
        let world = Arc::new(Mutex::new(TurnaroundWorld {
            clock: Arc::clone(&clock),
            input: Arc::clone(&input),
            seq: 0,
            last_frame: None,
            cum_yaw_dx: 0,
            lock_at_yaw_dx: None,
        }));
        let frames: Arc<dyn FrameSource> = Arc::new(TurnFrames {
            world: Arc::clone(&world),
            clock: Arc::clone(&clock),
        });
        let tmp = make_temp_dir("followup_pond_turnaround_clip");
        let ctx = TaskContext::new(
            1,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(tmp.0.clone())),
            None,
        );
        let mut backend = TurnBackend {
            world: Arc::clone(&world),
            reticle: DummyReticle,
        };
        let mut strategy = DirectFlickAimStrategy;
        let cfg = PondFishingConfig {
            max_catches: 1,
            no_catch_timeout_min: 5,
            patrol_mode: PondPatrolMode::WhiteLine,
            route_mode: PondRouteMode::Turnaround,
            ..Default::default()
        };
        let mut rcfg = PondRuntimeConfig::from_pond_config(&cfg);
        rcfg.pitch.steps = 1;
        rcfg.pitch.step_delay_ms = 0;
        rcfg.pitch.settle_ms = 0;
        rcfg.patrol.dead_end_confirm_ticks = 1;
        rcfg.patrol.pivot_settle_ms = 10;
        rcfg.max_patrol_ticks = Some(1);
        rcfg.save_safety_diagnostics = false;

        let summary = run_pond_fishing_with_backend(
            &cfg,
            &ctx,
            &mut backend,
            &mut strategy,
            CalibrationStore::memory_only(),
            &rcfg,
        )
        .expect("single turnaround budget clip run succeeds");
        assert_eq!(summary.turnarounds, 0);
        let yaw_steps: Vec<i32> = input
            .recorded()
            .iter()
            .filter_map(|r| match r {
                RecordedInput::Action(InputAction::MoveRel3d { dx, .. }) if *dx != 0 => {
                    Some(dx.abs())
                }
                _ => None,
            })
            .collect();
        let total_yaw: i32 = yaw_steps.iter().sum();
        assert_eq!(
            total_yaw,
            crate::tasks::pond::patrol::TURNAROUND_MAX_DX,
            "single pond turnaround must clip final step to exact default budget (3800), not overshoot to 3960; got {total_yaw} (steps={yaw_steps:?})"
        );
        assert!(
            total_yaw <= crate::tasks::pond::patrol::TURNAROUND_MAX_DX,
            "total yaw {total_yaw} must never exceed TURNAROUND_MAX_DX {}",
            crate::tasks::pond::patrol::TURNAROUND_MAX_DX
        );
        assert_eq!(
            yaw_steps.last().copied(),
            Some(20),
            "last yaw step under default 3800/180 budget must be clipped to 20 dx, got {yaw_steps:?}"
        );
    }
}

#[test]
fn r5_exhausted_approach_budget_rechecks_cast_readiness_and_skips_unready_fish() {
    // Fish remains unready at (310, 240) (`dist = 376 px`) even after 3 real moving approach pulses.
    let (ctx, input, _clock, _stop, world, _tmp) = build_test_harness(|w| {
        w.stage = SimStage::FishFarFromShore;
        w.airwall_mode = false;
    });
    struct UnreadyFishBackend {
        world: Arc<Mutex<SimWorld>>,
        reticle: MockReticleClassifier,
    }
    impl PondAiBackend for UnreadyFishBackend {
        fn segment_inland(&mut self, _: &BgrImage) -> Result<InlandSegResult, VisionError> {
            let shift_x = self.world.lock().unwrap().world_shift_x;
            let mut wl = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
            let mut water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
            let line_x = (640 + shift_x).clamp(300, 900) as u32;
            fill_mask_rect(&mut wl, line_x.saturating_sub(6), 120, line_x + 6, 640);
            let shore_x = (530 + shift_x).clamp(200, 590) as u32;
            fill_mask_rect(&mut water, 120, 140, shore_x, 620);
            Ok(make_seg(wl, water))
        }
        fn detect_fish(&mut self, _: &BgrImage, _: &FishDetOptions<'_>) -> Result<Vec<FishDetection>, VisionError> {
            // Stays outside cast-ready band (`cy = 240`, `dist = 376 > 335`) on every frame!
            Ok(vec![make_fish(310.0, 240.0, false)])
        }
        fn reticle_classifier(&mut self) -> &mut dyn ReticleClassifier {
            &mut self.reticle
        }
    }

    let mut backend = UnreadyFishBackend {
        reticle: MockReticleClassifier {
            world: Arc::clone(&world),
        },
        world: Arc::clone(&world),
    };
    let mut strategy = DirectFlickAimStrategy;
    let cfg = PondFishingConfig {
        max_catches: 1,
        no_catch_timeout_min: 5,
        ..Default::default()
    };
    let mut rcfg = PondRuntimeConfig::from_pond_config(&cfg);
    rcfg.pitch.steps = 1;
    rcfg.pitch.step_delay_ms = 0;
    rcfg.pitch.settle_ms = 0;
    rcfg.max_approach_pulses = 3;
    rcfg.max_patrol_ticks = Some(1);
    rcfg.save_safety_diagnostics = false;

    let summary = run_pond_fishing_with_backend(
        &cfg,
        &ctx,
        &mut backend,
        &mut strategy,
        CalibrationStore::memory_only(),
        &rcfg,
    )
    .expect("R5 unready fish after budget exhaustion must exit cleanly");

    assert_eq!(summary.airwall_aborts, 0, "steps actually moved (>9 px), not airwall");
    assert_eq!(summary.core.stats.casts, 0, "R5: must NEVER blind-cast at an unready fish");
    assert!(
        !summary.phases_visited.contains(&PondPhase::Aim),
        "R5: must not enter Aim when fish remains unready after approach budget exhaustion"
    );
    assert!(
        summary.skip_zones_recorded >= 1,
        "R5: unready fish after budget exhaustion must be added to SkipZoneTracker"
    );
    assert!(summary.return_steps >= 1, "R5: must return to patrol route after abort");
    assert_walk_only_and_zero_move_abs(&input.recorded());
}

#[test]
fn r6_airwall_detects_perpendicular_slide_and_refreshes_vanished_fish_on_final_frame() {
    // Subcase A: Pressing `MoveLeft` causes ONLY vertical slide `(0, +24 px)` (zero projection
    // along expected `+X` ground shift) AND on the 2nd stalled frame the ready fish disappears!
    struct SlideWorld {
        clock: Arc<MockClock>,
        input: Arc<MockInputController>,
        seq: u64,
        last_frame: Option<Arc<Frame>>,
        left_steps: usize,
        shift_y: i32,
    }
    impl SlideWorld {
        fn render(&mut self) -> Arc<Frame> {
            self.seq += 1;
            let rec = self.input.recorded();
            let l = recorded_key_down_count(&rec, LogicalKey::MoveLeft);
            if l > self.left_steps {
                // Pure vertical slide `(0, +24)` while holding `MoveLeft`!
                self.shift_y += ((l - self.left_steps) as i32) * 24;
                self.left_steps = l;
            }
            let mut img = textured_scene(0, self.shift_y);
            draw_tool_tab(&mut img);
            draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
            let f = Arc::new(Frame {
                seq: self.seq,
                captured_at: self.clock.now(),
                captured_at_reliable: true,
                system_relative_time_100ns: Some((self.seq as i64) * 333_333),
                geometry_epoch: 1,
                width: REF_WIDTH,
                height: REF_HEIGHT,
                bgr: img.data().to_vec(),
            });
            self.last_frame = Some(Arc::clone(&f));
            f
        }
    }
    struct SlideFrames {
        world: Arc<Mutex<SlideWorld>>,
        clock: Arc<MockClock>,
    }
    impl FrameSource for SlideFrames {
        fn latest_frame(&self) -> Option<Arc<Frame>> {
            let mut w = self.world.lock().unwrap();
            if let Some(ref f) = w.last_frame {
                return Some(Arc::clone(f));
            }
            Some(w.render())
        }
        fn wait_frame_after_seq(&self, _: u64, _: Duration) -> Result<Arc<Frame>, PlatformError> {
            self.clock.advance(Duration::from_millis(25));
            Ok(self.world.lock().unwrap().render())
        }
        fn capture_fresh_after(&self, after: Instant, _: Duration) -> Result<Arc<Frame>, PlatformError> {
            if self.clock.now() <= after {
                self.clock
                    .advance(after.saturating_duration_since(self.clock.now()) + Duration::from_millis(5));
            }
            Ok(self.world.lock().unwrap().render())
        }
        fn close(&self) {}
    }
    struct DummyReticle;
    impl ReticleClassifier for DummyReticle {
        fn classify(&mut self, _: &BgrImage, _: i32, _: i32) -> Result<ReticleClassification, VisionError> {
            Ok(ReticleClassification {
                label: ReticleClass::Solid,
                confidence: 0.95,
                probs: [0.01, 0.02, 0.95, 0.02],
            })
        }
    }
    struct SlideBackend {
        world: Arc<Mutex<SlideWorld>>,
        reticle: DummyReticle,
    }
    impl PondAiBackend for SlideBackend {
        fn segment_inland(&mut self, _: &BgrImage) -> Result<InlandSegResult, VisionError> {
            let mut wl = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
            let mut water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
            fill_mask_rect(&mut wl, 634, 120, 646, 640);
            fill_mask_rect(&mut water, 120, 140, 480, 620);
            Ok(make_seg(wl, water))
        }
        fn detect_fish(&mut self, _: &BgrImage, _: &FishDetOptions<'_>) -> Result<Vec<FishDetection>, VisionError> {
            let left_steps = self.world.lock().unwrap().left_steps;
            if left_steps < 2 {
                // Ready fish present before & on 1st stalled pulse, vanishes on 2nd stalled pulse!
                Ok(vec![make_fish(450.0, 390.0, false)])
            } else {
                Ok(Vec::new())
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
    let world = Arc::new(Mutex::new(SlideWorld {
        clock: Arc::clone(&clock),
        input: Arc::clone(&input),
        seq: 0,
        last_frame: None,
        left_steps: 0,
        shift_y: 0,
    }));
    let frames: Arc<dyn FrameSource> = Arc::new(SlideFrames {
        world: Arc::clone(&world),
        clock: Arc::clone(&clock),
    });
    let tmp = make_temp_dir("r6_slide_vanish");
    let ctx = TaskContext::new(
        1,
        frames,
        Arc::clone(&input) as Arc<dyn InputController>,
        Arc::new(StopSignal::new()),
        Arc::clone(&clock) as Arc<dyn Clock>,
        Arc::new(DiagnosticWriter::with_defaults(tmp.0.clone())),
        None,
    );

    let mut backend = SlideBackend {
        world: Arc::clone(&world),
        reticle: DummyReticle,
    };
    let mut strategy = DirectFlickAimStrategy;
    let cfg = PondFishingConfig {
        max_catches: 1,
        no_catch_timeout_min: 5,
        ..Default::default()
    };
    let mut rcfg = PondRuntimeConfig::from_pond_config(&cfg);
    rcfg.pitch.steps = 1;
    rcfg.pitch.step_delay_ms = 0;
    rcfg.pitch.settle_ms = 0;
    rcfg.airwall_confirm_streak = 2;
    rcfg.max_approach_pulses = 4;
    rcfg.max_patrol_ticks = Some(1);
    rcfg.save_safety_diagnostics = false;

    let summary = run_pond_fishing_with_backend(
        &cfg,
        &ctx,
        &mut backend,
        &mut strategy,
        CalibrationStore::memory_only(),
        &rcfg,
    )
    .expect("R6 slide+vanish test must exit cleanly");

    let rec = input.recorded();
    assert!(
        summary.airwall_aborts >= 1,
        "R6: perpendicular slide (0, +24) while pressing MoveLeft must be detected as air wall"
    );
    assert_eq!(
        recorded_key_down_count(&rec, LogicalKey::MoveRight),
        0,
        "R6: stalled perpendicular slide must NOT be recorded as real MoveLeft progress requiring MoveRight return"
    );
    assert_eq!(
        summary.core.stats.casts, 0,
        "R6: fish vanished on final air-wall frame must NOT be cast at from stale previous frame"
    );
    assert!(
        !summary.phases_visited.contains(&PondPhase::Aim),
        "R6: must not enter Aim when final air-wall frame shows fish disappeared"
    );
    assert_walk_only_and_zero_move_abs(&rec);
}

#[test]
fn r7_return_after_slow_rod_reset_refreshes_stale_frame_past_intent_ttl() {
    // Approach 1 step left -> cast -> bite -> reel times out -> `reset_active_rod_with_guard`
    // waits `active_reset_wait_ms = 350 ms` (> DEFAULT_INTENT_TTL = 250 ms) while `latest_frame`
    // stays aged past 250 ms. Verify `return_to_patrol_route` refreshes a fresh frame and succeeds!
    struct QuickCastStrategy;
    impl PondAimStrategy for QuickCastStrategy {
        fn aim_and_cast(
            &mut self,
            _ctx: &TaskContext,
            _vision: &FishingVision,
            _stamina: &StaminaVision,
            guard: &mut FishingStopGuard,
            _classifier: &mut dyn ReticleClassifier,
            _tracker: &mut AdaptiveFlickTracker,
            _target: &FishDetection,
            _seg: &InlandSegResult,
            _cast_cfg: &FlickCastConfig,
        ) -> Result<FlickCastOutcome, RuntimeError> {
            guard.note_cast();
            Ok(FlickCastOutcome::CastReleased {
                drop_xy: RefPoint::new(500, 390),
                steps: 1,
                calibration_saved: false,
            })
        }
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum R7Stage {
        Approach,
        WaitBite,
        ReelTimeout,
        IdleAfterReset,
    }
    struct R7World {
        input: Arc<MockInputController>,
        seq: u64,
        last_frame: Option<Arc<Frame>>,
        stage: R7Stage,
        left_steps: usize,
        shift_x: i32,
        reset_started: bool,
    }
    impl R7World {
        fn render(&mut self, captured_at: Instant) -> Arc<Frame> {
            self.seq += 1;
            let rec = self.input.recorded();
            let held = self.input.held_inputs();
            let l = recorded_key_down_count(&rec, LogicalKey::MoveLeft);
            if l > self.left_steps {
                self.shift_x += ((l - self.left_steps) as i32) * 36;
                self.left_steps = l;
            }
            if self.stage == R7Stage::WaitBite && held.left_mouse {
                self.stage = R7Stage::ReelTimeout;
            } else if self.stage == R7Stage::ReelTimeout && !held.left_mouse {
                self.reset_started = true;
                self.stage = R7Stage::IdleAfterReset;
            }
            let mut img = textured_scene(self.shift_x, 0);
            match self.stage {
                R7Stage::Approach | R7Stage::IdleAfterReset => {
                    draw_tool_tab(&mut img);
                    draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                }
                R7Stage::WaitBite => {
                    draw_white_rod_icon(&mut img, ROD_ACTION_ACTIVE_ROI);
                    draw_bite(&mut img);
                }
                R7Stage::ReelTimeout => {
                    draw_white_rod_icon(&mut img, ROD_ACTION_ACTIVE_ROI);
                }
            }
            let f = Arc::new(Frame {
                seq: self.seq,
                captured_at,
                captured_at_reliable: true,
                system_relative_time_100ns: Some((self.seq as i64) * 333_333),
                geometry_epoch: 1,
                width: REF_WIDTH,
                height: REF_HEIGHT,
                bgr: img.data().to_vec(),
            });
            self.last_frame = Some(Arc::clone(&f));
            f
        }
    }
    struct R7Frames {
        world: Arc<Mutex<R7World>>,
        clock: Arc<MockClock>,
    }
    impl FrameSource for R7Frames {
        fn latest_frame(&self) -> Option<Arc<Frame>> {
            let mut w = self.world.lock().unwrap();
            if let Some(ref f) = w.last_frame {
                return Some(Arc::clone(f));
            }
            let now = self.clock.now();
            Some(w.render(now))
        }
        fn wait_frame_after_seq(&self, _: u64, _: Duration) -> Result<Arc<Frame>, PlatformError> {
            self.clock.advance(Duration::from_millis(60));
            let now = self.clock.now();
            Ok(self.world.lock().unwrap().render(now))
        }
        fn capture_fresh_after(&self, after: Instant, _: Duration) -> Result<Arc<Frame>, PlatformError> {
            if self.clock.now() <= after {
                self.clock
                    .advance(after.saturating_duration_since(self.clock.now()) + Duration::from_millis(5));
            }
            let now = self.clock.now();
            Ok(self.world.lock().unwrap().render(now))
        }
        fn close(&self) {}
    }
    struct R7Cast {
        world: Arc<Mutex<R7World>>,
    }
    impl PondAimStrategy for R7Cast {
        fn aim_and_cast(
            &mut self,
            ctx: &TaskContext,
            vision: &FishingVision,
            stamina: &StaminaVision,
            guard: &mut FishingStopGuard,
            classifier: &mut dyn ReticleClassifier,
            tracker: &mut AdaptiveFlickTracker,
            target: &FishDetection,
            seg: &InlandSegResult,
            cast_cfg: &FlickCastConfig,
        ) -> Result<FlickCastOutcome, RuntimeError> {
            self.world.lock().unwrap().stage = R7Stage::WaitBite;
            QuickCastStrategy.aim_and_cast(
                ctx, vision, stamina, guard, classifier, tracker, target, seg, cast_cfg,
            )
        }
    }
    struct DummyReticle;
    impl ReticleClassifier for DummyReticle {
        fn classify(&mut self, _: &BgrImage, _: i32, _: i32) -> Result<ReticleClassification, VisionError> {
            Ok(ReticleClassification {
                label: ReticleClass::Solid,
                confidence: 0.9,
                probs: [0.02, 0.04, 0.90, 0.04],
            })
        }
    }
    struct R7Backend {
        world: Arc<Mutex<R7World>>,
        reticle: DummyReticle,
    }
    impl PondAiBackend for R7Backend {
        fn segment_inland(&mut self, _: &BgrImage) -> Result<InlandSegResult, VisionError> {
            let shift_x = self.world.lock().unwrap().shift_x;
            let mut wl = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
            let mut water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
            let line_x = (640 + shift_x) as u32;
            fill_mask_rect(&mut wl, line_x.saturating_sub(6), 120, line_x + 6, 640);
            let shore_x = (500 + shift_x).min(580) as u32;
            fill_mask_rect(&mut water, 120, 140, shore_x, 620);
            Ok(make_seg(wl, water))
        }
        fn detect_fish(&mut self, _: &BgrImage, _: &FishDetOptions<'_>) -> Result<Vec<FishDetection>, VisionError> {
            let w = self.world.lock().unwrap();
            if w.stage == R7Stage::Approach {
                Ok(vec![make_fish((450 + w.shift_x) as f64, 390.0, false)])
            } else {
                Ok(Vec::new())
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
    let world = Arc::new(Mutex::new(R7World {
        input: Arc::clone(&input),
        seq: 0,
        last_frame: None,
        stage: R7Stage::Approach,
        left_steps: 0,
        shift_x: 0,
        reset_started: false,
    }));
    let frames: Arc<dyn FrameSource> = Arc::new(R7Frames {
        world: Arc::clone(&world),
        clock: Arc::clone(&clock),
    });
    let tmp = make_temp_dir("r7_fresh_return");
    let ctx = TaskContext::new(
        1,
        frames,
        Arc::clone(&input) as Arc<dyn InputController>,
        Arc::new(StopSignal::new()),
        Arc::clone(&clock) as Arc<dyn Clock>,
        Arc::new(DiagnosticWriter::with_defaults(tmp.0.clone())),
        None,
    );

    let mut backend = R7Backend {
        world: Arc::clone(&world),
        reticle: DummyReticle,
    };
    let mut strategy = R7Cast {
        world: Arc::clone(&world),
    };
    let cfg = PondFishingConfig {
        max_catches: 1,
        no_catch_timeout_min: 5,
        ..Default::default()
    };
    let mut rcfg = PondRuntimeConfig::from_pond_config(&cfg);
    rcfg.pitch.steps = 1;
    rcfg.pitch.step_delay_ms = 0;
    rcfg.pitch.settle_ms = 0;
    rcfg.reel.timeout_ms = 120;
    rcfg.reel.poll_interval_ms = 20;
    rcfg.rod.active_reset_wait_ms = 350; // > DEFAULT_INTENT_TTL (250 ms)
    rcfg.max_patrol_ticks = Some(1);
    rcfg.save_safety_diagnostics = false;

    let summary = run_pond_fishing_with_backend(
        &cfg,
        &ctx,
        &mut backend,
        &mut strategy,
        CalibrationStore::memory_only(),
        &rcfg,
    )
    .expect("R7: return after 350 ms rod reset must refresh frame and NOT expire intent");

    assert!(world.lock().unwrap().reset_started);
    assert!(
        summary.return_steps >= 1,
        "R7: reverse return step must succeed with refreshed frame"
    );
    assert_walk_only_and_zero_move_abs(&input.recorded());
}

#[test]
fn r8_bank_aware_rejects_isolated_water_speck_and_allows_real_sloping_shore() {
    let player_xy = (640.0, 450.0);
    let fish = make_fish(490.0, 450.0, false); // 150 px <= 180 px limit

    // 1. Negative: isolated 5×5 water segmentation speck at fish center, dry everywhere else.
    let mut speck_water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    fill_mask_rect(&mut speck_water, 488, 448, 493, 453);
    assert!(
        bank_offset(&speck_water, REF_WIDTH, REF_HEIGHT, fish.cx, fish.cy).is_none(),
        "isolated speck must NOT produce a valid bank_offset"
    );
    assert!(
        is_fish_separated_by_land_barrier(
            &fish,
            Some(&speck_water),
            REF_WIDTH,
            REF_HEIGHT,
            player_xy,
            true
        ),
        "R8: isolated water speck must be conservatively rejected even with bank_aware=true"
    );

    // 2. Positive: real coherent shoreline extending to the left of x = 491 (`x in 340..492`,
    //    `y in 360..540`). The 32-point ray from (640,450) to (490,450) ends at t=0.96 (x=496, dry),
    //    fish center at (490,450) is wet on the sloping shore, and `bank_offset` points left (`dx < 0`).
    let mut shore_water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    fill_mask_rect(&mut shore_water, 340, 360, 492, 540);
    let offset = bank_offset(&shore_water, REF_WIDTH, REF_HEIGHT, fish.cx, fish.cy)
        .expect("real coherent shoreline must produce a valid bank_offset");
    assert!(
        offset.0 < 0,
        "bank_offset on left shoreline must point into water interior (dx < 0), got {offset:?}"
    );
    assert!(
        !is_fish_separated_by_land_barrier(
            &fish,
            Some(&shore_water),
            REF_WIDTH,
            REF_HEIGHT,
            player_xy,
            true
        ),
        "R8: fish on real sloping shoreline with aligned bank_offset must be allowed"
    );

    // 3. Negative (opposite direction): shoreline lies to the RIGHT of fish (between player and fish
    //    is dry, water interior is toward player rather than away from player) -> dot product < 0 -> rejected.
    let mut reversed_shore = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    // Place water strictly at x = 489..491? No, use a narrow coastal strip on the wrong side of (490,450)
    // by testing a fish at (490,450) with water strictly below/behind player side (x in 488..600 would hit ray).
    // Test bank_offset direction directly: water on right (`x in 490..620`) gives dx > 0, opposite to (fx-px) = -150.
    fill_mask_rect(&mut reversed_shore, 490, 360, 620, 540);
    let rev_off = bank_offset(&reversed_shore, REF_WIDTH, REF_HEIGHT, fish.cx, fish.cy);
    assert!(rev_off.is_some_and(|(dx, _)| dx > 0));
}

#[test]
fn r9_water_edge_recovery_turn_plan_does_not_truncate_return_steps() {
    // 1. Direct planner check: locked water side (-1) with no attachable forward strip produces
    //    a recovery turn plan (`found=true`, `dist_to_line_px=0`, `is_recovery_turn=true`,
    //    `has_attached_route() == false`).
    let mut far_water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    fill_mask_rect(&mut far_water, 100, 140, 320, 580); // > 220 px attach limit from player (640,450)
    let far_seg = make_seg(vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize], far_water);
    let rec_plan = plan_water_edge_patrol(&far_seg, (640.0, 450.0), 0, -1);
    assert!(rec_plan.found);
    assert_eq!(rec_plan.dist_to_line_px, 0.0);
    assert_eq!(rec_plan.reach_px, 0.0);
    assert!(rec_plan.is_recovery_turn);
    assert!(
        !rec_plan.has_attached_route(),
        "R9: recovery turn plan must NOT report has_attached_route() == true"
    );

    // 2. End-to-end return check: approach 3 steps left in WaterEdge mode, cancel cast, then
    //    during return step 1 & 2 water produces a locked-side recovery turn plan (`dist=0`,
    //    `is_recovery_turn=true`). Runner MUST NOT stop early after step 1 and must finish all 3 steps!
    struct CancelOnce;
    impl PondAimStrategy for CancelOnce {
        fn aim_and_cast(
            &mut self,
            _ctx: &TaskContext,
            _vision: &FishingVision,
            _stamina: &StaminaVision,
            guard: &mut FishingStopGuard,
            _classifier: &mut dyn ReticleClassifier,
            _tracker: &mut AdaptiveFlickTracker,
            _target: &FishDetection,
            _seg: &InlandSegResult,
            _cast_cfg: &FlickCastConfig,
        ) -> Result<FlickCastOutcome, RuntimeError> {
            guard.note_cancelled();
            Ok(FlickCastOutcome::Cancelled {
                reason: crate::tasks::fishing::FlickCancelReason::OutOfRangeRed,
                on_red: true,
                steps: 1,
            })
        }
    }
    struct R9World {
        clock: Arc<MockClock>,
        input: Arc<MockInputController>,
        seq: u64,
        last_frame: Option<Arc<Frame>>,
        left_steps: usize,
        right_steps: usize,
        shift_x: i32,
        returning: bool,
    }
    impl R9World {
        fn render(&mut self) -> Arc<Frame> {
            self.seq += 1;
            let rec = self.input.recorded();
            let l = recorded_key_down_count(&rec, LogicalKey::MoveLeft);
            let r = recorded_key_down_count(&rec, LogicalKey::MoveRight);
            if l > self.left_steps {
                self.shift_x += ((l - self.left_steps) as i32) * 24;
                self.left_steps = l;
            }
            if r > self.right_steps {
                self.returning = true;
                self.shift_x -= ((r - self.right_steps) as i32) * 24;
                self.right_steps = r;
            }
            let mut img = textured_scene(self.shift_x, 0);
            draw_tool_tab(&mut img);
            draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
            let f = Arc::new(Frame {
                seq: self.seq,
                captured_at: self.clock.now(),
                captured_at_reliable: true,
                system_relative_time_100ns: Some((self.seq as i64) * 333_333),
                geometry_epoch: 1,
                width: REF_WIDTH,
                height: REF_HEIGHT,
                bgr: img.data().to_vec(),
            });
            self.last_frame = Some(Arc::clone(&f));
            f
        }
    }
    struct R9Frames {
        world: Arc<Mutex<R9World>>,
        clock: Arc<MockClock>,
    }
    impl FrameSource for R9Frames {
        fn latest_frame(&self) -> Option<Arc<Frame>> {
            let mut w = self.world.lock().unwrap();
            if let Some(ref f) = w.last_frame {
                return Some(Arc::clone(f));
            }
            Some(w.render())
        }
        fn wait_frame_after_seq(&self, _: u64, _: Duration) -> Result<Arc<Frame>, PlatformError> {
            self.clock.advance(Duration::from_millis(25));
            Ok(self.world.lock().unwrap().render())
        }
        fn capture_fresh_after(&self, after: Instant, _: Duration) -> Result<Arc<Frame>, PlatformError> {
            if self.clock.now() <= after {
                self.clock
                    .advance(after.saturating_duration_since(self.clock.now()) + Duration::from_millis(5));
            }
            Ok(self.world.lock().unwrap().render())
        }
        fn close(&self) {}
    }
    struct DummyReticle;
    impl ReticleClassifier for DummyReticle {
        fn classify(&mut self, _: &BgrImage, _: i32, _: i32) -> Result<ReticleClassification, VisionError> {
            Ok(ReticleClassification {
                label: ReticleClass::Red,
                confidence: 0.95,
                probs: [0.01, 0.02, 0.02, 0.95],
            })
        }
    }
    struct R9Backend {
        world: Arc<Mutex<R9World>>,
        reticle: DummyReticle,
    }
    impl PondAiBackend for R9Backend {
        fn segment_inland(&mut self, _: &BgrImage) -> Result<InlandSegResult, VisionError> {
            let w = self.world.lock().unwrap();
            let mut water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
            if w.returning {
                // During return, pond is far left (> 220 px attach dist) so `plan_water_edge_patrol`
                // emits the locked-side recovery turn plan (`found=true, dist=0, is_recovery_turn=true`).
                fill_mask_rect(&mut water, 80, 140, 300, 600);
            } else {
                // Start shoreline at x = 480 (160 px <= 180 px peninsula limit; locks water_side = -1
                // and takes 3 left pulses of 24 px to reach 88 px <= 95 px).
                let shore_x = (480 + w.shift_x).clamp(200, 600) as u32;
                fill_mask_rect(&mut water, 80, 140, shore_x, 620);
            }
            Ok(make_seg(vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize], water))
        }
        fn detect_fish(&mut self, _: &BgrImage, _: &FishDetOptions<'_>) -> Result<Vec<FishDetection>, VisionError> {
            let w = self.world.lock().unwrap();
            if !w.returning {
                Ok(vec![make_fish((420 + w.shift_x) as f64, 390.0, false)])
            } else {
                Ok(Vec::new())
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
    let world = Arc::new(Mutex::new(R9World {
        clock: Arc::clone(&clock),
        input: Arc::clone(&input),
        seq: 0,
        last_frame: None,
        left_steps: 0,
        right_steps: 0,
        shift_x: 0,
        returning: false,
    }));
    let frames: Arc<dyn FrameSource> = Arc::new(R9Frames {
        world: Arc::clone(&world),
        clock: Arc::clone(&clock),
    });
    let tmp = make_temp_dir("r9_return_no_truncate");
    let ctx = TaskContext::new(
        1,
        frames,
        Arc::clone(&input) as Arc<dyn InputController>,
        Arc::new(StopSignal::new()),
        Arc::clone(&clock) as Arc<dyn Clock>,
        Arc::new(DiagnosticWriter::with_defaults(tmp.0.clone())),
        None,
    );

    let mut backend = R9Backend {
        world: Arc::clone(&world),
        reticle: DummyReticle,
    };
    let mut strategy = CancelOnce;
    let cfg = PondFishingConfig {
        max_catches: 1,
        no_catch_timeout_min: 5,
        patrol_mode: PondPatrolMode::WaterEdge,
        route_mode: PondRouteMode::Loop,
        ..Default::default()
    };
    let mut rcfg = PondRuntimeConfig::from_pond_config(&cfg);
    rcfg.pitch.steps = 1;
    rcfg.pitch.step_delay_ms = 0;
    rcfg.pitch.settle_ms = 0;
    rcfg.max_approach_pulses = 3;
    rcfg.max_patrol_ticks = Some(1);
    rcfg.save_safety_diagnostics = false;

    let summary = run_pond_fishing_with_backend(
        &cfg,
        &ctx,
        &mut backend,
        &mut strategy,
        CalibrationStore::memory_only(),
        &rcfg,
    )
    .expect("R9 return test must succeed");

    assert_eq!(
        summary.return_steps, 3,
        "R9: locked-side recovery turn plan must NOT truncate 3-step return early"
    );
    assert_walk_only_and_zero_move_abs(&input.recorded());
}

// ===========================================================================
// 7. Round 2 Regression Tests (RR1–RR5)
// ===========================================================================

#[test]
fn rr1_wait_for_bite_limit_reached_with_failed_retract_fails_closed() {
    // Cast succeeds -> enters WaitBite -> during WaitBite, `no_catch_timeout_min = 1` triggers ->
    // rod remains permanently active so `retract_cast_and_wait_with_guard` returns `Ok(false)`.
    // Must fail closed with explicit error instead of reporting Completed with a live line!
    struct CastAndStick {
        cast_active: Arc<AtomicBool>,
    }
    impl PondAimStrategy for CastAndStick {
        fn aim_and_cast(
            &mut self,
            _ctx: &TaskContext,
            _vision: &FishingVision,
            _stamina: &StaminaVision,
            guard: &mut FishingStopGuard,
            _classifier: &mut dyn ReticleClassifier,
            _tracker: &mut AdaptiveFlickTracker,
            _target: &FishDetection,
            _seg: &InlandSegResult,
            _cast_cfg: &FlickCastConfig,
        ) -> Result<FlickCastOutcome, RuntimeError> {
            self.cast_active.store(true, Ordering::SeqCst);
            guard.note_cast();
            Ok(FlickCastOutcome::CastReleased {
                drop_xy: RefPoint::new(520, 390),
                steps: 1,
                calibration_saved: false,
            })
        }
    }
    struct Rr1World {
        clock: Arc<MockClock>,
        seq: u64,
        last_frame: Option<Arc<Frame>>,
        cast_active: Arc<AtomicBool>,
    }
    impl Rr1World {
        fn render(&mut self) -> Arc<Frame> {
            self.seq += 1;
            let mut img = textured_scene(0, 0);
            if self.cast_active.load(Ordering::SeqCst) {
                // Permanently stuck active rod (never returns to idle HUD on retract).
                draw_white_rod_icon(&mut img, ROD_ACTION_ACTIVE_ROI);
            } else {
                draw_tool_tab(&mut img);
                draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
            }
            let f = Arc::new(Frame {
                seq: self.seq,
                captured_at: self.clock.now(),
                captured_at_reliable: true,
                system_relative_time_100ns: Some((self.seq as i64) * 333_333),
                geometry_epoch: 1,
                width: REF_WIDTH,
                height: REF_HEIGHT,
                bgr: img.data().to_vec(),
            });
            self.last_frame = Some(Arc::clone(&f));
            f
        }
    }
    struct Rr1Frames {
        world: Arc<Mutex<Rr1World>>,
        clock: Arc<MockClock>,
        cast_active: Arc<AtomicBool>,
    }
    impl FrameSource for Rr1Frames {
        fn latest_frame(&self) -> Option<Arc<Frame>> {
            let mut w = self.world.lock().unwrap();
            if let Some(ref f) = w.last_frame {
                return Some(Arc::clone(f));
            }
            Some(w.render())
        }
        fn wait_frame_after_seq(&self, _: u64, _: Duration) -> Result<Arc<Frame>, PlatformError> {
            // Once cast is active in WaitBite, jump MockClock past 60s to trigger `no_catch_timeout_min = 1`.
            if self.cast_active.load(Ordering::SeqCst) {
                self.clock.advance(Duration::from_secs(65));
            } else {
                self.clock.advance(Duration::from_millis(25));
            }
            Ok(self.world.lock().unwrap().render())
        }
        fn capture_fresh_after(&self, after: Instant, _: Duration) -> Result<Arc<Frame>, PlatformError> {
            if self.clock.now() <= after {
                self.clock
                    .advance(after.saturating_duration_since(self.clock.now()) + Duration::from_millis(5));
            }
            Ok(self.world.lock().unwrap().render())
        }
        fn close(&self) {}
    }
    struct DummyReticle;
    impl ReticleClassifier for DummyReticle {
        fn classify(&mut self, _: &BgrImage, _: i32, _: i32) -> Result<ReticleClassification, VisionError> {
            Ok(ReticleClassification {
                label: ReticleClass::Solid,
                confidence: 0.9,
                probs: [0.02, 0.04, 0.90, 0.04],
            })
        }
    }
    struct Rr1Backend {
        reticle: DummyReticle,
    }
    impl PondAiBackend for Rr1Backend {
        fn segment_inland(&mut self, _: &BgrImage) -> Result<InlandSegResult, VisionError> {
            let mut wl = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
            let mut water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
            fill_mask_rect(&mut wl, 634, 120, 646, 640);
            fill_mask_rect(&mut water, 120, 140, 560, 620); // 80 px <= 95 px -> ready immediately
            Ok(make_seg(wl, water))
        }
        fn detect_fish(&mut self, _: &BgrImage, _: &FishDetOptions<'_>) -> Result<Vec<FishDetection>, VisionError> {
            Ok(vec![make_fish(520.0, 390.0, false)])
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
    let cast_active = Arc::new(AtomicBool::new(false));
    let world = Arc::new(Mutex::new(Rr1World {
        clock: Arc::clone(&clock),
        seq: 0,
        last_frame: None,
        cast_active: Arc::clone(&cast_active),
    }));
    let frames: Arc<dyn FrameSource> = Arc::new(Rr1Frames {
        world: Arc::clone(&world),
        clock: Arc::clone(&clock),
        cast_active: Arc::clone(&cast_active),
    });
    let tmp = make_temp_dir("rr1_limit_retract_fail");
    let ctx = TaskContext::new(
        1,
        frames,
        Arc::clone(&input) as Arc<dyn InputController>,
        Arc::new(StopSignal::new()),
        Arc::clone(&clock) as Arc<dyn Clock>,
        Arc::new(DiagnosticWriter::with_defaults(tmp.0.clone())),
        None,
    );

    let mut backend = Rr1Backend {
        reticle: DummyReticle,
    };
    let mut strategy = CastAndStick {
        cast_active: Arc::clone(&cast_active),
    };
    let cfg = PondFishingConfig {
        max_catches: 0,
        max_duration_min: 0,
        no_catch_timeout_min: 1,
        ..Default::default()
    };
    let mut rcfg = PondRuntimeConfig::from_pond_config(&cfg);
    rcfg.pitch.steps = 1;
    rcfg.pitch.step_delay_ms = 0;
    rcfg.pitch.settle_ms = 0;
    // Keep wait_bite timeout longer than `no_catch_timeout_min = 1` (60s) so the limit-reached
    // branch inside `wait_for_bite` triggers before `BiteOutcome::TimedOut`.
    rcfg.wait_bite.timeout_ms = 120_000;
    rcfg.wait_bite.retract_timeout_ms = 200;
    rcfg.wait_bite.retract_retries = 1;
    rcfg.rod.retract_timeout_ms = 200;
    rcfg.rod.retract_retries = 1;
    rcfg.save_safety_diagnostics = false;

    let err = run_pond_fishing_with_backend(
        &cfg,
        &ctx,
        &mut backend,
        &mut strategy,
        CalibrationStore::memory_only(),
        &rcfg,
    )
    .expect_err("RR1: limit-reached retract failure during wait_for_bite must fail closed");

    assert!(
        err.to_string().contains("wait_for_bite reached limit")
            && err.to_string().contains("failed to confirm idle rod retraction"),
        "expected explicit limit-retract failure error, got: {err}"
    );
    assert!(input.held_inputs().is_empty());
    assert_walk_only_and_zero_move_abs(&input.recorded());
}

#[test]
fn rr2_low_texture_unmeasured_pulses_do_not_drift_off_line_or_bridge_stalls() {
    // Subcase A: Low-texture flat frames (`measure_ground_shift_px == None`) while blocked on
    // the white line (`dist_to_line_px == 0`). Unconfirmed approach pulses must NOT trigger
    // blind reverse `MoveRight` steps that walk the character off the white line!
    // Subcase B: Sequence `Stall (textured static) -> Unmeasured (flat None) -> Stall (textured static)`
    // must reset `airwall_streak` on `None` so it does NOT falsely trip `airwall_aborts`!
    #[derive(Clone, Copy)]
    enum Rr2Mode {
        AllLowTexture,
        StallNoneStall,
    }
    struct Rr2World {
        clock: Arc<MockClock>,
        input: Arc<MockInputController>,
        seq: u64,
        last_frame: Option<Arc<Frame>>,
        mode: Rr2Mode,
    }
    impl Rr2World {
        fn render(&mut self) -> Arc<Frame> {
            self.seq += 1;
            let left_count = recorded_key_down_count(&self.input.recorded(), LogicalKey::MoveLeft);
            let use_flat = match self.mode {
                Rr2Mode::AllLowTexture => true,
                // RRR3: 4 pulses form `Stall -> None -> None -> Stall`:
                //   Pulse 0->1: textured -> textured => Stall #1 (`airwall_streak`: 0 -> 1)
                //   Pulse 1->2: textured -> flat     => None     (`airwall_streak`: 1 -> 0)
                //   Pulse 2->3: flat     -> textured => None     (`airwall_streak`: 0 -> 0)
                //   Pulse 3->4: textured -> textured => Stall #2 (`airwall_streak`: 0 -> 1, NOT 2!)
                // If `None` failed to reset `airwall_streak`, Pulse 4 would trip `airwall_aborts = 1`.
                Rr2Mode::StallNoneStall => left_count == 2,
            };
            let mut img = if use_flat {
                BgrImage::filled(REF_WIDTH, REF_HEIGHT, [110, 125, 70]).unwrap()
            } else {
                textured_scene(0, 0)
            };
            draw_tool_tab(&mut img);
            draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
            let f = Arc::new(Frame {
                seq: self.seq,
                captured_at: self.clock.now(),
                captured_at_reliable: true,
                system_relative_time_100ns: Some((self.seq as i64) * 333_333),
                geometry_epoch: 1,
                width: REF_WIDTH,
                height: REF_HEIGHT,
                bgr: img.data().to_vec(),
            });
            self.last_frame = Some(Arc::clone(&f));
            f
        }
    }
    struct Rr2Frames {
        world: Arc<Mutex<Rr2World>>,
        clock: Arc<MockClock>,
    }
    impl FrameSource for Rr2Frames {
        fn latest_frame(&self) -> Option<Arc<Frame>> {
            let mut w = self.world.lock().unwrap();
            if let Some(ref f) = w.last_frame {
                return Some(Arc::clone(f));
            }
            Some(w.render())
        }
        fn wait_frame_after_seq(&self, _: u64, _: Duration) -> Result<Arc<Frame>, PlatformError> {
            self.clock.advance(Duration::from_millis(25));
            Ok(self.world.lock().unwrap().render())
        }
        fn capture_fresh_after(&self, after: Instant, _: Duration) -> Result<Arc<Frame>, PlatformError> {
            if self.clock.now() <= after {
                self.clock
                    .advance(after.saturating_duration_since(self.clock.now()) + Duration::from_millis(5));
            }
            Ok(self.world.lock().unwrap().render())
        }
        fn close(&self) {}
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
    struct Rr2Backend {
        reticle: DummyReticle,
        input: Arc<MockInputController>,
        actually_moves: bool,
    }
    impl PondAiBackend for Rr2Backend {
        fn segment_inland(&mut self, _: &BgrImage) -> Result<InlandSegResult, VisionError> {
            let mut wl = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
            let mut water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
            let shift_x = if self.actually_moves {
                let rec = self.input.recorded();
                let l = recorded_key_down_count(&rec, LogicalKey::MoveLeft) as i32;
                let r = recorded_key_down_count(&rec, LogicalKey::MoveRight) as i32;
                (l - r) * 60
            } else {
                0
            };
            let line_x = (640 + shift_x).clamp(300, 960) as u32;
            fill_mask_rect(&mut wl, line_x.saturating_sub(6), 120, line_x + 6, 640);
            fill_mask_rect(&mut water, 120, 140, 530, 620);
            Ok(make_seg(wl, water))
        }
        fn detect_fish(&mut self, _: &BgrImage, _: &FishDetOptions<'_>) -> Result<Vec<FishDetection>, VisionError> {
            // Unready distant fish (`cy = 240`, `dist = 376`) so approach runs and then aborts to return.
            Ok(vec![make_fish(310.0, 240.0, false)])
        }
        fn reticle_classifier(&mut self) -> &mut dyn ReticleClassifier {
            &mut self.reticle
        }
    }

    let run_rr2 = |mode: Rr2Mode, max_pulses: usize, actually_moves: bool| -> (PondRunSummary, Vec<RecordedInput>) {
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
        let world = Arc::new(Mutex::new(Rr2World {
            clock: Arc::clone(&clock),
            input: Arc::clone(&input),
            seq: 0,
            last_frame: None,
            mode,
        }));
        let frames: Arc<dyn FrameSource> = Arc::new(Rr2Frames {
            world,
            clock: Arc::clone(&clock),
        });
        let tmp = make_temp_dir("rr2_low_tex");
        let ctx = TaskContext::new(
            1,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(tmp.0.clone())),
            None,
        );
        let mut backend = Rr2Backend {
            reticle: DummyReticle,
            input: Arc::clone(&input),
            actually_moves,
        };
        let mut strategy = DirectFlickAimStrategy;
        let cfg = PondFishingConfig {
            max_catches: 1,
            no_catch_timeout_min: 5,
            ..Default::default()
        };
        let mut rcfg = PondRuntimeConfig::from_pond_config(&cfg);
        rcfg.pitch.steps = 1;
        rcfg.pitch.step_delay_ms = 0;
        rcfg.pitch.settle_ms = 0;
        rcfg.max_approach_pulses = max_pulses;
        rcfg.airwall_confirm_streak = 2;
        rcfg.max_patrol_ticks = Some(1);
        rcfg.save_safety_diagnostics = false;

        let summary = run_pond_fishing_with_backend(
            &cfg,
            &ctx,
            &mut backend,
            &mut strategy,
            CalibrationStore::memory_only(),
            &rcfg,
        )
        .expect("RR2 run must exit cleanly");
        let rec = input.recorded();
        assert_walk_only_and_zero_move_abs(&rec);
        (summary, rec)
    };

    // Subcase A: 2 low-texture (`None`) pulses while blocked on the white line -> 0 reverse MoveRight steps!
    let (sum_a, rec_a) = run_rr2(Rr2Mode::AllLowTexture, 2, false);
    assert_eq!(recorded_key_down_count(&rec_a, LogicalKey::MoveLeft), 2);
    assert_eq!(
        sum_a.return_steps, 0,
        "RR2: unconfirmed low-texture pulses while still on patrol line must NOT trigger reverse return steps"
    );
    assert_eq!(
        recorded_key_down_count(&rec_a, LogicalKey::MoveRight),
        0,
        "RR2: must not drift right off the white line on unconfirmed pulses"
    );

    // Subcase B (PR-2 night airwall preservation): `Stall -> None -> None -> Stall` across 4
    // pulses MUST preserve `airwall_streak` across `None` low-texture frames so pulse 4 still
    // confirms `airwall_aborts == 1` instead of endlessly resetting to 0 at night!
    let (sum_b, rec_b) = run_rr2(Rr2Mode::StallNoneStall, 4, false);
    assert_eq!(recorded_key_down_count(&rec_b, LogicalKey::MoveLeft), 4);
    assert_eq!(
        sum_b.airwall_aborts, 1,
        "PR-2: night low-texture None must NOT unconditionally reset airwall_streak, so Stall -> None -> None -> Stall confirms airwall_aborts == 1"
    );
    assert_eq!(sum_b.return_steps, 0);

    // Subcase C: Low-texture (`None`) pulses where segmentation proves the player actually moved
    // off the white line (`+120 px`) MUST still execute reverse steps until back on the line!
    let (sum_c, rec_c) = run_rr2(Rr2Mode::AllLowTexture, 2, true);
    assert_eq!(recorded_key_down_count(&rec_c, LogicalKey::MoveLeft), 2);
    assert_eq!(
        sum_c.return_steps, 2,
        "RR2: unconfirmed pulses MUST still return when segmentation proves player stepped off the white line"
    );
    assert_eq!(recorded_key_down_count(&rec_c, LogicalKey::MoveRight), 2);
}

#[test]
fn rr3_overshot_rear_side_arm_does_not_truncate_return_steps() {
    // 1. Direct planner check: rear-left white-line arm (`x=400..550, y=490..510`) with no forward
    //    line triggers `check_overshot_side_arm`, which MUST mark `is_recovery_turn = true` and
    //    `has_attached_route() == false`.
    let mut rear_arm_wl = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    fill_mask_rect(&mut rear_arm_wl, 400, 490, 550, 510);
    let rear_seg = make_seg(rear_arm_wl, vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize]);
    let arm_plan = plan_white_line_patrol(&rear_seg, (640.0, 450.0), 0);
    assert!(arm_plan.found, "overshot side arm should still produce a recovery pivot plan");
    assert!(arm_plan.is_recovery_turn, "RR3: synthetic overshot side arm must be marked is_recovery_turn=true");
    assert!(
        !arm_plan.has_attached_route(),
        "RR3: synthetic overshot side arm must NOT report has_attached_route() == true"
    );

    // 2. End-to-end return check: approach 3 steps left, cancel cast, and during return show ONLY
    //    a rear-left white-line arm (`x=400..550, y=490..510`). Runner must finish all 3 return steps!
    struct CancelOnce;
    impl PondAimStrategy for CancelOnce {
        fn aim_and_cast(
            &mut self,
            _ctx: &TaskContext,
            _vision: &FishingVision,
            _stamina: &StaminaVision,
            guard: &mut FishingStopGuard,
            _classifier: &mut dyn ReticleClassifier,
            _tracker: &mut AdaptiveFlickTracker,
            _target: &FishDetection,
            _seg: &InlandSegResult,
            _cast_cfg: &FlickCastConfig,
        ) -> Result<FlickCastOutcome, RuntimeError> {
            guard.note_cancelled();
            Ok(FlickCastOutcome::Cancelled {
                reason: crate::tasks::fishing::FlickCancelReason::OutOfRangeRed,
                on_red: true,
                steps: 1,
            })
        }
    }
    struct Rr3World {
        clock: Arc<MockClock>,
        input: Arc<MockInputController>,
        seq: u64,
        last_frame: Option<Arc<Frame>>,
        left_steps: usize,
        right_steps: usize,
        shift_x: i32,
        returning: bool,
    }
    impl Rr3World {
        fn render(&mut self) -> Arc<Frame> {
            self.seq += 1;
            let rec = self.input.recorded();
            let l = recorded_key_down_count(&rec, LogicalKey::MoveLeft);
            let r = recorded_key_down_count(&rec, LogicalKey::MoveRight);
            if l > self.left_steps {
                self.shift_x += ((l - self.left_steps) as i32) * 24;
                self.left_steps = l;
            }
            if r > self.right_steps {
                self.returning = true;
                self.shift_x -= ((r - self.right_steps) as i32) * 24;
                self.right_steps = r;
            }
            let mut img = textured_scene(self.shift_x, 0);
            draw_tool_tab(&mut img);
            draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
            let f = Arc::new(Frame {
                seq: self.seq,
                captured_at: self.clock.now(),
                captured_at_reliable: true,
                system_relative_time_100ns: Some((self.seq as i64) * 333_333),
                geometry_epoch: 1,
                width: REF_WIDTH,
                height: REF_HEIGHT,
                bgr: img.data().to_vec(),
            });
            self.last_frame = Some(Arc::clone(&f));
            f
        }
    }
    struct Rr3Frames {
        world: Arc<Mutex<Rr3World>>,
        clock: Arc<MockClock>,
    }
    impl FrameSource for Rr3Frames {
        fn latest_frame(&self) -> Option<Arc<Frame>> {
            let mut w = self.world.lock().unwrap();
            if let Some(ref f) = w.last_frame {
                return Some(Arc::clone(f));
            }
            Some(w.render())
        }
        fn wait_frame_after_seq(&self, _: u64, _: Duration) -> Result<Arc<Frame>, PlatformError> {
            self.clock.advance(Duration::from_millis(25));
            Ok(self.world.lock().unwrap().render())
        }
        fn capture_fresh_after(&self, after: Instant, _: Duration) -> Result<Arc<Frame>, PlatformError> {
            if self.clock.now() <= after {
                self.clock
                    .advance(after.saturating_duration_since(self.clock.now()) + Duration::from_millis(5));
            }
            Ok(self.world.lock().unwrap().render())
        }
        fn close(&self) {}
    }
    struct DummyReticle;
    impl ReticleClassifier for DummyReticle {
        fn classify(&mut self, _: &BgrImage, _: i32, _: i32) -> Result<ReticleClassification, VisionError> {
            Ok(ReticleClassification {
                label: ReticleClass::Red,
                confidence: 0.95,
                probs: [0.01, 0.02, 0.02, 0.95],
            })
        }
    }
    struct Rr3Backend {
        world: Arc<Mutex<Rr3World>>,
        reticle: DummyReticle,
    }
    impl PondAiBackend for Rr3Backend {
        fn segment_inland(&mut self, _: &BgrImage) -> Result<InlandSegResult, VisionError> {
            let w = self.world.lock().unwrap();
            let mut wl = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
            let mut water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
            if w.returning {
                // Only a rear-left overshot side arm exists during return!
                fill_mask_rect(&mut wl, 400, 490, 550, 510);
            } else {
                let line_x = (640 + w.shift_x).clamp(300, 900) as u32;
                fill_mask_rect(&mut wl, line_x.saturating_sub(6), 120, line_x + 6, 640);
                let shore_x = (480 + w.shift_x).clamp(200, 600) as u32;
                fill_mask_rect(&mut water, 80, 140, shore_x, 620);
            }
            Ok(make_seg(wl, water))
        }
        fn detect_fish(&mut self, _: &BgrImage, _: &FishDetOptions<'_>) -> Result<Vec<FishDetection>, VisionError> {
            let w = self.world.lock().unwrap();
            if !w.returning {
                Ok(vec![make_fish((420 + w.shift_x) as f64, 390.0, false)])
            } else {
                Ok(Vec::new())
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
    let world = Arc::new(Mutex::new(Rr3World {
        clock: Arc::clone(&clock),
        input: Arc::clone(&input),
        seq: 0,
        last_frame: None,
        left_steps: 0,
        right_steps: 0,
        shift_x: 0,
        returning: false,
    }));
    let frames: Arc<dyn FrameSource> = Arc::new(Rr3Frames {
        world: Arc::clone(&world),
        clock: Arc::clone(&clock),
    });
    let tmp = make_temp_dir("rr3_side_arm");
    let ctx = TaskContext::new(
        1,
        frames,
        Arc::clone(&input) as Arc<dyn InputController>,
        Arc::new(StopSignal::new()),
        Arc::clone(&clock) as Arc<dyn Clock>,
        Arc::new(DiagnosticWriter::with_defaults(tmp.0.clone())),
        None,
    );

    let mut backend = Rr3Backend {
        world: Arc::clone(&world),
        reticle: DummyReticle,
    };
    let mut strategy = CancelOnce;
    let cfg = PondFishingConfig {
        max_catches: 1,
        no_catch_timeout_min: 5,
        patrol_mode: PondPatrolMode::WhiteLine,
        route_mode: PondRouteMode::Loop,
        ..Default::default()
    };
    let mut rcfg = PondRuntimeConfig::from_pond_config(&cfg);
    rcfg.pitch.steps = 1;
    rcfg.pitch.step_delay_ms = 0;
    rcfg.pitch.settle_ms = 0;
    rcfg.max_approach_pulses = 3;
    rcfg.max_patrol_ticks = Some(1);
    rcfg.save_safety_diagnostics = false;

    let summary = run_pond_fishing_with_backend(
        &cfg,
        &ctx,
        &mut backend,
        &mut strategy,
        CalibrationStore::memory_only(),
        &rcfg,
    )
    .expect("RR3 side-arm return test must succeed");

    assert_eq!(
        summary.return_steps, 3,
        "RR3: rear-left overshot side arm must NOT prematurely terminate remaining return steps"
    );
    assert_walk_only_and_zero_move_abs(&input.recorded());
}

#[test]
fn rr4_turnaround_visual_lock_rejects_pre_rotation_buffered_frame_via_capture_fresh_after() {
    use std::sync::atomic::AtomicUsize;

    // Simulate a realistic `FrameSlot` holding a buffered frame from rotation #4 (timestamp BEFORE
    // rotation #5 + settle) that happens to contain a misleadingly aligned white line (encoded via
    // pixel marker B=200 at (0,0)).
    // - If runner erroneously used `wait_frame_after_seq`, it would receive the stale rotation #4
    //   buffered frame (`seq > prev_seq`!) and prematurely lock turnaround at 900 dx (5 steps).
    // - Because runner uses `capture_fresh_after(move_done_at + settle)`, the stale buffered frame
    //   is skipped, post-rotation #5 shows dead-end (not aligned), and only post-rotation #6
    //   (1080 dx) genuinely locks the reverse line!
    struct DelayedSlotFrames {
        clock: Arc<MockClock>,
        input: Arc<MockInputController>,
        seq: AtomicU64,
        stale_slot_returned: Arc<AtomicUsize>,
        fresh_after_calls: Arc<AtomicUsize>,
        latest: Mutex<Option<Arc<Frame>>>,
    }
    impl DelayedSlotFrames {
        fn total_yaw_dx(&self) -> i32 {
            self.input
                .recorded()
                .iter()
                .filter_map(|r| match r {
                    RecordedInput::Action(InputAction::MoveRel3d { dx, .. }) => Some(dx.abs()),
                    _ => None,
                })
                .sum()
        }
        fn build_frame(&self, captured_at: Instant, aligned_marker: bool) -> Arc<Frame> {
            let seq = self.seq.fetch_add(1, Ordering::SeqCst) + 1;
            let mut img = textured_scene(0, 0);
            draw_tool_tab(&mut img);
            draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
            // Encode alignment state in top-left pixel (0,0) so backend decodes frame-bound state
            // rather than peeking at live yaw (proving which frame was actually consumed!).
            img.set_pixel(0, 0, if aligned_marker { [200, 10, 10] } else { [10, 10, 10] });
            let f = Arc::new(Frame {
                seq,
                captured_at,
                captured_at_reliable: true,
                system_relative_time_100ns: Some((seq as i64) * 333_333),
                geometry_epoch: 1,
                width: REF_WIDTH,
                height: REF_HEIGHT,
                bgr: img.data().to_vec(),
            });
            *self.latest.lock().unwrap() = Some(Arc::clone(&f));
            f
        }
    }
    impl FrameSource for DelayedSlotFrames {
        fn latest_frame(&self) -> Option<Arc<Frame>> {
            if let Some(ref f) = *self.latest.lock().unwrap() {
                return Some(Arc::clone(f));
            }
            Some(self.build_frame(self.clock.now(), false))
        }
        fn wait_frame_after_seq(&self, _: u64, _: Duration) -> Result<Arc<Frame>, PlatformError> {
            let yaw = self.total_yaw_dx();
            if yaw == 900 {
                // Trap: if turnaround called `wait_frame_after_seq` at 900 dx, return the stale
                // rotation-#4 buffered frame (captured BEFORE rotation #5) with aligned_marker=true!
                self.stale_slot_returned.fetch_add(1, Ordering::SeqCst);
                let stale_ts = self
                    .clock
                    .now()
                    .checked_sub(Duration::from_millis(40))
                    .unwrap_or_else(|| self.clock.now());
                return Ok(self.build_frame(stale_ts, true));
            }
            self.clock.advance(Duration::from_millis(25));
            Ok(self.build_frame(self.clock.now(), yaw >= 1080))
        }
        fn capture_fresh_after(&self, after: Instant, _: Duration) -> Result<Arc<Frame>, PlatformError> {
            self.fresh_after_calls.fetch_add(1, Ordering::SeqCst);
            // Strictly advance clock PAST `after`, skipping any pre-action buffered frame!
            if self.clock.now() <= after {
                self.clock
                    .advance(after.saturating_duration_since(self.clock.now()) + Duration::from_millis(5));
            }
            let yaw = self.total_yaw_dx();
            // Post-rotation #5 (900 dx) is NOT yet aligned; post-rotation #6 (1080 dx) IS aligned!
            Ok(self.build_frame(self.clock.now(), yaw >= 1080))
        }
        fn close(&self) {}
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
    struct FrameBoundBackend {
        reticle: DummyReticle,
    }
    impl PondAiBackend for FrameBoundBackend {
        fn segment_inland(&mut self, bgr_720: &BgrImage) -> Result<InlandSegResult, VisionError> {
            let aligned = bgr_720.pixel(0, 0).is_some_and(|px| px[0] >= 180);
            let mut wl = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
            let water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
            if aligned {
                fill_mask_rect(&mut wl, 634, 140, 646, 440);
            } else {
                fill_mask_rect(&mut wl, 632, 470, 648, 680);
            }
            Ok(make_seg(wl, water))
        }
        fn detect_fish(&mut self, _: &BgrImage, _: &FishDetOptions<'_>) -> Result<Vec<FishDetection>, VisionError> {
            Ok(Vec::new())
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
    let stale_slot_returned = Arc::new(AtomicUsize::new(0));
    let fresh_after_calls = Arc::new(AtomicUsize::new(0));
    let frames_impl = Arc::new(DelayedSlotFrames {
        clock: Arc::clone(&clock),
        input: Arc::clone(&input),
        seq: AtomicU64::new(0),
        stale_slot_returned: Arc::clone(&stale_slot_returned),
        fresh_after_calls: Arc::clone(&fresh_after_calls),
        latest: Mutex::new(None),
    });
    let frames: Arc<dyn FrameSource> = frames_impl.clone();
    let tmp = make_temp_dir("rr4_causal_turnaround");
    let ctx = TaskContext::new(
        1,
        frames,
        Arc::clone(&input) as Arc<dyn InputController>,
        Arc::new(StopSignal::new()),
        Arc::clone(&clock) as Arc<dyn Clock>,
        Arc::new(DiagnosticWriter::with_defaults(tmp.0.clone())),
        None,
    );

    let mut backend = FrameBoundBackend {
        reticle: DummyReticle,
    };
    let mut strategy = DirectFlickAimStrategy;
    let cfg = PondFishingConfig {
        max_catches: 1,
        no_catch_timeout_min: 5,
        patrol_mode: PondPatrolMode::WhiteLine,
        route_mode: PondRouteMode::Turnaround,
        ..Default::default()
    };
    let mut rcfg = PondRuntimeConfig::from_pond_config(&cfg);
    rcfg.pitch.steps = 1;
    rcfg.pitch.step_delay_ms = 0;
    rcfg.pitch.settle_ms = 0;
    rcfg.patrol.dead_end_confirm_ticks = 1;
    rcfg.patrol.pivot_settle_ms = 20;
    rcfg.max_patrol_ticks = Some(2);
    rcfg.save_safety_diagnostics = false;

    let summary = run_pond_fishing_with_backend(
        &cfg,
        &ctx,
        &mut backend,
        &mut strategy,
        CalibrationStore::memory_only(),
        &rcfg,
    )
    .expect("RR4 turnaround causal test must succeed");

    assert_eq!(
        stale_slot_returned.load(Ordering::SeqCst),
        0,
        "RR4: turnaround visual lock must use capture_fresh_after and NEVER consume stale wait_frame_after_seq slot at 900 dx"
    );
    assert!(
        fresh_after_calls.load(Ordering::SeqCst) >= 2,
        "RR4: turnaround must call capture_fresh_after after rotation #5 and #6"
    );
    assert!(
        frames_impl.total_yaw_dx() >= 1080,
        "RR4: must continue to rotation #6 (1080 dx) after post-rotation-#5 frame is not aligned, got {}",
        frames_impl.total_yaw_dx()
    );
    assert_eq!(summary.turnarounds, 1);
    assert_walk_only_and_zero_move_abs(&input.recorded());
}

#[test]
fn rr5_with_config_path_clears_preexisting_conflicting_calibration_path() {
    use crate::runtime::config::AssetPaths;

    for raw in ["fishing_calibration.json", "Fishing_Calibration.JSON"] {
        let path = PathBuf::from(raw);
        let assets = AssetPaths::default()
            .with_calibration_path(Some(path.clone()))
            .with_config_path(&path);
        assert_eq!(
            assets.calibration_path, None,
            "RR5: with_config_path must explicitly clear pre-existing calibration_path on conflict ({raw})"
        );
    }

    let ok_assets = AssetPaths::default()
        .with_calibration_path(Some(PathBuf::from("old_cal.json")))
        .with_config_path(&PathBuf::from("dir/petit-kit.json"));
    assert_eq!(
        ok_assets.calibration_path,
        Some(PathBuf::from("dir/fishing_calibration.json"))
    );
}

// ===========================================================================
// 8. Round 3 Regression Tests (RRR1–RRR3)
// ===========================================================================

#[test]
fn rrr1_distant_horizontal_white_line_does_not_truncate_return_while_centered_vertical_does() {
    // Negative case (RRR1 counterexample): After approaching 3 confirmed left steps, return step 1
    // sees ONLY a distant horizontal white line (`x=440..840, y=280..292`, ~140 px above player
    // anchor, lateral offset ~0, NOT occluded by the player sprite). Return MUST NOT truncate
    // early and must finish all 3 reverse steps!
    // Positive case: After approaching 3 confirmed left steps, return step 1 lands on a centered
    // vertical white line (`x=634..646, y=120..640`) genuinely occluded by the avatar sprite.
    // Return SHOULD recognize arrival on the vertical white line after 1 reverse step.
    #[derive(Clone, Copy)]
    enum ReturnLineKind {
        HorizontalAhead,
        CenteredVertical,
    }
    struct CancelOnce;
    impl PondAimStrategy for CancelOnce {
        fn aim_and_cast(
            &mut self,
            _ctx: &TaskContext,
            _vision: &FishingVision,
            _stamina: &StaminaVision,
            guard: &mut FishingStopGuard,
            _classifier: &mut dyn ReticleClassifier,
            _tracker: &mut AdaptiveFlickTracker,
            _target: &FishDetection,
            _seg: &InlandSegResult,
            _cast_cfg: &FlickCastConfig,
        ) -> Result<FlickCastOutcome, RuntimeError> {
            guard.note_cancelled();
            Ok(FlickCastOutcome::Cancelled {
                reason: crate::tasks::fishing::FlickCancelReason::OutOfRangeRed,
                on_red: true,
                steps: 1,
            })
        }
    }
    struct Rrr1World {
        clock: Arc<MockClock>,
        input: Arc<MockInputController>,
        seq: u64,
        last_frame: Option<Arc<Frame>>,
        left_seen: usize,
        right_seen: usize,
        shift_x: i32,
        returning: bool,
    }
    impl Rrr1World {
        fn sync(&mut self) {
            let rec = self.input.recorded();
            let l = recorded_key_down_count(&rec, LogicalKey::MoveLeft);
            let r = recorded_key_down_count(&rec, LogicalKey::MoveRight);
            if l > self.left_seen {
                self.shift_x += ((l - self.left_seen) as i32) * 32;
                self.left_seen = l;
            }
            if r > self.right_seen {
                self.shift_x -= ((r - self.right_seen) as i32) * 32;
                self.right_seen = r;
                self.returning = true;
            }
        }
        fn render(&mut self) -> Arc<Frame> {
            self.sync();
            self.seq += 1;
            let mut img = textured_scene(self.shift_x, 0);
            draw_tool_tab(&mut img);
            draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
            let f = Arc::new(Frame {
                seq: self.seq,
                captured_at: self.clock.now(),
                captured_at_reliable: true,
                system_relative_time_100ns: Some((self.seq as i64) * 333_333),
                geometry_epoch: 1,
                width: REF_WIDTH,
                height: REF_HEIGHT,
                bgr: img.data().to_vec(),
            });
            self.last_frame = Some(Arc::clone(&f));
            f
        }
    }
    struct Rrr1Frames {
        world: Arc<Mutex<Rrr1World>>,
        clock: Arc<MockClock>,
    }
    impl FrameSource for Rrr1Frames {
        fn latest_frame(&self) -> Option<Arc<Frame>> {
            let mut w = self.world.lock().unwrap();
            if let Some(ref f) = w.last_frame {
                return Some(Arc::clone(f));
            }
            Some(w.render())
        }
        fn wait_frame_after_seq(&self, _: u64, _: Duration) -> Result<Arc<Frame>, PlatformError> {
            self.clock.advance(Duration::from_millis(25));
            Ok(self.world.lock().unwrap().render())
        }
        fn capture_fresh_after(
            &self,
            after: Instant,
            _: Duration,
        ) -> Result<Arc<Frame>, PlatformError> {
            if self.clock.now() <= after {
                self.clock.advance(
                    after.saturating_duration_since(self.clock.now()) + Duration::from_millis(5),
                );
            }
            Ok(self.world.lock().unwrap().render())
        }
        fn close(&self) {}
    }
    struct DummyReticle;
    impl ReticleClassifier for DummyReticle {
        fn classify(
            &mut self,
            _: &BgrImage,
            _: i32,
            _: i32,
        ) -> Result<ReticleClassification, VisionError> {
            Ok(ReticleClassification {
                label: ReticleClass::Red,
                confidence: 0.9,
                probs: [0.02, 0.03, 0.05, 0.90],
            })
        }
    }
    struct Rrr1Backend {
        world: Arc<Mutex<Rrr1World>>,
        reticle: DummyReticle,
        kind: ReturnLineKind,
    }
    impl PondAiBackend for Rrr1Backend {
        fn segment_inland(&mut self, _: &BgrImage) -> Result<InlandSegResult, VisionError> {
            let mut w = self.world.lock().unwrap();
            w.sync();
            let mut wl = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
            let mut water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
            if w.returning {
                match self.kind {
                    ReturnLineKind::HorizontalAhead => {
                        // Distant horizontal white line strictly above the player sprite cutout
                        // (`y=280..292`, `x=440..840`): lateral offset ~0, dist ~132-140 px.
                        fill_mask_rect(&mut wl, 440, 280, 840, 292);
                    }
                    ReturnLineKind::CenteredVertical => {
                        // Centered vertical white line passing directly through the player sprite.
                        fill_mask_rect(&mut wl, 634, 120, 646, 640);
                    }
                }
            } else {
                let line_x = (640 + w.shift_x).clamp(300, 900) as u32;
                fill_mask_rect(&mut wl, line_x.saturating_sub(6), 120, line_x + 6, 640);
                let shore_x = (480 + w.shift_x).clamp(200, 600) as u32;
                fill_mask_rect(&mut water, 80, 140, shore_x, 620);
            }
            Ok(make_seg(wl, water))
        }
        fn detect_fish(
            &mut self,
            _: &BgrImage,
            _: &FishDetOptions<'_>,
        ) -> Result<Vec<FishDetection>, VisionError> {
            let w = self.world.lock().unwrap();
            Ok(vec![make_fish((420 + w.shift_x) as f64, 390.0, false)])
        }
        fn reticle_classifier(&mut self) -> &mut dyn ReticleClassifier {
            &mut self.reticle
        }
    }

    let run_case = |kind: ReturnLineKind| -> PondRunSummary {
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
        let world = Arc::new(Mutex::new(Rrr1World {
            clock: Arc::clone(&clock),
            input: Arc::clone(&input),
            seq: 0,
            last_frame: None,
            left_seen: 0,
            right_seen: 0,
            shift_x: 0,
            returning: false,
        }));
        let frames: Arc<dyn FrameSource> = Arc::new(Rrr1Frames {
            world: Arc::clone(&world),
            clock: Arc::clone(&clock),
        });
        let tmp = make_temp_dir("rrr1_return");
        let ctx = TaskContext::new(
            1,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(tmp.0.clone())),
            None,
        );
        let mut backend = Rrr1Backend {
            world,
            reticle: DummyReticle,
            kind,
        };
        let mut strategy = CancelOnce;
        let cfg = PondFishingConfig {
            max_catches: 1,
            no_catch_timeout_min: 5,
            ..Default::default()
        };
        let mut rcfg = PondRuntimeConfig::from_pond_config(&cfg);
        rcfg.pitch.steps = 1;
        rcfg.pitch.step_delay_ms = 0;
        rcfg.pitch.settle_ms = 0;
        rcfg.max_approach_pulses = 3;
        rcfg.max_patrol_ticks = Some(1);
        rcfg.save_safety_diagnostics = false;

        let summary = run_pond_fishing_with_backend(
            &cfg,
            &ctx,
            &mut backend,
            &mut strategy,
            CalibrationStore::memory_only(),
            &rcfg,
        )
        .expect("RRR1 return case must exit cleanly");
        assert_walk_only_and_zero_move_abs(&input.recorded());
        summary
    };

    let horiz = run_case(ReturnLineKind::HorizontalAhead);
    assert_eq!(
        horiz.return_steps, 3,
        "RRR1: distant horizontal white line (x=440..840, y=280..292) must NOT be misclassified as sprite occlusion or truncate 3-step return"
    );

    let vert = run_case(ReturnLineKind::CenteredVertical);
    assert_eq!(
        vert.return_steps, 1,
        "RRR1: centered vertical white line genuinely occluded by avatar sprite should still confirm return arrival on step 1"
    );
}

#[test]
fn rrr2_preexisting_off_route_blocked_unconfirmed_pulses_do_not_drift_away() {
    // Subcase A (RRR2 counterexample): Pre-approach vertical white line is already 120 px to the
    // LEFT (`x=520`). Player attempts 2 `MoveLeft` approach pulses while blocked on low-texture
    // flat frames (`measure_ground_shift_px == None`); white line stays at `x=520`. Return MUST
    // NOT press `MoveRight` (which would walk FURTHER away from the left white line!).
    // Subcase B: Pre-approach vertical white line is already 120 px to the RIGHT (`x=760`),
    // blocked `MoveLeft` on low-texture frames leaves line unchanged at `x=760` (zero pre/post
    // offset growth). Return MUST ALSO skip unconfirmed `MoveRight` pulses!
    struct Rrr2World {
        clock: Arc<MockClock>,
        seq: u64,
        last_frame: Option<Arc<Frame>>,
    }
    impl Rrr2World {
        fn render(&mut self) -> Arc<Frame> {
            self.seq += 1;
            let mut img = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [110, 125, 70]).unwrap();
            draw_tool_tab(&mut img);
            draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
            let f = Arc::new(Frame {
                seq: self.seq,
                captured_at: self.clock.now(),
                captured_at_reliable: true,
                system_relative_time_100ns: Some((self.seq as i64) * 333_333),
                geometry_epoch: 1,
                width: REF_WIDTH,
                height: REF_HEIGHT,
                bgr: img.data().to_vec(),
            });
            self.last_frame = Some(Arc::clone(&f));
            f
        }
    }
    struct Rrr2Frames {
        world: Arc<Mutex<Rrr2World>>,
        clock: Arc<MockClock>,
    }
    impl FrameSource for Rrr2Frames {
        fn latest_frame(&self) -> Option<Arc<Frame>> {
            let mut w = self.world.lock().unwrap();
            if let Some(ref f) = w.last_frame {
                return Some(Arc::clone(f));
            }
            Some(w.render())
        }
        fn wait_frame_after_seq(&self, _: u64, _: Duration) -> Result<Arc<Frame>, PlatformError> {
            self.clock.advance(Duration::from_millis(25));
            Ok(self.world.lock().unwrap().render())
        }
        fn capture_fresh_after(
            &self,
            after: Instant,
            _: Duration,
        ) -> Result<Arc<Frame>, PlatformError> {
            if self.clock.now() <= after {
                self.clock.advance(
                    after.saturating_duration_since(self.clock.now()) + Duration::from_millis(5),
                );
            }
            Ok(self.world.lock().unwrap().render())
        }
        fn close(&self) {}
    }
    struct DummyReticle;
    impl ReticleClassifier for DummyReticle {
        fn classify(
            &mut self,
            _: &BgrImage,
            _: i32,
            _: i32,
        ) -> Result<ReticleClassification, VisionError> {
            Ok(ReticleClassification {
                label: ReticleClass::None,
                confidence: 0.9,
                probs: [0.9, 0.04, 0.03, 0.03],
            })
        }
    }
    struct Rrr2Backend {
        reticle: DummyReticle,
        static_line_x: u32,
    }
    impl PondAiBackend for Rrr2Backend {
        fn segment_inland(&mut self, _: &BgrImage) -> Result<InlandSegResult, VisionError> {
            let mut wl = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
            let mut water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
            fill_mask_rect(
                &mut wl,
                self.static_line_x.saturating_sub(6),
                120,
                self.static_line_x + 6,
                640,
            );
            fill_mask_rect(&mut water, 120, 140, 500, 620);
            Ok(make_seg(wl, water))
        }
        fn detect_fish(
            &mut self,
            _: &BgrImage,
            _: &FishDetOptions<'_>,
        ) -> Result<Vec<FishDetection>, VisionError> {
            Ok(vec![make_fish(310.0, 240.0, false)])
        }
        fn reticle_classifier(&mut self) -> &mut dyn ReticleClassifier {
            &mut self.reticle
        }
    }

    for (label, static_line_x) in [
        ("pre-existing left white line (x=520)", 520u32),
        ("pre-existing right white line unchanged (x=760)", 760u32),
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
        let world = Arc::new(Mutex::new(Rrr2World {
            clock: Arc::clone(&clock),
            seq: 0,
            last_frame: None,
        }));
        let frames: Arc<dyn FrameSource> = Arc::new(Rrr2Frames {
            world,
            clock: Arc::clone(&clock),
        });
        let tmp = make_temp_dir("rrr2_off_route");
        let ctx = TaskContext::new(
            1,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(tmp.0.clone())),
            None,
        );
        let mut backend = Rrr2Backend {
            reticle: DummyReticle,
            static_line_x,
        };
        let mut strategy = DirectFlickAimStrategy;
        let cfg = PondFishingConfig {
            max_catches: 1,
            no_catch_timeout_min: 5,
            ..Default::default()
        };
        let mut rcfg = PondRuntimeConfig::from_pond_config(&cfg);
        rcfg.pitch.steps = 1;
        rcfg.pitch.step_delay_ms = 0;
        rcfg.pitch.settle_ms = 0;
        rcfg.max_approach_pulses = 2;
        rcfg.max_patrol_ticks = Some(1);
        rcfg.save_safety_diagnostics = false;

        let summary = run_pond_fishing_with_backend(
            &cfg,
            &ctx,
            &mut backend,
            &mut strategy,
            CalibrationStore::memory_only(),
            &rcfg,
        )
        .expect("RRR2 blocked off-route test must exit cleanly");
        let rec = input.recorded();
        let pure_left_pulses = rec
            .iter()
            .filter(|ev| {
                matches!(
                    ev,
                    RecordedInput::SetHeldDiff { keys_down, .. }
                        if keys_down.len() == 1 && keys_down.contains(&LogicalKey::MoveLeft)
                )
            })
            .count();
        let pure_right_pulses = rec
            .iter()
            .filter(|ev| {
                matches!(
                    ev,
                    RecordedInput::SetHeldDiff { keys_down, .. }
                        if keys_down.len() == 1 && keys_down.contains(&LogicalKey::MoveRight)
                )
            })
            .count();
        assert_eq!(
            summary.approach_attempts, 1,
            "RRR2 ({label}): expected 1 approach attempt"
        );
        assert_eq!(
            pure_left_pulses, 2,
            "RRR2 ({label}): expected 2 attempted pure-MoveLeft approach pulses"
        );
        assert_eq!(
            summary.return_steps, 0,
            "RRR2 ({label}): blocked unconfirmed pulses with unchanged off-route line must NOT emit reverse return steps"
        );
        assert_eq!(
            pure_right_pulses, 0,
            "RRR2 ({label}): must NOT emit reverse pure-MoveRight return pulses when blocked off-route"
        );
        if static_line_x < 640 {
            assert_eq!(
                recorded_key_down_count(&rec, LogicalKey::MoveRight),
                0,
                "RRR2 ({label}): must NEVER press MoveRight away from a left-side white line"
            );
        }
        assert_walk_only_and_zero_move_abs(&rec);
    }
}

#[test]
fn pr14_pond_fish_detection_thresholds_and_player_sprite_hud_mask() {
    use crate::tasks::fishing::ai::build_player_sprite_mask;
    use crate::tasks::pond::runner::{
        build_pond_fish_hud_mask, POND_FISH_CONF_THRESHOLD, POND_GOLD_CONF_THRESHOLD,
    };

    assert!((POND_FISH_CONF_THRESHOLD - 0.35).abs() < 1e-6);
    assert!((POND_GOLD_CONF_THRESHOLD - 0.36).abs() < 1e-6);

    // Verify `build_pond_fish_hud_mask` merges `build_player_sprite_mask` into `hud_mask`.
    let img = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [80, 90, 70]).unwrap();
    let hud = build_pond_fish_hud_mask(&img);
    let sprite = build_player_sprite_mask(REF_WIDTH, REF_HEIGHT);
    let mut sprite_px = 0usize;
    for (&h_px, &s_px) in hud.iter().zip(sprite.iter()) {
        if s_px > 0 {
            sprite_px += 1;
            assert_eq!(
                h_px, 255,
                "every player sprite pixel must be masked inside pond hud_mask"
            );
        }
    }
    assert!(sprite_px > 1000, "player sprite mask must be non-trivial");

    // Verify `run_pond_fishing_with_backend` passes conf_fish=0.35, conf_gold=0.36 and
    // player-masked `hud_mask` into `PondAiBackend::detect_fish`.
    let observed_opts = Arc::new(Mutex::new(Vec::<(f32, f32, bool)>::new()));
    let obs_c = Arc::clone(&observed_opts);
    struct InspectFishOptsBackend {
        obs: Arc<Mutex<Vec<(f32, f32, bool)>>>,
        seg: InlandSegResult,
        reticle: DummyReticleClassifier,
    }
    struct DummyReticleClassifier;
    impl ReticleClassifier for DummyReticleClassifier {
        fn classify(
            &mut self,
            _: &BgrImage,
            _: i32,
            _: i32,
        ) -> Result<ReticleClassification, VisionError> {
            Ok(ReticleClassification {
                label: ReticleClass::None,
                confidence: 1.0,
                probs: [1.0, 0.0, 0.0, 0.0],
            })
        }
    }
    impl PondAiBackend for InspectFishOptsBackend {
        fn segment_inland(&mut self, _: &BgrImage) -> Result<InlandSegResult, VisionError> {
            Ok(self.seg.clone())
        }
        fn detect_fish(
            &mut self,
            _: &BgrImage,
            opts: &FishDetOptions<'_>,
        ) -> Result<Vec<FishDetection>, VisionError> {
            // Player feet center (640, 420) must be masked in `hud_mask`.
            let feet_masked = opts
                .hud_mask
                .is_some_and(|m| m[(420 * REF_WIDTH + 640) as usize] > 0);
            self.obs
                .lock()
                .unwrap()
                .push((opts.conf_fish, opts.conf_gold, feet_masked));
            Ok(Vec::new())
        }
        fn reticle_classifier(&mut self) -> &mut dyn ReticleClassifier {
            &mut self.reticle
        }
    }

    let (ctx, _input, _clock, _stop, _world, _tmp) = build_test_harness(|_| {});
    let mut wl = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    let mut water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    fill_mask_rect(&mut wl, 634, 120, 646, 640);
    fill_mask_rect(&mut water, 120, 140, 480, 620);
    let mut backend = InspectFishOptsBackend {
        obs: obs_c,
        seg: make_seg(wl, water),
        reticle: DummyReticleClassifier,
    };
    let mut aim = DirectFlickAimStrategy;
    let cfg = PondFishingConfig {
        max_catches: 1,
        no_catch_timeout_min: 5,
        ..PondFishingConfig::default()
    };
    let mut rt_cfg = PondRuntimeConfig::from_pond_config(&cfg);
    rt_cfg.pitch.steps = 1;
    rt_cfg.pitch.step_delay_ms = 0;
    rt_cfg.pitch.settle_ms = 0;
    rt_cfg.max_patrol_ticks = Some(1);

    let _ = run_pond_fishing_with_backend(
        &cfg,
        &ctx,
        &mut backend,
        &mut aim,
        CalibrationStore::memory_only(),
        &rt_cfg,
    )
    .expect("pond inspect run must succeed");

    let calls = observed_opts.lock().unwrap().clone();
    assert!(!calls.is_empty(), "detect_fish must be called during pond patrol");
    for (cf, cg, feet_masked) in calls {
        assert!((cf - 0.35).abs() < 1e-6, "expected conf_fish=0.35, got {cf}");
        assert!((cg - 0.36).abs() < 1e-6, "expected conf_gold=0.36, got {cg}");
        assert!(feet_masked, "player sprite feet (640, 420) must be masked in hud_mask");
    }
}

// ===========================================================================
// PR-2 Long-Run Hardening Tests (Circuit Breakers, Night Airwall, Light Pitch,
// Periodic Rod Recheck, Delayed Dialogue Recovery & HUD Occlusion Convergence)
// ===========================================================================

struct Pr2NoopReticle;
impl ReticleClassifier for Pr2NoopReticle {
    fn classify(&mut self, _: &BgrImage, _: i32, _: i32) -> Result<ReticleClassification, VisionError> {
        Ok(ReticleClassification {
            label: ReticleClass::None,
            confidence: 0.9,
            probs: [0.9, 0.04, 0.03, 0.03],
        })
    }
}

#[test]
fn pr2_pond_patrol_anti_loop_circuit_breakers_safety_stop() {
    #[derive(Clone, Copy)]
    enum BreakerScenario {
        StartupMissing,
        LostLineAfterStart,
        FailedTurnarounds,
        LoopStalled,
    }

    struct BreakerWorld {
        clock: Arc<MockClock>,
        seq: u64,
        last_frame: Option<Arc<Frame>>,
    }
    impl BreakerWorld {
        fn render(&mut self) -> Arc<Frame> {
            self.seq += 1;
            // Static textured scene -> phase correlation measures 0 shift on every walk step.
            let mut img = textured_scene(0, 0);
            draw_tool_tab(&mut img);
            draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
            let f = Arc::new(Frame {
                seq: self.seq,
                captured_at: self.clock.now(),
                captured_at_reliable: true,
                system_relative_time_100ns: Some((self.seq as i64) * 333_333),
                geometry_epoch: 1,
                width: REF_WIDTH,
                height: REF_HEIGHT,
                bgr: img.data().to_vec(),
            });
            self.last_frame = Some(Arc::clone(&f));
            f
        }
    }
    struct BreakerFrames {
        world: Arc<Mutex<BreakerWorld>>,
        clock: Arc<MockClock>,
    }
    impl FrameSource for BreakerFrames {
        fn latest_frame(&self) -> Option<Arc<Frame>> {
            let mut w = self.world.lock().unwrap();
            if let Some(ref f) = w.last_frame {
                return Some(Arc::clone(f));
            }
            Some(w.render())
        }
        fn wait_frame_after_seq(&self, _: u64, _: Duration) -> Result<Arc<Frame>, PlatformError> {
            self.clock.advance(Duration::from_millis(25));
            Ok(self.world.lock().unwrap().render())
        }
        fn capture_fresh_after(&self, after: Instant, _: Duration) -> Result<Arc<Frame>, PlatformError> {
            if self.clock.now() <= after {
                self.clock
                    .advance(after.saturating_duration_since(self.clock.now()) + Duration::from_millis(5));
            }
            Ok(self.world.lock().unwrap().render())
        }
        fn close(&self) {}
    }

    struct BreakerBackend {
        scenario: BreakerScenario,
        seg_calls: usize,
        reticle: Pr2NoopReticle,
    }
    impl PondAiBackend for BreakerBackend {
        fn segment_inland(&mut self, _: &BgrImage) -> Result<InlandSegResult, VisionError> {
            self.seg_calls += 1;
            let mut wl = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
            let water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
            match self.scenario {
                BreakerScenario::StartupMissing => {}
                BreakerScenario::LostLineAfterStart => {
                    if self.seg_calls == 1 {
                        fill_mask_rect(&mut wl, 634, 120, 646, 640);
                    }
                }
                BreakerScenario::FailedTurnarounds => {
                    // Dead-end white line behind feet: never locks reverse line.
                    fill_mask_rect(&mut wl, 632, 470, 648, 680);
                }
                BreakerScenario::LoopStalled => {
                    // Straight white line ahead, but scene never shifts -> stalls repeatedly.
                    fill_mask_rect(&mut wl, 634, 120, 646, 640);
                }
            }
            Ok(make_seg(wl, water))
        }
        fn detect_fish(&mut self, _: &BgrImage, _: &FishDetOptions<'_>) -> Result<Vec<FishDetection>, VisionError> {
            Ok(Vec::new())
        }
        fn reticle_classifier(&mut self) -> &mut dyn ReticleClassifier {
            &mut self.reticle
        }
    }

    let run_scenario = |scenario: BreakerScenario| -> (String, Vec<RecordedInput>) {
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
        let world = Arc::new(Mutex::new(BreakerWorld {
            clock: Arc::clone(&clock),
            seq: 0,
            last_frame: None,
        }));
        let frames: Arc<dyn FrameSource> = Arc::new(BreakerFrames {
            world,
            clock: Arc::clone(&clock),
        });
        let tmp = make_temp_dir("pr2_breaker");
        let ctx = TaskContext::new(
            1,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(tmp.0.clone())),
            None,
        );
        let mut backend = BreakerBackend {
            scenario,
            seg_calls: 0,
            reticle: Pr2NoopReticle,
        };
        let mut strategy = DirectFlickAimStrategy;
        let cfg = PondFishingConfig {
            max_catches: 1,
            no_catch_timeout_min: 10,
            patrol_mode: PondPatrolMode::WhiteLine,
            route_mode: match scenario {
                BreakerScenario::FailedTurnarounds => PondRouteMode::Turnaround,
                _ => PondRouteMode::Loop,
            },
            ..Default::default()
        };
        let mut rcfg = PondRuntimeConfig::from_pond_config(&cfg);
        rcfg.pitch.steps = 1;
        rcfg.pitch.step_delay_ms = 0;
        rcfg.pitch.settle_ms = 0;
        rcfg.startup_route_confirm_max_ticks = 3;
        rcfg.patrol.max_consecutive_search_sweeps = 4;
        rcfg.patrol.dead_end_confirm_ticks = 1;
        rcfg.patrol.max_consecutive_failed_turnarounds = 2;
        rcfg.patrol.stall_confirm_ticks = 2;
        rcfg.patrol.max_loop_stall_recoveries = 2;
        rcfg.patrol.pivot_settle_ms = 5;
        rcfg.patrol.walk_pulse_ms = 40;
        rcfg.move_settle_ms = 5;
        rcfg.save_safety_diagnostics = false;

        let err = run_pond_fishing_with_backend(
            &cfg,
            &ctx,
            &mut backend,
            &mut strategy,
            CalibrationStore::memory_only(),
            &rcfg,
        )
        .expect_err("circuit breaker scenario must converge to SafetyStop");
        let rec = input.recorded();
        assert_walk_only_and_zero_move_abs(&rec);
        assert!(input.held_inputs().is_empty());
        match err {
            RuntimeError::SafetyStop { code, .. } => (code, rec),
            other => panic!("expected SafetyStop, got {other:?}"),
        }
    };

    let (c1, _) = run_scenario(BreakerScenario::StartupMissing);
    assert_eq!(c1, "pond_startup_route_missing");

    let (c2, _) = run_scenario(BreakerScenario::LostLineAfterStart);
    assert_eq!(c2, "pond_route_lost");

    let (c3, _) = run_scenario(BreakerScenario::FailedTurnarounds);
    assert_eq!(c3, "pond_turnaround_failed");

    let (c4, _) = run_scenario(BreakerScenario::LoopStalled);
    assert_eq!(c4, "pond_loop_stalled");
}

#[test]
fn pr2_approach_bounded_unmeasured_streak_exits_early_in_dark() {
    struct DarkWorld {
        clock: Arc<MockClock>,
        seq: u64,
        last_frame: Option<Arc<Frame>>,
    }
    impl DarkWorld {
        fn render(&mut self) -> Arc<Frame> {
            self.seq += 1;
            let mut img = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [28, 30, 32]).unwrap();
            draw_tool_tab(&mut img);
            draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
            let f = Arc::new(Frame {
                seq: self.seq,
                captured_at: self.clock.now(),
                captured_at_reliable: true,
                system_relative_time_100ns: Some((self.seq as i64) * 333_333),
                geometry_epoch: 1,
                width: REF_WIDTH,
                height: REF_HEIGHT,
                bgr: img.data().to_vec(),
            });
            self.last_frame = Some(Arc::clone(&f));
            f
        }
    }
    struct DarkFrames {
        world: Arc<Mutex<DarkWorld>>,
        clock: Arc<MockClock>,
    }
    impl FrameSource for DarkFrames {
        fn latest_frame(&self) -> Option<Arc<Frame>> {
            let mut w = self.world.lock().unwrap();
            if let Some(ref f) = w.last_frame {
                return Some(Arc::clone(f));
            }
            Some(w.render())
        }
        fn wait_frame_after_seq(&self, _: u64, _: Duration) -> Result<Arc<Frame>, PlatformError> {
            self.clock.advance(Duration::from_millis(25));
            Ok(self.world.lock().unwrap().render())
        }
        fn capture_fresh_after(&self, after: Instant, _: Duration) -> Result<Arc<Frame>, PlatformError> {
            if self.clock.now() <= after {
                self.clock
                    .advance(after.saturating_duration_since(self.clock.now()) + Duration::from_millis(5));
            }
            Ok(self.world.lock().unwrap().render())
        }
        fn close(&self) {}
    }
    struct DarkBackend {
        reticle: Pr2NoopReticle,
    }
    impl PondAiBackend for DarkBackend {
        fn segment_inland(&mut self, _: &BgrImage) -> Result<InlandSegResult, VisionError> {
            let mut wl = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
            let mut water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
            fill_mask_rect(&mut wl, 634, 120, 646, 640);
            fill_mask_rect(&mut water, 120, 140, 530, 620);
            Ok(make_seg(wl, water))
        }
        fn detect_fish(&mut self, _: &BgrImage, _: &FishDetOptions<'_>) -> Result<Vec<FishDetection>, VisionError> {
            Ok(vec![make_fish(310.0, 240.0, false)])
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
    let world = Arc::new(Mutex::new(DarkWorld {
        clock: Arc::clone(&clock),
        seq: 0,
        last_frame: None,
    }));
    let frames: Arc<dyn FrameSource> = Arc::new(DarkFrames {
        world,
        clock: Arc::clone(&clock),
    });
    let tmp = make_temp_dir("pr2_dark_approach");
    let ctx = TaskContext::new(
        1,
        frames,
        Arc::clone(&input) as Arc<dyn InputController>,
        Arc::new(StopSignal::new()),
        Arc::clone(&clock) as Arc<dyn Clock>,
        Arc::new(DiagnosticWriter::with_defaults(tmp.0.clone())),
        None,
    );
    let mut backend = DarkBackend {
        reticle: Pr2NoopReticle,
    };
    let mut strategy = DirectFlickAimStrategy;
    let cfg = PondFishingConfig {
        max_catches: 1,
        no_catch_timeout_min: 5,
        ..Default::default()
    };
    let mut rcfg = PondRuntimeConfig::from_pond_config(&cfg);
    rcfg.pitch.steps = 1;
    rcfg.pitch.step_delay_ms = 0;
    rcfg.pitch.settle_ms = 0;
    rcfg.max_approach_pulses = 6;
    rcfg.max_approach_unmeasured_streak = 3;
    rcfg.max_patrol_ticks = Some(1);
    rcfg.save_safety_diagnostics = false;

    let _ = run_pond_fishing_with_backend(
        &cfg,
        &ctx,
        &mut backend,
        &mut strategy,
        CalibrationStore::memory_only(),
        &rcfg,
    )
    .expect("bounded dark approach must finish cleanly");
    assert_eq!(
        recorded_key_down_count(&input.recorded(), LogicalKey::MoveLeft),
        3,
        "consecutive low-texture None frames must boundedly exit approach at max_approach_unmeasured_streak=3 instead of burning all 6 pulses"
    );
    assert_walk_only_and_zero_move_abs(&input.recorded());
}

#[test]
fn pr2_light_pitch_self_heal_resets_tracking_and_zero_move_abs() {
    struct TrackingAimStrategy {
        resets: Arc<AtomicUsize>,
        casts: usize,
    }
    impl PondAimStrategy for TrackingAimStrategy {
        fn reset_patrol_tracking(&mut self) {
            self.resets.fetch_add(1, Ordering::SeqCst);
        }
        fn aim_and_cast(
            &mut self,
            _ctx: &TaskContext,
            _vision: &FishingVision,
            _stamina: &StaminaVision,
            guard: &mut FishingStopGuard,
            _classifier: &mut dyn ReticleClassifier,
            _tracker: &mut AdaptiveFlickTracker,
            _target: &FishDetection,
            _seg: &InlandSegResult,
            _cast_cfg: &FlickCastConfig,
        ) -> Result<FlickCastOutcome, RuntimeError> {
            self.casts += 1;
            guard.note_cancelled();
            Ok(FlickCastOutcome::Cancelled {
                reason: FlickCancelReason::OutOfRangeRed,
                on_red: true,
                steps: 1,
            })
        }
    }

    struct PitchWorld {
        clock: Arc<MockClock>,
        input: Arc<MockInputController>,
        seq: u64,
        last_frame: Option<Arc<Frame>>,
        pitch_y_shift: i32,
        seen_dy_events: usize,
    }
    impl PitchWorld {
        fn render(&mut self) -> Arc<Frame> {
            self.seq += 1;
            let rec = self.input.recorded();
            let dy_events = rec
                .iter()
                .filter(|r| matches!(r, RecordedInput::Action(InputAction::MoveRel3d { dy, .. }) if *dy > 0))
                .count();
            if dy_events > self.seen_dy_events {
                // Shift image dramatically when pitching to verify pitch displacement NEVER
                // leaks into patrol motion / skip zone tracking!
                self.pitch_y_shift += ((dy_events - self.seen_dy_events) as i32) * 80;
                self.seen_dy_events = dy_events;
            }
            let mut img = textured_scene(0, self.pitch_y_shift);
            draw_tool_tab(&mut img);
            draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
            let f = Arc::new(Frame {
                seq: self.seq,
                captured_at: self.clock.now(),
                captured_at_reliable: true,
                system_relative_time_100ns: Some((self.seq as i64) * 333_333),
                geometry_epoch: 1,
                width: REF_WIDTH,
                height: REF_HEIGHT,
                bgr: img.data().to_vec(),
            });
            self.last_frame = Some(Arc::clone(&f));
            f
        }
    }
    struct PitchFrames {
        world: Arc<Mutex<PitchWorld>>,
        clock: Arc<MockClock>,
        fresh_after_calls: Arc<AtomicUsize>,
    }
    impl FrameSource for PitchFrames {
        fn latest_frame(&self) -> Option<Arc<Frame>> {
            let mut w = self.world.lock().unwrap();
            if let Some(ref f) = w.last_frame {
                return Some(Arc::clone(f));
            }
            Some(w.render())
        }
        fn wait_frame_after_seq(&self, _: u64, _: Duration) -> Result<Arc<Frame>, PlatformError> {
            self.clock.advance(Duration::from_millis(25));
            Ok(self.world.lock().unwrap().render())
        }
        fn capture_fresh_after(&self, after: Instant, _: Duration) -> Result<Arc<Frame>, PlatformError> {
            self.fresh_after_calls.fetch_add(1, Ordering::SeqCst);
            if self.clock.now() <= after {
                self.clock
                    .advance(after.saturating_duration_since(self.clock.now()) + Duration::from_millis(5));
            }
            Ok(self.world.lock().unwrap().render())
        }
        fn close(&self) {}
    }
    struct PitchBackend {
        fish_calls: usize,
        reticle: Pr2NoopReticle,
    }
    impl PondAiBackend for PitchBackend {
        fn segment_inland(&mut self, _: &BgrImage) -> Result<InlandSegResult, VisionError> {
            let mut wl = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
            let mut water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
            fill_mask_rect(&mut wl, 634, 120, 646, 640);
            fill_mask_rect(&mut water, 120, 140, 560, 620);
            Ok(make_seg(wl, water))
        }
        fn detect_fish(&mut self, _: &BgrImage, _: &FishDetOptions<'_>) -> Result<Vec<FishDetection>, VisionError> {
            self.fish_calls += 1;
            if self.fish_calls == 1 {
                // Immediately castable fish -> triggers Cancelled -> recovery light_pitch!
                Ok(vec![make_fish(480.0, 400.0, false)])
            } else {
                Ok(Vec::new())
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
    let world = Arc::new(Mutex::new(PitchWorld {
        clock: Arc::clone(&clock),
        input: Arc::clone(&input),
        seq: 0,
        last_frame: None,
        pitch_y_shift: 0,
        seen_dy_events: 0,
    }));
    let fresh_after_calls = Arc::new(AtomicUsize::new(0));
    let frames: Arc<dyn FrameSource> = Arc::new(PitchFrames {
        world,
        clock: Arc::clone(&clock),
        fresh_after_calls: Arc::clone(&fresh_after_calls),
    });
    let tmp = make_temp_dir("pr2_light_pitch");
    let ctx = TaskContext::new(
        1,
        frames,
        Arc::clone(&input) as Arc<dyn InputController>,
        Arc::new(StopSignal::new()),
        Arc::clone(&clock) as Arc<dyn Clock>,
        Arc::new(DiagnosticWriter::with_defaults(tmp.0.clone())),
        None,
    );
    let resets = Arc::new(AtomicUsize::new(0));
    let mut backend = PitchBackend {
        fish_calls: 0,
        reticle: Pr2NoopReticle,
    };
    let mut strategy = TrackingAimStrategy {
        resets: Arc::clone(&resets),
        casts: 0,
    };
    let cfg = PondFishingConfig {
        max_catches: 1,
        no_catch_timeout_min: 5,
        ..Default::default()
    };
    let mut rcfg = PondRuntimeConfig::from_pond_config(&cfg);
    rcfg.pitch.steps = 1;
    rcfg.pitch.step_delay_ms = 0;
    rcfg.pitch.settle_ms = 0;
    rcfg.light_pitch = PitchConfig {
        steps: 2,
        dy_step: 200,
        step_delay_ms: 0,
        settle_ms: 20,
    };
    rcfg.max_approach_pulses = 0;
    rcfg.max_patrol_ticks = Some(1);
    rcfg.save_safety_diagnostics = false;

    let _ = run_pond_fishing_with_backend(
        &cfg,
        &ctx,
        &mut backend,
        &mut strategy,
        CalibrationStore::memory_only(),
        &rcfg,
    )
    .expect("light pitch recovery run must succeed");

    let rec = input.recorded();
    assert_walk_only_and_zero_move_abs(&rec);
    let dy_moves: Vec<i32> = rec
        .iter()
        .filter_map(|r| match r {
            RecordedInput::Action(InputAction::MoveRel3d { dx: 0, dy }) if *dy > 0 => Some(*dy),
            _ => None,
        })
        .collect();
    // 1 startup pitch step + 2 recovery light_pitch steps = 3 MoveRel3d(0, 200)
    assert_eq!(dy_moves, vec![200, 200, 200]);
    assert!(
        resets.load(Ordering::SeqCst) >= 1,
        "light pitch must call aim_strategy.reset_patrol_tracking()"
    );
    assert!(
        fresh_after_calls.load(Ordering::SeqCst) >= 2,
        "startup and recovery light pitch must both sample causal settled frames via capture_fresh_after"
    );
}

#[test]
fn pr2_periodic_idle_rod_recheck_debounce_and_safety_stop() {
    #[derive(Clone, Copy)]
    enum RodCase {
        FlickerTwoFrames,
        MissingThreeFramesRecover,
        EquipAlwaysFails,
    }

    struct RodWorld {
        clock: Arc<MockClock>,
        input: Arc<MockInputController>,
        case: RodCase,
        seq: u64,
        patrol_frames: usize,
        tab_presses_seen: usize,
        rod_restored: bool,
        last_frame: Option<Arc<Frame>>,
    }
    impl RodWorld {
        fn render(&mut self) -> Arc<Frame> {
            self.seq += 1;
            let rec = self.input.recorded();
            let tabs = recorded_key_down_count(&rec, LogicalKey::ToolWheel);
            let held = self.input.held_inputs();
            if tabs > self.tab_presses_seen {
                self.tab_presses_seen = tabs;
                if matches!(self.case, RodCase::MissingThreeFramesRecover) {
                    self.rod_restored = true;
                }
            }

            let mut img = textured_scene(0, 0);
            if held.keys.contains(&LogicalKey::ToolWheel) {
                if matches!(self.case, RodCase::MissingThreeFramesRecover) {
                    draw_wheel_rod(&mut img, crate::tasks::fishing::WHEEL_ROD_DEFAULT_XY, true);
                }
                // In EquipAlwaysFails, wheel shows no rod slot so every equip attempt fails.
            } else {
                draw_tool_tab(&mut img);
                // First 2 frames are startup equip + startup pitch; afterwards count patrol frames.
                let show_rod = if self.seq <= 2 {
                    true
                } else {
                    self.patrol_frames += 1;
                    match self.case {
                        // Only 2 consecutive frames miss the rod icon -> must NOT press Tab!
                        RodCase::FlickerTwoFrames => self.patrol_frames > 2,
                        RodCase::MissingThreeFramesRecover => self.rod_restored,
                        RodCase::EquipAlwaysFails => false,
                    }
                };
                if show_rod {
                    draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                }
            }
            let f = Arc::new(Frame {
                seq: self.seq,
                captured_at: self.clock.now(),
                captured_at_reliable: true,
                system_relative_time_100ns: Some((self.seq as i64) * 333_333),
                geometry_epoch: 1,
                width: REF_WIDTH,
                height: REF_HEIGHT,
                bgr: img.data().to_vec(),
            });
            self.last_frame = Some(Arc::clone(&f));
            f
        }
    }
    struct RodFrames {
        world: Arc<Mutex<RodWorld>>,
        clock: Arc<MockClock>,
    }
    impl FrameSource for RodFrames {
        fn latest_frame(&self) -> Option<Arc<Frame>> {
            let mut w = self.world.lock().unwrap();
            if let Some(ref f) = w.last_frame {
                return Some(Arc::clone(f));
            }
            Some(w.render())
        }
        fn wait_frame_after_seq(&self, _: u64, _: Duration) -> Result<Arc<Frame>, PlatformError> {
            self.clock.advance(Duration::from_millis(25));
            Ok(self.world.lock().unwrap().render())
        }
        fn capture_fresh_after(&self, after: Instant, _: Duration) -> Result<Arc<Frame>, PlatformError> {
            if self.clock.now() <= after {
                self.clock
                    .advance(after.saturating_duration_since(self.clock.now()) + Duration::from_millis(5));
            }
            Ok(self.world.lock().unwrap().render())
        }
        fn close(&self) {}
    }
    struct LineBackend {
        reticle: Pr2NoopReticle,
    }
    impl PondAiBackend for LineBackend {
        fn segment_inland(&mut self, _: &BgrImage) -> Result<InlandSegResult, VisionError> {
            let mut wl = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
            fill_mask_rect(&mut wl, 634, 120, 646, 640);
            Ok(make_seg(wl, vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize]))
        }
        fn detect_fish(&mut self, _: &BgrImage, _: &FishDetOptions<'_>) -> Result<Vec<FishDetection>, VisionError> {
            Ok(Vec::new())
        }
        fn reticle_classifier(&mut self) -> &mut dyn ReticleClassifier {
            &mut self.reticle
        }
    }

    let run_case = |case: RodCase| -> (Result<PondRunSummary, RuntimeError>, usize) {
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
        let world = Arc::new(Mutex::new(RodWorld {
            clock: Arc::clone(&clock),
            input: Arc::clone(&input),
            case,
            seq: 0,
            patrol_frames: 0,
            tab_presses_seen: 0,
            rod_restored: false,
            last_frame: None,
        }));
        let frames: Arc<dyn FrameSource> = Arc::new(RodFrames {
            world,
            clock: Arc::clone(&clock),
        });
        let tmp = make_temp_dir("pr2_rod_recheck");
        let ctx = TaskContext::new(
            1,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(tmp.0.clone())),
            None,
        );
        let mut backend = LineBackend {
            reticle: Pr2NoopReticle,
        };
        let mut strategy = DirectFlickAimStrategy;
        let cfg = PondFishingConfig {
            max_catches: 1,
            no_catch_timeout_min: 5,
            ..Default::default()
        };
        let mut rcfg = PondRuntimeConfig::from_pond_config(&cfg);
        rcfg.pitch.steps = 1;
        rcfg.pitch.step_delay_ms = 0;
        rcfg.pitch.settle_ms = 0;
        rcfg.rod.max_attempts = 1;
        rcfg.rod.wheel_open_wait_ms = 10;
        rcfg.rod.wheel_retry_wait_ms = 10;
        rcfg.rod.wheel_nudge_settle_ms = 10;
        rcfg.rod.release_settle_ms = 10;
        rcfg.rod.retry_cooldown_ms = 10;
        rcfg.rod_missing_confirm_frames = 3;
        rcfg.max_consecutive_rod_equip_failures = 2;
        rcfg.patrol.walk_pulse_ms = 40;
        rcfg.move_settle_ms = 5;
        rcfg.max_patrol_ticks = match case {
            RodCase::EquipAlwaysFails => None,
            _ => Some(4),
        };
        rcfg.save_safety_diagnostics = false;

        let res = run_pond_fishing_with_backend(
            &cfg,
            &ctx,
            &mut backend,
            &mut strategy,
            CalibrationStore::memory_only(),
            &rcfg,
        );
        let rec = input.recorded();
        assert_walk_only_and_zero_move_abs(&rec);
        let tab_downs = recorded_key_down_count(&rec, LogicalKey::ToolWheel);
        (res, tab_downs)
    };

    // Subcase A: 2-frame transient flicker -> ZERO Tab presses!
    let (res_a, tabs_a) = run_case(RodCase::FlickerTwoFrames);
    assert!(res_a.is_ok(), "2-frame flicker must continue cleanly, got {res_a:?}");
    assert_eq!(tabs_a, 0, "1-2 frame rod flicker must NOT press Tab");

    // Subcase B: >= 3 consecutive missing frames -> triggers Tab re-equip and recovers cleanly.
    let (res_b, tabs_b) = run_case(RodCase::MissingThreeFramesRecover);
    assert!(res_b.is_ok(), "3-frame missing rod must self-heal via Tab, got {res_b:?}");
    assert_eq!(tabs_b, 1, "3-frame missing rod must invoke Tab wheel once");

    // Subcase C: Consecutive equip failures converge to SafetyStop("rod_equip_failed").
    let (res_c, tabs_c) = run_case(RodCase::EquipAlwaysFails);
    assert!(tabs_c >= 2 && tabs_c <= 4, "bounded Tab attempts before SafetyStop, got {tabs_c}");
    match res_c {
        Err(RuntimeError::SafetyStop { code, .. }) => assert_eq!(code, "rod_equip_failed"),
        other => panic!("expected SafetyStop(rod_equip_failed), got {other:?}"),
    }
}

#[test]
fn pr2_rod_recovery_delayed_dialogue_self_heal_and_hud_occlusion_safety_stop() {
    // Subcase A: Failed rod reset encounters delayed catch dialogue -> self-heals via Interact
    // without failing or pressing Esc!
    {
        struct CancelledCastStrategy {
            fired: Arc<AtomicBool>,
        }
        impl PondAimStrategy for CancelledCastStrategy {
            fn aim_and_cast(
                &mut self,
                ctx: &TaskContext,
                _vision: &FishingVision,
                _stamina: &StaminaVision,
                guard: &mut FishingStopGuard,
                _classifier: &mut dyn ReticleClassifier,
                _tracker: &mut AdaptiveFlickTracker,
                _target: &FishDetection,
                _seg: &InlandSegResult,
                _cast_cfg: &FlickCastConfig,
            ) -> Result<FlickCastOutcome, RuntimeError> {
                self.fired.store(true, Ordering::SeqCst);
                let prev_seq = ctx.latest_frame().map_or(0, |f| f.seq);
                let _ = ctx.wait_frame_after_seq(prev_seq, Duration::from_millis(500))?;
                guard.note_cancelled();
                Ok(FlickCastOutcome::Cancelled {
                    reason: FlickCancelReason::ReticleLost,
                    on_red: false,
                    steps: 1,
                })
            }
        }
        struct DelayedDlgWorld {
            clock: Arc<MockClock>,
            input: Arc<MockInputController>,
            fired: Arc<AtomicBool>,
            seq: u64,
            after_cancel_frames: usize,
            last_frame: Option<Arc<Frame>>,
        }
        impl DelayedDlgWorld {
            fn render(&mut self) -> Arc<Frame> {
                self.seq += 1;
                let mut img = textured_scene(0, 0);
                let dismissed =
                    recorded_key_down_count(&self.input.recorded(), LogicalKey::Interact) > 0;
                if self.fired.load(Ordering::SeqCst) && !dismissed {
                    self.after_cancel_frames += 1;
                    if self.after_cancel_frames <= 1 {
                        // Triggers `reset_active_rod_with_guard`
                        draw_white_rod_icon(&mut img, ROD_ACTION_ACTIVE_ROI);
                    } else {
                        // Delayed catch dialogue pops up during rod reset -> causes reset to return
                        // `Ok(false)` and lets `require_idle_rod_recovery` self-heal via Interact!
                        draw_catch_dialogue_teardrop(&mut img);
                    }
                } else {
                    draw_tool_tab(&mut img);
                    draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                }
                let f = Arc::new(Frame {
                    seq: self.seq,
                    captured_at: self.clock.now(),
                    captured_at_reliable: true,
                    system_relative_time_100ns: Some((self.seq as i64) * 333_333),
                    geometry_epoch: 1,
                    width: REF_WIDTH,
                    height: REF_HEIGHT,
                    bgr: img.data().to_vec(),
                });
                self.last_frame = Some(Arc::clone(&f));
                f
            }
        }
        struct DelayedDlgFrames {
            world: Arc<Mutex<DelayedDlgWorld>>,
            clock: Arc<MockClock>,
        }
        impl FrameSource for DelayedDlgFrames {
            fn latest_frame(&self) -> Option<Arc<Frame>> {
                let mut w = self.world.lock().unwrap();
                if let Some(ref f) = w.last_frame {
                    return Some(Arc::clone(f));
                }
                Some(w.render())
            }
            fn wait_frame_after_seq(&self, _: u64, _: Duration) -> Result<Arc<Frame>, PlatformError> {
                self.clock.advance(Duration::from_millis(25));
                Ok(self.world.lock().unwrap().render())
            }
            fn capture_fresh_after(&self, after: Instant, _: Duration) -> Result<Arc<Frame>, PlatformError> {
                if self.clock.now() <= after {
                    self.clock
                        .advance(after.saturating_duration_since(self.clock.now()) + Duration::from_millis(5));
                }
                Ok(self.world.lock().unwrap().render())
            }
            fn close(&self) {}
        }
        struct OneFishBackend {
            calls: usize,
            reticle: Pr2NoopReticle,
        }
        impl PondAiBackend for OneFishBackend {
            fn segment_inland(&mut self, _: &BgrImage) -> Result<InlandSegResult, VisionError> {
                let mut wl = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
                let mut water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
                fill_mask_rect(&mut wl, 634, 120, 646, 640);
                fill_mask_rect(&mut water, 120, 140, 560, 620);
                Ok(make_seg(wl, water))
            }
            fn detect_fish(&mut self, _: &BgrImage, _: &FishDetOptions<'_>) -> Result<Vec<FishDetection>, VisionError> {
                self.calls += 1;
                if self.calls == 1 {
                    Ok(vec![make_fish(480.0, 400.0, false)])
                } else {
                    Ok(Vec::new())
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
        let fired = Arc::new(AtomicBool::new(false));
        let world = Arc::new(Mutex::new(DelayedDlgWorld {
            clock: Arc::clone(&clock),
            input: Arc::clone(&input),
            fired: Arc::clone(&fired),
            seq: 0,
            after_cancel_frames: 0,
            last_frame: None,
        }));
        let frames: Arc<dyn FrameSource> = Arc::new(DelayedDlgFrames {
            world,
            clock: Arc::clone(&clock),
        });
        let tmp = make_temp_dir("pr2_delayed_dlg_recovery");
        let ctx = TaskContext::new(
            1,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(tmp.0.clone())),
            None,
        );
        let mut backend = OneFishBackend {
            calls: 0,
            reticle: Pr2NoopReticle,
        };
        let mut strategy = CancelledCastStrategy { fired };
        let cfg = PondFishingConfig {
            max_catches: 1,
            no_catch_timeout_min: 5,
            ..Default::default()
        };
        let mut rcfg = PondRuntimeConfig::from_pond_config(&cfg);
        rcfg.pitch.steps = 1;
        rcfg.pitch.step_delay_ms = 0;
        rcfg.pitch.settle_ms = 0;
        rcfg.light_pitch.steps = 0;
        rcfg.rod.active_reset_wait_ms = 20;
        rcfg.rod.retract_timeout_ms = 80;
        rcfg.rod.retract_retries = 1;
        rcfg.max_approach_pulses = 0;
        rcfg.max_patrol_ticks = Some(1);
        rcfg.save_safety_diagnostics = false;

        let summary = run_pond_fishing_with_backend(
            &cfg,
            &ctx,
            &mut backend,
            &mut strategy,
            CalibrationStore::memory_only(),
            &rcfg,
        )
        .expect("require_idle_rod_recovery must self-heal delayed catch dialogue");
        let rec = input.recorded();
        assert_walk_only_and_zero_move_abs(&rec);
        assert_eq!(recorded_key_down_count(&rec, LogicalKey::Cancel), 0);
        assert!(
            summary.core.stats.dialogues_dismissed >= 1,
            "delayed dialogue dismissal must be recorded"
        );
    }

    // Subcase B: Persistent non-dialogue HUD occlusion during patrol -> pure-release, ZERO Esc,
    // ZERO MoveAbs, returns `SafetyStop("hud_occluded")`, and writes UID-masked diagnostic PNG!
    {
        struct OccludedWorld {
            clock: Arc<MockClock>,
            seq: u64,
            last_frame: Option<Arc<Frame>>,
        }
        impl OccludedWorld {
            fn render(&mut self) -> Arc<Frame> {
                self.seq += 1;
                let mut img = textured_scene(0, 0);
                // Paint bright non-zero UID pixels in bottom-right UID region to prove UID masking!
                for y in 692..REF_HEIGHT {
                    for x in 1120..REF_WIDTH {
                        img.set_pixel(x, y, [255, 250, 245]);
                    }
                }
                if self.seq <= 2 {
                    draw_tool_tab(&mut img);
                    draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                }
                // From seq >= 3 onward: unknown non-dialogue modal occludes idle HUD completely!
                let f = Arc::new(Frame {
                    seq: self.seq,
                    captured_at: self.clock.now(),
                    captured_at_reliable: true,
                    system_relative_time_100ns: Some((self.seq as i64) * 333_333),
                    geometry_epoch: 1,
                    width: REF_WIDTH,
                    height: REF_HEIGHT,
                    bgr: img.data().to_vec(),
                });
                self.last_frame = Some(Arc::clone(&f));
                f
            }
        }
        struct OccludedFrames {
            world: Arc<Mutex<OccludedWorld>>,
            clock: Arc<MockClock>,
        }
        impl FrameSource for OccludedFrames {
            fn latest_frame(&self) -> Option<Arc<Frame>> {
                let mut w = self.world.lock().unwrap();
                if let Some(ref f) = w.last_frame {
                    return Some(Arc::clone(f));
                }
                Some(w.render())
            }
            fn wait_frame_after_seq(&self, _: u64, _: Duration) -> Result<Arc<Frame>, PlatformError> {
                self.clock.advance(Duration::from_millis(50));
                Ok(self.world.lock().unwrap().render())
            }
            fn capture_fresh_after(&self, after: Instant, _: Duration) -> Result<Arc<Frame>, PlatformError> {
                if self.clock.now() <= after {
                    self.clock
                        .advance(after.saturating_duration_since(self.clock.now()) + Duration::from_millis(5));
                }
                Ok(self.world.lock().unwrap().render())
            }
            fn close(&self) {}
        }
        struct PlainBackend {
            reticle: Pr2NoopReticle,
        }
        impl PondAiBackend for PlainBackend {
            fn segment_inland(&mut self, _: &BgrImage) -> Result<InlandSegResult, VisionError> {
                let mut wl = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
                fill_mask_rect(&mut wl, 634, 120, 646, 640);
                Ok(make_seg(wl, vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize]))
            }
            fn detect_fish(&mut self, _: &BgrImage, _: &FishDetOptions<'_>) -> Result<Vec<FishDetection>, VisionError> {
                Ok(Vec::new())
            }
            fn reticle_classifier(&mut self) -> &mut dyn ReticleClassifier {
                &mut self.reticle
            }
        }

        let tmp = make_temp_dir("pr2_hud_occluded");
        let rec;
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
            let world = Arc::new(Mutex::new(OccludedWorld {
                clock: Arc::clone(&clock),
                seq: 0,
                last_frame: None,
            }));
            let frames: Arc<dyn FrameSource> = Arc::new(OccludedFrames {
                world,
                clock: Arc::clone(&clock),
            });
            let ctx = TaskContext::new(
                1,
                frames,
                Arc::clone(&input) as Arc<dyn InputController>,
                Arc::new(StopSignal::new()),
                Arc::clone(&clock) as Arc<dyn Clock>,
                Arc::new(DiagnosticWriter::with_defaults(tmp.0.clone())),
                None,
            );
            let mut backend = PlainBackend {
                reticle: Pr2NoopReticle,
            };
            let mut strategy = DirectFlickAimStrategy;
            let cfg = PondFishingConfig {
                max_catches: 1,
                no_catch_timeout_min: 5,
                ..Default::default()
            };
            let mut rcfg = PondRuntimeConfig::from_pond_config(&cfg);
            rcfg.pitch.steps = 1;
            rcfg.pitch.step_delay_ms = 0;
            rcfg.pitch.settle_ms = 0;
            rcfg.hud_occlusion_timeout_ms = 8_500;
            rcfg.hud_occlusion_poll_ms = 500;

            let err = run_pond_fishing_with_backend(
                &cfg,
                &ctx,
                &mut backend,
                &mut strategy,
                CalibrationStore::memory_only(),
                &rcfg,
            )
            .expect_err("persistent HUD occlusion must converge to SafetyStop");
            match err {
                RuntimeError::SafetyStop { code, .. } => assert_eq!(code, "hud_occluded"),
                other => panic!("expected SafetyStop(hud_occluded), got {other:?}"),
            }
            assert!(input.held_inputs().is_empty());
            rec = input.recorded();
            // Dropping `ctx` flushes and joins `DiagnosticWriter` deterministically.
        }
        assert_walk_only_and_zero_move_abs(&rec);
        assert_eq!(
            recorded_key_down_count(&rec, LogicalKey::Cancel),
            0,
            "HUD occlusion must NEVER blindly press Esc"
        );

        let diag_png = fs::read_dir(&tmp.0)
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .find(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("petit_diag_fishing_hud_occluded_") && n.ends_with(".png"))
            })
            .expect("hud_occluded SafetyStop must save a UID-masked diagnostic PNG");

        let decoder = png::Decoder::new(std::fs::File::open(&diag_png).unwrap());
        let mut reader = decoder.read_info().unwrap();
        let mut rgb = vec![0u8; reader.output_buffer_size()];
        let info = reader.next_frame(&mut rgb).unwrap();
        let rgb = &rgb[..info.buffer_size()];
        let mut bgr = Vec::with_capacity(rgb.len());
        for px in rgb.chunks_exact(3) {
            bgr.extend_from_slice(&[px[2], px[1], px[0]]);
        }
        let (_uid_rect, non_zero) = crate::vision::probe_metrics::verify_uid_mask_zeroed(
            &bgr,
            info.width,
            info.height,
        );
        assert_eq!(
            non_zero, 0,
            "hud_occluded diagnostic PNG must have 0 non-zero bytes in bottom-right UID region"
        );
    }
}

/// PR-2 Fix Round 1 (R3): `PondPatrolController` MUST bound continuous non-walking recovery ticks
/// across `is_recovery_turn` (locked `water_edge` losing shoreline attach / overshot side arm),
/// `Pivot`, and `SearchSweep` instead of spinning in place indefinitely.
#[test]
fn pr2_r3_locked_water_edge_recovery_turn_and_pivot_loop_converge_to_safety_stop() {
    // Subcase A (E2E runner, Auto + Loop): lock `locked_water_side` on tick 1 via WaterEdge, then
    // shift water far away (> 220 px) so `plan_water_edge_patrol` emits `found=true,
    // is_recovery_turn=true, bearing=±88°` forever -> runner must converge to SafetyStop("pond_route_lost").
    {
        struct LostWaterEdgeWorld {
            clock: Arc<MockClock>,
            seq: u64,
            last_frame: Option<Arc<Frame>>,
        }
        impl LostWaterEdgeWorld {
            fn render(&mut self) -> Arc<Frame> {
                self.seq += 1;
                let mut img = textured_scene(0, 0);
                draw_tool_tab(&mut img);
                draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                let f = Arc::new(Frame {
                    seq: self.seq,
                    captured_at: self.clock.now(),
                    captured_at_reliable: true,
                    system_relative_time_100ns: Some((self.seq as i64) * 333_333),
                    geometry_epoch: 1,
                    width: REF_WIDTH,
                    height: REF_HEIGHT,
                    bgr: img.data().to_vec(),
                });
                self.last_frame = Some(Arc::clone(&f));
                f
            }
        }
        struct LostWaterEdgeFrames {
            world: Arc<Mutex<LostWaterEdgeWorld>>,
            clock: Arc<MockClock>,
        }
        impl FrameSource for LostWaterEdgeFrames {
            fn latest_frame(&self) -> Option<Arc<Frame>> {
                let mut w = self.world.lock().unwrap();
                if let Some(ref f) = w.last_frame {
                    return Some(Arc::clone(f));
                }
                Some(w.render())
            }
            fn wait_frame_after_seq(&self, _: u64, _: Duration) -> Result<Arc<Frame>, PlatformError> {
                self.clock.advance(Duration::from_millis(25));
                Ok(self.world.lock().unwrap().render())
            }
            fn capture_fresh_after(&self, after: Instant, _: Duration) -> Result<Arc<Frame>, PlatformError> {
                if self.clock.now() <= after {
                    self.clock
                        .advance(after.saturating_duration_since(self.clock.now()) + Duration::from_millis(5));
                }
                Ok(self.world.lock().unwrap().render())
            }
            fn close(&self) {}
        }
        struct LostWaterEdgeBackend {
            calls: usize,
            reticle: Pr2NoopReticle,
        }
        impl PondAiBackend for LostWaterEdgeBackend {
            fn segment_inland(&mut self, _: &BgrImage) -> Result<InlandSegResult, VisionError> {
                self.calls += 1;
                let wl = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
                let mut water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
                if self.calls == 1 {
                    // Tick 1: valid pond water along the left bank (`x=180..590`), attaching
                    // WaterEdge and locking `locked_water_side = -1`.
                    fill_mask_rect(&mut water, 180, 120, 590, 620);
                } else {
                    // Subsequent ticks: water sits > 220 px away on far left (`x=40..300`), so
                    // `plan_water_edge_patrol` produces synthetic `found=true, is_recovery_turn=true`.
                    fill_mask_rect(&mut water, 40, 140, 300, 600);
                }
                Ok(make_seg(wl, water))
            }
            fn detect_fish(&mut self, _: &BgrImage, _: &FishDetOptions<'_>) -> Result<Vec<FishDetection>, VisionError> {
                Ok(Vec::new())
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
        let world = Arc::new(Mutex::new(LostWaterEdgeWorld {
            clock: Arc::clone(&clock),
            seq: 0,
            last_frame: None,
        }));
        let frames: Arc<dyn FrameSource> = Arc::new(LostWaterEdgeFrames {
            world,
            clock: Arc::clone(&clock),
        });
        let tmp = make_temp_dir("pr2_r3_locked_water_edge");
        let ctx = TaskContext::new(
            1,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(tmp.0.clone())),
            None,
        );
        let mut backend = LostWaterEdgeBackend {
            calls: 0,
            reticle: Pr2NoopReticle,
        };
        let mut strategy = DirectFlickAimStrategy;
        let cfg = PondFishingConfig {
            max_catches: 1,
            no_catch_timeout_min: 10,
            patrol_mode: PondPatrolMode::Auto,
            route_mode: PondRouteMode::Loop,
            ..Default::default()
        };
        let mut rcfg = PondRuntimeConfig::from_pond_config(&cfg);
        rcfg.pitch.steps = 1;
        rcfg.pitch.step_delay_ms = 0;
        rcfg.pitch.settle_ms = 0;
        rcfg.patrol.max_consecutive_no_walk_ticks = 4;
        rcfg.patrol.pivot_settle_ms = 5;
        rcfg.patrol.walk_pulse_ms = 40;
        rcfg.move_settle_ms = 5;
        rcfg.save_safety_diagnostics = false;

        let err = run_pond_fishing_with_backend(
            &cfg,
            &ctx,
            &mut backend,
            &mut strategy,
            CalibrationStore::memory_only(),
            &rcfg,
        )
        .expect_err("R3: locked water_edge losing attach must not spin Pivot forever");
        assert_walk_only_and_zero_move_abs(&input.recorded());
        assert!(input.held_inputs().is_empty());
        match err {
            RuntimeError::SafetyStop { code, .. } => assert_eq!(code, "pond_route_lost"),
            other => panic!("expected SafetyStop(pond_route_lost), got {other:?}"),
        }
    }

    // Subcase B (Controller unit check, Turnaround mode): continuous `is_recovery_turn` escalates
    // to `Turnaround` after `max_consecutive_no_walk_ticks`, and converges to `pond_turnaround_failed`.
    {
        let mut ctrl = PondPatrolController::new(PatrolControllerConfig {
            patrol_mode: PondPatrolMode::WaterEdge,
            route_mode: PondRouteMode::Turnaround,
            max_consecutive_no_walk_ticks: 3,
            max_consecutive_failed_turnarounds: 2,
            ..Default::default()
        });
        let recovery_plan = PatrolPlan {
            mode: ActivePatrolMode::WaterEdge,
            found: true,
            at_dead_end: false,
            bearing_deg: 88.0,
            preview_bearing_deg: 88.0,
            signed_lateral_px: 0.0,
            dist_to_line_px: 0.0,
            reach_px: 0.0,
            target_xy: (840.0, 450.0),
            preview_xy: (880.0, 450.0),
            rear_px: 0,
            mask_px: 2000,
            water_side: -1,
            water_ahead: false,
            is_recovery_turn: true,
        };
        for _ in 0..2 {
            for _ in 0..3 {
                assert!(matches!(ctrl.decide_command(&recovery_plan), PatrolCommand::Pivot { .. }));
            }
            assert!(matches!(
                ctrl.decide_command(&recovery_plan),
                PatrolCommand::Turnaround { .. }
            ));
            ctrl.commit_turnaround(false);
        }
        assert!(matches!(
            ctrl.decide_command(&recovery_plan),
            PatrolCommand::SafetyStop {
                code: "pond_turnaround_failed",
                ..
            }
        ));
    }

    // Subcase C (Controller unit check, Loop mode, R4):
    // 1) Attached route with `water_ahead = true` and moderate `bearing_deg` (< 54°) MUST keep
    //    walking (never ping-pong `Pivot` into `pond_loop_stalled`), stripping water-side strafe
    //    and applying a gentle away-from-water yaw trim.
    // 2) Persistent sharp bearing (`|bearing_deg| >= 54°`) on an attached route still emits
    //    bounded in-place `Pivot` and converges to `SafetyStop("pond_loop_stalled")`.
    // 3) Alternating-sign in-place `Pivot` commands dampen exponentially (`0.5^flip_streak`).
    {
        let mut ctrl = PondPatrolController::new(PatrolControllerConfig {
            patrol_mode: PondPatrolMode::WaterEdge,
            route_mode: PondRouteMode::Loop,
            max_consecutive_no_walk_ticks: 3,
            ..Default::default()
        });
        let water_ahead_attached = PatrolPlan {
            mode: ActivePatrolMode::WaterEdge,
            found: true,
            at_dead_end: false,
            bearing_deg: -24.0,
            preview_bearing_deg: -24.0,
            signed_lateral_px: -48.0,
            dist_to_line_px: 12.0,
            reach_px: 180.0,
            target_xy: (630.0, 300.0),
            preview_xy: (620.0, 220.0),
            rear_px: 400,
            mask_px: 4000,
            water_side: -1,
            water_ahead: true,
            is_recovery_turn: false,
        };
        for _ in 0..5 {
            match ctrl.decide_command(&water_ahead_attached) {
                PatrolCommand::Walk { keys, yaw_dx, .. } => {
                    assert!(
                        keys.contains(&LogicalKey::MoveForward),
                        "attached water_ahead walk must still step forward: {keys:?}"
                    );
                    assert!(
                        !keys.contains(&LogicalKey::MoveLeft),
                        "water_side=-1 + water_ahead must strip MoveLeft strafe toward water: {keys:?}"
                    );
                    assert!(
                        yaw_dx > 0,
                        "water_side=-1 + water_ahead must trim yaw away from water (>0), got {yaw_dx}"
                    );
                }
                other => panic!("expected Walk on attached water_ahead plan, got {other:?}"),
            }
        }
        assert_eq!(ctrl.no_walk_recovery_ticks(), 0);

        // Exiting `water_ahead` keeps 1-tick hysteresis suppressing snap-back toward water
        // (water_side=-1 -> no MoveLeft and no negative yaw), then releases on tick 2.
        let just_cleared = PatrolPlan {
            water_ahead: false,
            ..water_ahead_attached
        };
        match ctrl.decide_command(&just_cleared) {
            PatrolCommand::Walk { keys, yaw_dx, .. } => {
                assert!(!keys.contains(&LogicalKey::MoveLeft));
                assert!(yaw_dx >= 0, "hysteresis tick must suppress toward-water yaw, got {yaw_dx}");
            }
            other => panic!("expected Walk on hysteresis tick, got {other:?}"),
        }
        match ctrl.decide_command(&just_cleared) {
            PatrolCommand::Walk { keys, yaw_dx, .. } => {
                assert!(keys.contains(&LogicalKey::MoveLeft));
                assert!(yaw_dx < 0, "after hysteresis expires, normal bearing trim resumes, got {yaw_dx}");
            }
            other => panic!("expected normal Walk after hysteresis, got {other:?}"),
        }

        let sharp_attached = PatrolPlan {
            bearing_deg: 70.0,
            preview_bearing_deg: 70.0,
            water_ahead: false,
            ..water_ahead_attached
        };
        for _ in 0..3 {
            assert!(matches!(
                ctrl.decide_command(&sharp_attached),
                PatrolCommand::Pivot { .. }
            ));
        }
        assert!(matches!(
            ctrl.decide_command(&sharp_attached),
            PatrolCommand::SafetyStop {
                code: "pond_loop_stalled",
                ..
            }
        ));

        // Alternating-sign pivots dampen exponentially by 0.5^flip_streak (min 12 mickeys).
        let mut damp_ctrl = PondPatrolController::new(PatrolControllerConfig {
            patrol_mode: PondPatrolMode::WaterEdge,
            route_mode: PondRouteMode::Loop,
            max_consecutive_no_walk_ticks: 10,
            ..Default::default()
        });
        let right_sharp = PatrolPlan {
            bearing_deg: 70.0,
            ..sharp_attached
        };
        let left_sharp = PatrolPlan {
            bearing_deg: -70.0,
            ..sharp_attached
        };
        let mut mags = Vec::new();
        for i in 0..4 {
            let plan = if i % 2 == 0 { &right_sharp } else { &left_sharp };
            match damp_ctrl.decide_command(plan) {
                PatrolCommand::Pivot { yaw_dx, .. } => {
                    if i % 2 == 0 {
                        assert!(yaw_dx > 0);
                    } else {
                        assert!(yaw_dx < 0);
                    }
                    mags.push(yaw_dx.abs());
                }
                other => panic!("expected damped Pivot, got {other:?}"),
            }
        }
        assert!(
            mags[0] > mags[1] && mags[1] > mags[2] && mags[2] >= mags[3] && mags[3] >= 12,
            "alternating-sign pivots must dampen monotonically down to >= 12, got {mags:?}"
        );
    }
}

#[test]
fn pr3_pond_auto_eat_recovers_with_light_pitch_and_respects_disable() {
    use crate::platform::{FrameSource, MockClock, MockInputController, RecordedInput};
    use crate::runtime::{DiagnosticWriter, StopSignal, TaskContext};
    use crate::tasks::fishing::vision::HUNGER_ZERO_ROI;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    let z_tpl = load_template_bgr_bytes(include_bytes!(
        "../../../../assets/templates/fishing/food_z_key.png"
    ))
    .unwrap();
    let zero_tpl = load_template_gray_bytes(include_bytes!(
        "../../../../assets/templates/fishing/food_zero_mask.png"
    ))
    .unwrap();

    // Helper: run pond fishing with a low-stamina patrol frame that recovers after short-press Z.
    let run_pond_case = |auto_eat: bool| {
        let clock = Arc::new(MockClock::new());
        let stop = Arc::new(StopSignal::new());
        let input = Arc::new(MockInputController::new());
        input.arm(1).unwrap();
        let z_seen = Arc::new(AtomicBool::new(false));
        let anim_frames = Arc::new(AtomicUsize::new(0));
        let seq_counter = Arc::new(AtomicUsize::new(0));

        struct PondEatFrameSource {
            clock: Arc<MockClock>,
            input: Arc<MockInputController>,
            z_seen: Arc<AtomicBool>,
            anim_frames: Arc<AtomicUsize>,
            seq: Arc<AtomicUsize>,
            z_tpl: BgrImage,
            zero_tpl: GrayImage,
            latest: Mutex<Option<Arc<Frame>>>,
        }
        impl PondEatFrameSource {
            fn make_next(&self) -> Arc<Frame> {
                let recs = self.input.recorded();
                if recs.iter().any(|r| {
                    matches!(r, RecordedInput::Action(InputAction::KeyDown(LogicalKey::QuickFood)))
                }) {
                    self.z_seen.store(true, Ordering::SeqCst);
                }
                let s = (self.seq.fetch_add(1, Ordering::SeqCst) + 1) as u64;
                let mut img = textured_scene(0, 0);
                // Draw white line & water on left so patrol has a valid route.
                fill_rect(&mut img, RefRect::new(628, 120, 24, 520), [245, 245, 245]);
                let z_pressed = self.z_seen.load(Ordering::SeqCst);
                if !z_pressed {
                    draw_tool_tab(&mut img);
                    draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                    if s >= 3 {
                        for y in 0..self.zero_tpl.height() {
                            for x in 0..self.zero_tpl.width() {
                                if self.zero_tpl.pixel(x, y).unwrap_or(0) > 128 {
                                    img.set_pixel(
                                        HUNGER_ZERO_ROI.x + 12 + x,
                                        HUNGER_ZERO_ROI.y + 6 + y,
                                        [25, 130, 245],
                                    );
                                }
                            }
                        }
                        paste_bgr(&mut img, &self.z_tpl, 1081, 595);
                        fill_rect(&mut img, RefRect::new(1076, 560, 28, 28), [40, 180, 230]);
                    }
                } else if self.anim_frames.fetch_add(1, Ordering::SeqCst) >= 2 {
                    // Eating animation finished -> restored idle HUD!
                    draw_tool_tab(&mut img);
                    draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                }
                let frame = Arc::new(Frame {
                    seq: s,
                    width: img.width(),
                    height: img.height(),
                    bgr: img.data().to_vec(),
                    captured_at: self.clock.now(),
                    captured_at_reliable: true,
                    system_relative_time_100ns: None,
                    geometry_epoch: 1,
                });
                *self.latest.lock().unwrap() = Some(Arc::clone(&frame));
                frame
            }
        }
        impl FrameSource for PondEatFrameSource {
            fn latest_frame(&self) -> Option<Arc<Frame>> {
                let g = self.latest.lock().unwrap();
                if g.is_some() {
                    return g.clone();
                }
                drop(g);
                Some(self.make_next())
            }
            fn wait_frame_after_seq(&self, prev_seq: u64, _timeout: Duration) -> Result<Arc<Frame>, crate::platform::PlatformError> {
                loop {
                    let f = self.make_next();
                    if f.seq > prev_seq {
                        return Ok(f);
                    }
                }
            }
            fn capture_fresh_after(&self, after: Instant, _timeout: Duration) -> Result<Arc<Frame>, crate::platform::PlatformError> {
                if self.clock.now() <= after {
                    self.clock.advance(Duration::from_millis(20));
                }
                Ok(self.make_next())
            }
            fn close(&self) {}
        }

        let frames = Arc::new(PondEatFrameSource {
            clock: Arc::clone(&clock),
            input: Arc::clone(&input),
            z_seen: Arc::clone(&z_seen),
            anim_frames: Arc::clone(&anim_frames),
            seq: Arc::clone(&seq_counter),
            z_tpl: z_tpl.clone(),
            zero_tpl: zero_tpl.clone(),
            latest: Mutex::new(None),
        });
        let ctx = TaskContext::new(
            1,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::clone(&stop),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );

        let world = Arc::new(Mutex::new(SimWorld::new(
            Arc::clone(&clock),
            Arc::clone(&input),
            Arc::clone(&stop),
        )));
        {
            let mut w = world.lock().unwrap();
            w.stage = SimStage::PatrolClear;
            w.never_spawn_fish = true;
        }
        let mut backend = MockPondAiBackend::new(world);
        let mut strategy = DirectFlickAimStrategy;
        let cfg = PondFishingConfig {
            max_catches: 5,
            no_catch_timeout_min: 5,
            auto_eat,
            ..Default::default()
        };
        let mut rcfg = PondRuntimeConfig::from_pond_config(&cfg);
        rcfg.pitch.steps = 1;
        rcfg.pitch.step_delay_ms = 0;
        rcfg.pitch.settle_ms = 0;
        rcfg.light_pitch.steps = 2;
        rcfg.light_pitch.step_delay_ms = 0;
        rcfg.light_pitch.settle_ms = 0;
        rcfg.auto_eat.poll_interval_ms = 50;
        rcfg.max_patrol_ticks = Some(2);
        rcfg.save_safety_diagnostics = false;

        let res = run_pond_fishing_with_backend(
            &cfg,
            &ctx,
            &mut backend,
            &mut strategy,
            CalibrationStore::memory_only(),
            &rcfg,
        );
        (res, input.recorded(), input.held_inputs())
    };

    // 1. `auto_eat: true`: recovers via short Z, runs lightweight 2-step pitch, finishes patrol cleanly.
    let (ok_res, ok_recs, ok_held) = run_pond_case(true);
    let summary = ok_res.expect("pond auto_eat=true must recover and resume patrol");
    assert_eq!(summary.core.stats.auto_eats, 1);
    assert!(ok_held.is_empty());
    assert_walk_only_and_zero_move_abs(&ok_recs);
    let z_presses = ok_recs
        .iter()
        .filter(|r| matches!(r, RecordedInput::Action(InputAction::KeyDown(LogicalKey::QuickFood))))
        .count();
    assert_eq!(z_presses, 1, "pond auto_eat must emit exactly one Z short press");
    let downward_pitches = ok_recs
        .iter()
        .filter(|r| matches!(r, RecordedInput::Action(InputAction::MoveRel3d { dx: 0, dy }) if *dy > 0))
        .count();
    assert!(
        downward_pitches >= 3,
        "expected startup pitch (1) + post-eat light pitch (2), got {downward_pitches}"
    );

    // 2. `auto_eat: false`: preserves immediate SafetyStop with ZERO Z presses.
    let (off_res, off_recs, off_held) = run_pond_case(false);
    let err = off_res.expect_err("pond auto_eat=false must immediately SafetyStop");
    assert!(
        matches!(err, RuntimeError::SafetyStop { ref code, .. } if code == "stamina_zero_hunger"),
        "expected stamina_zero_hunger, got {err:?}"
    );
    assert!(off_held.is_empty());
    assert!(
        !off_recs.iter().any(|r| matches!(r, RecordedInput::Action(InputAction::KeyDown(LogicalKey::QuickFood)))),
        "auto_eat=false must never press Z"
    );
}

#[test]
fn pr3_r1_auto_eat_settles_exhausting_catches_and_hits_max_catches_without_ineffective_stop() {
    use crate::tasks::fishing::vision::HUNGER_ZERO_ROI;

    // Small-stamina food (each meal only supports 1 catch):
    // - Catch #1 lands with `zero_hunger` + left catch notification pill (`CaughtIdle`) ->
    //   must settle `catches = 1`, call `note_fishing_progress()`, then auto-eat #1 (`Z`).
    // - Catch #2 lands with `zero_hunger` + catch dialogue (`Teardrop`, dismissed via `F`
    //   despite `zero_hunger`) -> must settle `catches = 2`, immediately hit `max_catches = 2`
    //   with ZERO wasted 2nd eat and ZERO false `SafetyStop("stamina_eat_ineffective")`!
    let z_tpl = load_template_bgr_bytes(include_bytes!(
        "../../../../assets/templates/fishing/food_z_key.png"
    ))
    .unwrap();
    let zero_tpl = load_template_gray_bytes(include_bytes!(
        "../../../../assets/templates/fishing/food_zero_mask.png"
    ))
    .unwrap();

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum R1Stage {
        PatrolReady,
        WaitBite,
        Reeling,
        Catch1ToastZeroHunger,
        EatingAnim,
        Catch2DialogueZeroHunger,
        IdleZeroHungerAfterCatch2,
    }

    struct R1World {
        clock: Arc<MockClock>,
        input: Arc<MockInputController>,
        seq: u64,
        last_frame: Option<Arc<Frame>>,
        stage: R1Stage,
        catch_index: usize,
        lmb_downs_seen: usize,
        f_downs_seen: usize,
        z_downs_seen: usize,
        reel_frames: usize,
        anim_frames: usize,
        z_tpl: BgrImage,
        zero_tpl: GrayImage,
    }

    impl R1World {
        fn draw_zero_and_food(&self, img: &mut BgrImage) {
            for y in 0..self.zero_tpl.height() {
                for x in 0..self.zero_tpl.width() {
                    if self.zero_tpl.pixel(x, y).unwrap_or(0) > 128 {
                        img.set_pixel(
                            HUNGER_ZERO_ROI.x + 12 + x,
                            HUNGER_ZERO_ROI.y + 6 + y,
                            [25, 130, 245],
                        );
                    }
                }
            }
            paste_bgr(img, &self.z_tpl, 1081, 595);
            fill_rect(img, RefRect::new(1076, 560, 28, 28), [40, 180, 230]);
        }

        fn draw_catch_toast_pill(img: &mut BgrImage) {
            let (x0, y0, w, h) = (36u32, 320u32, 232u32, 44u32);
            fill_rect(img, RefRect::new(x0, y0, w, h), [38, 34, 32]);
            for y in (y0 + 8)..(y0 + 36) {
                for x in (x0 + 10)..(x0 + 42) {
                    let dx = x as i32 - (x0 + 26) as i32;
                    let dy = y as i32 - (y0 + 22) as i32;
                    if dx * dx + dy * dy * 2 <= 160 {
                        img.set_pixel(x, y, [40, 175, 240]);
                    }
                }
            }
            for glyph in 0..8u32 {
                let gx = x0 + 62 + glyph * 18;
                for y in (y0 + 14)..(y0 + 30) {
                    img.set_pixel(gx, y, [242, 242, 242]);
                    img.set_pixel(gx + 1, y, [242, 242, 242]);
                    if (y - y0) % 4 == 0 {
                        for dx in 0..10u32 {
                            img.set_pixel(gx + dx, y, [242, 242, 242]);
                        }
                    }
                }
            }
        }

        fn render(&mut self) -> Arc<Frame> {
            self.seq += 1;
            let rec = self.input.recorded();
            let lmb_downs = rec
                .iter()
                .filter(|r| {
                    matches!(
                        r,
                        RecordedInput::SetHeldDiff {
                            left_change: Some(true),
                            ..
                        }
                    )
                })
                .count();
            let f_downs = recorded_key_down_count(&rec, LogicalKey::Interact);
            let z_downs = recorded_key_down_count(&rec, LogicalKey::QuickFood);

            if self.stage == R1Stage::WaitBite && lmb_downs > self.lmb_downs_seen {
                self.lmb_downs_seen = lmb_downs;
                self.stage = R1Stage::Reeling;
                self.reel_frames = 0;
            }
            if self.stage == R1Stage::Catch1ToastZeroHunger && z_downs > self.z_downs_seen {
                self.z_downs_seen = z_downs;
                self.stage = R1Stage::EatingAnim;
                self.anim_frames = 0;
            }
            if self.stage == R1Stage::Catch2DialogueZeroHunger && f_downs > self.f_downs_seen {
                self.f_downs_seen = f_downs;
                self.stage = R1Stage::IdleZeroHungerAfterCatch2;
            }

            let mut img = textured_scene(0, 0);
            match self.stage {
                R1Stage::PatrolReady => {
                    draw_tool_tab(&mut img);
                    draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                }
                R1Stage::WaitBite => {
                    draw_white_rod_icon(&mut img, ROD_ACTION_ACTIVE_ROI);
                    draw_bite(&mut img);
                }
                R1Stage::Reeling => {
                    self.reel_frames += 1;
                    if self.reel_frames >= 2 {
                        if self.catch_index == 0 {
                            self.catch_index = 1;
                            self.stage = R1Stage::Catch1ToastZeroHunger;
                            draw_tool_tab(&mut img);
                            draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                            Self::draw_catch_toast_pill(&mut img);
                            self.draw_zero_and_food(&mut img);
                        } else {
                            self.catch_index = 2;
                            self.stage = R1Stage::Catch2DialogueZeroHunger;
                            draw_catch_dialogue_teardrop(&mut img);
                            self.draw_zero_and_food(&mut img);
                        }
                    } else {
                        draw_white_rod_icon(&mut img, ROD_ACTION_ACTIVE_ROI);
                    }
                }
                R1Stage::Catch1ToastZeroHunger => {
                    draw_tool_tab(&mut img);
                    draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                    Self::draw_catch_toast_pill(&mut img);
                    self.draw_zero_and_food(&mut img);
                }
                R1Stage::EatingAnim => {
                    self.anim_frames += 1;
                    if self.anim_frames >= 2 {
                        self.stage = R1Stage::PatrolReady;
                        draw_tool_tab(&mut img);
                        draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                    }
                }
                R1Stage::Catch2DialogueZeroHunger => {
                    draw_catch_dialogue_teardrop(&mut img);
                    self.draw_zero_and_food(&mut img);
                }
                R1Stage::IdleZeroHungerAfterCatch2 => {
                    draw_tool_tab(&mut img);
                    draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                    self.draw_zero_and_food(&mut img);
                }
            }

            let f = Arc::new(Frame {
                seq: self.seq,
                captured_at: self.clock.now(),
                captured_at_reliable: true,
                system_relative_time_100ns: Some((self.seq as i64) * 333_333),
                geometry_epoch: 1,
                width: REF_WIDTH,
                height: REF_HEIGHT,
                bgr: img.data().to_vec(),
            });
            self.last_frame = Some(Arc::clone(&f));
            f
        }
    }

    struct R1Frames {
        world: Arc<Mutex<R1World>>,
        clock: Arc<MockClock>,
    }
    impl FrameSource for R1Frames {
        fn latest_frame(&self) -> Option<Arc<Frame>> {
            let mut w = self.world.lock().unwrap();
            if let Some(ref f) = w.last_frame {
                return Some(Arc::clone(f));
            }
            Some(w.render())
        }
        fn wait_frame_after_seq(&self, _: u64, _: Duration) -> Result<Arc<Frame>, PlatformError> {
            self.clock.advance(Duration::from_millis(30));
            Ok(self.world.lock().unwrap().render())
        }
        fn capture_fresh_after(&self, after: Instant, _: Duration) -> Result<Arc<Frame>, PlatformError> {
            if self.clock.now() <= after {
                self.clock.advance(
                    after.saturating_duration_since(self.clock.now()) + Duration::from_millis(10),
                );
            }
            Ok(self.world.lock().unwrap().render())
        }
        fn close(&self) {}
    }

    struct R1Cast {
        world: Arc<Mutex<R1World>>,
    }
    impl PondAimStrategy for R1Cast {
        fn aim_and_cast(
            &mut self,
            _ctx: &TaskContext,
            _vision: &FishingVision,
            _stamina: &StaminaVision,
            guard: &mut FishingStopGuard,
            _classifier: &mut dyn ReticleClassifier,
            _tracker: &mut AdaptiveFlickTracker,
            _target: &FishDetection,
            _seg: &InlandSegResult,
            _cast_cfg: &FlickCastConfig,
        ) -> Result<FlickCastOutcome, RuntimeError> {
            let mut w = self.world.lock().unwrap();
            w.stage = R1Stage::WaitBite;
            w.lmb_downs_seen = w
                .input
                .recorded()
                .iter()
                .filter(|r| {
                    matches!(
                        r,
                        RecordedInput::SetHeldDiff {
                            left_change: Some(true),
                            ..
                        }
                    )
                })
                .count();
            guard.note_cast();
            Ok(FlickCastOutcome::CastReleased {
                drop_xy: RefPoint::new(560, 390),
                steps: 1,
                calibration_saved: false,
            })
        }
    }

    struct R1Reticle;
    impl ReticleClassifier for R1Reticle {
        fn classify(&mut self, _: &BgrImage, _: i32, _: i32) -> Result<ReticleClassification, VisionError> {
            Ok(ReticleClassification {
                label: ReticleClass::Solid,
                confidence: 0.95,
                probs: [0.01, 0.02, 0.95, 0.02],
            })
        }
    }

    struct R1Backend {
        reticle: R1Reticle,
    }
    impl PondAiBackend for R1Backend {
        fn segment_inland(&mut self, _: &BgrImage) -> Result<InlandSegResult, VisionError> {
            let mut wl = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
            let mut water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
            fill_mask_rect(&mut wl, 634, 120, 646, 640);
            fill_mask_rect(&mut water, 120, 140, 580, 620);
            Ok(make_seg(wl, water))
        }
        fn detect_fish(&mut self, _: &BgrImage, _: &FishDetOptions<'_>) -> Result<Vec<FishDetection>, VisionError> {
            Ok(vec![make_fish(550.0, 390.0, false)])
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
    let world = Arc::new(Mutex::new(R1World {
        clock: Arc::clone(&clock),
        input: Arc::clone(&input),
        seq: 0,
        last_frame: None,
        stage: R1Stage::PatrolReady,
        catch_index: 0,
        lmb_downs_seen: 0,
        f_downs_seen: 0,
        z_downs_seen: 0,
        reel_frames: 0,
        anim_frames: 0,
        z_tpl,
        zero_tpl,
    }));
    let frames: Arc<dyn FrameSource> = Arc::new(R1Frames {
        world: Arc::clone(&world),
        clock: Arc::clone(&clock),
    });
    let tmp = make_temp_dir("r1_small_food_catches");
    let ctx = TaskContext::new(
        1,
        frames,
        Arc::clone(&input) as Arc<dyn InputController>,
        Arc::new(StopSignal::new()),
        Arc::clone(&clock) as Arc<dyn Clock>,
        Arc::new(DiagnosticWriter::with_defaults(tmp.0.clone())),
        None,
    );

    let mut backend = R1Backend { reticle: R1Reticle };
    let mut strategy = R1Cast {
        world: Arc::clone(&world),
    };
    let cfg = PondFishingConfig {
        max_catches: 2,
        no_catch_timeout_min: 5,
        auto_eat: true,
        ..Default::default()
    };
    let mut rcfg = PondRuntimeConfig::from_pond_config(&cfg);
    rcfg.pitch.steps = 1;
    rcfg.pitch.step_delay_ms = 0;
    rcfg.pitch.settle_ms = 0;
    rcfg.light_pitch.steps = 1;
    rcfg.light_pitch.step_delay_ms = 0;
    rcfg.light_pitch.settle_ms = 0;
    rcfg.max_approach_pulses = 0;
    rcfg.reel.poll_interval_ms = 20;
    rcfg.auto_eat.poll_interval_ms = 40;
    rcfg.auto_eat.pre_eat_settle_ms = 20;
    rcfg.auto_eat.max_consecutive_ineffective_eats = 1; // strict cap: would trip if note_fishing_progress missed!
    rcfg.save_safety_diagnostics = false;

    let summary = run_pond_fishing_with_backend(
        &cfg,
        &ctx,
        &mut backend,
        &mut strategy,
        CalibrationStore::memory_only(),
        &rcfg,
    )
    .expect("R1: both exhausting catches (toast + dialogue) must settle cleanly and hit max_catches");

    assert_eq!(summary.core.stats.catches, 2, "both catches must be counted");
    assert_eq!(summary.core.stats.new_catches, 1, "catch #2 dialogue must be counted as new catch");
    assert_eq!(
        summary.core.stop_trigger,
        Some(FishingStopTrigger::MaxCatches(2)),
        "must stop cleanly at max_catches=2 without overshooting"
    );
    assert_eq!(
        summary.core.stats.auto_eats, 1,
        "must eat only between catch #1 and catch #2, NOT after reaching max_catches=2"
    );
    let recs = input.recorded();
    assert_eq!(
        recorded_key_down_count(&recs, LogicalKey::QuickFood),
        1,
        "must press Z exactly once"
    );
    assert!(input.held_inputs().is_empty());
    assert_walk_only_and_zero_move_abs(&recs);
}

#[test]
fn pr3_r4_pond_auto_eat_mid_return_completes_remaining_return_steps() {
    use crate::tasks::fishing::vision::HUNGER_ZERO_ROI;

    // Approach takes 2 MoveLeft steps off the white line toward a fish; cast cancels;
    // return step 1 (MoveRight #1) succeeds and pops pulse 2, then `zero_hunger` triggers
    // before return step 2 -> `auto_eat` recovers + light pitch -> next loop iteration MUST
    // resume and complete ONLY the 1 remaining MoveRight pulse (total MoveRight == 2,
    // `summary.return_steps == 2`) without losing the trace or double-reversing!
    let z_tpl = load_template_bgr_bytes(include_bytes!(
        "../../../../assets/templates/fishing/food_z_key.png"
    ))
    .unwrap();
    let zero_tpl = load_template_gray_bytes(include_bytes!(
        "../../../../assets/templates/fishing/food_zero_mask.png"
    ))
    .unwrap();

    struct CancelOnce;
    impl PondAimStrategy for CancelOnce {
        fn aim_and_cast(
            &mut self,
            _ctx: &TaskContext,
            _vision: &FishingVision,
            _stamina: &StaminaVision,
            guard: &mut FishingStopGuard,
            _classifier: &mut dyn ReticleClassifier,
            _tracker: &mut AdaptiveFlickTracker,
            _target: &FishDetection,
            _seg: &InlandSegResult,
            _cast_cfg: &FlickCastConfig,
        ) -> Result<FlickCastOutcome, RuntimeError> {
            guard.note_cancelled();
            Ok(FlickCastOutcome::Cancelled {
                reason: FlickCancelReason::OutOfRangeRed,
                on_red: true,
                steps: 1,
            })
        }
    }

    struct R4PondWorld {
        clock: Arc<MockClock>,
        input: Arc<MockInputController>,
        seq: u64,
        last_frame: Option<Arc<Frame>>,
        left_steps: usize,
        right_steps: usize,
        z_pressed: bool,
        anim_frames: usize,
        shift_x: i32,
        z_tpl: BgrImage,
        zero_tpl: GrayImage,
    }
    impl R4PondWorld {
        fn render(&mut self) -> Arc<Frame> {
            self.seq += 1;
            let rec = self.input.recorded();
            let l = recorded_key_down_count(&rec, LogicalKey::MoveLeft);
            let r = recorded_key_down_count(&rec, LogicalKey::MoveRight);
            let z = recorded_key_down_count(&rec, LogicalKey::QuickFood);
            if l > self.left_steps {
                self.shift_x += ((l - self.left_steps) as i32) * 32;
                self.left_steps = l;
            }
            if r > self.right_steps {
                self.shift_x -= ((r - self.right_steps) as i32) * 32;
                self.right_steps = r;
            }
            if z > 0 {
                self.z_pressed = true;
            }
            let mut img = textured_scene(self.shift_x, 0);
            if self.z_pressed {
                self.anim_frames += 1;
                if self.anim_frames >= 2 {
                    draw_tool_tab(&mut img);
                    draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                }
            } else {
                draw_tool_tab(&mut img);
                draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                // Trigger `zero_hunger` right after return step #1 (MoveRight #1) completes!
                if self.right_steps >= 1 {
                    for y in 0..self.zero_tpl.height() {
                        for x in 0..self.zero_tpl.width() {
                            if self.zero_tpl.pixel(x, y).unwrap_or(0) > 128 {
                                img.set_pixel(
                                    HUNGER_ZERO_ROI.x + 12 + x,
                                    HUNGER_ZERO_ROI.y + 6 + y,
                                    [25, 130, 245],
                                );
                            }
                        }
                    }
                    paste_bgr(&mut img, &self.z_tpl, 1081, 595);
                    fill_rect(&mut img, RefRect::new(1076, 560, 28, 28), [40, 180, 230]);
                }
            }
            let f = Arc::new(Frame {
                seq: self.seq,
                captured_at: self.clock.now(),
                captured_at_reliable: true,
                system_relative_time_100ns: Some((self.seq as i64) * 333_333),
                geometry_epoch: 1,
                width: REF_WIDTH,
                height: REF_HEIGHT,
                bgr: img.data().to_vec(),
            });
            self.last_frame = Some(Arc::clone(&f));
            f
        }
    }

    struct R4PondFrames {
        world: Arc<Mutex<R4PondWorld>>,
        clock: Arc<MockClock>,
    }
    impl FrameSource for R4PondFrames {
        fn latest_frame(&self) -> Option<Arc<Frame>> {
            let mut w = self.world.lock().unwrap();
            if let Some(ref f) = w.last_frame {
                return Some(Arc::clone(f));
            }
            Some(w.render())
        }
        fn wait_frame_after_seq(&self, _: u64, _: Duration) -> Result<Arc<Frame>, PlatformError> {
            self.clock.advance(Duration::from_millis(25));
            Ok(self.world.lock().unwrap().render())
        }
        fn capture_fresh_after(&self, after: Instant, _: Duration) -> Result<Arc<Frame>, PlatformError> {
            if self.clock.now() <= after {
                self.clock.advance(
                    after.saturating_duration_since(self.clock.now()) + Duration::from_millis(5),
                );
            }
            Ok(self.world.lock().unwrap().render())
        }
        fn close(&self) {}
    }

    struct DummyReticle;
    impl ReticleClassifier for DummyReticle {
        fn classify(&mut self, _: &BgrImage, _: i32, _: i32) -> Result<ReticleClassification, VisionError> {
            Ok(ReticleClassification {
                label: ReticleClass::Red,
                confidence: 0.95,
                probs: [0.01, 0.02, 0.02, 0.95],
            })
        }
    }

    struct R4PondBackend {
        world: Arc<Mutex<R4PondWorld>>,
        reticle: DummyReticle,
    }
    impl PondAiBackend for R4PondBackend {
        fn segment_inland(&mut self, _: &BgrImage) -> Result<InlandSegResult, VisionError> {
            let w = self.world.lock().unwrap();
            let mut wl = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
            let mut water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
            // White line starts at x=640; moving left shifts it right (`640 + shift_x`).
            let line_x = (640 + w.shift_x).clamp(200, 1100) as u32;
            fill_mask_rect(&mut wl, line_x.saturating_sub(6), 120, line_x + 6, 640);
            // Water starts at x=480 (160 px left of player), takes 2 left steps of 32 px to reach 96 px -> 2 steps.
            let shore_x = (480 + w.shift_x).clamp(180, 620) as u32;
            fill_mask_rect(&mut water, 80, 140, shore_x, 620);
            Ok(make_seg(wl, water))
        }
        fn detect_fish(&mut self, _: &BgrImage, _: &FishDetOptions<'_>) -> Result<Vec<FishDetection>, VisionError> {
            let w = self.world.lock().unwrap();
            if w.right_steps == 0 {
                Ok(vec![make_fish((420 + w.shift_x) as f64, 390.0, false)])
            } else {
                Ok(Vec::new())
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
    let world = Arc::new(Mutex::new(R4PondWorld {
        clock: Arc::clone(&clock),
        input: Arc::clone(&input),
        seq: 0,
        last_frame: None,
        left_steps: 0,
        right_steps: 0,
        z_pressed: false,
        anim_frames: 0,
        shift_x: 0,
        z_tpl,
        zero_tpl,
    }));
    let frames: Arc<dyn FrameSource> = Arc::new(R4PondFrames {
        world: Arc::clone(&world),
        clock: Arc::clone(&clock),
    });
    let tmp = make_temp_dir("r4_pond_return_after_eat");
    let ctx = TaskContext::new(
        1,
        frames,
        Arc::clone(&input) as Arc<dyn InputController>,
        Arc::new(StopSignal::new()),
        Arc::clone(&clock) as Arc<dyn Clock>,
        Arc::new(DiagnosticWriter::with_defaults(tmp.0.clone())),
        None,
    );

    let mut backend = R4PondBackend {
        world: Arc::clone(&world),
        reticle: DummyReticle,
    };
    let mut strategy = CancelOnce;
    let cfg = PondFishingConfig {
        max_catches: 1,
        no_catch_timeout_min: 5,
        auto_eat: true,
        ..Default::default()
    };
    let mut rcfg = PondRuntimeConfig::from_pond_config(&cfg);
    rcfg.pitch.steps = 1;
    rcfg.pitch.step_delay_ms = 0;
    rcfg.pitch.settle_ms = 0;
    rcfg.light_pitch.steps = 1;
    rcfg.light_pitch.step_delay_ms = 0;
    rcfg.light_pitch.settle_ms = 0;
    rcfg.max_approach_pulses = 2;
    rcfg.auto_eat.poll_interval_ms = 40;
    rcfg.auto_eat.pre_eat_settle_ms = 20;
    rcfg.max_patrol_ticks = Some(1);
    rcfg.save_safety_diagnostics = false;

    let summary = run_pond_fishing_with_backend(
        &cfg,
        &ctx,
        &mut backend,
        &mut strategy,
        CalibrationStore::memory_only(),
        &rcfg,
    )
    .expect("R4 pond: auto_eat mid-return must recover and complete remaining return steps");

    let recs = input.recorded();
    assert_eq!(summary.core.stats.auto_eats, 1);
    assert_eq!(
        recorded_key_down_count(&recs, LogicalKey::MoveLeft),
        2,
        "Approach must take 2 left steps"
    );
    assert_eq!(
        recorded_key_down_count(&recs, LogicalKey::MoveRight),
        2,
        "R4 pond: must finish remaining 2nd MoveRight step after auto_eat without dropping or duplicating step 1"
    );
    assert_eq!(summary.return_steps, 2);
    assert_eq!(world.lock().unwrap().shift_x, 0, "avatar must return to original patrol x=0");
    assert!(input.held_inputs().is_empty());
    assert_walk_only_and_zero_move_abs(&recs);
}

#[test]
fn pr2_followups_hud_occluded_respects_diag_flag_and_light_pitch_zero_steps_self_heal() {
    struct NoopBackend {
        fish_once: bool,
        reticle: Pr2NoopReticle,
    }
    impl PondAiBackend for NoopBackend {
        fn segment_inland(&mut self, _: &BgrImage) -> Result<InlandSegResult, VisionError> {
            let mut wl = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
            let mut water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
            fill_mask_rect(&mut wl, 634, 120, 646, 640);
            fill_mask_rect(&mut water, 120, 140, 560, 620);
            Ok(make_seg(wl, water))
        }
        fn detect_fish(
            &mut self,
            _: &BgrImage,
            _: &FishDetOptions<'_>,
        ) -> Result<Vec<FishDetection>, VisionError> {
            if self.fish_once {
                self.fish_once = false;
                Ok(vec![make_fish(480.0, 400.0, false)])
            } else {
                Ok(Vec::new())
            }
        }
        fn reticle_classifier(&mut self) -> &mut dyn ReticleClassifier {
            &mut self.reticle
        }
    }

    struct TrackingCancelStrategy {
        fired: Arc<AtomicBool>,
        resets: Arc<AtomicUsize>,
    }
    impl PondAimStrategy for TrackingCancelStrategy {
        fn reset_patrol_tracking(&mut self) {
            self.resets.fetch_add(1, Ordering::SeqCst);
        }
        fn aim_and_cast(
            &mut self,
            ctx: &TaskContext,
            _vision: &FishingVision,
            _stamina: &StaminaVision,
            guard: &mut FishingStopGuard,
            _classifier: &mut dyn ReticleClassifier,
            _tracker: &mut AdaptiveFlickTracker,
            _target: &FishDetection,
            _seg: &InlandSegResult,
            _cast_cfg: &FlickCastConfig,
        ) -> Result<FlickCastOutcome, RuntimeError> {
            self.fired.store(true, Ordering::SeqCst);
            let prev_seq = ctx.latest_frame().map_or(0, |f| f.seq);
            let _ = ctx.wait_frame_after_seq(prev_seq, Duration::from_millis(500))?;
            guard.note_cancelled();
            Ok(FlickCastOutcome::Cancelled {
                reason: FlickCancelReason::ReticleLost,
                on_red: false,
                steps: 1,
            })
        }
    }

    // Part A (PR-2 F1): Both patrol `hud_occluded` and rod-recovery `hud_occluded` MUST respect
    // `runtime_cfg.save_safety_diagnostics = false` (0 diagnostic PNGs written).
    for rod_recovery_path in [false, true] {
        struct OccludedCaseWorld {
            clock: Arc<MockClock>,
            fired: Arc<AtomicBool>,
            rod_recovery_path: bool,
            after_cancel_frames: usize,
            seq: u64,
            last_frame: Option<Arc<Frame>>,
        }
        impl OccludedCaseWorld {
            fn render(&mut self) -> Arc<Frame> {
                self.seq += 1;
                let mut img = textured_scene(0, 0);
                if self.rod_recovery_path {
                    if !self.fired.load(Ordering::SeqCst) {
                        draw_tool_tab(&mut img);
                        draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                    } else {
                        self.after_cancel_frames += 1;
                        if self.after_cancel_frames == 1 {
                            // Active rod on cancel return frame enters `reset_active_rod_with_guard`
                            // -> `require_idle_rod_recovery` (`runner.rs:701`).
                            draw_white_rod_icon(&mut img, ROD_ACTION_ACTIVE_ROI);
                        }
                    }
                } else if self.seq <= 2 {
                    draw_tool_tab(&mut img);
                    draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                }
                let f = Arc::new(Frame {
                    seq: self.seq,
                    captured_at: self.clock.now(),
                    captured_at_reliable: true,
                    system_relative_time_100ns: Some((self.seq as i64) * 333_333),
                    geometry_epoch: 1,
                    width: REF_WIDTH,
                    height: REF_HEIGHT,
                    bgr: img.data().to_vec(),
                });
                self.last_frame = Some(Arc::clone(&f));
                f
            }
        }
        struct OccludedCaseFrames {
            world: Arc<Mutex<OccludedCaseWorld>>,
            clock: Arc<MockClock>,
        }
        impl FrameSource for OccludedCaseFrames {
            fn latest_frame(&self) -> Option<Arc<Frame>> {
                let mut w = self.world.lock().unwrap();
                if let Some(ref f) = w.last_frame {
                    return Some(Arc::clone(f));
                }
                Some(w.render())
            }
            fn wait_frame_after_seq(&self, _: u64, _: Duration) -> Result<Arc<Frame>, PlatformError> {
                self.clock.advance(Duration::from_millis(40));
                Ok(self.world.lock().unwrap().render())
            }
            fn capture_fresh_after(
                &self,
                after: Instant,
                _: Duration,
            ) -> Result<Arc<Frame>, PlatformError> {
                if self.clock.now() <= after {
                    self.clock.advance(
                        after.saturating_duration_since(self.clock.now())
                            + Duration::from_millis(5),
                    );
                }
                Ok(self.world.lock().unwrap().render())
            }
            fn close(&self) {}
        }

        let tmp = make_temp_dir(if rod_recovery_path {
            "pr2_f1_hud_occluded_recovery_nodiag"
        } else {
            "pr2_f1_hud_occluded_patrol_nodiag"
        });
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
            let fired = Arc::new(AtomicBool::new(false));
            let world = Arc::new(Mutex::new(OccludedCaseWorld {
                clock: Arc::clone(&clock),
                fired: Arc::clone(&fired),
                rod_recovery_path,
                after_cancel_frames: 0,
                seq: 0,
                last_frame: None,
            }));
            let frames: Arc<dyn FrameSource> = Arc::new(OccludedCaseFrames {
                world,
                clock: Arc::clone(&clock),
            });
            let ctx = TaskContext::new(
                1,
                frames,
                Arc::clone(&input) as Arc<dyn InputController>,
                Arc::new(StopSignal::new()),
                Arc::clone(&clock) as Arc<dyn Clock>,
                Arc::new(DiagnosticWriter::with_defaults(tmp.0.clone())),
                None,
            );
            let mut backend = NoopBackend {
                fish_once: rod_recovery_path,
                reticle: Pr2NoopReticle,
            };
            let mut strategy = TrackingCancelStrategy {
                fired,
                resets: Arc::new(AtomicUsize::new(0)),
            };
            let cfg = PondFishingConfig {
                max_catches: 1,
                no_catch_timeout_min: 5,
                ..Default::default()
            };
            let mut rcfg = PondRuntimeConfig::from_pond_config(&cfg);
            rcfg.pitch.steps = 1;
            rcfg.pitch.step_delay_ms = 0;
            rcfg.pitch.settle_ms = 0;
            rcfg.rod.active_reset_wait_ms = 20;
            rcfg.rod.retract_timeout_ms = 60;
            rcfg.rod.retract_retries = 1;
            rcfg.max_approach_pulses = 0;
            rcfg.hud_occlusion_timeout_ms = 60;
            rcfg.hud_occlusion_poll_ms = 25;
            rcfg.save_safety_diagnostics = false;

            let err = run_pond_fishing_with_backend(
                &cfg,
                &ctx,
                &mut backend,
                &mut strategy,
                CalibrationStore::memory_only(),
                &rcfg,
            )
            .expect_err("persistent HUD occlusion must return SafetyStop(hud_occluded)");
            match err {
                RuntimeError::SafetyStop { code, .. } => assert_eq!(code, "hud_occluded"),
                other => panic!("expected SafetyStop(hud_occluded), got {other:?}"),
            }
        }
        let png_count = fs::read_dir(&tmp.0)
            .map(|rd| {
                rd.filter_map(|e| e.ok())
                    .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("png"))
                    .count()
            })
            .unwrap_or(0);
        assert_eq!(
            png_count, 0,
            "hud_occluded (rod_recovery_path={rod_recovery_path}) must NOT write diagnostic PNG when save_safety_diagnostics=false"
        );
    }

    // Part B (PR-2 F2):
    // 1. When a second delayed dialogue page pops up right as `try_dismiss_delayed_dialogue`'s
    //    retry `reset_active_rod_with_guard` attempts to emit LMB, `defer_dialogue_emit_block`
    //    catches the dialogue `EmitBlocked` and self-heals the second dialogue instead of aborting.
    // 2. Even with `runtime_cfg.light_pitch.steps == 0`, `execute_light_pitch_self_heal` resets
    //    `aim_strategy.reset_patrol_tracking()` and advances `cur_frame`.
    {
        struct ChainedDelayedDlgWorld {
            clock: Arc<MockClock>,
            input: Arc<MockInputController>,
            fired: Arc<AtomicBool>,
            after_cancel_frames: usize,
            active_after_first_dlg_frames: usize,
            second_dlg_active: bool,
            second_dlg_injected: Arc<AtomicBool>,
            seq: u64,
            last_frame: Option<Arc<Frame>>,
        }
        impl ChainedDelayedDlgWorld {
            fn interacts(&self) -> usize {
                recorded_key_down_count(&self.input.recorded(), LogicalKey::Interact)
            }
            fn render(&mut self, force_dialogue: bool) -> Arc<Frame> {
                self.seq += 1;
                let mut img = textured_scene(0, 0);
                let interacts = self.interacts();
                if force_dialogue {
                    self.second_dlg_active = true;
                    draw_catch_dialogue_teardrop(&mut img);
                } else if self.fired.load(Ordering::SeqCst) && interacts == 0 {
                    self.after_cancel_frames += 1;
                    if self.after_cancel_frames == 1 {
                        // Active rod on cancel return frame enters `reset_active_rod_with_guard`
                        // -> `require_idle_rod_recovery`.
                        draw_white_rod_icon(&mut img, ROD_ACTION_ACTIVE_ROI);
                    } else {
                        draw_catch_dialogue_teardrop(&mut img);
                    }
                } else if self.fired.load(Ordering::SeqCst) && interacts == 1 {
                    if self.second_dlg_active {
                        draw_catch_dialogue_teardrop(&mut img);
                    } else {
                        // Allow dialogue #1's clear confirmation + `try_dismiss_delayed_dialogue`'s
                        // post-dismiss `after_view` to see the active rod and enter retry
                        // `reset_active_rod_with_guard`.
                        self.active_after_first_dlg_frames += 1;
                        draw_white_rod_icon(&mut img, ROD_ACTION_ACTIVE_ROI);
                    }
                } else {
                    draw_tool_tab(&mut img);
                    draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                }
                let f = Arc::new(Frame {
                    seq: self.seq,
                    captured_at: self.clock.now(),
                    captured_at_reliable: true,
                    system_relative_time_100ns: Some((self.seq as i64) * 333_333),
                    geometry_epoch: 1,
                    width: REF_WIDTH,
                    height: REF_HEIGHT,
                    bgr: img.data().to_vec(),
                });
                self.last_frame = Some(Arc::clone(&f));
                f
            }
        }
        struct ChainedDelayedDlgFrames {
            world: Arc<Mutex<ChainedDelayedDlgWorld>>,
            clock: Arc<MockClock>,
        }
        impl FrameSource for ChainedDelayedDlgFrames {
            fn latest_frame(&self) -> Option<Arc<Frame>> {
                let mut w = self.world.lock().unwrap();
                // Once `try_dismiss_delayed_dialogue` has observed `after_view` with active rod
                // (`active_after_first_dlg_frames >= 3`) and calls retry `reset_active_rod_with_guard`,
                // `reset_active_rod_with_guard` queries `latest_frame()`: pop up dialogue #2 right
                // here so its LMB press hits `EmitBlocked("fishing_dialogue_blocking_press")` and
                // must be caught by `defer_dialogue_emit_block`!
                if w.active_after_first_dlg_frames >= 3
                    && w.interacts() == 1
                    && !w.second_dlg_injected.swap(true, Ordering::SeqCst)
                {
                    return Some(w.render(true));
                }
                if let Some(ref f) = w.last_frame {
                    return Some(Arc::clone(f));
                }
                Some(w.render(false))
            }
            fn wait_frame_after_seq(&self, _: u64, _: Duration) -> Result<Arc<Frame>, PlatformError> {
                self.clock.advance(Duration::from_millis(25));
                Ok(self.world.lock().unwrap().render(false))
            }
            fn capture_fresh_after(
                &self,
                after: Instant,
                _: Duration,
            ) -> Result<Arc<Frame>, PlatformError> {
                if self.clock.now() <= after {
                    self.clock.advance(
                        after.saturating_duration_since(self.clock.now())
                            + Duration::from_millis(5),
                    );
                }
                Ok(self.world.lock().unwrap().render(false))
            }
            fn close(&self) {}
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
        let fired = Arc::new(AtomicBool::new(false));
        let second_dlg_injected = Arc::new(AtomicBool::new(false));
        let world = Arc::new(Mutex::new(ChainedDelayedDlgWorld {
            clock: Arc::clone(&clock),
            input: Arc::clone(&input),
            fired: Arc::clone(&fired),
            after_cancel_frames: 0,
            active_after_first_dlg_frames: 0,
            second_dlg_active: false,
            second_dlg_injected: Arc::clone(&second_dlg_injected),
            seq: 0,
            last_frame: None,
        }));
        let frames: Arc<dyn FrameSource> = Arc::new(ChainedDelayedDlgFrames {
            world: Arc::clone(&world),
            clock: Arc::clone(&clock),
        });
        let tmp = make_temp_dir("pr2_f2_chained_dlg_zero_light_pitch");
        let ctx = TaskContext::new(
            1,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(tmp.0.clone())),
            None,
        );
        let mut backend = NoopBackend {
            fish_once: true,
            reticle: Pr2NoopReticle,
        };
        let resets = Arc::new(AtomicUsize::new(0));
        let mut strategy = TrackingCancelStrategy {
            fired,
            resets: Arc::clone(&resets),
        };
        let cfg = PondFishingConfig {
            max_catches: 1,
            no_catch_timeout_min: 5,
            ..Default::default()
        };
        let mut rcfg = PondRuntimeConfig::from_pond_config(&cfg);
        rcfg.pitch.steps = 1;
        rcfg.pitch.step_delay_ms = 0;
        rcfg.pitch.settle_ms = 0;
        rcfg.light_pitch.steps = 0;
        rcfg.rod.active_reset_wait_ms = 20;
        rcfg.rod.retract_timeout_ms = 80;
        rcfg.rod.retract_retries = 1;
        rcfg.hud_occlusion_timeout_ms = 200;
        rcfg.hud_occlusion_poll_ms = 25;
        rcfg.max_approach_pulses = 0;
        rcfg.max_patrol_ticks = Some(1);
        rcfg.save_safety_diagnostics = false;

        let summary = run_pond_fishing_with_backend(
            &cfg,
            &ctx,
            &mut backend,
            &mut strategy,
            CalibrationStore::memory_only(),
            &rcfg,
        )
        .expect("PR-2 F2: chained delayed dialogue during retry rod reset + light_pitch.steps=0 must succeed");
        let recs = input.recorded();
        assert!(second_dlg_injected.load(Ordering::SeqCst));
        assert_eq!(recorded_key_down_count(&recs, LogicalKey::Interact), 2);
        assert!(summary.core.stats.dialogues_dismissed >= 2);
        assert!(
            resets.load(Ordering::SeqCst) >= 1,
            "execute_light_pitch_self_heal with steps == 0 must still call reset_patrol_tracking()"
        );
        assert_walk_only_and_zero_move_abs(&recs);
    }
}

#[test]
fn p0_pond_cancel_enforces_forward_patrol_cooldown_and_writes_cancel_streak_diagnostic_sidecar() {
    struct StreakCancelStrategy {
        aim_calls: Arc<AtomicUsize>,
    }
    impl PondAimStrategy for StreakCancelStrategy {
        fn aim_and_cast(
            &mut self,
            _ctx: &TaskContext,
            _vision: &FishingVision,
            _stamina: &StaminaVision,
            guard: &mut FishingStopGuard,
            _classifier: &mut dyn ReticleClassifier,
            _tracker: &mut AdaptiveFlickTracker,
            _target: &FishDetection,
            _seg: &InlandSegResult,
            _cast_cfg: &FlickCastConfig,
        ) -> Result<FlickCastOutcome, RuntimeError> {
            self.aim_calls.fetch_add(1, Ordering::SeqCst);
            guard.note_cancelled_reason(FlickCancelReason::ReticleLost.as_str());
            Ok(FlickCastOutcome::Cancelled {
                reason: FlickCancelReason::ReticleLost,
                on_red: false,
                steps: 0,
            })
        }
    }

    struct MultiFishBackend {
        world: Arc<Mutex<SimWorld>>,
        reticle: MockReticleClassifier,
    }
    impl PondAiBackend for MultiFishBackend {
        fn segment_inland(&mut self, _: &BgrImage) -> Result<InlandSegResult, VisionError> {
            let mut wl = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
            let mut water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
            fill_mask_rect(&mut wl, 628, 140, 652, 600);
            fill_mask_rect(&mut water, 240, 180, 560, 560);
            Ok(make_seg(wl, water))
        }
        fn detect_fish(&mut self, _: &BgrImage, _: &FishDetOptions<'_>) -> Result<Vec<FishDetection>, VisionError> {
            // Always present 3 spread-out castable fish so without forward-patrol cooldown the
            // runner would immediately aim all 3 in a row with 0 patrol ticks.
            Ok(vec![
                make_fish(480.0, 260.0, false),
                make_fish(480.0, 390.0, false),
                make_fish(480.0, 510.0, false),
            ])
        }
        fn reticle_classifier(&mut self) -> &mut dyn ReticleClassifier {
            let _ = &self.world;
            &mut self.reticle
        }
    }

    let (ctx, _input, _clock, _stop, world, tmp) = build_test_harness(|w| {
        w.stage = SimStage::PatrolClear;
    });
    let mut backend = MultiFishBackend {
        world: Arc::clone(&world),
        reticle: MockReticleClassifier {
            world: Arc::clone(&world),
        },
    };
    let aim_calls = Arc::new(AtomicUsize::new(0));
    let mut strategy = StreakCancelStrategy {
        aim_calls: Arc::clone(&aim_calls),
    };

    let cfg = PondFishingConfig {
        max_catches: 5,
        patrol_mode: PondPatrolMode::WhiteLine,
        route_mode: PondRouteMode::Loop,
        ..PondFishingConfig::default()
    };
    let mut rcfg = PondRuntimeConfig::from_pond_config(&cfg);
    rcfg.pitch.steps = 1;
    rcfg.pitch.step_delay_ms = 0;
    rcfg.pitch.settle_ms = 0;
    rcfg.light_pitch.steps = 0;
    rcfg.max_approach_pulses = 0;
    rcfg.post_stop_confirm_ms = 0;
    rcfg.max_chained_school_catches = 0;
    rcfg.max_patrol_ticks = Some(28);
    rcfg.save_safety_diagnostics = true;

    let summary = run_pond_fishing_with_backend(
        &cfg,
        &ctx,
        &mut backend,
        &mut strategy,
        CalibrationStore::memory_only(),
        &rcfg,
    )
    .expect("cancel cooldown test must finish cleanly");
    ctx.diagnostics_writer().flush_and_shutdown();

    assert!(
        summary.patrol_ticks >= 3,
        "post-cancel forward patrol cooldown must force patrol steps between cancels, got {summary:?}"
    );
    assert!(
        aim_calls.load(Ordering::SeqCst) >= 3,
        "expected >= 3 cancelled aim attempts across cooldown windows, got {}",
        aim_calls.load(Ordering::SeqCst)
    );
    assert_eq!(
        summary.core.stats.cancel_reasons.get("reticle_lost").copied().unwrap_or(0),
        aim_calls.load(Ordering::SeqCst) as u32
    );

    // Verify 3 consecutive cancels saved BOTH a UID-masked PNG AND sibling JSON sidecar.
    let entries: Vec<String> = std::fs::read_dir(&tmp.0)
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    let png_name = entries
        .iter()
        .find(|n| n.starts_with("petit_diag_fishing_pond_cancel_streak_") && n.ends_with(".png"))
        .expect("3 consecutive cancels must save a UID-masked diagnostic PNG");
    let json_name = png_name.replace(".png", ".json");
    assert!(
        entries.iter().any(|n| n == &json_name),
        "diagnostic PNG must have a matching sibling JSON sidecar ({json_name}), got {entries:?}"
    );
    let sidecar_text = std::fs::read_to_string(tmp.0.join(&json_name)).unwrap();
    let parsed: serde_json::Value = serde_json::from_str(&sidecar_text).unwrap();
    assert_eq!(parsed["mode"], "pond");
    assert_eq!(parsed["reason"], "reticle_lost");
    assert!(parsed["consecutive_cancels"].as_u64().unwrap_or(0) >= 3);
}

#[test]
fn p1_pond_cam_px_per_deg_ema_and_same_spot_school_chaining_with_adjacent_retry() {
    // Part A (R5): Online `cam_px_per_deg` EMA updates BOTH upward and downward (< 5.0) AND
    // dynamically scales `PatrolCommand::Turnaround` (`min_total_dx`, `step_dx`, `max_total_dx`).
    let make_dead_end_plan = || PatrolPlan {
        mode: ActivePatrolMode::WhiteLine,
        found: true,
        at_dead_end: true,
        bearing_deg: 0.0,
        preview_bearing_deg: 0.0,
        signed_lateral_px: 0.0,
        dist_to_line_px: 0.0,
        reach_px: 20.0,
        target_xy: (640.0, 400.0),
        preview_xy: (640.0, 350.0),
        rear_px: 1000,
        mask_px: 1200,
        water_side: -1,
        water_ahead: false,
        is_recovery_turn: false,
    };
    let mut ctrl_up = PondPatrolController::new(PatrolControllerConfig {
        route_mode: PondRouteMode::Turnaround,
        dead_end_confirm_ticks: 1,
        ..Default::default()
    });
    let init_yaw = ctrl_up.cam_px_per_deg();
    assert!((init_yaw - 7.5).abs() < 1e-6);
    ctrl_up.observe_turnaround_yaw(2160); // 12.0 mickeys/deg > 7.5
    assert!(
        ctrl_up.cam_px_per_deg() > init_yaw,
        "cam_px_per_deg EMA must increase toward 12.0 (init={init_yaw}, now={})",
        ctrl_up.cam_px_per_deg()
    );
    match ctrl_up.decide_command(&make_dead_end_plan()) {
        PatrolCommand::Turnaround {
            min_total_dx,
            step_dx,
            max_total_dx,
            ..
        } => {
            assert!(min_total_dx > 900, "scaled min_total_dx must grow above 900, got {min_total_dx}");
            assert!(step_dx > 180, "scaled step_dx must grow above 180, got {step_dx}");
            assert!(max_total_dx > 3800, "scaled max_total_dx must grow above 3800, got {max_total_dx}");
        }
        other => panic!("expected Turnaround command, got {other:?}"),
    }

    // Downward contraction below 5.0 mickeys/deg: because min_total_dx = 120 deg * cam_px_per_deg,
    // high-sensitivity mice smoothly contract below 5.0 instead of being truncated at 900 mickeys.
    let mut ctrl_down = PondPatrolController::new(PatrolControllerConfig {
        route_mode: PondRouteMode::Turnaround,
        dead_end_confirm_ticks: 1,
        ..Default::default()
    });
    for _ in 0..8 {
        if let PatrolCommand::Turnaround { min_total_dx, .. } =
            ctrl_down.decide_command(&make_dead_end_plan())
        {
            // Simulate a high-sensitivity mouse whose true 180 deg is 540 mickeys (3.0 mickeys/deg):
            // turnaround locks at max(min_total_dx, 540).
            ctrl_down.observe_turnaround_yaw(min_total_dx.max(540));
            ctrl_down.commit_turnaround(true);
        }
    }
    assert!(
        ctrl_down.cam_px_per_deg() < 4.5,
        "high-sensitivity mouse must contract cam_px_per_deg smoothly below 4.5, got {}",
        ctrl_down.cam_px_per_deg()
    );
    match ctrl_down.decide_command(&make_dead_end_plan()) {
        PatrolCommand::Turnaround { min_total_dx, .. } => {
            assert!(
                min_total_dx < 600,
                "contracted Turnaround min_total_dx must drop below 600, got {min_total_dx}"
            );
        }
        other => panic!("expected Turnaround command, got {other:?}"),
    }

    // Part B: Same-spot adjacent-fish retry (>= 90 px) after cancel on fish #1 switches directly
    // to fish #2 at the same shoreline spot without returning to patrol route first.
    struct CancelFirstThenCatchStrategy {
        calls: Arc<AtomicUsize>,
    }
    impl PondAimStrategy for CancelFirstThenCatchStrategy {
        fn aim_and_cast(
            &mut self,
            _ctx: &TaskContext,
            _vision: &FishingVision,
            _stamina: &StaminaVision,
            guard: &mut FishingStopGuard,
            _classifier: &mut dyn ReticleClassifier,
            _tracker: &mut AdaptiveFlickTracker,
            target: &FishDetection,
            _seg: &InlandSegResult,
            _cast_cfg: &FlickCastConfig,
        ) -> Result<FlickCastOutcome, RuntimeError> {
            let n = self.calls.fetch_add(1, Ordering::SeqCst);
            if n == 0 {
                guard.note_cancelled_reason(FlickCancelReason::OutOfRangeRed.as_str());
                Ok(FlickCastOutcome::Cancelled {
                    reason: FlickCancelReason::OutOfRangeRed,
                    on_red: true,
                    steps: 1,
                })
            } else {
                guard.note_cast();
                Ok(FlickCastOutcome::CastReleased {
                    drop_xy: RefPoint::new(target.cx as u32, target.cy as u32),
                    steps: 1,
                    calibration_saved: false,
                })
            }
        }
    }

    struct TwoFishBackend {
        reticle: MockReticleClassifier,
    }
    impl PondAiBackend for TwoFishBackend {
        fn segment_inland(&mut self, _: &BgrImage) -> Result<InlandSegResult, VisionError> {
            let mut wl = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
            let mut water = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
            fill_mask_rect(&mut wl, 628, 140, 652, 600);
            fill_mask_rect(&mut water, 240, 180, 560, 560);
            Ok(make_seg(wl, water))
        }
        fn detect_fish(&mut self, _: &BgrImage, _: &FishDetOptions<'_>) -> Result<Vec<FishDetection>, VisionError> {
            // Two ready fish >= 90 px apart at the same spot.
            Ok(vec![
                make_fish(480.0, 260.0, false),
                make_fish(480.0, 420.0, false),
            ])
        }
        fn reticle_classifier(&mut self) -> &mut dyn ReticleClassifier {
            &mut self.reticle
        }
    }

    let (ctx, _input, _clock, _stop, world, _tmp) = build_test_harness(|w| {
        w.stage = SimStage::PatrolClear;
    });
    let mut backend = TwoFishBackend {
        reticle: MockReticleClassifier {
            world: Arc::clone(&world),
        },
    };
    let calls = Arc::new(AtomicUsize::new(0));
    let mut strategy = CancelFirstThenCatchStrategy {
        calls: Arc::clone(&calls),
    };
    let cfg = PondFishingConfig {
        max_catches: 1,
        patrol_mode: PondPatrolMode::WhiteLine,
        route_mode: PondRouteMode::Loop,
        ..PondFishingConfig::default()
    };
    let mut rcfg = PondRuntimeConfig::from_pond_config(&cfg);
    rcfg.pitch.steps = 1;
    rcfg.pitch.step_delay_ms = 0;
    rcfg.pitch.settle_ms = 0;
    rcfg.light_pitch.steps = 0;
    rcfg.max_approach_pulses = 0;
    rcfg.post_stop_confirm_ms = 0;
    rcfg.wait_bite.timeout_ms = 80;
    rcfg.wait_bite.poll_interval_ms = 20;
    rcfg.max_chained_school_catches = 8;
    rcfg.max_patrol_ticks = Some(1);
    rcfg.save_safety_diagnostics = false;

    let summary = run_pond_fishing_with_backend(
        &cfg,
        &ctx,
        &mut backend,
        &mut strategy,
        CalibrationStore::memory_only(),
        &rcfg,
    )
    .expect("adjacent-fish retry must complete cleanly");

    assert_eq!(
        calls.load(Ordering::SeqCst),
        2,
        "after cancel on fish #1, adjacent fish #2 (>= 90 px) must be retried immediately at same spot"
    );
    assert_eq!(summary.core.stats.cancelled, 1);
    assert_eq!(summary.core.stats.casts, 1);

    // Part C (F3): Same-spot consecutive school chaining catches 2 fish in a row at the same
    // bank spot with `return_steps == 0` and `patrol_ticks == 0` between catches.
    {
        struct AlwaysCastStrategy {
            world: Arc<Mutex<SimWorld>>,
        }
        impl PondAimStrategy for AlwaysCastStrategy {
            fn aim_and_cast(
                &mut self,
                _ctx: &TaskContext,
                _vision: &FishingVision,
                _stamina: &StaminaVision,
                guard: &mut FishingStopGuard,
                _classifier: &mut dyn ReticleClassifier,
                _tracker: &mut AdaptiveFlickTracker,
                target: &FishDetection,
                _seg: &InlandSegResult,
                _cast_cfg: &FlickCastConfig,
            ) -> Result<FlickCastOutcome, RuntimeError> {
                guard.note_cast();
                self.world.lock().unwrap().stage = SimStage::WaitingBite;
                Ok(FlickCastOutcome::CastReleased {
                    drop_xy: RefPoint::new(target.cx as u32, target.cy as u32),
                    steps: 1,
                    calibration_saved: false,
                })
            }
        }
        let (ctx2, _inp2, _clk2, _stp2, world2, _tmp2) = build_test_harness(|w| {
            w.stage = SimStage::PatrolClear;
        });
        let mut backend2 = TwoFishBackend {
            reticle: MockReticleClassifier {
                world: Arc::clone(&world2),
            },
        };
        let mut strat2 = AlwaysCastStrategy {
            world: Arc::clone(&world2),
        };
        let cfg2 = PondFishingConfig {
            max_catches: 2,
            patrol_mode: PondPatrolMode::WhiteLine,
            route_mode: PondRouteMode::Loop,
            ..PondFishingConfig::default()
        };
        let mut rcfg2 = PondRuntimeConfig::from_pond_config(&cfg2);
        rcfg2.pitch.steps = 1;
        rcfg2.pitch.step_delay_ms = 0;
        rcfg2.pitch.settle_ms = 0;
        rcfg2.light_pitch.steps = 0;
        rcfg2.max_approach_pulses = 0;
        rcfg2.post_stop_confirm_ms = 0;
        rcfg2.wait_bite.poll_interval_ms = 10;
        rcfg2.reel.poll_interval_ms = 10;
        rcfg2.reel.dialogue.advance_settle_ms = 20;
        rcfg2.reel.dialogue.clear_confirm_ms = 20;
        rcfg2.max_chained_school_catches = 8;
        rcfg2.save_safety_diagnostics = false;

        let summary2 = run_pond_fishing_with_backend(
            &cfg2,
            &ctx2,
            &mut backend2,
            &mut strat2,
            CalibrationStore::memory_only(),
            &rcfg2,
        )
        .expect("pond same-spot 2-fish school chaining must succeed");
        assert_eq!(summary2.core.stats.catches, 2);
        assert_eq!(
            summary2.return_steps, 0,
            "consecutive same-spot school chaining must not return to route between catches"
        );
        assert_eq!(
            summary2.patrol_ticks, 0,
            "consecutive same-spot school chaining must catch both fish without resuming patrol"
        );
    }
}

#[test]
fn p2_inner_bank_cove_chord_divider_bridging_and_patrol_controller() {
    use crate::tasks::pond::patrol::{build_inner_bank_envelope_small, plan_inner_bank_patrol};

    // Part A: `build_inner_bank_envelope_small` bridges a narrow inter-pond land divider
    // (`gap = 28` in quarter-res `320×180`) AND smooths a shallow cove via 2D convex hull chord
    // without mutating the original water mask.
    let w = 320usize;
    let h = 180usize;
    let mut water_small = vec![0u8; w * h];
    // Upper pond pool (y: 18..72, x: 40..135) with a small cove indentation at (x: 118..135, y: 36..54).
    for y in 18..72 {
        for x in 40..135 {
            if !(y >= 36 && y < 54 && x >= 118) {
                water_small[y * w + x] = 255;
            }
        }
    }
    // Lower pond pool (y: 100..162, x: 40..135) separated by a 28-row land divider (y: 72..100).
    for y in 100..162 {
        for x in 40..135 {
            water_small[y * w + x] = 255;
        }
    }

    let (steering, divider) =
        build_inner_bank_envelope_small(&water_small, w as u32, h as u32)
            .expect("two valid pools must produce an inner_bank steering mask");
    assert!(
        divider.is_some(),
        "two vertically overlapping pools separated by 28 rows must detect BankDivider"
    );
    // Shallow cove pocket inside upper pond (126, 45) must be chord-filled in steering copy.
    assert_eq!(
        steering[45 * w + 126],
        255,
        "shallow cove pocket must be filled by convex-hull chord"
    );
    // Divider mouth (120, 86) must be bridged in steering copy while original water_small stays dry!
    assert_eq!(
        steering[86 * w + 120],
        255,
        "narrow inter-pond divider mouth must be bridged in steering copy"
    );
    assert_eq!(
        water_small[86 * w + 120],
        0,
        "real unbridged water_small must stay untouched"
    );

    // Part B: Full 1280×720 `plan_inner_bank_patrol` & `PondPatrolController` in `InnerBank` mode
    // plans a valid forward walk-only route smoothly crossing the inter-pond divider.
    let mut water_full = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    fill_mask_rect(&mut water_full, 160, 72, 540, 288); // upper pond
    fill_mask_rect(&mut water_full, 160, 400, 540, 648); // lower pond
    let seg = make_seg(vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize], water_full);

    let plan = plan_inner_bank_patrol(&seg, (640.0, 420.0), 0, -1);
    assert_eq!(plan.mode, ActivePatrolMode::InnerBank);
    assert!(
        plan.has_attached_route(),
        "inner_bank must attach smoothly across bridged divider, got {plan:?}"
    );
    assert!(plan.bearing_deg.abs() < 45.0, "plan must steer forward along bank, got {plan:?}");

    let mut ctrl = PondPatrolController::new(PatrolControllerConfig {
        patrol_mode: PondPatrolMode::InnerBank,
        route_mode: PondRouteMode::Loop,
        ..Default::default()
    });
    assert_eq!(ctrl.active_mode(), ActivePatrolMode::InnerBank);
    let cplan = ctrl.plan_frame(&seg);
    assert_eq!(cplan.mode, ActivePatrolMode::InnerBank);
    let cmd = ctrl.decide_command(&cplan);
    match cmd {
        PatrolCommand::Walk { keys, .. } => {
            assert!(!keys.is_empty());
            assert!(!keys.contains(&LogicalKey::Sprint));
        }
        other => panic!("expected walk-only command in InnerBank mode, got {other:?}"),
    }

    // Part C (R5): Narrow grass island with an opposite-side pond visible (`x_s >= 215`) MUST NOT
    // pull the convex hull across the player's walkable grass island (`x_s = 120..215`).
    {
        let mut dual_side = vec![0u8; w * h];
        // Left-bank pools with a 28-row inter-pond divider.
        for y in 18..72 {
            for x in 20..120 {
                dual_side[y * w + x] = 255;
            }
        }
        for y in 100..162 {
            for x in 20..120 {
                dual_side[y * w + x] = 255;
            }
        }
        // Opposite-side pond across the walkable grass island (`x: 215..300`).
        for y in 20..160 {
            for x in 215..300 {
                dual_side[y * w + x] = 255;
            }
        }
        let (steering_dual, divider_dual) =
            build_inner_bank_envelope_small(&dual_side, w as u32, h as u32)
                .expect("dual-side island scene must still build left-bank steering envelope");
        assert!(divider_dual.is_some());
        assert_eq!(
            steering_dual[86 * w + 110],
            255,
            "left-bank divider mouth must still be bridged"
        );
        assert_eq!(
            steering_dual[90 * w + 165],
            0,
            "walkable grass island center must NOT be flooded by opposite-side pond hull"
        );
    }

    // Part D (R5): Right-side (`side == +1`) inter-pond divider crossing (player standing beside
    // dry divider so `y: 71..150` has low water) detects `water_side == +1` in BOTH unlocked (`0`)
    // and locked (`+1`) modes and plans a smooth forward route without false 176-deg U-turn.
    {
        let mut water_right = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
        fill_mask_rect(&mut water_right, 740, 72, 1120, 280); // upper right pond
        fill_mask_rect(&mut water_right, 740, 420, 1120, 648); // lower right pond
        let seg_right = make_seg(vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize], water_right);

        for locked_side in [0, 1] {
            let plan_r = plan_inner_bank_patrol(&seg_right, (640.0, 420.0), 0, locked_side);
            assert_eq!(plan_r.mode, ActivePatrolMode::InnerBank);
            assert_eq!(
                plan_r.water_side, 1,
                "right-side divider crossing (locked_side={locked_side}) must detect water_side=+1, got {plan_r:?}"
            );
            assert!(
                plan_r.has_attached_route(),
                "right-side divider crossing (locked_side={locked_side}) must attach smoothly, got {plan_r:?}"
            );
            assert!(
                plan_r.bearing_deg.abs() < 45.0,
                "right-side divider crossing must steer forward without false 176-deg U-turn, got {plan_r:?}"
            );
        }
    }
}

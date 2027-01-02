//! Comprehensive offline deterministic tests for Stage 2 PR-8a coastal shoreline patrol,
//! rock sidestep, cliff/beach-end 180° turnaround, target filtering, and synchronous state machine.
//!
//! Strictly zero `.onnx` model files, zero real sleeps (`MockClock`), zero external paths,
//! and explicit hard-invariant assertions:
//! - Walk-Only Q6: ZERO `LogicalKey::Sprint` (`LShift`) and ZERO right-mouse sprint events.
//! - 3D Zero `MoveAbs`: ZERO `InputAction::MoveAbs` / `MouseLeftDown` / `MouseRightDown` events.
//! - ReadOnly calibration store performs ZERO disk writes.
//! - Stamina safety stop saves UID-masked diagnostic PNGs verified 0 non-zero bytes in UID rect.

use super::*;
use crate::game::{LogicalKey, RefPoint, RefRect, REF_HEIGHT, REF_WIDTH};
use crate::platform::{
    Clock, Frame, FrameSource, InputAction, InputController, MockClock, MockInputController,
    PlatformError, RecordedInput, WindowState,
};
use crate::runtime::{DiagnosticWriter, RuntimeError, StopReason, StopSignal, TaskContext};
use crate::tasks::fishing::ai::{
    CoastalSegResult, FishDetOptions, FishDetection, ReticleClass, ReticleClassification,
};
use crate::tasks::fishing::calibration::{CalibrationStore, CalibrationStoreMode};
use crate::tasks::fishing::cast::ReticleClassifier;
use crate::tasks::fishing::guard::{FishingStopTrigger, TargetFishQuality};
use crate::tasks::fishing::vision::{
    ARROW_ROI, BUBBLE_INTERIOR_ROI, LOW_STAMINA_TOAST_ROI, QUOTE_ROI, ROD_ACTION_ACTIVE_ROI,
    ROD_ACTION_ROI, TOOL_TAB_ROI,
};
use crate::vision::cv::{
    load_template_bgr_bytes, load_template_gray_bytes, load_template_rgba_bytes, BgrImage,
    GrayImage, RgbaTemplate,
};
use crate::vision::probe_metrics::verify_uid_mask_zeroed;
use crate::vision::VisionError;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

// ===========================================================================
// Shared Test Assets & Deterministic Helpers
// ===========================================================================

struct CoastalTestAssets {
    rod_action: GrayImage,
    tool_tab: BgrImage,
    wheel_rod: GrayImage,
    bite_icon: BgrImage,
    bobber_hit: GrayImage,
    quote: RgbaTemplate,
    continue_cream: RgbaTemplate,
    no_stamina: GrayImage,
}

impl CoastalTestAssets {
    fn shared() -> &'static Self {
        static ASSETS: OnceLock<CoastalTestAssets> = OnceLock::new();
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

pub(super) struct TempDirGuard(pub(super) PathBuf);
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

pub(super) fn make_temp_dir(tag: &str) -> TempDirGuard {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed) + 1;
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir = std::env::temp_dir().join(format!(
        "petit_coastal_test_{tag}_{}_{seq}_{nanos}",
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

pub(super) fn textured_coastal_scene(shift_x: i32, shift_y: i32) -> BgrImage {
    static BASE: OnceLock<BgrImage> = OnceLock::new();
    let base = BASE.get_or_init(|| {
        let mut img = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [110, 125, 95]).unwrap();
        for y in 0..REF_HEIGHT {
            for x in 0..REF_WIDTH {
                let c1 = (((x / 23) ^ (y / 19)) % 5) as u8 * 16;
                let c2 = (((x * 3 + y * 7) / 17) % 4) as u8 * 12;
                let c3 = if (x % 61 < 14) && (y % 47 < 14) { 42u8 } else { 0u8 };
                img.set_pixel(
                    x,
                    y,
                    [
                        78u8.saturating_add(c1).saturating_add(c3),
                        98u8.saturating_add(c2).saturating_add(c3 / 2),
                        62u8.saturating_add(c1 / 2),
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

pub(super) fn draw_tool_tab(img: &mut BgrImage) {
    let assets = CoastalTestAssets::shared();
    paste_bgr(img, &assets.tool_tab, TOOL_TAB_ROI.x + 20, TOOL_TAB_ROI.y + 20);
}

pub(super) fn draw_white_rod_icon(img: &mut BgrImage, roi: RefRect) {
    let assets = CoastalTestAssets::shared();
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
    let assets = CoastalTestAssets::shared();
    let wedge_color = if highlighted {
        [30, 210, 245]
    } else {
        [205, 215, 220]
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

pub(super) fn draw_reticle_template(img: &mut BgrImage, center: RefPoint) {
    let assets = CoastalTestAssets::shared();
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
        [150, 110, 38],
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

pub(super) fn draw_bite(img: &mut BgrImage) {
    let assets = CoastalTestAssets::shared();
    paste_bgr(img, &assets.bite_icon, 560, 260);
}

pub(super) fn draw_red_tension_line(img: &mut BgrImage) {
    draw_line(img, 540, 210, 740, 360, [30, 35, 250], 1);
}

pub(super) fn draw_catch_dialogue_teardrop(img: &mut BgrImage) {
    let assets = CoastalTestAssets::shared();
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

pub(super) fn draw_no_stamina_toast(img: &mut BgrImage) {
    let assets = CoastalTestAssets::shared();
    fill_rect(img, RefRect::new(410, 162, 462, 46), [42, 44, 48]);
    for y in 0..assets.no_stamina.height() {
        for x in 0..assets.no_stamina.width() {
            let v = assets.no_stamina.pixel(x, y).unwrap_or(0);
            img.set_pixel(LOW_STAMINA_TOAST_ROI.x + 52 + x, 173 + y, [v, v, v]);
        }
    }
}

pub(super) fn fill_mask_rect(mask: &mut [u8], x0: u32, y0: u32, x1: u32, y1: u32) {
    let w = REF_WIDTH as usize;
    for y in y0.min(REF_HEIGHT)..y1.min(REF_HEIGHT) {
        let row = &mut mask[(y as usize) * w..(y as usize + 1) * w];
        row[(x0.min(REF_WIDTH) as usize)..(x1.min(REF_WIDTH) as usize)].fill(255);
    }
}

pub(super) fn make_coastal_seg(ocean: Vec<u8>, pier: Vec<u8>) -> CoastalSegResult {
    let ocean_px = ocean.iter().filter(|&&v| v > 0).count();
    let pier_px = pier.iter().filter(|&&v| v > 0).count();
    CoastalSegResult {
        width: REF_WIDTH,
        height: REF_HEIGHT,
        ocean_mask: ocean,
        pier_mask: pier,
        ocean_px,
        pier_px,
    }
}

pub(super) fn make_straight_ocean_seg(side: OceanSide) -> CoastalSegResult {
    let mut ocean = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    let pier = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    match side {
        OceanSide::Left => fill_mask_rect(&mut ocean, 0, 0, 560, REF_HEIGHT),
        OceanSide::Right => fill_mask_rect(&mut ocean, 720, 0, REF_WIDTH, REF_HEIGHT),
    }
    make_coastal_seg(ocean, pier)
}

fn make_curved_ocean_seg(side: OceanSide) -> CoastalSegResult {
    let mut ocean = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    let pier = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    let w = REF_WIDTH as usize;
    for y in 0..REF_HEIGHT {
        // Curve shoreline toward inland near the top of the screen.
        let bend = ((420i32 - (y as i32)).max(0) as f64) * 0.45;
        let row = &mut ocean[(y as usize) * w..((y as usize) + 1) * w];
        match side {
            OceanSide::Left => {
                let x_edge = (540.0 + bend).round().clamp(0.0, f64::from(REF_WIDTH)) as usize;
                row[..x_edge].fill(255);
            }
            OceanSide::Right => {
                let x_edge = (740.0 - bend).round().clamp(0.0, f64::from(REF_WIDTH)) as usize;
                row[x_edge..].fill(255);
            }
        }
    }
    make_coastal_seg(ocean, pier)
}

pub(super) fn make_cliff_end_ocean_seg(side: OceanSide) -> CoastalSegResult {
    // Narrow coastal spit / cove dead-end: ocean borders `side`, floods the entire forward
    // corridor (`y < 395`), and closes the opposite flank so no forward `contour_2d` band exists
    // while `detect_ocean_side` still unambiguously resolves `side`.
    let mut ocean = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    let pier = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    fill_mask_rect(&mut ocean, 0, 0, REF_WIDTH, 395);
    match side {
        OceanSide::Left => {
            fill_mask_rect(&mut ocean, 0, 395, 585, REF_HEIGHT);
            fill_mask_rect(&mut ocean, 735, 395, REF_WIDTH, REF_HEIGHT);
        }
        OceanSide::Right => {
            fill_mask_rect(&mut ocean, 0, 395, 545, REF_HEIGHT);
            fill_mask_rect(&mut ocean, 695, 395, REF_WIDTH, REF_HEIGHT);
        }
    }
    make_coastal_seg(ocean, pier)
}

pub(super) fn make_fish(cx: f64, cy: f64, confidence: f32, is_gold: bool) -> FishDetection {
    let dist = (cx - 640.0).hypot(cy - 420.0);
    FishDetection {
        cx,
        cy,
        area_px: 1200,
        confidence,
        box_rect: [(cx - 25.0) as i32, (cy - 20.0) as i32, 50, 40],
        dist_to_player: dist,
        is_gold,
    }
}

/// Hard-invariant auditor asserting:
/// - ZERO `LogicalKey::Sprint` (`LShift`)
/// - ZERO right-mouse press (`MouseRightDown` / `SetHeldDiff { right_mouse: Some(true) }`)
/// - ZERO `MoveAbs` / absolute-coordinate mouse press events
pub(super) fn assert_walk_only_no_right_sprint_and_zero_move_abs(recorded: &[RecordedInput]) {
    let mut sprint_events = 0usize;
    let mut right_mouse_events = 0usize;
    let mut move_abs_events = 0usize;
    for item in recorded {
        match item {
            RecordedInput::Action(InputAction::KeyDown(LogicalKey::Sprint))
            | RecordedInput::Action(InputAction::KeyUp(LogicalKey::Sprint)) => {
                sprint_events += 1;
            }
            RecordedInput::Action(InputAction::MouseRightDown(_)) => {
                right_mouse_events += 1;
                move_abs_events += 1;
            }
            RecordedInput::Action(InputAction::MoveAbs(_))
            | RecordedInput::Action(InputAction::MouseLeftDown(_)) => {
                move_abs_events += 1;
            }
            RecordedInput::SetHeldDiff {
                keys_down,
                keys_up,
                right_change,
                ..
            } => {
                if keys_down.contains(&LogicalKey::Sprint) || keys_up.contains(&LogicalKey::Sprint)
                {
                    sprint_events += 1;
                }
                if *right_change == Some(true) {
                    right_mouse_events += 1;
                }
            }
            _ => {}
        }
    }
    assert_eq!(
        sprint_events, 0,
        "Q6 violation: recorded {sprint_events} LShift/Sprint event(s)!"
    );
    assert_eq!(
        right_mouse_events, 0,
        "Q6 violation: recorded {right_mouse_events} right-mouse press event(s)!"
    );
    assert_eq!(
        move_abs_events, 0,
        "3D zero-MoveAbs violation: recorded {move_abs_events} absolute mouse event(s)!"
    );
}

fn total_abs_move_rel_dx(recorded: &[RecordedInput]) -> i32 {
    recorded
        .iter()
        .filter_map(|item| match item {
            RecordedInput::Action(InputAction::MoveRel3d { dx, .. }) => Some(dx.abs()),
            _ => None,
        })
        .sum()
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

/// Reactive deterministic `FrameSource` driven by `MockClock` (zero real sleeps).
pub(super) struct ReactiveFrameSource {
    clock: Arc<MockClock>,
    stop: Arc<StopSignal>,
    closed: AtomicBool,
    next_seq: AtomicU64,
    latest: Mutex<Option<Arc<Frame>>>,
    producer: Box<dyn Fn(u64) -> BgrImage + Send + Sync>,
    frame_step: Duration,
}

impl ReactiveFrameSource {
    pub(super) fn new(
        clock: Arc<MockClock>,
        stop: Arc<StopSignal>,
        frame_step: Duration,
        producer: impl Fn(u64) -> BgrImage + Send + Sync + 'static,
    ) -> Arc<Self> {
        let src = Arc::new(Self {
            clock,
            stop,
            closed: AtomicBool::new(false),
            next_seq: AtomicU64::new(0),
            latest: Mutex::new(None),
            producer: Box::new(producer),
            frame_step,
        });
        let _ = src.produce_next();
        src
    }

    fn produce_next(&self) -> Arc<Frame> {
        let seq = self.next_seq.fetch_add(1, Ordering::SeqCst) + 1;
        let bgr = (self.producer)(seq);
        let frame = Arc::new(Frame {
            seq,
            captured_at: self.clock.now(),
            captured_at_reliable: true,
            system_relative_time_100ns: Some((seq as i64) * 330_000),
            geometry_epoch: 1,
            width: bgr.width(),
            height: bgr.height(),
            bgr: bgr.into_data(),
        });
        *self.latest.lock().unwrap() = Some(Arc::clone(&frame));
        frame
    }

    pub(super) fn inject_latest(&self, bgr: BgrImage) -> u64 {
        let seq = self.next_seq.fetch_add(1, Ordering::SeqCst) + 1;
        let frame = Arc::new(Frame {
            seq,
            captured_at: self.clock.now(),
            captured_at_reliable: true,
            system_relative_time_100ns: Some((seq as i64) * 330_000),
            geometry_epoch: 1,
            width: bgr.width(),
            height: bgr.height(),
            bgr: bgr.into_data(),
        });
        *self.latest.lock().unwrap() = Some(frame);
        seq
    }
}

impl FrameSource for ReactiveFrameSource {
    fn latest_frame(&self) -> Option<Arc<Frame>> {
        self.latest.lock().unwrap().clone()
    }

    fn wait_frame_after_seq(
        &self,
        prev_seq: u64,
        _timeout: Duration,
    ) -> Result<Arc<Frame>, PlatformError> {
        if self.stop.is_stopped() || self.closed.load(Ordering::SeqCst) {
            return Err(PlatformError::WindowClosed);
        }
        self.clock.advance(self.frame_step);
        let mut frame = self.produce_next();
        while frame.seq <= prev_seq {
            self.clock.advance(self.frame_step);
            frame = self.produce_next();
        }
        Ok(frame)
    }

    fn capture_fresh_after(
        &self,
        after: Instant,
        _timeout: Duration,
    ) -> Result<Arc<Frame>, PlatformError> {
        if self.stop.is_stopped() || self.closed.load(Ordering::SeqCst) {
            return Err(PlatformError::WindowClosed);
        }
        if self.clock.now() <= after {
            let delta = after.saturating_duration_since(self.clock.now()) + self.frame_step;
            self.clock.advance(delta);
        } else {
            self.clock.advance(self.frame_step);
        }
        Ok(self.produce_next())
    }

    fn close(&self) {
        self.closed.store(true, Ordering::SeqCst);
    }
}

pub(super) fn make_ctx_with_clock(
    frames: Arc<dyn FrameSource>,
    input: Arc<MockInputController>,
    stop: Arc<StopSignal>,
    clock: Arc<dyn Clock>,
    diag_dir: PathBuf,
) -> (TaskContext, Arc<DiagnosticWriter>) {
    input.arm(1).expect("arm mock input");
    let diag = Arc::new(DiagnosticWriter::new(diag_dir, 16, 20));
    let ctx = TaskContext::new(
        1,
        frames,
        input,
        stop,
        clock,
        Arc::clone(&diag),
        None,
    );
    (ctx, diag)
}

pub(super) fn make_ctx(
    frames: Arc<dyn FrameSource>,
    input: Arc<MockInputController>,
    stop: Arc<StopSignal>,
    clock: Arc<MockClock>,
    diag_dir: PathBuf,
) -> (TaskContext, Arc<DiagnosticWriter>) {
    make_ctx_with_clock(frames, input, stop, clock as Arc<dyn Clock>, diag_dir)
}

pub(super) fn recorded_left_mouse_down_count(recorded: &[RecordedInput]) -> usize {
    recorded
        .iter()
        .filter(|r| {
            matches!(
                r,
                RecordedInput::SetHeldDiff {
                    left_change: Some(true),
                    ..
                } | RecordedInput::Action(InputAction::MouseLeftDown(_))
            )
        })
        .count()
}

pub(super) fn make_mock_input() -> Arc<MockInputController> {
    Arc::new(MockInputController::with_window(WindowState {
        hwnd: 1,
        client_origin: [0, 0],
        client_size: [REF_WIDTH, REF_HEIGHT],
        is_foreground: true,
        is_minimized: false,
        geometry_epoch: 1,
    }))
}

pub(super) struct MockCoastalBackend {
    pub(super) seg_fn: Box<dyn FnMut(&BgrImage) -> CoastalSegResult + Send>,
    pub(super) fish_fn: Box<dyn FnMut(&BgrImage, &FishDetOptions<'_>) -> Vec<FishDetection> + Send>,
    pub(super) reticle_fn: Box<dyn FnMut(&BgrImage, i32, i32) -> ReticleClassification + Send>,
}

impl ReticleClassifier for Box<dyn FnMut(&BgrImage, i32, i32) -> ReticleClassification + Send> {
    fn classify(
        &mut self,
        bgr_720: &BgrImage,
        cx: i32,
        cy: i32,
    ) -> Result<ReticleClassification, VisionError> {
        Ok((self)(bgr_720, cx, cy))
    }
}

impl CoastalAiBackend for MockCoastalBackend {
    fn segment_coastal(&mut self, bgr_720: &BgrImage) -> Result<CoastalSegResult, VisionError> {
        Ok((self.seg_fn)(bgr_720))
    }

    fn detect_fish(
        &mut self,
        bgr_720: &BgrImage,
        opts: &FishDetOptions<'_>,
    ) -> Result<Vec<FishDetection>, VisionError> {
        Ok((self.fish_fn)(bgr_720, opts))
    }

    fn reticle_classifier(&mut self) -> &mut dyn ReticleClassifier {
        &mut self.reticle_fn
    }
}

// ===========================================================================
// 1. Ocean Side Detection & Minimum Coverage Guardrail
// ===========================================================================

#[test]
fn ocean_side_detects_left_right_and_rejects_low_coverage() {
    let left_seg = make_straight_ocean_seg(OceanSide::Left);
    assert_eq!(detect_ocean_side(&left_seg), Some(OceanSide::Left));

    let right_seg = make_straight_ocean_seg(OceanSide::Right);
    assert_eq!(detect_ocean_side(&right_seg), Some(OceanSide::Right));

    // Tiny ocean patch (< 4% of left half) must be rejected fail-closed (`None`).
    let mut low_ocean = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    fill_mask_rect(&mut low_ocean, 10, 200, 110, 260); // 6000 px << 4% of 640*490 (~12544 px)
    let low_seg = make_coastal_seg(low_ocean, vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize]);
    assert_eq!(detect_ocean_side(&low_seg), None);
}

// ===========================================================================
// 2. `contour_2d` Straight / Curved Guidance & PR-8b Pluggable Seam
// ===========================================================================

#[test]
fn contour_2d_guides_straight_and_curved_coastlines_for_both_sides() {
    let mut no_op = NoOpPierBypassPolicy;
    let opts = CoastalContourOptions::default();

    // 1. Straight Left coast -> straight ahead (`|bearing| <= 12°`), walk-only `MoveForward`.
    let seg_l = make_straight_ocean_seg(OceanSide::Left);
    let plan_l = plan_coastal_contour_2d(&seg_l, OceanSide::Left, &mut no_op, opts);
    assert!(plan_l.has_attached_route(), "expected attached Left route: {plan_l:?}");
    assert!(
        plan_l.bearing_deg.abs() <= 15.0,
        "straight Left coast bearing should stay near 0°, got {}",
        plan_l.bearing_deg
    );
    let keys_l = bearing_to_coastal_walk_keys(plan_l.bearing_deg, plan_l.signed_lateral_px);
    assert!(keys_l.contains(&LogicalKey::MoveForward));
    assert!(!keys_l.contains(&LogicalKey::Sprint));

    // 2. Straight Right coast -> straight ahead (`|bearing| <= 15°`).
    let seg_r = make_straight_ocean_seg(OceanSide::Right);
    let plan_r = plan_coastal_contour_2d(&seg_r, OceanSide::Right, &mut no_op, opts);
    assert!(plan_r.has_attached_route(), "expected attached Right route: {plan_r:?}");
    assert!(
        plan_r.bearing_deg.abs() <= 15.0,
        "straight Right coast bearing should stay near 0°, got {}",
        plan_r.bearing_deg
    );

    // 3. Curved Left coast bending inland (right) ahead -> positive bearing (steer right).
    let curved_l = make_curved_ocean_seg(OceanSide::Left);
    let plan_cl = plan_coastal_contour_2d(&curved_l, OceanSide::Left, &mut no_op, opts);
    assert!(plan_cl.has_attached_route());
    assert!(
        plan_cl.bearing_deg > 10.0,
        "curved Left coast bending right must command positive bearing, got {}",
        plan_cl.bearing_deg
    );

    // 4. Curved Right coast bending inland (left) ahead -> negative bearing (steer left).
    let curved_r = make_curved_ocean_seg(OceanSide::Right);
    let plan_cr = plan_coastal_contour_2d(&curved_r, OceanSide::Right, &mut no_op, opts);
    assert!(plan_cr.has_attached_route());
    assert!(
        plan_cr.bearing_deg < -10.0,
        "curved Right coast bending left must command negative bearing, got {}",
        plan_cr.bearing_deg
    );
}

#[test]
fn contour_2d_pluggable_obstacle_policy_seam_allows_pr8b_pier_merge() {
    struct MockPr8bPierPolicy {
        calls: usize,
    }
    impl CoastalContourObstaclePolicy for MockPr8bPierPolicy {
        fn augment_blocked_mask(
            &mut self,
            _seg: &CoastalSegResult,
            _ocean_side: OceanSide,
            blocked_small: &mut [u8],
            small_w: u32,
            small_h: u32,
        ) -> CoastalObstacleAugment {
            self.calls += 1;
            // Inject a protruding obstacle ahead-left (x in 140..195, y in 40..95 @ 320x180).
            let sw = small_w as usize;
            let sh = small_h as usize;
            for y in 40..95.min(sh) {
                let row = &mut blocked_small[y * sw..(y + 1) * sw];
                row[140..195.min(sw)].fill(255);
            }
            CoastalObstacleAugment {
                obstacle_active: true,
                allow_without_ocean: false,
                lookahead_override_px: Some(135.0),
                standoff_bonus_px: 12.0,
                pier_beside_player: true,
                ..CoastalObstacleAugment::default()
            }
        }
    }

    let seg = make_straight_ocean_seg(OceanSide::Left);
    let mut no_op = NoOpPierBypassPolicy;
    let base_plan =
        plan_coastal_contour_2d(&seg, OceanSide::Left, &mut no_op, CoastalContourOptions::default());

    let mut custom = MockPr8bPierPolicy { calls: 0 };
    let aug_plan = plan_coastal_contour_2d(
        &seg,
        OceanSide::Left,
        &mut custom,
        CoastalContourOptions::default(),
    );
    assert_eq!(custom.calls, 1);
    assert!(aug_plan.obstacle_augment.obstacle_active);
    assert!(aug_plan.obstacle_augment.pier_beside_player);
    assert!(
        aug_plan.bearing_deg > base_plan.bearing_deg + 10.0,
        "injected pier obstacle should push contour bearing inland right (base={}, aug={})",
        base_plan.bearing_deg,
        aug_plan.bearing_deg
    );
}

// ===========================================================================
// 3. Directional-Projection Stall Detection & Walk-Only Rock Sidestep
// ===========================================================================

#[test]
fn directional_projection_distinguishes_unmeasurable_wall_slide_and_progress() {
    let fwd = [LogicalKey::MoveForward];
    // 1. Unmeasurable (`None`) must NOT be treated as stalled and must reset consecutive stall streak.
    let mut ctrl = CoastalPatrolController::new(CoastalPatrolConfig::default());
    assert!(matches!(
        ctrl.observe_walk_motion(&fwd, Some((0.0, 1.0))),
        MotionAssessment::Stalled { .. }
    ));
    assert_eq!(ctrl.stall_streak(), 1);
    assert_eq!(
        ctrl.observe_walk_motion(&fwd, None),
        MotionAssessment::Unmeasurable
    );
    assert_eq!(
        ctrl.stall_streak(),
        0,
        "unmeasurable frame must break consecutive stall streak"
    );

    // 2. Sideways wall-slide (`dx = 24, dy = 0` while pressing `W`): large total shift, zero forward proj -> Stalled!
    assert!(matches!(
        evaluate_walk_progress(&fwd, Some((24.0, 0.0)), 9.0),
        MotionAssessment::Stalled { .. }
    ));

    // 3. Real forward progress (`W` shifts ground down `dy = +18`): Progressed!
    assert!(matches!(
        evaluate_walk_progress(&fwd, Some((1.0, 18.0)), 9.0),
        MotionAssessment::Progressed { .. }
    ));
}

#[test]
fn rock_sidestep_clears_obstacle_shifts_skip_zone_and_resumes_patrol() {
    let tmp = make_temp_dir("rock_sidestep");
    let clock = Arc::new(MockClock::new());
    let stop = Arc::new(StopSignal::new());
    let input = make_mock_input();

    // R6-1: Establish a REAL Skip Zone at (460, 340) via a Red-cancelled cast BEFORE the rock
    // sidestep. Then stall twice on a beach rock -> Sidestep executes:
    // - Inland strafe (`MoveRight`) shifts scene left (`dx = -125`, > 110 px skip radius!)
    // - Forward probe (`MoveForward`) shifts scene down (`dy = +60`)
    // So the Skip Zone translates from `(460, 340)` to `(335, 400)` (distance 138.6 px > 110 px).
    // After sidestep resumes Patrol, present BOTH `(335, 400)` (MUST stay suppressed!) and
    // `(460, 340)` (MUST now be targeted because the Skip Zone moved off it!).
    let world_shift = Arc::new(Mutex::new((0i32, 0i32)));
    let cleared_rock = Arc::new(AtomicBool::new(false));
    let initial_skip_recorded = Arc::new(AtomicBool::new(false));
    let aim_in_progress = Arc::new(AtomicBool::new(false));
    let post_sidestep_aim_targets = Arc::new(Mutex::new(Vec::<(i32, i32)>::new()));

    let input_for_frames = Arc::clone(&input);
    let shift_for_frames = Arc::clone(&world_shift);
    let rock_for_frames = Arc::clone(&cleared_rock);
    let aim_for_frames = Arc::clone(&aim_in_progress);
    let skip_rec_for_frames = Arc::clone(&initial_skip_recorded);
    let last_recorded_len = Arc::new(AtomicUsize::new(0));

    let frames = ReactiveFrameSource::new(
        Arc::clone(&clock),
        Arc::clone(&stop),
        Duration::from_millis(32),
        move |_seq| {
            let rec = input_for_frames.recorded();
            let prev_len = last_recorded_len.swap(rec.len(), Ordering::SeqCst);
            for item in &rec[prev_len..] {
                if let RecordedInput::SetHeldDiff {
                    keys_down,
                    left_change,
                    ..
                } = item
                {
                    if *left_change == Some(true) {
                        aim_for_frames.store(true, Ordering::SeqCst);
                    }
                    if *left_change == Some(false) {
                        aim_for_frames.store(false, Ordering::SeqCst);
                        skip_rec_for_frames.store(true, Ordering::SeqCst);
                    }
                    let mut sh = shift_for_frames.lock().unwrap();
                    if keys_down.contains(&LogicalKey::MoveRight) {
                        sh.0 -= 125;
                        rock_for_frames.store(true, Ordering::SeqCst);
                    } else if keys_down.contains(&LogicalKey::MoveForward)
                        && rock_for_frames.load(Ordering::SeqCst)
                        && sh.1 == 0
                    {
                        sh.1 += 60;
                    }
                }
            }
            let (sx, sy) = *shift_for_frames.lock().unwrap();
            let mut img = textured_coastal_scene(sx, sy);
            if aim_for_frames.load(Ordering::SeqCst) {
                draw_white_rod_icon(&mut img, ROD_ACTION_ACTIVE_ROI);
            } else {
                draw_tool_tab(&mut img);
                draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
            }
            img
        },
    );

    let (ctx, _diag) = make_ctx(
        frames,
        Arc::clone(&input),
        Arc::clone(&stop),
        Arc::clone(&clock),
        tmp.0.clone(),
    );

    let seg_left = make_straight_ocean_seg(OceanSide::Left);
    let skip_rec_b = Arc::clone(&initial_skip_recorded);
    let shift_b = Arc::clone(&world_shift);
    let targets_b = Arc::clone(&post_sidestep_aim_targets);
    // RR3-A: Two separate post-sidestep single-fish probes eliminate closer-target masking and
    // verify BOTH dx (-125) and dy (+60) sign & magnitude:
    // - Probe 1 offers ONLY `(335, 480)`: 80 px from true shifted Skip Zone `(335, 400)` -> MUST be
    //   suppressed (if dy=+60 is dropped -> 140 px; if dx sign is flipped -> 262.5 px; if dx is
    //   dropped -> 148.4 px; if no shift -> 187.7 px: EVERY wrong shift fails to suppress it!).
    // - Probe 2 offers ONLY `(460, 340)`: 138.6 px from true shifted Skip Zone `(335, 400)` ->
    //   MUST now be selected and aimed (if no shift -> 0 px, stays suppressed -> fails!).
    let post_sidestep_probe_stage = Arc::new(AtomicUsize::new(0));
    let stage_b = Arc::clone(&post_sidestep_probe_stage);

    let mut backend = MockCoastalBackend {
        seg_fn: Box::new(move |_| seg_left.clone()),
        fish_fn: Box::new(move |_, _| {
            if !skip_rec_b.load(Ordering::SeqCst) {
                // Step 0: Offer fish at (460, 340) -> Red cancel records Skip Zone at (460, 340).
                return vec![make_fish(460.0, 340.0, 0.90, false)];
            }
            let (sx, sy) = *shift_b.lock().unwrap();
            if sx <= -125 && sy >= 60 {
                let stage = stage_b.fetch_add(1, Ordering::SeqCst);
                if stage == 0 {
                    return vec![make_fish(335.0, 480.0, 0.92, false)];
                } else if stage == 1 {
                    return vec![make_fish(460.0, 340.0, 0.88, false)];
                }
            }
            Vec::new()
        }),
        reticle_fn: Box::new(move |_, cx, cy| {
            let (sx, sy) = *shift_for_reticle_or_check(&world_shift);
            if sx <= -125 && sy >= 60 {
                targets_b.lock().unwrap().push((cx, cy));
            }
            ReticleClassification {
                label: ReticleClass::Red,
                confidence: 0.95,
                probs: [0.01, 0.02, 0.02, 0.95],
            }
        }),
    };

    fn shift_for_reticle_or_check(m: &Arc<Mutex<(i32, i32)>>) -> std::sync::MutexGuard<'_, (i32, i32)> {
        m.lock().unwrap()
    }

    let cfg = CoastalFishingConfig {
        max_catches: 1,
        no_catch_timeout_min: 5,
        ..CoastalFishingConfig::default()
    };
    let mut rt_cfg = CoastalRuntimeConfig::from_coastal_config(&cfg);
    rt_cfg.pitch.steps = 1;
    rt_cfg.pitch.step_delay_ms = 0;
    rt_cfg.pitch.settle_ms = 0;
    rt_cfg.max_approach_pulses = 0;
    rt_cfg.cast.initial_appear_wait_ms = 10;
    rt_cfg.cast.step_settle_ms = 10;
    rt_cfg.cast.red_cancel_streak = 1;
    rt_cfg.cast.cancel_settle_ms = 10;
    rt_cfg.patrol.stall_confirm_ticks = 2;
    rt_cfg.max_patrol_ticks = Some(6);

    let summary = run_coastal_fishing_with_backend(
        &cfg,
        &ctx,
        &mut backend,
        CalibrationStore::memory_only(),
        &rt_cfg,
    )
    .expect("rock sidestep patrol must complete cleanly");

    assert_eq!(summary.ocean_side, Some(OceanSide::Left));
    assert!(
        summary.sidesteps >= 1,
        "expected >= 1 rock sidestep, got {summary:?}"
    );
    assert_eq!(
        summary.turnarounds, 0,
        "cleared rock sidestep should resume patrol without escalating to turnaround"
    );
    assert!(summary.phases_visited.contains(&CoastalPhase::Sidestep));
    assert_eq!(summary.phases_visited.last(), Some(&CoastalPhase::Patrol));

    assert!(
        post_sidestep_probe_stage.load(Ordering::SeqCst) >= 2,
        "expected both Probe 1 (suppressed shifted target) and Probe 2 (released old target) to run"
    );
    // Verify Skip Zone translated by both dx=-125 and dy=+60 during sidestep:
    // - Probe 1 `(335, 480)` MUST be suppressed (never aimed)
    // - Probe 2 `(460, 340)` MUST be un-suppressed and aimed
    let aimed = post_sidestep_aim_targets.lock().unwrap();
    assert!(
        !aimed.is_empty(),
        "expected Probe 2 fish at (460, 340) to be un-suppressed after Skip Zone shift"
    );
    assert!(
        aimed.iter().all(|&(x, y)| x == 460 && y == 340),
        "shifted Skip Zone must suppress Probe 1 (335, 480) and allow Probe 2 (460, 340), got aimed={aimed:?}"
    );

    let recorded = input.recorded();
    assert!(
        recorded_key_down_count(&recorded, LogicalKey::MoveRight) >= 1,
        "Left ocean sidestep must strafe inland via MoveRight"
    );
    assert_walk_only_no_right_sprint_and_zero_move_abs(&recorded);
    assert!(input.held_inputs().is_empty());
}

// ===========================================================================
// 4. Cliff / Beach-End 180° Turnaround (Causal Lock & Budget Clipping)
// ===========================================================================

#[test]
fn cliff_turnaround_locks_opposite_ocean_side_on_causal_post_move_frame() {
    let tmp = make_temp_dir("cliff_turnaround_lock");
    let clock = Arc::new(MockClock::new());
    let stop = Arc::new(StopSignal::new());
    let input = make_mock_input();

    // R6-2: Encode the scene into actual frame pixels and enforce causal post-move settle timing:
    // - A frame produced before `yaw >= 900` OR before `last_yaw_at + settle` carries marker `10`
    //   (contradictory Left cliff-end).
    // - Only a causal frame produced strictly AFTER `last_yaw_at + settle` once `yaw >= 900`
    //   carries marker `250` (Right ocean).
    // - `backend.segment_coastal(bgr_720)` decodes ONLY from `bgr_720.pixel(10, 10)` (never reads
    //   `input.recorded()`), so reusing a stale pre-move/pre-settle frame CANNOT falsely lock!
    let settle_ms = 80u64;
    let settle_dur = Duration::from_millis(settle_ms);
    let last_yaw_at = Arc::new(Mutex::new(None::<Instant>));
    let last_rec_len = Arc::new(AtomicUsize::new(0));
    let causal_check_seen = Arc::new(AtomicBool::new(false));

    let sync_yaw_timestamp: Arc<dyn Fn() + Send + Sync> = {
        let input = Arc::clone(&input);
        let clock = Arc::clone(&clock);
        let last_yaw_at = Arc::clone(&last_yaw_at);
        let last_rec_len = Arc::clone(&last_rec_len);
        Arc::new(move || {
            let rec = input.recorded();
            let prev = last_rec_len.swap(rec.len(), Ordering::SeqCst);
            if rec[prev..].iter().any(|r| {
                matches!(r, RecordedInput::Action(InputAction::MoveRel3d { dx, .. }) if *dx != 0)
            }) {
                *last_yaw_at.lock().unwrap() = Some(clock.now());
            }
        })
    };

    struct YawTimestampClock {
        inner: Arc<MockClock>,
        sync: Arc<dyn Fn() + Send + Sync>,
    }

    impl Clock for YawTimestampClock {
        fn now(&self) -> Instant {
            (self.sync)();
            self.inner.now()
        }

        fn sleep(&self, dur: Duration) {
            (self.sync)();
            self.inner.sleep(dur);
        }

        fn wait_interruptible(&self, stop: &StopSignal, dur: Duration) -> bool {
            (self.sync)();
            self.inner.wait_interruptible(stop, dur)
        }
    }

    struct CausalTurnaroundFrameSource {
        clock: Arc<MockClock>,
        stop: Arc<StopSignal>,
        input: Arc<MockInputController>,
        settle: Duration,
        last_yaw_at: Arc<Mutex<Option<Instant>>>,
        sync: Arc<dyn Fn() + Send + Sync>,
        causal_check_seen: Arc<AtomicBool>,
        next_seq: AtomicU64,
        latest: Mutex<Option<Arc<Frame>>>,
        closed: AtomicBool,
    }

    impl CausalTurnaroundFrameSource {
        fn produce(&self, settled_post_move: bool) -> Arc<Frame> {
            (self.sync)();
            let seq = self.next_seq.fetch_add(1, Ordering::SeqCst) + 1;
            let yaw = total_abs_move_rel_dx(&self.input.recorded());
            let mut img = textured_coastal_scene(0, 0);
            draw_tool_tab(&mut img);
            draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
            let marker = if settled_post_move && yaw >= 900 { 250u8 } else { 10u8 };
            img.set_pixel(10, 10, [marker, 0, 0]);
            let frame = Arc::new(Frame {
                seq,
                captured_at: self.clock.now(),
                captured_at_reliable: true,
                system_relative_time_100ns: Some((seq as i64) * 330_000),
                geometry_epoch: 1,
                width: img.width(),
                height: img.height(),
                bgr: img.into_data(),
            });
            *self.latest.lock().unwrap() = Some(Arc::clone(&frame));
            frame
        }
    }

    impl FrameSource for CausalTurnaroundFrameSource {
        fn latest_frame(&self) -> Option<Arc<Frame>> {
            self.latest.lock().unwrap().clone()
        }

        fn wait_frame_after_seq(
            &self,
            _prev_seq: u64,
            _timeout: Duration,
        ) -> Result<Arc<Frame>, PlatformError> {
            if self.stop.is_stopped() || self.closed.load(Ordering::SeqCst) {
                return Err(PlatformError::WindowClosed);
            }
            self.clock.advance(Duration::from_millis(32));
            // `wait_frame_after_seq` does NOT satisfy turnaround's post-settle causal barrier.
            Ok(self.produce(false))
        }

        fn capture_fresh_after(
            &self,
            after: Instant,
            _timeout: Duration,
        ) -> Result<Arc<Frame>, PlatformError> {
            if self.stop.is_stopped() || self.closed.load(Ordering::SeqCst) {
                return Err(PlatformError::WindowClosed);
            }
            (self.sync)();
            let yaw = total_abs_move_rel_dx(&self.input.recorded());
            let settled = if let Some(yaw_at) = *self.last_yaw_at.lock().unwrap() {
                // `after` MUST be anchored at least `move_done_at + settle` (not pre-settle)!
                let ok = after >= yaw_at + self.settle;
                if yaw >= 900 && ok {
                    self.causal_check_seen.store(true, Ordering::SeqCst);
                }
                ok
            } else {
                false
            };
            if self.clock.now() <= after {
                let delta = after.saturating_duration_since(self.clock.now())
                    + Duration::from_millis(16);
                self.clock.advance(delta);
            } else {
                self.clock.advance(Duration::from_millis(16));
            }
            Ok(self.produce(settled))
        }

        fn close(&self) {
            self.closed.store(true, Ordering::SeqCst);
        }
    }

    let custom_clock: Arc<dyn Clock> = Arc::new(YawTimestampClock {
        inner: Arc::clone(&clock),
        sync: Arc::clone(&sync_yaw_timestamp),
    });

    let frames = Arc::new(CausalTurnaroundFrameSource {
        clock: Arc::clone(&clock),
        stop: Arc::clone(&stop),
        input: Arc::clone(&input),
        settle: settle_dur,
        last_yaw_at,
        sync: sync_yaw_timestamp,
        causal_check_seen: Arc::clone(&causal_check_seen),
        next_seq: AtomicU64::new(0),
        latest: Mutex::new(None),
        closed: AtomicBool::new(false),
    });
    let _ = frames.produce(false);

    let (ctx, _diag) = make_ctx_with_clock(
        frames,
        Arc::clone(&input),
        Arc::clone(&stop),
        custom_clock,
        tmp.0.clone(),
    );

    let cliff_left = make_cliff_end_ocean_seg(OceanSide::Left);
    let straight_right = make_straight_ocean_seg(OceanSide::Right);
    let mut backend = MockCoastalBackend {
        seg_fn: Box::new(move |bgr_720| {
            // Strictly inspect image pixels (NEVER `input.recorded()`).
            let blue = bgr_720.pixel(10, 10).map(|p| p[0]).unwrap_or(0);
            if blue >= 200 {
                straight_right.clone()
            } else {
                cliff_left.clone()
            }
        }),
        fish_fn: Box::new(|_, _| Vec::new()),
        reticle_fn: Box::new(|_, _, _| ReticleClassification {
            label: ReticleClass::None,
            confidence: 1.0,
            probs: [1.0, 0.0, 0.0, 0.0],
        }),
    };

    let cfg = CoastalFishingConfig {
        max_catches: 1,
        no_catch_timeout_min: 5,
        ..CoastalFishingConfig::default()
    };
    let mut rt_cfg = CoastalRuntimeConfig::from_coastal_config(&cfg);
    rt_cfg.pitch.steps = 1;
    rt_cfg.pitch.step_delay_ms = 0;
    rt_cfg.pitch.settle_ms = 0;
    rt_cfg.patrol.pivot_settle_ms = settle_ms;
    rt_cfg.patrol.coast_end_confirm_ticks = 1;
    rt_cfg.patrol.turnaround_step_dx = 180;
    rt_cfg.patrol.turnaround_min_dx = 900;
    rt_cfg.patrol.turnaround_max_dx = 2000;
    rt_cfg.max_patrol_ticks = Some(2);

    let summary = run_coastal_fishing_with_backend(
        &cfg,
        &ctx,
        &mut backend,
        CalibrationStore::memory_only(),
        &rt_cfg,
    )
    .expect("cliff turnaround must complete cleanly");

    assert!(
        causal_check_seen.load(Ordering::SeqCst),
        "turnaround must confirm on a causal capture_fresh_after(move_done_at + settle) frame"
    );
    assert_eq!(
        summary.ocean_side,
        Some(OceanSide::Right),
        "OceanSide must flip from Left to Right only after visual reverse coastline lock"
    );
    assert_eq!(summary.turnarounds, 1);
    assert!(summary.phases_visited.contains(&CoastalPhase::Turnaround));
    let recorded = input.recorded();
    assert_walk_only_no_right_sprint_and_zero_move_abs(&recorded);
    assert!(input.held_inputs().is_empty());
}

#[test]
fn cliff_turnaround_clips_final_step_to_budget_and_refuses_false_flip_when_unlocked() {
    let tmp = make_temp_dir("cliff_turnaround_clip");
    let clock = Arc::new(MockClock::new());
    let stop = Arc::new(StopSignal::new());
    let input = make_mock_input();

    let frames = ReactiveFrameSource::new(
        Arc::clone(&clock),
        Arc::clone(&stop),
        Duration::from_millis(32),
        move |_seq| {
            let mut img = textured_coastal_scene(0, 0);
            draw_tool_tab(&mut img);
            draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
            img
        },
    );

    let (ctx, _diag) = make_ctx(
        frames,
        Arc::clone(&input),
        Arc::clone(&stop),
        Arc::clone(&clock),
        tmp.0.clone(),
    );

    // Always return cliff-end Left (opposite coast NEVER locks).
    let cliff_left = make_cliff_end_ocean_seg(OceanSide::Left);
    let mut backend = MockCoastalBackend {
        seg_fn: Box::new(move |_| cliff_left.clone()),
        fish_fn: Box::new(|_, _| Vec::new()),
        reticle_fn: Box::new(|_, _, _| ReticleClassification {
            label: ReticleClass::None,
            confidence: 1.0,
            probs: [1.0, 0.0, 0.0, 0.0],
        }),
    };

    let cfg = CoastalFishingConfig {
        max_catches: 1,
        no_catch_timeout_min: 5,
        ..CoastalFishingConfig::default()
    };
    let mut rt_cfg = CoastalRuntimeConfig::from_coastal_config(&cfg);
    rt_cfg.pitch.steps = 1;
    rt_cfg.pitch.step_delay_ms = 0;
    rt_cfg.pitch.settle_ms = 0;
    rt_cfg.patrol.coast_end_confirm_ticks = 1;
    rt_cfg.patrol.turnaround_step_dx = 180;
    rt_cfg.patrol.turnaround_min_dx = 720;
    // Non-divisible budget: 5 * 180 = 900, final clipped step MUST be 100 -> exact total 1000.
    rt_cfg.patrol.turnaround_max_dx = 1000;
    rt_cfg.max_patrol_ticks = Some(1);

    let summary = run_coastal_fishing_with_backend(
        &cfg,
        &ctx,
        &mut backend,
        CalibrationStore::memory_only(),
        &rt_cfg,
    )
    .expect("unconfirmed turnaround must exit cleanly without panicking");

    assert_eq!(
        summary.ocean_side,
        Some(OceanSide::Left),
        "unconfirmed turnaround must NEVER falsely flip OceanSide"
    );
    assert_eq!(
        summary.turnarounds, 0,
        "unconfirmed turnaround must NEVER increment turnaround counter"
    );
    let recorded = input.recorded();
    let total_yaw = total_abs_move_rel_dx(&recorded);
    assert_eq!(
        total_yaw, 1000,
        "turnaround must clip final step to exact remaining budget (expected 1000, got {total_yaw})"
    );
    assert_walk_only_no_right_sprint_and_zero_move_abs(&recorded);
}

// ===========================================================================
// 5. Target Fish Filtering (`wooden_pier` Exclusion, `<= 22 px`, Skip Zone)
// ===========================================================================

#[test]
fn filter_castable_coastal_fishes_enforces_quality_conf_pier_ocean_dist_and_coverage() {
    let mut ocean = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    let mut pier = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    // Left ocean x in 0..520, wooden pier overlapping x in 320..440, y in 260..420.
    fill_mask_rect(&mut ocean, 0, 0, 520, REF_HEIGHT);
    fill_mask_rect(&mut pier, 320, 260, 440, 420);
    let seg = make_coastal_seg(ocean, pier);
    let now = Instant::now();
    let skip = CoastalSkipZoneTracker::new();

    let fishes = vec![
        make_fish(480.0, 340.0, 0.80, false), // valid normal in ocean
        make_fish(538.0, 360.0, 0.82, true),  // valid gold within 18 px (<= 22 px) of ocean
        make_fish(550.0, 360.0, 0.90, false), // 30 px (> 22 px) inland -> REJECTED
        make_fish(380.0, 340.0, 0.92, true),  // inside wooden_pier mask -> REJECTED
        make_fish(470.0, 300.0, 0.35, false), // confidence 0.35 < 0.36 -> REJECTED
        make_fish(640.0, 420.0, 0.95, false), // inside player exclusion ellipse -> REJECTED
    ];

    let all = filter_castable_coastal_fishes(
        &fishes,
        TargetFishQuality::All,
        COASTAL_FISH_DEFAULT_MIN_CONF,
        &skip,
        now,
        &seg,
        None,
    );
    assert_eq!(all.len(), 2, "expected exactly 2 castable fish, got {all:?}");
    assert!((all[0].cx - 538.0).abs() < 1e-3, "nearest fish should rank first");
    assert!((all[1].cx - 480.0).abs() < 1e-3);

    let gold = filter_castable_coastal_fishes(
        &fishes,
        TargetFishQuality::GoldOnly,
        COASTAL_FISH_DEFAULT_MIN_CONF,
        &skip,
        now,
        &seg,
        None,
    );
    assert_eq!(gold.len(), 1);
    assert!(gold[0].is_gold && (gold[0].cx - 538.0).abs() < 1e-3);

    let normal = filter_castable_coastal_fishes(
        &fishes,
        TargetFishQuality::NormalOnly,
        COASTAL_FISH_DEFAULT_MIN_CONF,
        &skip,
        now,
        &seg,
        None,
    );
    assert_eq!(normal.len(), 1);
    assert!(!normal[0].is_gold && (normal[0].cx - 480.0).abs() < 1e-3);

    // Minimum ocean coverage guardrail: low ocean mask rejects all detections.
    let mut low_ocean = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    fill_mask_rect(&mut low_ocean, 460, 320, 500, 360);
    let low_seg = make_coastal_seg(low_ocean, vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize]);
    let blocked = filter_castable_coastal_fishes(
        &fishes,
        TargetFishQuality::All,
        COASTAL_FISH_DEFAULT_MIN_CONF,
        &skip,
        now,
        &low_seg,
        None,
    );
    assert!(blocked.is_empty(), "low ocean coverage must refuse fish selection");
}

#[test]
fn coastal_skip_zone_ttl_expiry_and_roundtrip_translation() {
    let t0 = Instant::now();
    let mut skip = CoastalSkipZoneTracker::new();
    skip.record_target_failure(460.0, 340.0, t0, CoastalSkipZoneReason::OutOfRangeRed);
    assert!(skip.is_skipped(460.0, 340.0, t0));

    // R6-3: Shift by (+150, -40) (155.2 px > COASTAL_SKIP_ZONE_RADIUS_PX = 110 px) and assert
    // exact translated coordinates plus exclusion of the old position (catches no-op & sign bugs).
    skip.shift(150.0, -40.0);
    assert_eq!(skip.zones().len(), 1);
    assert!((skip.zones()[0].cx - 610.0).abs() < 1e-6);
    assert!((skip.zones()[0].cy - 300.0).abs() < 1e-6);
    assert!(skip.is_skipped(610.0, 300.0, t0 + Duration::from_secs(2)));
    assert!(
        !skip.is_skipped(460.0, 340.0, t0 + Duration::from_secs(2)),
        "old unshifted location must NOT stay inside Skip Zone after > radius translation"
    );

    // Reverse roundtrip shift (-150, +40) restores exact center and suppresses original spot again.
    skip.shift(-150.0, 40.0);
    assert!((skip.zones()[0].cx - 460.0).abs() < 1e-6);
    assert!((skip.zones()[0].cy - 340.0).abs() < 1e-6);
    assert!(
        skip.is_skipped(460.0, 340.0, t0 + Duration::from_secs(4)),
        "after roundtrip shift, original unreachable spot must stay suppressed"
    );
    assert!(!skip.is_skipped(610.0, 300.0, t0 + Duration::from_secs(4)));

    // After TTL (8s for OutOfRangeRed), zone expires cleanly.
    let after_ttl = t0 + COASTAL_SKIP_ZONE_OUT_OF_RANGE_TTL + Duration::from_millis(1);
    assert!(!skip.is_skipped(460.0, 340.0, after_ttl));
    skip.prune_expired(after_ttl);
    assert_eq!(skip.active_count(after_ttl), 0);
}

// ===========================================================================
// 6. Full End-to-End Closed Loop (Tab Equip -> Patrol -> Approach -> flick_cast
//    -> WaitBite -> Q5 Red Line Reel -> Dialogue -> max_catches, ReadOnly 0 write)
// ===========================================================================

#[test]
fn end_to_end_coastal_fishing_loop_uses_flick_cast_red_line_and_zero_writes_in_readonly() {
    let tmp = make_temp_dir("e2e_coastal");
    let cal_path = tmp.0.join("readonly_calibration.json");
    assert!(!cal_path.exists());

    let clock = Arc::new(MockClock::new());
    let stop = Arc::new(StopSignal::new());
    let input = make_mock_input();

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum Stage {
        NoRod,
        WheelOpen,
        PatrolAndApproach,
        AimMiss,
        AimSolid,
        WaitBite,
        ReelPull1,
        ReelRed1,
        ReelRed2,
        ReelClear,
        CatchDialogue,
        IdleDone,
    }

    let stage = Arc::new(Mutex::new(Stage::NoRod));
    let world_shift = Arc::new(Mutex::new((0i32, 0i32)));
    let reticle_pos = Arc::new(Mutex::new(RefPoint::new(500, 360)));
    let target_xy = RefPoint::new(450, 340);

    let st_f = Arc::clone(&stage);
    let inp_f = Arc::clone(&input);
    let sh_f = Arc::clone(&world_shift);
    let ret_f = Arc::clone(&reticle_pos);
    let last_rec_idx = Arc::new(AtomicUsize::new(0));
    let red_released_seen = Arc::new(AtomicBool::new(false));
    let red_seen_f = Arc::clone(&red_released_seen);

    let frames = ReactiveFrameSource::new(
        Arc::clone(&clock),
        Arc::clone(&stop),
        Duration::from_millis(25),
        move |_seq| {
            let rec = inp_f.recorded();
            let prev_len = last_rec_idx.swap(rec.len(), Ordering::SeqCst);
            let mut cur = st_f.lock().unwrap();
            for item in &rec[prev_len..] {
                match item {
                    RecordedInput::SetHeldDiff {
                        keys_down,
                        keys_up,
                        left_change,
                        ..
                    } => {
                        if keys_down.contains(&LogicalKey::ToolWheel) && *cur == Stage::NoRod {
                            *cur = Stage::WheelOpen;
                        }
                        if keys_up.contains(&LogicalKey::ToolWheel) && *cur == Stage::WheelOpen {
                            *cur = Stage::PatrolAndApproach;
                        }
                        if keys_down.contains(&LogicalKey::MoveLeft)
                            && matches!(*cur, Stage::PatrolAndApproach | Stage::IdleDone)
                        {
                            *cur = Stage::PatrolAndApproach;
                            sh_f.lock().unwrap().0 += 36;
                        }
                        if keys_down.contains(&LogicalKey::MoveRight)
                            && matches!(*cur, Stage::IdleDone | Stage::PatrolAndApproach)
                        {
                            *cur = Stage::PatrolAndApproach;
                            sh_f.lock().unwrap().0 -= 36;
                        }
                        if *left_change == Some(true)
                            && matches!(*cur, Stage::PatrolAndApproach | Stage::IdleDone)
                        {
                            *ret_f.lock().unwrap() = RefPoint::new(500, 360);
                            *cur = Stage::AimMiss;
                        }
                        if *left_change == Some(false) && *cur == Stage::AimSolid {
                            *cur = Stage::WaitBite;
                        }
                        if *left_change == Some(true) && *cur == Stage::WaitBite {
                            red_seen_f.store(false, Ordering::SeqCst);
                            *cur = Stage::ReelPull1;
                        }
                        if *left_change == Some(false)
                            && matches!(*cur, Stage::ReelRed2 | Stage::ReelClear)
                        {
                            red_seen_f.store(true, Ordering::SeqCst);
                            *cur = Stage::ReelClear;
                        }
                    }
                    RecordedInput::Action(InputAction::MoveRel3d { dx, dy }) => {
                        if *cur == Stage::AimMiss && (*dx != 0 || *dy != 0) {
                            *ret_f.lock().unwrap() = target_xy;
                            *cur = Stage::AimSolid;
                        }
                    }
                    RecordedInput::Action(InputAction::KeyDown(LogicalKey::Interact)) => {
                        if *cur == Stage::CatchDialogue {
                            *cur = Stage::IdleDone;
                        }
                    }
                    _ => {}
                }
            }

            // Advance reel tension & catch stages deterministically frame-by-frame.
            let render_stage = *cur;
            match *cur {
                Stage::ReelPull1 => *cur = Stage::ReelRed1,
                Stage::ReelRed1 => *cur = Stage::ReelRed2,
                Stage::ReelClear if red_seen_f.load(Ordering::SeqCst) => {
                    *cur = Stage::CatchDialogue;
                }
                _ => {}
            }
            drop(cur);

            let (sx, sy) = *sh_f.lock().unwrap();
            let mut img = match render_stage {
                Stage::NoRod | Stage::WheelOpen | Stage::PatrolAndApproach | Stage::IdleDone => {
                    textured_coastal_scene(sx, sy)
                }
                _ => BgrImage::filled(REF_WIDTH, REF_HEIGHT, [140, 100, 35]).unwrap(),
            };
            match render_stage {
                Stage::NoRod => {
                    draw_tool_tab(&mut img);
                }
                Stage::WheelOpen => {
                    draw_wheel_rod(&mut img, RefPoint::new(642, 206), true);
                }
                Stage::PatrolAndApproach => {
                    draw_tool_tab(&mut img);
                    draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                }
                Stage::AimMiss | Stage::AimSolid => {
                    draw_white_rod_icon(&mut img, ROD_ACTION_ACTIVE_ROI);
                    draw_reticle_template(&mut img, *ret_f.lock().unwrap());
                }
                Stage::WaitBite => {
                    draw_white_rod_icon(&mut img, ROD_ACTION_ACTIVE_ROI);
                    draw_bite(&mut img);
                }
                Stage::ReelPull1 => {
                    draw_white_rod_icon(&mut img, ROD_ACTION_ACTIVE_ROI);
                }
                Stage::ReelRed1 | Stage::ReelRed2 => {
                    draw_white_rod_icon(&mut img, ROD_ACTION_ACTIVE_ROI);
                    draw_red_tension_line(&mut img);
                }
                Stage::ReelClear => {
                    draw_white_rod_icon(&mut img, ROD_ACTION_ACTIVE_ROI);
                }
                Stage::CatchDialogue => {
                    draw_catch_dialogue_teardrop(&mut img);
                }
                Stage::IdleDone => {
                    draw_tool_tab(&mut img);
                    draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                }
            }
            img
        },
    );

    let (ctx, _diag) = make_ctx(
        frames,
        Arc::clone(&input),
        Arc::clone(&stop),
        Arc::clone(&clock),
        tmp.0.clone(),
    );

    let st_b = Arc::clone(&stage);
    let sh_b = Arc::clone(&world_shift);
    let seg_far = {
        let mut oc = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
        // Ocean starts at x <= 480 (player at 640 -> 160 px from shore, triggers Approach!)
        fill_mask_rect(&mut oc, 0, 0, 480, REF_HEIGHT);
        make_coastal_seg(oc, vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize])
    };
    let seg_near = {
        let mut oc = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
        // After stepping left toward shore, ocean reaches x <= 575 (65 px from player <= 95 px).
        fill_mask_rect(&mut oc, 0, 0, 575, REF_HEIGHT);
        make_coastal_seg(oc, vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize])
    };

    let mut backend = MockCoastalBackend {
        seg_fn: Box::new(move |_| {
            if sh_b.lock().unwrap().0 > 0 {
                seg_near.clone()
            } else {
                seg_far.clone()
            }
        }),
        fish_fn: Box::new(|_, _| vec![make_fish(450.0, 340.0, 0.88, false)]),
        reticle_fn: Box::new(move |_, _, _| match *st_b.lock().unwrap() {
            Stage::AimSolid => ReticleClassification {
                label: ReticleClass::Solid,
                confidence: 0.95,
                probs: [0.01, 0.02, 0.95, 0.02],
            },
            Stage::AimMiss => ReticleClassification {
                label: ReticleClass::Miss,
                confidence: 0.90,
                probs: [0.02, 0.90, 0.05, 0.03],
            },
            _ => ReticleClassification {
                label: ReticleClass::None,
                confidence: 0.99,
                probs: [0.99, 0.01, 0.0, 0.0],
            },
        }),
    };

    // R6-4: Use `max_catches: 2` so catch #1 executes the FULL `return_to_coastal_route` flow
    // (`summary.return_steps >= 1`, reverse `MoveRight` emitted) before resuming patrol and
    // catching fish #2 to stop gracefully on `MaxCatches(2)`.
    let cfg = CoastalFishingConfig {
        max_catches: 2,
        no_catch_timeout_min: 5,
        ..CoastalFishingConfig::default()
    };
    let mut rt_cfg = CoastalRuntimeConfig::from_coastal_config(&cfg);
    rt_cfg.pitch.steps = 2;
    rt_cfg.pitch.step_delay_ms = 0;
    rt_cfg.pitch.settle_ms = 0;
    rt_cfg.cast.initial_appear_wait_ms = 20;
    rt_cfg.cast.step_settle_ms = 20;
    rt_cfg.cast.initial_hint = Some(RefPoint::new(500, 360));
    rt_cfg.wait_bite.poll_interval_ms = 10;
    rt_cfg.reel.poll_interval_ms = 10;
    rt_cfg.reel.red_cooldown_ms = 45;
    rt_cfg.reel.dialogue.advance_settle_ms = 20;
    rt_cfg.reel.dialogue.clear_confirm_ms = 20;
    // Disable same-spot school chaining here so catch #1 explicitly exercises return_to_coastal_route
    // and catch #2 exercises a second shore approach (school chaining is covered by its own test).
    rt_cfg.max_chained_school_catches = 0;

    let summary = run_coastal_fishing_with_backend(
        &cfg,
        &ctx,
        &mut backend,
        CalibrationStore::new(CalibrationStoreMode::ReadOnly(Some(cal_path.clone()))),
        &rt_cfg,
    )
    .expect("end-to-end coastal fishing loop must succeed");

    assert_eq!(
        summary.core.stop_trigger,
        Some(FishingStopTrigger::MaxCatches(2))
    );
    assert_eq!(summary.core.stats.catches, 2);
    assert_eq!(summary.core.stats.casts, 2);
    assert!(
        summary.core.stats.red_line_releases >= 2,
        "Q5 red-line fast release must have triggered during both reels"
    );
    assert!(
        summary.core.stats.dialogues_dismissed >= 2,
        "catch dialogue must have been dismissed via zero-OCR detector"
    );
    assert!(summary.approach_attempts >= 2);
    assert!(
        summary.return_steps >= 1,
        "catch #1 below max_catches must exercise return_to_coastal_route (got return_steps={})",
        summary.return_steps
    );
    for expected in [
        CoastalPhase::Patrol,
        CoastalPhase::Approach,
        CoastalPhase::Aim,
        CoastalPhase::WaitBite,
        CoastalPhase::Reel,
    ] {
        assert!(
            summary.phases_visited.contains(&expected),
            "missing phase {expected:?} in {:?}",
            summary.phases_visited
        );
    }

    let recorded = input.recorded();
    assert!(
        recorded_key_down_count(&recorded, LogicalKey::MoveRight) >= 1,
        "reverse return walk after catch #1 must emit MoveRight"
    );
    assert_walk_only_no_right_sprint_and_zero_move_abs(&recorded);
    assert!(
        input.held_inputs().is_empty(),
        "zero held inputs must remain after graceful max_catches stop"
    );
    assert!(
        !cal_path.exists(),
        "CalibrationStoreMode::ReadOnly must perform ZERO disk writes"
    );
}

// ===========================================================================
// 7. Safety & Fail-Closed Tests (Stamina PreEmitHook + UID Diag, No-Catch
//    Timeout, Mid-Walk E-Stop, Retract Fail-Closed, R2-R5 Regressions, Config)
// ===========================================================================

#[test]
fn stamina_pre_emit_hook_transient_alert_triggers_safety_stop_with_uid_masked_diagnostic() {
    let tmp = make_temp_dir("stamina_hook");
    let clock = Arc::new(MockClock::new());
    let stop = Arc::new(StopSignal::new());
    let input = make_mock_input();

    // R6-5: Normal loop frames are ALWAYS clean (NO stamina toast), so `stop_guard.check_stamina`
    // in the patrol loop passes cleanly. Right AFTER `segment_coastal` runs and BEFORE
    // `execute_walk_pulse` presses `W`, we inject a brand-new transient stamina-alert frame into
    // `frames.latest_frame()` so ONLY `FishingPreEmitGuard` (PreEmitHook) can catch and block it!
    let frames = ReactiveFrameSource::new(
        Arc::clone(&clock),
        Arc::clone(&stop),
        Duration::from_millis(25),
        move |_seq| {
            let mut img = textured_coastal_scene(0, 0);
            draw_tool_tab(&mut img);
            draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
            img
        },
    );

    let (ctx, diag) = make_ctx(
        Arc::clone(&frames) as Arc<dyn FrameSource>,
        Arc::clone(&input),
        Arc::clone(&stop),
        Arc::clone(&clock),
        tmp.0.clone(),
    );

    // Place ocean shoreline at x=585 so `standoff=55` aligns the contour lane right on player x=640
    // (`yaw_dx == 0`), sending `CoastalPatrolCommand::Walk` directly into `execute_walk_pulse`
    // without an intervening post-yaw frame refresh.
    let mut ocean_aligned = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    fill_mask_rect(&mut ocean_aligned, 0, 0, 585, REF_HEIGHT);
    let seg_left = make_coastal_seg(ocean_aligned, vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize]);
    let injected_seq = Arc::new(AtomicU64::new(0));
    let frames_for_seg = Arc::clone(&frames);
    let seq_for_seg = Arc::clone(&injected_seq);
    let mut backend = MockCoastalBackend {
        seg_fn: Box::new(move |_| {
            if seq_for_seg.load(Ordering::SeqCst) == 0 {
                let mut alert_img = textured_coastal_scene(0, 0);
                draw_tool_tab(&mut alert_img);
                draw_white_rod_icon(&mut alert_img, ROD_ACTION_ROI);
                draw_no_stamina_toast(&mut alert_img);
                let s = frames_for_seg.inject_latest(alert_img);
                seq_for_seg.store(s, Ordering::SeqCst);
            }
            seg_left.clone()
        }),
        fish_fn: Box::new(|_, _| Vec::new()),
        reticle_fn: Box::new(|_, _, _| ReticleClassification {
            label: ReticleClass::None,
            confidence: 1.0,
            probs: [1.0, 0.0, 0.0, 0.0],
        }),
    };

    let cfg = CoastalFishingConfig {
        max_catches: 5,
        auto_eat: false,
        ..CoastalFishingConfig::default()
    };
    let mut rt_cfg = CoastalRuntimeConfig::from_coastal_config(&cfg);
    rt_cfg.pitch.steps = 1;
    rt_cfg.pitch.step_delay_ms = 0;
    rt_cfg.pitch.settle_ms = 0;
    rt_cfg.max_patrol_ticks = Some(2);

    let res = run_coastal_fishing_with_backend(
        &cfg,
        &ctx,
        &mut backend,
        CalibrationStore::memory_only(),
        &rt_cfg,
    );
    match res {
        Err(RuntimeError::SafetyStop { code, .. }) => {
            assert!(
                code.starts_with("stamina_"),
                "expected stamina_* safety stop code, got {code}"
            );
        }
        other => panic!("expected SafetyStop on PreEmitHook stamina toast, got {other:?}"),
    }

    let alert_seq = injected_seq.load(Ordering::SeqCst);
    assert!(alert_seq > 0, "transient stamina frame must have been injected");
    let recorded = input.recorded();
    assert_eq!(
        recorded_key_down_count(&recorded, LogicalKey::MoveForward),
        0,
        "PreEmitHook must block MoveForward BEFORE reaching HAL"
    );
    assert!(input.held_inputs().is_empty());
    assert_walk_only_no_right_sprint_and_zero_move_abs(&recorded);

    // Flush async diagnostic writer and verify saved PNG corresponds to the exact PreEmitHook
    // triggering frame (`alert_seq`) and has 0 non-zero bytes in UID mask rect.
    drop(ctx);
    drop(diag);
    let pngs: Vec<PathBuf> = fs::read_dir(&tmp.0)
        .unwrap()
        .filter_map(|e| e.ok().map(|d| d.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("png"))
        .collect();
    assert!(
        !pngs.is_empty(),
        "stamina SafetyStop must write a UID-masked diagnostic PNG"
    );
    let fname = pngs[0].file_name().unwrap().to_string_lossy();
    assert!(
        fname.contains(&format!("_{alert_seq}_")),
        "diagnostic PNG must capture exact PreEmitHook triggering frame seq={alert_seq}, got {fname}"
    );
    let bytes = fs::read(&pngs[0]).expect("read diagnostic PNG");
    let decoded = load_template_bgr_bytes(&bytes).expect("decode diagnostic PNG");
    let (_, nonzero_bytes) =
        verify_uid_mask_zeroed(decoded.data(), decoded.width(), decoded.height());
    assert_eq!(
        nonzero_bytes, 0,
        "diagnostic PNG must have 0 non-zero bytes inside UID mask rect"
    );
}

#[test]
fn no_catch_timeout_stops_gracefully_with_zero_held_inputs() {
    let tmp = make_temp_dir("no_catch_timeout");
    let clock = Arc::new(MockClock::new());
    let stop = Arc::new(StopSignal::new());
    let input = make_mock_input();

    let clock_f = Arc::clone(&clock);
    let frames = ReactiveFrameSource::new(
        Arc::clone(&clock),
        Arc::clone(&stop),
        Duration::from_millis(25),
        move |seq| {
            if seq >= 3 {
                clock_f.advance(Duration::from_secs(65));
            }
            let mut img = textured_coastal_scene(0, 0);
            draw_tool_tab(&mut img);
            draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
            img
        },
    );

    let (ctx, _diag) = make_ctx(
        frames,
        Arc::clone(&input),
        Arc::clone(&stop),
        Arc::clone(&clock),
        tmp.0.clone(),
    );

    let seg_left = make_straight_ocean_seg(OceanSide::Left);
    let mut backend = MockCoastalBackend {
        seg_fn: Box::new(move |_| seg_left.clone()),
        fish_fn: Box::new(|_, _| Vec::new()),
        reticle_fn: Box::new(|_, _, _| ReticleClassification {
            label: ReticleClass::None,
            confidence: 1.0,
            probs: [1.0, 0.0, 0.0, 0.0],
        }),
    };

    let cfg = CoastalFishingConfig {
        max_catches: 0,
        max_duration_min: 0,
        no_catch_timeout_min: 1,
        ..CoastalFishingConfig::default()
    };
    let mut rt_cfg = CoastalRuntimeConfig::from_coastal_config(&cfg);
    rt_cfg.pitch.steps = 1;
    rt_cfg.pitch.step_delay_ms = 0;
    rt_cfg.pitch.settle_ms = 0;

    let summary = run_coastal_fishing_with_backend(
        &cfg,
        &ctx,
        &mut backend,
        CalibrationStore::memory_only(),
        &rt_cfg,
    )
    .expect("no_catch_timeout_min must terminate cleanly");

    assert_eq!(
        summary.core.stop_trigger,
        Some(FishingStopTrigger::NoCatchTimeoutMin(1))
    );
    assert!(input.held_inputs().is_empty());
    assert_walk_only_no_right_sprint_and_zero_move_abs(&input.recorded());
}

#[test]
fn emergency_stop_while_holding_walk_keys_releases_all_inputs() {
    let tmp = make_temp_dir("estop_mid_walk");
    let base_clock = Arc::new(MockClock::new());
    let stop = Arc::new(StopSignal::new());
    let input = make_mock_input();
    let saw_held_during_sleep = Arc::new(AtomicBool::new(false));

    // R1 + R6-6: Trigger Hotkey StopSignal strictly INSIDE `wait_interruptible` while `W` is
    // actively held DOWN in `MockInputController` (standalone runner without `Engine` wrapper).
    struct MidSleepStopClock {
        inner: Arc<MockClock>,
        input: Arc<MockInputController>,
        saw_held: Arc<AtomicBool>,
    }

    impl Clock for MidSleepStopClock {
        fn now(&self) -> Instant {
            self.inner.now()
        }

        fn sleep(&self, dur: Duration) {
            self.inner.sleep(dur);
        }

        fn wait_interruptible(&self, stop: &StopSignal, dur: Duration) -> bool {
            if self
                .input
                .held_inputs()
                .keys
                .contains(&LogicalKey::MoveForward)
            {
                self.saw_held.store(true, Ordering::SeqCst);
                stop.trigger(StopReason::Hotkey);
                return true;
            }
            self.inner.wait_interruptible(stop, dur)
        }
    }

    let custom_clock: Arc<dyn Clock> = Arc::new(MidSleepStopClock {
        inner: Arc::clone(&base_clock),
        input: Arc::clone(&input),
        saw_held: Arc::clone(&saw_held_during_sleep),
    });

    let frames = ReactiveFrameSource::new(
        Arc::clone(&base_clock),
        Arc::clone(&stop),
        Duration::from_millis(25),
        move |_seq| {
            let mut img = textured_coastal_scene(0, 0);
            draw_tool_tab(&mut img);
            draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
            img
        },
    );

    let (ctx, _diag) = make_ctx_with_clock(
        frames,
        Arc::clone(&input),
        Arc::clone(&stop),
        custom_clock,
        tmp.0.clone(),
    );

    let seg_left = make_straight_ocean_seg(OceanSide::Left);
    let mut backend = MockCoastalBackend {
        seg_fn: Box::new(move |_| seg_left.clone()),
        fish_fn: Box::new(|_, _| Vec::new()),
        reticle_fn: Box::new(|_, _, _| ReticleClassification {
            label: ReticleClass::None,
            confidence: 1.0,
            probs: [1.0, 0.0, 0.0, 0.0],
        }),
    };

    let cfg = CoastalFishingConfig {
        max_catches: 1,
        ..CoastalFishingConfig::default()
    };
    let mut rt_cfg = CoastalRuntimeConfig::from_coastal_config(&cfg);
    rt_cfg.pitch.steps = 1;
    rt_cfg.pitch.step_delay_ms = 0;
    rt_cfg.pitch.settle_ms = 0;

    let res = run_coastal_fishing_with_backend(
        &cfg,
        &ctx,
        &mut backend,
        CalibrationStore::memory_only(),
        &rt_cfg,
    );
    assert!(
        saw_held_during_sleep.load(Ordering::SeqCst),
        "emergency stop MUST fire while MoveForward is actively held DOWN inside sleep_interruptible"
    );
    assert!(
        matches!(res, Err(RuntimeError::Stopped(Some(StopReason::Hotkey)))),
        "expected Hotkey Stopped error, got {res:?}"
    );
    assert!(
        input.held_inputs().is_empty(),
        "runner RAII hold scope must release MoveForward via emergency fallback even when StopSignal rejects normal release"
    );
}

#[test]
fn r2_wait_bite_retract_false_fails_closed_without_second_retract_press() {
    let tmp = make_temp_dir("r2_wait_bite_retract_once");
    let clock = Arc::new(MockClock::new());
    let stop = Arc::new(StopSignal::new());
    let input = make_mock_input();

    let inp_f = Arc::clone(&input);
    let target_xy = RefPoint::new(450, 340);

    // Counterexample A:
    // - LMB press #1: flick_cast aim & release -> active cast in water.
    // - LMB press #2: `wait_for_bite`'s first (and only) retract pulse.
    //   HUD stays active for 6 frames after press #2 so `wait_for_bite` times out with
    //   `TimedOut { retracted: false }`, and then turns idle on later frames.
    // - Runner MUST fail closed immediately on `retracted == false` and NEVER emit LMB press #3!
    let post_retract_frames = Arc::new(AtomicUsize::new(0));
    let post_retract_f = Arc::clone(&post_retract_frames);
    let frames = ReactiveFrameSource::new(
        Arc::clone(&clock),
        Arc::clone(&stop),
        Duration::from_millis(30),
        move |_seq| {
            let lmb_downs = recorded_left_mouse_down_count(&inp_f.recorded());
            let mut img = textured_coastal_scene(0, 0);
            if lmb_downs == 0 {
                draw_tool_tab(&mut img);
                draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
            } else if lmb_downs == 1 {
                draw_white_rod_icon(&mut img, ROD_ACTION_ACTIVE_ROI);
                draw_reticle_template(&mut img, target_xy);
            } else {
                // During wait_for_bite's single retract attempt stay active; if a second retract
                // attempt were ever issued later, HUD would recover to idle — catching regressions!
                let n = post_retract_f.fetch_add(1, Ordering::SeqCst);
                if n < 8 {
                    draw_white_rod_icon(&mut img, ROD_ACTION_ACTIVE_ROI);
                } else {
                    draw_tool_tab(&mut img);
                    draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                }
            }
            img
        },
    );

    let (ctx, _diag) = make_ctx(
        frames,
        Arc::clone(&input),
        Arc::clone(&stop),
        Arc::clone(&clock),
        tmp.0.clone(),
    );

    let seg_near = make_straight_ocean_seg(OceanSide::Left);
    let mut backend = MockCoastalBackend {
        seg_fn: Box::new(move |_| seg_near.clone()),
        fish_fn: Box::new(|_, _| vec![make_fish(450.0, 340.0, 0.90, false)]),
        reticle_fn: Box::new(|_, _, _| ReticleClassification {
            label: ReticleClass::Solid,
            confidence: 0.95,
            probs: [0.01, 0.02, 0.95, 0.02],
        }),
    };

    let cfg = CoastalFishingConfig {
        max_catches: 1,
        ..CoastalFishingConfig::default()
    };
    let mut rt_cfg = CoastalRuntimeConfig::from_coastal_config(&cfg);
    rt_cfg.pitch.steps = 1;
    rt_cfg.pitch.step_delay_ms = 0;
    rt_cfg.pitch.settle_ms = 0;
    rt_cfg.max_approach_pulses = 0;
    rt_cfg.cast.initial_appear_wait_ms = 10;
    rt_cfg.cast.step_settle_ms = 10;
    rt_cfg.cast.initial_hint = Some(target_xy);
    rt_cfg.wait_bite.timeout_ms = 90;
    rt_cfg.wait_bite.poll_interval_ms = 20;
    rt_cfg.wait_bite.retract_timeout_ms = 150;
    rt_cfg.wait_bite.retract_retries = 1;

    let res = run_coastal_fishing_with_backend(
        &cfg,
        &ctx,
        &mut backend,
        CalibrationStore::memory_only(),
        &rt_cfg,
    );
    assert!(
        matches!(res, Err(RuntimeError::Other(ref msg)) if msg.contains("fail-closed")),
        "expected immediate fail-closed error on wait_for_bite retracted=false, got {res:?}"
    );
    let recorded = input.recorded();
    assert_eq!(
        recorded_left_mouse_down_count(&recorded),
        2,
        "must emit only cast press (#1) + wait_for_bite retract press (#2) and ZERO extra retract press after Ok(false)"
    );
    assert!(input.held_inputs().is_empty());
}

#[test]
fn r2_startup_active_rod_reset_false_fails_closed_without_wheel_switch() {
    let tmp = make_temp_dir("r2_startup_active_rod_fail_closed");
    let clock = Arc::new(MockClock::new());
    let stop = Arc::new(StopSignal::new());
    let input = make_mock_input();

    // Counterexample B: Startup frame shows an active rod; stays active through `reset_active_rod`
    // so it returns `Ok(false)` (and would have switched via Tab wheel if runner called
    // `ensure_fishing_rod_equipped_with_guard` first). Runner MUST fail closed with 0 `ToolWheel`!
    let inp_f = Arc::clone(&input);
    let frames = ReactiveFrameSource::new(
        Arc::clone(&clock),
        Arc::clone(&stop),
        Duration::from_millis(30),
        move |seq| {
            let mut img = textured_coastal_scene(0, 0);
            if recorded_key_down_count(&inp_f.recorded(), LogicalKey::ToolWheel) > 0 {
                draw_wheel_rod(&mut img, RefPoint::new(642, 206), true);
            } else if seq <= 12 {
                draw_white_rod_icon(&mut img, ROD_ACTION_ACTIVE_ROI);
            } else {
                draw_tool_tab(&mut img);
                draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
            }
            img
        },
    );

    let (ctx, _diag) = make_ctx(
        frames,
        Arc::clone(&input),
        Arc::clone(&stop),
        Arc::clone(&clock),
        tmp.0.clone(),
    );

    let seg_left = make_straight_ocean_seg(OceanSide::Left);
    let mut backend = MockCoastalBackend {
        seg_fn: Box::new(move |_| seg_left.clone()),
        fish_fn: Box::new(|_, _| Vec::new()),
        reticle_fn: Box::new(|_, _, _| ReticleClassification {
            label: ReticleClass::None,
            confidence: 1.0,
            probs: [1.0, 0.0, 0.0, 0.0],
        }),
    };

    let cfg = CoastalFishingConfig {
        max_catches: 1,
        ..CoastalFishingConfig::default()
    };
    let mut rt_cfg = CoastalRuntimeConfig::from_coastal_config(&cfg);
    rt_cfg.rod.active_reset_wait_ms = 20;
    rt_cfg.rod.retract_timeout_ms = 120;
    rt_cfg.rod.retract_retries = 1;

    let res = run_coastal_fishing_with_backend(
        &cfg,
        &ctx,
        &mut backend,
        CalibrationStore::memory_only(),
        &rt_cfg,
    );
    assert!(
        matches!(res, Err(RuntimeError::Other(ref msg)) if msg.contains("fail-closed")),
        "startup active-rod reset returning Ok(false) must abort fail-closed, got {res:?}"
    );
    let recorded = input.recorded();
    assert_eq!(
        recorded_key_down_count(&recorded, LogicalKey::ToolWheel),
        0,
        "startup active-rod reset failure must NEVER fall through into Tab tool-wheel switching"
    );
    assert!(input.held_inputs().is_empty());
}

#[test]
fn rr1_startup_cross_frame_active_rod_reset_false_fails_closed_without_wheel_switch() {
    let tmp = make_temp_dir("rr1_cross_frame_active_rod");
    let clock = Arc::new(MockClock::new());
    let stop = Arc::new(StopSignal::new());
    let input = make_mock_input();

    // RR1 counterexample:
    // - Frame F1 (read by runner as `init_view`): NO active rod and NO equipped rod -> runner
    //   enters the `else` branch calling `ensure_fishing_rod_equipped_strict_with_guard`.
    // - Frame F2 (read inside `ensure_fishing_rod_equipped_strict_with_guard::current_or_fresh_frame`):
    //   active rod appears, and stays active through `reset_active_rod_with_guard` (`Ok(false)`).
    // Strict entry MUST fail closed immediately with ZERO `ToolWheel` (`Tab`) presses!
    struct CrossFrameActiveRodSource {
        clock: Arc<MockClock>,
        stop: Arc<StopSignal>,
        input: Arc<MockInputController>,
        latest_calls: AtomicUsize,
        next_seq: AtomicU64,
        closed: AtomicBool,
    }

    impl CrossFrameActiveRodSource {
        fn build_frame(&self, active_rod: bool) -> Arc<Frame> {
            let seq = self.next_seq.fetch_add(1, Ordering::SeqCst) + 1;
            let mut img = textured_coastal_scene(0, 0);
            if recorded_key_down_count(&self.input.recorded(), LogicalKey::ToolWheel) > 0 {
                draw_wheel_rod(&mut img, RefPoint::new(642, 206), true);
            } else if active_rod {
                draw_white_rod_icon(&mut img, ROD_ACTION_ACTIVE_ROI);
            }
            Arc::new(Frame {
                seq,
                captured_at: self.clock.now(),
                captured_at_reliable: true,
                system_relative_time_100ns: Some((seq as i64) * 330_000),
                geometry_epoch: 1,
                width: img.width(),
                height: img.height(),
                bgr: img.into_data(),
            })
        }
    }

    impl FrameSource for CrossFrameActiveRodSource {
        fn latest_frame(&self) -> Option<Arc<Frame>> {
            let n = self.latest_calls.fetch_add(1, Ordering::SeqCst);
            // Call 0 (`init_view` F1): no active rod; Call >= 1 (F2 inside equip): active rod!
            Some(self.build_frame(n >= 1))
        }

        fn wait_frame_after_seq(
            &self,
            _prev_seq: u64,
            _timeout: Duration,
        ) -> Result<Arc<Frame>, PlatformError> {
            if self.stop.is_stopped() || self.closed.load(Ordering::SeqCst) {
                return Err(PlatformError::WindowClosed);
            }
            self.clock.advance(Duration::from_millis(30));
            Ok(self.build_frame(true))
        }

        fn capture_fresh_after(
            &self,
            after: Instant,
            _timeout: Duration,
        ) -> Result<Arc<Frame>, PlatformError> {
            if self.stop.is_stopped() || self.closed.load(Ordering::SeqCst) {
                return Err(PlatformError::WindowClosed);
            }
            if self.clock.now() <= after {
                let delta = after.saturating_duration_since(self.clock.now())
                    + Duration::from_millis(20);
                self.clock.advance(delta);
            } else {
                self.clock.advance(Duration::from_millis(20));
            }
            Ok(self.build_frame(true))
        }

        fn close(&self) {
            self.closed.store(true, Ordering::SeqCst);
        }
    }

    let frames: Arc<dyn FrameSource> = Arc::new(CrossFrameActiveRodSource {
        clock: Arc::clone(&clock),
        stop: Arc::clone(&stop),
        input: Arc::clone(&input),
        latest_calls: AtomicUsize::new(0),
        next_seq: AtomicU64::new(0),
        closed: AtomicBool::new(false),
    });

    let (ctx, _diag) = make_ctx(
        frames,
        Arc::clone(&input),
        Arc::clone(&stop),
        Arc::clone(&clock),
        tmp.0.clone(),
    );

    let seg_left = make_straight_ocean_seg(OceanSide::Left);
    let mut backend = MockCoastalBackend {
        seg_fn: Box::new(move |_| seg_left.clone()),
        fish_fn: Box::new(|_, _| Vec::new()),
        reticle_fn: Box::new(|_, _, _| ReticleClassification {
            label: ReticleClass::None,
            confidence: 1.0,
            probs: [1.0, 0.0, 0.0, 0.0],
        }),
    };

    let cfg = CoastalFishingConfig {
        max_catches: 1,
        ..CoastalFishingConfig::default()
    };
    let mut rt_cfg = CoastalRuntimeConfig::from_coastal_config(&cfg);
    rt_cfg.rod.active_reset_wait_ms = 20;
    rt_cfg.rod.retract_timeout_ms = 120;
    rt_cfg.rod.retract_retries = 1;

    let res = run_coastal_fishing_with_backend(
        &cfg,
        &ctx,
        &mut backend,
        CalibrationStore::memory_only(),
        &rt_cfg,
    );
    assert!(
        matches!(res, Err(RuntimeError::Other(ref msg)) if msg.contains("fail-closed")),
        "RR1: cross-frame active-rod reset returning Ok(false) must abort fail-closed, got {res:?}"
    );
    let recorded = input.recorded();
    assert!(
        recorded_left_mouse_down_count(&recorded) >= 1,
        "RR1: F2 active rod inside equip must have attempted active-rod reset"
    );
    assert_eq!(
        recorded_key_down_count(&recorded, LogicalKey::ToolWheel),
        0,
        "RR1: failed active-rod reset inside strict equip MUST NOT fall through to Tab wheel"
    );
    assert!(input.held_inputs().is_empty());
}

#[test]
fn r3_unconfirmed_diagonal_pulse_rejects_away_from_contour_and_missing_pre_plan() {
    let make_plan = |ox: f64, oy: f64| -> CoastalContourPlan {
        let dist = ox.hypot(oy);
        CoastalContourPlan {
            ocean_side: OceanSide::Left,
            found: true,
            at_coast_end: false,
            bearing_deg: 0.0,
            preview_bearing_deg: 0.0,
            signed_lateral_px: ox,
            nearest_offset_xy: (ox, oy),
            dist_to_lane_px: dist,
            player_ocean_dist_px: 55.0 + dist,
            reach_px: 200.0,
            target_xy: (640.0 + ox, 420.0 + oy),
            preview_xy: (640.0 + ox, 260.0),
            ocean_ratio: 0.30,
            ahead_water_ratio: 0.0,
            inland_ocean_ratio: 0.0,
            is_recovery_turn: false,
            obstacle_augment: CoastalObstacleAugment::default(),
        }
    };

    let rev_sd = [LogicalKey::MoveBackward, LogicalKey::MoveRight]; // (+1/sqrt2, +1/sqrt2)
    // Astra's exact R3 counterexample: pre (36, -140) -> cur (60, -140).
    // Dot with S+D is (60 - 140) / sqrt(2) = -56.6 < 0 -> walking S+D moves AWAY from contour!
    let pre_counter = make_plan(36.0, -140.0);
    let cur_counter = make_plan(60.0, -140.0);
    assert!(
        !runner::should_reverse_unconfirmed_coastal_pulse(
            &rev_sd,
            &cur_counter,
            Some(&pre_counter),
            65.0
        ),
        "R3: diagonal reverse pulse whose 2D projection points away from contour MUST be rejected"
    );

    // Missing `pre_plan` (no offset-growth evidence) MUST be rejected fail-closed.
    let cur_off = make_plan(90.0, 90.0);
    assert!(
        !runner::should_reverse_unconfirmed_coastal_pulse(&rev_sd, &cur_off, None, 65.0),
        "R3: unconfirmed pulse without attached pre-approach baseline MUST be rejected"
    );

    // Genuine diagonal displacement away from contour: pre (30, 30) -> cur (90, 90) with S+D.
    let pre_valid = make_plan(30.0, 30.0);
    assert!(
        runner::should_reverse_unconfirmed_coastal_pulse(
            &rev_sd,
            &cur_off,
            Some(&pre_valid),
            65.0
        ),
        "R3: genuine 2D offset growth aligned with S+D toward contour should be accepted"
    );
}

#[test]
fn r4_curved_patrol_yaw_rotation_does_not_mask_rock_stall() {
    let tmp = make_temp_dir("r4_yaw_rock_stall");
    let clock = Arc::new(MockClock::new());
    let stop = Arc::new(StopSignal::new());
    let input = make_mock_input();

    // RR3-B + R4: Construct a curved Left coastline that genuinely produces diagonal `[W, D]`
    // Walk commands with `yaw_dx > 0` (`bearing ~ 28.9 deg`, `ahead_water_ratio ~ 0.35 < 0.45`):
    // - Camera yaw (`MoveRel3d { dx != 0 }`) shifts scenery horizontally (`sx -= 28`)!
    // - Reconstruct historical held keys chronologically from `rec[prev..]` (NEVER reading live
    //   `inp_f.held_inputs()` after RAII release!) so `[W, D]` patrol pulses are NEVER mistaken
    //   for pure `[D]` sidesteps!
    // - Holding `[W, D]` during Patrol produces ZERO walk shift (stuck on rock!).
    // - Only a pure Sidestep `MoveRight` (without `MoveForward` held) clears the rock.
    let curved_left = {
        let mut oc = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
        let w = REF_WIDTH as usize;
        for y in 0..REF_HEIGHT {
            let bend = ((420i32 - (y as i32)).max(0) as f64) * 0.65;
            let x_edge = (545.0 + bend).round().clamp(0.0, f64::from(REF_WIDTH)) as usize;
            oc[(y as usize) * w..(y as usize) * w + x_edge].fill(255);
        }
        make_coastal_seg(oc, vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize])
    };
    {
        // Self-check fixture geometry: MUST emit Walk { keys: [W, D], yaw_dx > 0 }!
        let mut probe_ctrl = CoastalPatrolController::new(CoastalPatrolConfig::default());
        let mut probe_policy = NoOpPierBypassPolicy;
        let plan = probe_ctrl
            .plan_frame(&curved_left, &mut probe_policy)
            .expect("curved_left fixture must produce contour plan");
        match probe_ctrl.decide_command(&plan) {
            CoastalPatrolCommand::Walk {
                ref keys, yaw_dx, ..
            } => {
                assert!(yaw_dx > 0, "curved_left fixture must emit yaw_dx > 0, got {yaw_dx}");
                assert!(
                    keys.contains(&LogicalKey::MoveForward)
                        && keys.contains(&LogicalKey::MoveRight),
                    "curved_left fixture must emit diagonal [W, D], got {keys:?}"
                );
            }
            other => panic!("curved_left fixture must emit Walk [W, D] + yaw, got {other:?}"),
        }
    }

    let world_shift = Arc::new(Mutex::new((0i32, 0i32)));
    let sim_held = Arc::new(Mutex::new(std::collections::HashSet::<LogicalKey>::new()));
    let pending_yaw_for_walk = Arc::new(AtomicBool::new(false));
    let diagonal_wd_with_yaw_pulses = Arc::new(AtomicUsize::new(0));
    let pure_sidestep_d_pulses = Arc::new(AtomicUsize::new(0));
    let rock_cleared = Arc::new(AtomicBool::new(false));
    let last_rec_len = Arc::new(AtomicUsize::new(0));
    let inp_f = Arc::clone(&input);
    let sh_f = Arc::clone(&world_shift);
    let held_f = Arc::clone(&sim_held);
    let yaw_pend_f = Arc::clone(&pending_yaw_for_walk);
    let diag_wd_f = Arc::clone(&diagonal_wd_with_yaw_pulses);
    let sidestep_d_f = Arc::clone(&pure_sidestep_d_pulses);
    let rock_f = Arc::clone(&rock_cleared);

    let frames = ReactiveFrameSource::new(
        Arc::clone(&clock),
        Arc::clone(&stop),
        Duration::from_millis(25),
        move |_seq| {
            let rec = inp_f.recorded();
            let prev = last_rec_len.swap(rec.len(), Ordering::SeqCst);
            let mut held = held_f.lock().unwrap();
            for item in &rec[prev..] {
                match item {
                    RecordedInput::Action(InputAction::MoveRel3d { dx, .. }) if *dx != 0 => {
                        yaw_pend_f.store(true, Ordering::SeqCst);
                        // Camera rotation shifts scenery horizontally even though player is stuck!
                        sh_f.lock().unwrap().0 -= 28;
                    }
                    RecordedInput::Action(InputAction::KeyDown(k)) => {
                        held.insert(*k);
                    }
                    RecordedInput::Action(InputAction::KeyUp(k)) => {
                        held.remove(k);
                    }
                    RecordedInput::Action(InputAction::ReleaseAll) => {
                        held.clear();
                    }
                    RecordedInput::SetHeldDiff {
                        keys_down, keys_up, ..
                    } => {
                        for k in keys_up {
                            held.remove(k);
                        }
                        for k in keys_down {
                            held.insert(*k);
                        }
                        if keys_down.contains(&LogicalKey::MoveRight) {
                            if held.contains(&LogicalKey::MoveForward) {
                                // Diagonal `W+D` patrol pulse while stuck on rock -> ZERO walk shift!
                                if yaw_pend_f.swap(false, Ordering::SeqCst) {
                                    diag_wd_f.fetch_add(1, Ordering::SeqCst);
                                }
                            } else {
                                // Pure inland sidestep (`MoveRight` alone) clears the rock!
                                sidestep_d_f.fetch_add(1, Ordering::SeqCst);
                                sh_f.lock().unwrap().0 -= 32;
                                rock_f.store(true, Ordering::SeqCst);
                            }
                        } else if keys_down.contains(&LogicalKey::MoveForward)
                            && rock_f.load(Ordering::SeqCst)
                        {
                            sh_f.lock().unwrap().1 += 28;
                        }
                    }
                    _ => {}
                }
            }
            drop(held);
            let (sx, sy) = *sh_f.lock().unwrap();
            let mut img = textured_coastal_scene(sx, sy);
            draw_tool_tab(&mut img);
            draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
            img
        },
    );

    let (ctx, _diag) = make_ctx(
        frames,
        Arc::clone(&input),
        Arc::clone(&stop),
        Arc::clone(&clock),
        tmp.0.clone(),
    );

    let mut backend = MockCoastalBackend {
        seg_fn: Box::new(move |_| curved_left.clone()),
        fish_fn: Box::new(|_, _| Vec::new()),
        reticle_fn: Box::new(|_, _, _| ReticleClassification {
            label: ReticleClass::None,
            confidence: 1.0,
            probs: [1.0, 0.0, 0.0, 0.0],
        }),
    };

    let cfg = CoastalFishingConfig {
        max_catches: 1,
        no_catch_timeout_min: 5,
        ..CoastalFishingConfig::default()
    };
    let mut rt_cfg = CoastalRuntimeConfig::from_coastal_config(&cfg);
    rt_cfg.pitch.steps = 1;
    rt_cfg.pitch.step_delay_ms = 0;
    rt_cfg.pitch.settle_ms = 0;
    rt_cfg.patrol.stall_confirm_ticks = 2;
    rt_cfg.max_patrol_ticks = Some(4);

    let summary = run_coastal_fishing_with_backend(
        &cfg,
        &ctx,
        &mut backend,
        CalibrationStore::memory_only(),
        &rt_cfg,
    )
    .expect("curved patrol with rock stall must trigger sidestep");

    assert!(
        diagonal_wd_with_yaw_pulses.load(Ordering::SeqCst) >= 2,
        "RR3-B: must exercise >= 2 diagonal [W, D] patrol pulses preceded by non-zero yaw_dx, got {}",
        diagonal_wd_with_yaw_pulses.load(Ordering::SeqCst)
    );
    assert!(
        pure_sidestep_d_pulses.load(Ordering::SeqCst) >= 1,
        "RR3-B: must emit >= 1 standalone Sidestep MoveRight pulse after diagonal stalls"
    );
    assert!(
        summary.sidesteps >= 1,
        "R4: camera yaw during diagonal Walk must NOT mask rock stall; expected sidesteps >= 1, got {summary:?}"
    );
    assert!(summary.phases_visited.contains(&CoastalPhase::Sidestep));
    assert_walk_only_no_right_sprint_and_zero_move_abs(&input.recorded());
}

#[test]
fn r5_sidestep_rechecks_limits_before_forward_probe() {
    let tmp = make_temp_dir("r5_sidestep_limit");
    let clock = Arc::new(MockClock::new());
    let stop = Arc::new(StopSignal::new());
    let input = make_mock_input();

    // Advance clock past `max_duration_min = 1` (60s) right after Sidestep emits `MoveRight`
    // (inland strafe). Runner MUST check limits before emitting the `MoveForward` probe pulse!
    let last_rec_len = Arc::new(AtomicUsize::new(0));
    let strafe_expired = Arc::new(AtomicBool::new(false));
    let fwd_count_at_strafe = Arc::new(AtomicUsize::new(0));
    let inp_f = Arc::clone(&input);
    let clk_f = Arc::clone(&clock);
    let exp_f = Arc::clone(&strafe_expired);
    let fwd_at_f = Arc::clone(&fwd_count_at_strafe);

    let frames = ReactiveFrameSource::new(
        Arc::clone(&clock),
        Arc::clone(&stop),
        Duration::from_millis(25),
        move |_seq| {
            let rec = inp_f.recorded();
            let prev = last_rec_len.swap(rec.len(), Ordering::SeqCst);
            if rec[prev..].iter().any(|r| {
                matches!(r, RecordedInput::SetHeldDiff { keys_down, .. } if keys_down.contains(&LogicalKey::MoveRight))
            }) && !exp_f.swap(true, Ordering::SeqCst)
            {
                fwd_at_f.store(
                    recorded_key_down_count(&rec, LogicalKey::MoveForward),
                    Ordering::SeqCst,
                );
                clk_f.advance(Duration::from_secs(65));
            }
            let mut img = textured_coastal_scene(0, 0);
            draw_tool_tab(&mut img);
            draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
            img
        },
    );

    let (ctx, _diag) = make_ctx(
        frames,
        Arc::clone(&input),
        Arc::clone(&stop),
        Arc::clone(&clock),
        tmp.0.clone(),
    );

    let seg_left = make_straight_ocean_seg(OceanSide::Left);
    let mut backend = MockCoastalBackend {
        seg_fn: Box::new(move |_| seg_left.clone()),
        fish_fn: Box::new(|_, _| Vec::new()),
        reticle_fn: Box::new(|_, _, _| ReticleClassification {
            label: ReticleClass::None,
            confidence: 1.0,
            probs: [1.0, 0.0, 0.0, 0.0],
        }),
    };

    let cfg = CoastalFishingConfig {
        max_catches: 0,
        max_duration_min: 1,
        no_catch_timeout_min: 5,
        ..CoastalFishingConfig::default()
    };
    let mut rt_cfg = CoastalRuntimeConfig::from_coastal_config(&cfg);
    rt_cfg.pitch.steps = 1;
    rt_cfg.pitch.step_delay_ms = 0;
    rt_cfg.pitch.settle_ms = 0;
    rt_cfg.patrol.stall_confirm_ticks = 2;

    let summary = run_coastal_fishing_with_backend(
        &cfg,
        &ctx,
        &mut backend,
        CalibrationStore::memory_only(),
        &rt_cfg,
    )
    .expect("sidestep limit stop must complete cleanly");

    assert!(strafe_expired.load(Ordering::SeqCst));
    assert_eq!(
        summary.core.stop_trigger,
        Some(FishingStopTrigger::MaxDurationMin(1))
    );
    let fwd_after = recorded_key_down_count(&input.recorded(), LogicalKey::MoveForward);
    assert_eq!(
        fwd_after,
        fwd_count_at_strafe.load(Ordering::SeqCst),
        "R5: sidestep MUST NOT emit MoveForward probe after max_duration_min elapsed during inland strafe"
    );
    assert!(input.held_inputs().is_empty());
}

#[test]
fn r5_return_to_route_rechecks_limits_before_reverse_pulse() {
    let tmp = make_temp_dir("r5_return_limit");
    let clock = Arc::new(MockClock::new());
    let stop = Arc::new(StopSignal::new());
    let input = make_mock_input();

    // Approach moves 1 confirmed step (`MoveLeft`), then `flick_cast` cancels on `Red` and the
    // clock crosses `max_duration_min = 1` before return begins. Runner MUST stop with
    // `MaxDurationMin(1)` and emit ZERO reverse `MoveRight` pulses (`return_steps == 0`)!
    let world_shift = Arc::new(Mutex::new((0i32, 0i32)));
    let last_rec_len = Arc::new(AtomicUsize::new(0));
    let aim_active = Arc::new(AtomicBool::new(false));
    let expired_after_cancel = Arc::new(AtomicBool::new(false));
    let inp_f = Arc::clone(&input);
    let clk_f = Arc::clone(&clock);
    let sh_f = Arc::clone(&world_shift);
    let aim_f = Arc::clone(&aim_active);
    let exp_f = Arc::clone(&expired_after_cancel);

    let frames = ReactiveFrameSource::new(
        Arc::clone(&clock),
        Arc::clone(&stop),
        Duration::from_millis(25),
        move |_seq| {
            let rec = inp_f.recorded();
            let prev = last_rec_len.swap(rec.len(), Ordering::SeqCst);
            for item in &rec[prev..] {
                if let RecordedInput::SetHeldDiff {
                    keys_down,
                    left_change,
                    ..
                } = item
                {
                    if keys_down.contains(&LogicalKey::MoveLeft) {
                        sh_f.lock().unwrap().0 += 36;
                    }
                    if *left_change == Some(true) {
                        aim_f.store(true, Ordering::SeqCst);
                    }
                    if *left_change == Some(false) {
                        aim_f.store(false, Ordering::SeqCst);
                        if !exp_f.swap(true, Ordering::SeqCst) {
                            clk_f.advance(Duration::from_secs(65));
                        }
                    }
                }
            }
            let (sx, sy) = *sh_f.lock().unwrap();
            let mut img = textured_coastal_scene(sx, sy);
            if aim_f.load(Ordering::SeqCst) {
                draw_white_rod_icon(&mut img, ROD_ACTION_ACTIVE_ROI);
            } else {
                draw_tool_tab(&mut img);
                draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
            }
            img
        },
    );

    let (ctx, _diag) = make_ctx(
        frames,
        Arc::clone(&input),
        Arc::clone(&stop),
        Arc::clone(&clock),
        tmp.0.clone(),
    );

    let sh_b = Arc::clone(&world_shift);
    let seg_far = {
        let mut oc = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
        fill_mask_rect(&mut oc, 0, 0, 480, REF_HEIGHT);
        make_coastal_seg(oc, vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize])
    };
    let seg_near = {
        let mut oc = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
        fill_mask_rect(&mut oc, 0, 0, 575, REF_HEIGHT);
        make_coastal_seg(oc, vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize])
    };
    let mut backend = MockCoastalBackend {
        seg_fn: Box::new(move |_| {
            if sh_b.lock().unwrap().0 > 0 {
                seg_near.clone()
            } else {
                seg_far.clone()
            }
        }),
        fish_fn: Box::new(|_, _| vec![make_fish(450.0, 340.0, 0.90, false)]),
        reticle_fn: Box::new(|_, _, _| ReticleClassification {
            label: ReticleClass::Red,
            confidence: 0.95,
            probs: [0.01, 0.02, 0.02, 0.95],
        }),
    };

    let cfg = CoastalFishingConfig {
        max_catches: 0,
        max_duration_min: 1,
        no_catch_timeout_min: 5,
        ..CoastalFishingConfig::default()
    };
    let mut rt_cfg = CoastalRuntimeConfig::from_coastal_config(&cfg);
    rt_cfg.pitch.steps = 1;
    rt_cfg.pitch.step_delay_ms = 0;
    rt_cfg.pitch.settle_ms = 0;
    rt_cfg.cast.initial_appear_wait_ms = 10;
    rt_cfg.cast.step_settle_ms = 10;
    rt_cfg.cast.red_cancel_streak = 1;
    rt_cfg.cast.cancel_settle_ms = 10;

    let summary = run_coastal_fishing_with_backend(
        &cfg,
        &ctx,
        &mut backend,
        CalibrationStore::memory_only(),
        &rt_cfg,
    )
    .expect("return-to-route limit stop must complete cleanly");

    assert!(expired_after_cancel.load(Ordering::SeqCst));
    assert!(summary.approach_attempts >= 1);
    assert_eq!(
        summary.core.stop_trigger,
        Some(FishingStopTrigger::MaxDurationMin(1))
    );
    assert_eq!(
        summary.return_steps, 0,
        "R5: return_to_coastal_route MUST NOT emit reverse walk pulses once max_duration_min elapsed"
    );
    assert_eq!(
        recorded_key_down_count(&input.recorded(), LogicalKey::MoveRight),
        0
    );
    assert!(input.held_inputs().is_empty());
}

#[test]
fn rr2_unconfirmed_return_inference_crossing_limit_blocks_reverse_walk_pulse() {
    let tmp = make_temp_dir("rr2_return_inference_limit");
    let clock = Arc::new(MockClock::new());
    let stop = Arc::new(StopSignal::new());
    let input = make_mock_input();

    // RR2 counterexample:
    // - `max_duration_min = 1` (60s).
    // - Approach executes 1 UNCONFIRMED `MoveLeft` pulse (flat low-texture land -> Unmeasurable),
    //   leaving `confirmed_motion == false` in `trace.moved_pulses` with an attached pre-plan.
    // - After `flick_cast` Red-cancels, advance clock to 59.95s so `return_to_coastal_route`'s
    //   loop-top `guard.check_limits` returns `None`!
    // - Then inside `return_to_coastal_route`'s `backend.segment_coastal` inference, advance
    //   clock by 100 ms to 60.05s (still within the 250 ms frame TTL!).
    // - Final limit gate in `execute_walk_pulse` MUST catch 60.05s >= 60s and return
    //   `MaxDurationMin(1)` with ZERO reverse `MoveRight` pulses emitted!
    let start_instant = clock.now();
    let last_rec_len = Arc::new(AtomicUsize::new(0));
    let moved_left = Arc::new(AtomicBool::new(false));
    let aim_active = Arc::new(AtomicBool::new(false));
    let ready_for_return_seg = Arc::new(AtomicBool::new(false));
    let inference_crossed_limit = Arc::new(AtomicBool::new(false));

    let inp_f = Arc::clone(&input);
    let clk_f = Arc::clone(&clock);
    let moved_f = Arc::clone(&moved_left);
    let aim_f = Arc::clone(&aim_active);
    let ready_ret_f = Arc::clone(&ready_for_return_seg);

    let frames = ReactiveFrameSource::new(
        Arc::clone(&clock),
        Arc::clone(&stop),
        Duration::from_millis(10),
        move |_seq| {
            let rec = inp_f.recorded();
            let prev = last_rec_len.swap(rec.len(), Ordering::SeqCst);
            for item in &rec[prev..] {
                if let RecordedInput::SetHeldDiff {
                    keys_down,
                    left_change,
                    ..
                } = item
                {
                    if keys_down.contains(&LogicalKey::MoveLeft) {
                        moved_f.store(true, Ordering::SeqCst);
                    }
                    if *left_change == Some(true) {
                        aim_f.store(true, Ordering::SeqCst);
                    }
                    if *left_change == Some(false) {
                        aim_f.store(false, Ordering::SeqCst);
                        if !ready_ret_f.swap(true, Ordering::SeqCst) {
                            // Position clock at ~59.95s so loop-top check_limits STILL returns None!
                            let target = start_instant + Duration::from_millis(59_950);
                            let cur = clk_f.now();
                            if target > cur {
                                clk_f.advance(target.saturating_duration_since(cur));
                            }
                        }
                    }
                }
            }
            // Flat uniform gray scene -> phase correlation returns `None` (`Unmeasurable`) so
            // approach records `confirmed_motion = false` and return MUST run `segment_coastal`!
            let mut img = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [120, 128, 132]).unwrap();
            if aim_f.load(Ordering::SeqCst) {
                draw_white_rod_icon(&mut img, ROD_ACTION_ACTIVE_ROI);
            } else {
                draw_tool_tab(&mut img);
                draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
            }
            img
        },
    );

    let (ctx, _diag) = make_ctx(
        frames,
        Arc::clone(&input),
        Arc::clone(&stop),
        Arc::clone(&clock),
        tmp.0.clone(),
    );

    // Pre-approach ocean x < 520 (shore_dist = 120 > 95 -> triggers approach; contour x = 575,
    // pre_offset = (-65, 0), pre_dist = 65).
    // Post-approach ocean x < 710 (contour x = 765, cur_offset = (+125, 0), cur_dist = 125):
    // `should_reverse_unconfirmed_coastal_pulse` for `[MoveRight]` (`rx = +1`) is strictly TRUE
    // (cur_proj = +125 > 32.5, proj growth = +190 >= 12, dist growth = +60 >= 12), proving ONLY
    // the RR2 post-inference limit gate prevents emitting `MoveRight`!
    let seg_pre = {
        let mut oc = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
        fill_mask_rect(&mut oc, 0, 0, 520, REF_HEIGHT);
        make_coastal_seg(oc, vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize])
    };
    let seg_post_shifted_right = {
        let mut oc = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
        fill_mask_rect(&mut oc, 0, 0, 710, REF_HEIGHT);
        make_coastal_seg(oc, vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize])
    };
    {
        // Self-check: return direction gate MUST allow `[MoveRight]` so only RR2's limit gate blocks it.
        let mut probe_ctrl = CoastalPatrolController::new(CoastalPatrolConfig::default());
        let mut probe_policy = NoOpPierBypassPolicy;
        let pre_plan = probe_ctrl
            .plan_frame(&seg_pre, &mut probe_policy)
            .expect("pre_plan");
        let cur_plan = probe_ctrl
            .plan_frame(&seg_post_shifted_right, &mut probe_policy)
            .expect("cur_plan");
        assert!(
            crate::tasks::coastal::runner::should_reverse_unconfirmed_coastal_pulse(
                &[LogicalKey::MoveRight],
                &cur_plan,
                Some(&pre_plan),
                65.0
            ),
            "RR2 fixture must pass should_reverse_unconfirmed_coastal_pulse so only the final limit gate stops MoveRight"
        );
    }
    let moved_b = Arc::clone(&moved_left);
    let ready_ret_b = Arc::clone(&ready_for_return_seg);
    let crossed_b = Arc::clone(&inference_crossed_limit);
    let clk_b = Arc::clone(&clock);
    let mut backend = MockCoastalBackend {
        seg_fn: Box::new(move |_| {
            if ready_ret_b.load(Ordering::SeqCst) {
                // Simulate 100 ms `coastal_seg` inference inside `return_to_coastal_route`,
                // crossing 60.0s AFTER loop-top `check_limits` passed and BEFORE `execute_walk_pulse`!
                if !crossed_b.swap(true, Ordering::SeqCst) {
                    clk_b.advance(Duration::from_millis(100));
                }
                seg_post_shifted_right.clone()
            } else if moved_b.load(Ordering::SeqCst) {
                seg_post_shifted_right.clone()
            } else {
                seg_pre.clone()
            }
        }),
        fish_fn: Box::new(|_, _| vec![make_fish(450.0, 340.0, 0.90, false)]),
        reticle_fn: Box::new(|_, _, _| ReticleClassification {
            label: ReticleClass::Red,
            confidence: 0.95,
            probs: [0.01, 0.02, 0.02, 0.95],
        }),
    };

    let cfg = CoastalFishingConfig {
        max_catches: 0,
        max_duration_min: 1,
        no_catch_timeout_min: 5,
        ..CoastalFishingConfig::default()
    };
    let mut rt_cfg = CoastalRuntimeConfig::from_coastal_config(&cfg);
    rt_cfg.pitch.steps = 1;
    rt_cfg.pitch.step_delay_ms = 0;
    rt_cfg.pitch.settle_ms = 0;
    rt_cfg.max_approach_pulses = 1;
    rt_cfg.cast.initial_appear_wait_ms = 10;
    rt_cfg.cast.step_settle_ms = 10;
    rt_cfg.cast.red_cancel_streak = 1;
    rt_cfg.cast.cancel_settle_ms = 10;

    let summary = run_coastal_fishing_with_backend(
        &cfg,
        &ctx,
        &mut backend,
        CalibrationStore::memory_only(),
        &rt_cfg,
    )
    .expect("RR2 return-inference limit stop must complete cleanly");

    assert!(
        inference_crossed_limit.load(Ordering::SeqCst),
        "RR2: test must cross max_duration_min DURING return_to_coastal_route's segment_coastal call"
    );
    assert_eq!(
        summary.core.stop_trigger,
        Some(FishingStopTrigger::MaxDurationMin(1))
    );
    assert_eq!(
        summary.return_steps, 0,
        "RR2: execute_walk_pulse MUST block reverse walk after inference crossed max_duration_min"
    );
    assert_eq!(
        recorded_key_down_count(&input.recorded(), LogicalKey::MoveRight),
        0,
        "RR2: ZERO MoveRight reverse key presses may be emitted after limit expires mid-inference"
    );
    assert!(input.held_inputs().is_empty());
}

#[test]
fn retract_failure_aborts_fail_closed() {
    let tmp = make_temp_dir("retract_fail_closed");
    let clock = Arc::new(MockClock::new());
    let stop = Arc::new(StopSignal::new());
    let input = make_mock_input();

    let cast_started = Arc::new(AtomicBool::new(false));
    let cast_f = Arc::clone(&cast_started);
    let inp_f = Arc::clone(&input);
    let target_xy = RefPoint::new(450, 340);

    // Once cast releases, HUD stays stuck in active-rod (never returns to idle) so retraction returns Ok(false).
    let frames = ReactiveFrameSource::new(
        Arc::clone(&clock),
        Arc::clone(&stop),
        Duration::from_millis(30),
        move |_seq| {
            let rec = inp_f.recorded();
            let lmb_pressed = rec.iter().any(|r| {
                matches!(
                    r,
                    RecordedInput::SetHeldDiff {
                        left_change: Some(true),
                        ..
                    }
                )
            });
            if lmb_pressed {
                cast_f.store(true, Ordering::SeqCst);
            }
            let mut img = textured_coastal_scene(0, 0);
            if !cast_f.load(Ordering::SeqCst) {
                draw_tool_tab(&mut img);
                draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
            } else {
                draw_white_rod_icon(&mut img, ROD_ACTION_ACTIVE_ROI);
                draw_reticle_template(&mut img, target_xy);
            }
            img
        },
    );

    let (ctx, _diag) = make_ctx(
        frames,
        Arc::clone(&input),
        Arc::clone(&stop),
        Arc::clone(&clock),
        tmp.0.clone(),
    );

    let seg_near = make_straight_ocean_seg(OceanSide::Left);
    let mut backend = MockCoastalBackend {
        seg_fn: Box::new(move |_| seg_near.clone()),
        fish_fn: Box::new(|_, _| vec![make_fish(450.0, 340.0, 0.90, false)]),
        reticle_fn: Box::new(|_, _, _| ReticleClassification {
            label: ReticleClass::Solid,
            confidence: 0.95,
            probs: [0.01, 0.02, 0.95, 0.02],
        }),
    };

    let cfg = CoastalFishingConfig {
        max_catches: 1,
        ..CoastalFishingConfig::default()
    };
    let mut rt_cfg = CoastalRuntimeConfig::from_coastal_config(&cfg);
    rt_cfg.pitch.steps = 1;
    rt_cfg.pitch.step_delay_ms = 0;
    rt_cfg.pitch.settle_ms = 0;
    rt_cfg.max_approach_pulses = 0;
    rt_cfg.cast.initial_appear_wait_ms = 10;
    rt_cfg.cast.step_settle_ms = 10;
    rt_cfg.cast.initial_hint = Some(target_xy);
    rt_cfg.wait_bite.timeout_ms = 120;
    rt_cfg.wait_bite.poll_interval_ms = 20;
    rt_cfg.wait_bite.retract_timeout_ms = 150;
    rt_cfg.wait_bite.retract_retries = 1;
    rt_cfg.rod.retract_timeout_ms = 150;
    rt_cfg.rod.retract_retries = 1;

    let res = run_coastal_fishing_with_backend(
        &cfg,
        &ctx,
        &mut backend,
        CalibrationStore::memory_only(),
        &rt_cfg,
    );
    match res {
        Err(RuntimeError::Other(msg)) => {
            assert!(
                msg.contains("fail-closed") || msg.contains("idle fishing rod"),
                "expected fail-closed rod retraction error, got: {msg}"
            );
        }
        other => panic!("expected fail-closed Err when retract returns Ok(false), got {other:?}"),
    }
    assert!(input.held_inputs().is_empty());
}

#[test]
fn coastal_fishing_config_serde_compat_unknown_field_rejection_and_unbounded_guard() {
    // 1. Legacy minimal JSON deserializes cleanly with safe defaults.
    let legacy: CoastalFishingConfig =
        serde_json::from_str(r#"{"intra_threads":4,"inter_threads":1,"use_directml":false}"#)
            .expect("legacy CoastalFishingConfig JSON must deserialize");
    assert_eq!(legacy.target_quality, TargetFishQuality::All);
    assert_eq!(legacy.no_catch_timeout_min, 5);
    assert!(legacy.validate_prestart().is_ok());

    // 2. Unknown fields are rejected fail-closed (`deny_unknown_fields`).
    let unknown = serde_json::from_str::<CoastalFishingConfig>(r#"{"patrol_mode":"auto"}"#);
    assert!(
        unknown.is_err(),
        "CoastalFishingConfig must reject unknown fields"
    );

    // 3. Unbounded configuration (`0 / 0 / 0`) is rejected fail-closed before OS/model side effects.
    let unbounded = CoastalFishingConfig {
        max_catches: 0,
        max_duration_min: 0,
        no_catch_timeout_min: 0,
        ..CoastalFishingConfig::default()
    };
    let err = unbounded
        .validate_prestart()
        .expect_err("unbounded coastal config must fail closed");
    assert!(err.to_string().contains("unbounded"));

    // 4. Phase labels remain stable for UI/Engine status reporting.
    assert_eq!(CoastalPhase::Patrol.as_label(), "coastal_patrol");
    assert_eq!(CoastalPhase::Sidestep.as_label(), "coastal_sidestep");
    assert_eq!(CoastalPhase::Turnaround.as_label(), "coastal_turnaround");
    assert_eq!(CoastalPhase::Approach.as_label(), "coastal_approach");
    assert_eq!(CoastalPhase::Aim.as_label(), "coastal_aim");
    assert_eq!(CoastalPhase::WaitBite.as_label(), "coastal_wait_bite");
    assert_eq!(CoastalPhase::Reel.as_label(), "coastal_reel");
}

// ===========================================================================
// Stage 2 Follow-up Hardening Regression Tests (PR-9: Group 5)
// ===========================================================================

/// PR-9 (Group 5): After startup `pitch_to_top_down`, the initial `OceanSide` frame MUST be
/// captured via `capture_fresh_after(pitch_done_at + settle, ...)` rather than
/// `wait_frame_after_seq`, so buffered mid-pitch frames cannot corrupt initial ocean-side
/// detection.
#[test]
fn followup_pitch_to_top_down_anchors_initial_ocean_side_on_causal_post_settle_frame() {
    let tmp = make_temp_dir("followup_pitch_causal");
    let clock = Arc::new(MockClock::new());
    let stop = Arc::new(StopSignal::new());
    let input = make_mock_input();

    let pitch_steps = 3usize;
    let pitch_step_delay_ms = 20u64;
    let pitch_settle_ms = 90u64;
    // Expected lower bound: startup t0 + (3 * 20 ms) + 90 ms = t0 + 150 ms.
    let t0 = clock.now();
    let expected_min_settled_at =
        t0 + Duration::from_millis(pitch_steps as u64 * pitch_step_delay_ms + pitch_settle_ms);

    struct PitchCausalFrameSource {
        clock: Arc<MockClock>,
        stop: Arc<StopSignal>,
        next_seq: AtomicU64,
        latest: Mutex<Option<Arc<Frame>>>,
        fresh_after_calls: Mutex<Vec<Instant>>,
        wait_seq_calls: AtomicU64,
        min_settled_at: Instant,
    }

    impl PitchCausalFrameSource {
        fn build_frame(&self, seq: u64, captured_at: Instant, marker: [u8; 3]) -> Arc<Frame> {
            let mut img = textured_coastal_scene(0, 0);
            draw_tool_tab(&mut img);
            draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
            img.set_pixel(12, 12, marker);
            let f = Arc::new(Frame {
                seq,
                captured_at,
                captured_at_reliable: true,
                system_relative_time_100ns: Some((seq as i64) * 330_000),
                geometry_epoch: 1,
                width: img.width(),
                height: img.height(),
                bgr: img.into_data(),
            });
            *self.latest.lock().unwrap() = Some(Arc::clone(&f));
            f
        }
    }

    impl FrameSource for PitchCausalFrameSource {
        fn latest_frame(&self) -> Option<Arc<Frame>> {
            self.latest.lock().unwrap().clone()
        }

        fn wait_frame_after_seq(
            &self,
            _prev_seq: u64,
            _timeout: Duration,
        ) -> Result<Arc<Frame>, PlatformError> {
            if self.stop.is_stopped() {
                return Err(PlatformError::WindowClosed);
            }
            self.wait_seq_calls.fetch_add(1, Ordering::SeqCst);
            let seq = self.next_seq.fetch_add(1, Ordering::SeqCst) + 1;
            // Serve a buffered mid-pitch frame carrying the WRONG `OceanSide::Right` marker
            // `[11, 22, 233]` to prove `wait_frame_after_seq` would misclassify initial ocean side!
            self.clock.advance(Duration::from_millis(10));
            Ok(self.build_frame(seq, self.clock.now(), [11, 22, 233]))
        }

        fn capture_fresh_after(
            &self,
            after: Instant,
            _timeout: Duration,
        ) -> Result<Arc<Frame>, PlatformError> {
            if self.stop.is_stopped() {
                return Err(PlatformError::WindowClosed);
            }
            self.fresh_after_calls.lock().unwrap().push(after);
            if self.clock.now() <= after {
                let delta = after.saturating_duration_since(self.clock.now())
                    + Duration::from_millis(15);
                self.clock.advance(delta);
            } else {
                self.clock.advance(Duration::from_millis(15));
            }
            let seq = self.next_seq.fetch_add(1, Ordering::SeqCst) + 1;
            // Only frames strictly after `min_settled_at` reflect the true top-down `OceanSide::Left`
            // marker `[233, 22, 11]`; anything earlier carries mid-pitch `OceanSide::Right`.
            let marker = if after >= self.min_settled_at {
                [233, 22, 11]
            } else {
                [11, 22, 233]
            };
            Ok(self.build_frame(seq, self.clock.now(), marker))
        }
    }

    let source = Arc::new(PitchCausalFrameSource {
        clock: Arc::clone(&clock),
        stop: Arc::clone(&stop),
        next_seq: AtomicU64::new(1),
        latest: Mutex::new(None),
        fresh_after_calls: Mutex::new(Vec::new()),
        wait_seq_calls: AtomicU64::new(0),
        min_settled_at: expected_min_settled_at,
    });
    // Seed initial pre-pitch frame (seq=1) at t0 with wrong mid-pitch marker.
    let _ = source.build_frame(1, t0, [11, 22, 233]);

    let (ctx, _diag) = make_ctx(
        Arc::clone(&source) as Arc<dyn FrameSource>,
        Arc::clone(&input),
        Arc::clone(&stop),
        Arc::clone(&clock),
        tmp.0.clone(),
    );

    let seg_left = make_straight_ocean_seg(OceanSide::Left);
    let seg_right = make_straight_ocean_seg(OceanSide::Right);
    let mut backend = MockCoastalBackend {
        seg_fn: Box::new(move |bgr| {
            if bgr.pixel(12, 12) == Some([233, 22, 11]) {
                seg_left.clone()
            } else {
                seg_right.clone()
            }
        }),
        fish_fn: Box::new(|_, _| Vec::new()),
        reticle_fn: Box::new(|_, _, _| ReticleClassification {
            label: ReticleClass::None,
            confidence: 0.9,
            probs: [0.9, 0.04, 0.03, 0.03],
        }),
    };

    let cfg = CoastalFishingConfig {
        max_catches: 1,
        ..CoastalFishingConfig::default()
    };
    let mut rt_cfg = CoastalRuntimeConfig::from_coastal_config(&cfg);
    rt_cfg.pitch.steps = pitch_steps;
    rt_cfg.pitch.step_delay_ms = pitch_step_delay_ms;
    rt_cfg.pitch.settle_ms = pitch_settle_ms;
    rt_cfg.max_patrol_ticks = Some(1);
    rt_cfg.save_safety_diagnostics = false;

    let summary = run_coastal_fishing_with_backend(
        &cfg,
        &ctx,
        &mut backend,
        CalibrationStore::memory_only(),
        &rt_cfg,
    )
    .expect("pitch causal anchor run succeeds");

    let first_fresh_after = source
        .fresh_after_calls
        .lock()
        .unwrap()
        .first()
        .copied()
        .expect("pitch_to_top_down must use capture_fresh_after for initial OceanSide frame");
    assert!(
        first_fresh_after >= expected_min_settled_at,
        "initial OceanSide capture_fresh_after ({first_fresh_after:?}) must be >= pitch_done_at + settle ({expected_min_settled_at:?})"
    );
    assert_eq!(
        source.wait_seq_calls.load(Ordering::SeqCst),
        0,
        "startup pitch_to_top_down must not fall back to wait_frame_after_seq"
    );
    assert_eq!(
        summary.ocean_side,
        Some(OceanSide::Left),
        "initial OceanSide must reflect causal post-pitch frame (Left), not buffered mid-pitch frame (Right)"
    );
    assert_walk_only_no_right_sprint_and_zero_move_abs(&input.recorded());
}

/// PR-9 (Group 5): During `execute_coastal_sidestep`, a purely low-texture `Unmeasurable` (`None`)
/// forward probe MUST NOT be treated as a confirmed `Stalled` obstruction to blindly escalate into
/// a 180° turnaround; sidestep must stay bounded and resume patrol without flipping `OceanSide`.
#[test]
fn followup_sidestep_low_texture_unmeasurable_forward_probe_avoids_blind_turnaround() {
    let tmp = make_temp_dir("followup_sidestep_unmeasurable");
    let clock = Arc::new(MockClock::new());
    let stop = Arc::new(StopSignal::new());
    let input = make_mock_input();

    let inp_f = Arc::clone(&input);
    let frames = ReactiveFrameSource::new(
        Arc::clone(&clock),
        Arc::clone(&stop),
        Duration::from_millis(25),
        move |_seq| {
            let rec = inp_f.recorded();
            // Count completed walk pulses:
            // - First 2 patrol forward walk pulses return identical textured frames (0 px shift ->
            //   2 confirmed `Stalled` observations -> enters `CoastalPhase::Sidestep`).
            // - Once sidestep begins (inland `MoveRight` key pressed), return uniform low-texture
            //   sand so `measure_coastal_ground_shift_px` returns `None` (`Unmeasurable`) on the
            //   forward probes!
            let entered_sidestep = rec.iter().any(|r| match r {
                RecordedInput::Action(InputAction::KeyDown(LogicalKey::MoveRight)) => true,
                RecordedInput::SetHeldDiff { keys_down, .. } => {
                    keys_down.contains(&LogicalKey::MoveRight)
                }
                _ => false,
            });
            let mut img = if entered_sidestep {
                BgrImage::filled(REF_WIDTH, REF_HEIGHT, [135, 145, 155]).unwrap()
            } else {
                textured_coastal_scene(0, 0)
            };
            draw_tool_tab(&mut img);
            draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
            img
        },
    );

    let (ctx, _diag) = make_ctx(
        frames,
        Arc::clone(&input),
        Arc::clone(&stop),
        Arc::clone(&clock),
        tmp.0.clone(),
    );

    let seg_left = make_straight_ocean_seg(OceanSide::Left);
    let mut backend = MockCoastalBackend {
        seg_fn: Box::new(move |_| seg_left.clone()),
        fish_fn: Box::new(|_, _| Vec::new()),
        reticle_fn: Box::new(|_, _, _| ReticleClassification {
            label: ReticleClass::None,
            confidence: 0.9,
            probs: [0.9, 0.04, 0.03, 0.03],
        }),
    };

    let cfg = CoastalFishingConfig {
        max_catches: 1,
        ..CoastalFishingConfig::default()
    };
    let mut rt_cfg = CoastalRuntimeConfig::from_coastal_config(&cfg);
    rt_cfg.pitch.steps = 1;
    rt_cfg.pitch.step_delay_ms = 0;
    rt_cfg.pitch.settle_ms = 0;
    rt_cfg.patrol.stall_confirm_ticks = 2;
    rt_cfg.patrol.sidestep_max_steps = 2;
    rt_cfg.patrol.sidestep_pulse_ms = 80;
    rt_cfg.patrol.walk_pulse_ms = 80;
    rt_cfg.patrol.pivot_settle_ms = 20;
    rt_cfg.move_settle_ms = 20;
    rt_cfg.max_patrol_ticks = Some(4);
    rt_cfg.save_safety_diagnostics = false;

    let summary = run_coastal_fishing_with_backend(
        &cfg,
        &ctx,
        &mut backend,
        CalibrationStore::memory_only(),
        &rt_cfg,
    )
    .expect("low-texture sidestep run succeeds");

    assert_eq!(
        summary.sidesteps, 1,
        "2 confirmed textured patrol stalls must trigger 1 bounded sidestep"
    );
    assert!(
        summary.phases_visited.contains(&CoastalPhase::Sidestep),
        "CoastalPhase::Sidestep must be visited"
    );
    assert_eq!(
        summary.turnarounds, 0,
        "purely low-texture Unmeasurable forward probe must NOT trigger a 180° turnaround"
    );
    assert!(
        !summary.phases_visited.contains(&CoastalPhase::Turnaround),
        "CoastalPhase::Turnaround must NOT be entered when forward probes were only Unmeasurable"
    );
    assert_eq!(
        summary.ocean_side,
        Some(OceanSide::Left),
        "OceanSide must remain Left without blind flip"
    );
    assert_walk_only_no_right_sprint_and_zero_move_abs(&input.recorded());
}

/// PR-9 (Astra R1-4): Under a valid unbounded-time config (`max_catches: 1, max_duration_min: 0,
/// no_catch_timeout_min: 0`, NO artificial `max_patrol_ticks` cap), entering sidestep via 2
/// confirmed textured stalls and then being permanently blocked on low-texture frames (`Unmeasurable`)
/// with valid straight coast segmentation and empty fishes MUST terminate within a bounded recovery
/// budget via `RuntimeError::SafetyStop` (never looping infinitely and never blindly executing a
/// 180° turnaround).
#[test]
fn pr9_r1_4_persistent_low_texture_after_unconfirmed_sidestep_exits_within_bounded_budget() {
    let tmp = make_temp_dir("pr9_r1_4_unmeasurable_budget");
    let clock = Arc::new(MockClock::new());
    let stop = Arc::new(StopSignal::new());
    let input = make_mock_input();

    let inp_f = Arc::clone(&input);
    let frames = ReactiveFrameSource::new(
        Arc::clone(&clock),
        Arc::clone(&stop),
        Duration::from_millis(25),
        move |_seq| {
            let rec = inp_f.recorded();
            let entered_sidestep = rec.iter().any(|r| match r {
                RecordedInput::Action(InputAction::KeyDown(LogicalKey::MoveRight)) => true,
                RecordedInput::SetHeldDiff { keys_down, .. } => {
                    keys_down.contains(&LogicalKey::MoveRight)
                }
                _ => false,
            });
            let mut img = if entered_sidestep {
                // Permanently blocked on uniform low-texture sand after sidestep begins.
                BgrImage::filled(REF_WIDTH, REF_HEIGHT, [135, 145, 155]).unwrap()
            } else {
                textured_coastal_scene(0, 0)
            };
            draw_tool_tab(&mut img);
            draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
            img
        },
    );

    let (ctx, _diag) = make_ctx(
        frames,
        Arc::clone(&input),
        Arc::clone(&stop),
        Arc::clone(&clock),
        tmp.0.clone(),
    );

    let seg_calls = Arc::new(AtomicU64::new(0));
    let seg_calls_c = Arc::clone(&seg_calls);
    let seg_left = make_straight_ocean_seg(OceanSide::Left);
    let mut backend = MockCoastalBackend {
        seg_fn: Box::new(move |_| {
            seg_calls_c.fetch_add(1, Ordering::SeqCst);
            seg_left.clone()
        }),
        fish_fn: Box::new(|_, _| Vec::new()),
        reticle_fn: Box::new(|_, _, _| ReticleClassification {
            label: ReticleClass::None,
            confidence: 0.9,
            probs: [0.9, 0.04, 0.03, 0.03],
        }),
    };

    // Exact Astra R1-4 counterexample config: only `max_catches: 1` active, NO time limit,
    // NO artificial `max_patrol_ticks` cap.
    let cfg = CoastalFishingConfig {
        max_catches: 1,
        max_duration_min: 0,
        no_catch_timeout_min: 0,
        ..CoastalFishingConfig::default()
    };
    let mut rt_cfg = CoastalRuntimeConfig::from_coastal_config(&cfg);
    rt_cfg.pitch.steps = 1;
    rt_cfg.pitch.step_delay_ms = 0;
    rt_cfg.pitch.settle_ms = 0;
    rt_cfg.patrol.stall_confirm_ticks = 2;
    rt_cfg.patrol.sidestep_max_steps = 2;
    rt_cfg.patrol.sidestep_pulse_ms = 80;
    rt_cfg.patrol.walk_pulse_ms = 80;
    rt_cfg.patrol.pivot_settle_ms = 20;
    rt_cfg.patrol.post_sidestep_unmeasurable_reframe_ticks = 3;
    rt_cfg.patrol.max_unmeasurable_reframe_attempts = 2;
    rt_cfg.move_settle_ms = 20;
    rt_cfg.max_patrol_ticks = None;
    rt_cfg.save_safety_diagnostics = false;

    let err = run_coastal_fishing_with_backend(
        &cfg,
        &ctx,
        &mut backend,
        CalibrationStore::memory_only(),
        &rt_cfg,
    )
    .expect_err("persistent low-texture deadlock after unconfirmed sidestep must exit via SafetyStop");

    assert!(
        matches!(err, RuntimeError::SafetyStop { ref code, .. } if code == "coastal_unmeasurable_recovery_exhausted"),
        "expected SafetyStop(coastal_unmeasurable_recovery_exhausted), got {err:?}"
    );
    let total_segs = seg_calls.load(Ordering::SeqCst);
    assert!(
        total_segs <= 30,
        "bounded recovery must terminate promptly instead of patrolling infinitely (seg_calls={total_segs})"
    );
    let recorded = input.recorded();
    let total_yaw_abs: i32 = recorded
        .iter()
        .filter_map(|r| match r {
            RecordedInput::Action(InputAction::MoveRel3d { dx, .. }) if *dx != 0 => Some(dx.abs()),
            _ => None,
        })
        .sum();
    // Bounded reframes emit small SearchSweep nudges (2 reframes × <= 260 dx = <= 520 dx),
    // strictly below the 900 dx minimum of a 180° turnaround!
    assert!(
        total_yaw_abs > 0 && total_yaw_abs < crate::tasks::coastal::patrol::COASTAL_TURNAROUND_MIN_DX,
        "must execute bounded reframe yaw nudges without triggering a 180° turnaround (total_yaw_abs={total_yaw_abs})"
    );
    assert!(input.held_inputs().is_empty());
    assert_walk_only_no_right_sprint_and_zero_move_abs(&recorded);
}

/// PR-9 (Astra R2-2): After an `Unconfirmed` sidestep, an isolated single `Stalled` observation
/// interleaved between `Unmeasurable` frames (`Unmeasurable -> Unmeasurable -> Stalled ->
/// Unmeasurable -> ...`) MUST NOT clear `post_sidestep_unmeasurable_watch` or its recovery budget.
/// Under `max_catches: 1, max_duration_min: 0, no_catch_timeout_min: 0` with `max_patrol_ticks = None`,
/// coastal patrol must still exhaust its bounded low-texture budget and exit via `SafetyStop`.
#[test]
fn pr9_r2_2_isolated_stalled_frame_does_not_clear_post_sidestep_unmeasurable_guard() {
    let tmp = make_temp_dir("pr9_r2_2_isolated_stall");
    let clock = Arc::new(MockClock::new());
    let stop = Arc::new(StopSignal::new());
    let input = make_mock_input();

    // Unit-level state-machine check of exact Astra R2-2 sequence:
    // `Unmeasurable -> Unmeasurable -> Stalled -> Unmeasurable -> ...`
    {
        let mut cfg = CoastalPatrolConfig::default();
        cfg.stall_confirm_ticks = 2;
        cfg.post_sidestep_unmeasurable_reframe_ticks = 3;
        cfg.max_unmeasurable_reframe_attempts = 2;
        let mut ctrl = CoastalPatrolController::new(cfg);
        let seg = make_straight_ocean_seg(OceanSide::Left);
        let mut noop = NoOpPierBypassPolicy;
        let plan = ctrl.plan_frame(&seg, &mut noop).expect("initial plan");
        ctrl.note_sidestep_unconfirmed();

        let fwd = [LogicalKey::MoveForward];
        // 2 unmeasurable + 1 isolated stall (streak=1 < 2) + 1 unmeasurable -> reaches 3 -> reframe #1!
        assert_eq!(ctrl.observe_walk_motion(&fwd, None), MotionAssessment::Unmeasurable);
        assert!(matches!(ctrl.decide_command(&plan), CoastalPatrolCommand::Walk { .. }));
        assert_eq!(ctrl.observe_walk_motion(&fwd, None), MotionAssessment::Unmeasurable);
        assert!(matches!(ctrl.decide_command(&plan), CoastalPatrolCommand::Walk { .. }));
        assert!(matches!(
            ctrl.observe_walk_motion(&fwd, Some((0.0, 0.0))),
            MotionAssessment::Stalled { .. }
        ));
        assert!(matches!(ctrl.decide_command(&plan), CoastalPatrolCommand::Walk { .. }));
        assert_eq!(ctrl.observe_walk_motion(&fwd, None), MotionAssessment::Unmeasurable);
        assert!(
            matches!(ctrl.decide_command(&plan), CoastalPatrolCommand::SearchSweep { .. }),
            "R2-2: isolated single Stalled must NOT reset post-sidestep unmeasurable counter; 3rd Unmeasurable must trigger reframe #1"
        );
    }

    // End-to-end runner test under exact Astra R2-2 config (`max_catches: 1, max_duration_min: 0,
    // no_catch_timeout_min: 0, max_patrol_ticks: None`):
    // - First 2 patrol walks: textured static scene -> 2 Stalled -> enters Sidestep.
    // - During Sidestep: uniform low-texture frames -> `Unconfirmed`.
    // - After Sidestep: 2 Unmeasurable walks, then 1 isolated textured static pair (1 Stalled),
    //   then continuous low-texture Unmeasurable walks -> MUST terminate via SafetyStop (not loop).
    let inp_f = Arc::clone(&input);
    let post_sidestep_walks = Arc::new(AtomicU64::new(0));
    let last_recorded_len = Arc::new(AtomicU64::new(0));
    let walks_c = Arc::clone(&post_sidestep_walks);
    let last_len_c = Arc::clone(&last_recorded_len);

    let frames = ReactiveFrameSource::new(
        Arc::clone(&clock),
        Arc::clone(&stop),
        Duration::from_millis(25),
        move |_seq| {
            let rec = inp_f.recorded();
            let sidestep_idx = rec.iter().position(|r| match r {
                RecordedInput::Action(InputAction::KeyDown(LogicalKey::MoveRight)) => true,
                RecordedInput::SetHeldDiff { keys_down, .. } => {
                    keys_down.contains(&LogicalKey::MoveRight)
                }
                _ => false,
            });
            let mut img = if let Some(s_idx) = sidestep_idx {
                // Count MoveForward releases after sidestep finished (sidestep has 2 steps ->
                // 2 MoveForward key-ups inside sidestep, subsequent ones are patrol walks).
                let fwd_ups = rec[s_idx..]
                    .iter()
                    .filter(|r| match r {
                        RecordedInput::Action(InputAction::KeyUp(LogicalKey::MoveForward)) => true,
                        RecordedInput::SetHeldDiff { keys_up, .. } => {
                            keys_up.contains(&LogicalKey::MoveForward)
                        }
                        _ => false,
                    })
                    .count() as u64;
                let prev_len = last_len_c.swap(rec.len() as u64, Ordering::SeqCst);
                if rec.len() as u64 > prev_len && fwd_ups >= 2 {
                    walks_c.store(fwd_ups - 2, Ordering::SeqCst);
                }
                let post_walks = walks_c.load(Ordering::SeqCst);
                // On post-sidestep patrol walk #3 (after 2 Unmeasurable walks), serve identical
                // textured frames across the walk pulse to inject an isolated single `Stalled`,
                // then return to continuous uniform low-texture frames.
                if post_walks == 2 || post_walks == 3 {
                    // Only serve textured scene during the 3rd patrol walk (pre + post frame).
                    let fwd_downs = rec[s_idx..]
                        .iter()
                        .filter(|r| match r {
                            RecordedInput::Action(InputAction::KeyDown(LogicalKey::MoveForward)) => {
                                true
                            }
                            RecordedInput::SetHeldDiff { keys_down, .. } => {
                                keys_down.contains(&LogicalKey::MoveForward)
                            }
                            _ => false,
                        })
                        .count() as u64;
                    if (post_walks == 2 && fwd_downs >= 5) || (post_walks == 3 && fwd_downs == 5) {
                        textured_coastal_scene(0, 0)
                    } else {
                        BgrImage::filled(REF_WIDTH, REF_HEIGHT, [135, 145, 155]).unwrap()
                    }
                } else {
                    BgrImage::filled(REF_WIDTH, REF_HEIGHT, [135, 145, 155]).unwrap()
                }
            } else {
                textured_coastal_scene(0, 0)
            };
            draw_tool_tab(&mut img);
            draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
            img
        },
    );

    let (ctx, _diag) = make_ctx(
        frames,
        Arc::clone(&input),
        Arc::clone(&stop),
        Arc::clone(&clock),
        tmp.0.clone(),
    );

    let seg_calls = Arc::new(AtomicU64::new(0));
    let seg_calls_c = Arc::clone(&seg_calls);
    let seg_left = make_straight_ocean_seg(OceanSide::Left);
    let mut backend = MockCoastalBackend {
        seg_fn: Box::new(move |_| {
            seg_calls_c.fetch_add(1, Ordering::SeqCst);
            seg_left.clone()
        }),
        fish_fn: Box::new(|_, _| Vec::new()),
        reticle_fn: Box::new(|_, _, _| ReticleClassification {
            label: ReticleClass::None,
            confidence: 0.9,
            probs: [0.9, 0.04, 0.03, 0.03],
        }),
    };

    let cfg = CoastalFishingConfig {
        max_catches: 1,
        max_duration_min: 0,
        no_catch_timeout_min: 0,
        ..CoastalFishingConfig::default()
    };
    let mut rt_cfg = CoastalRuntimeConfig::from_coastal_config(&cfg);
    rt_cfg.pitch.steps = 1;
    rt_cfg.pitch.step_delay_ms = 0;
    rt_cfg.pitch.settle_ms = 0;
    rt_cfg.patrol.stall_confirm_ticks = 2;
    rt_cfg.patrol.sidestep_max_steps = 2;
    rt_cfg.patrol.sidestep_pulse_ms = 80;
    rt_cfg.patrol.walk_pulse_ms = 80;
    rt_cfg.patrol.pivot_settle_ms = 20;
    rt_cfg.patrol.post_sidestep_unmeasurable_reframe_ticks = 3;
    rt_cfg.patrol.max_unmeasurable_reframe_attempts = 2;
    rt_cfg.move_settle_ms = 20;
    rt_cfg.max_patrol_ticks = None;
    rt_cfg.save_safety_diagnostics = false;

    let err = run_coastal_fishing_with_backend(
        &cfg,
        &ctx,
        &mut backend,
        CalibrationStore::memory_only(),
        &rt_cfg,
    )
    .expect_err("R2-2: isolated Stalled between Unmeasurable frames must still exit via SafetyStop");

    assert!(
        matches!(err, RuntimeError::SafetyStop { ref code, .. } if code == "coastal_unmeasurable_recovery_exhausted"),
        "expected SafetyStop(coastal_unmeasurable_recovery_exhausted), got {err:?}"
    );
    assert!(
        seg_calls.load(Ordering::SeqCst) <= 35,
        "R2-2: bounded recovery must terminate promptly instead of looping"
    );
    assert!(input.held_inputs().is_empty());
    assert_walk_only_no_right_sprint_and_zero_move_abs(&input.recorded());
}

#[test]
fn pr14_coastal_turnaround_budget_6000_and_seaward_direction() {
    assert_eq!(
        COASTAL_TURNAROUND_MAX_DX, 6_000,
        "coastal turnaround max yaw budget must be 6000 to avoid 3800 exhaustion"
    );
    let ctrl = CoastalPatrolController::new(CoastalPatrolConfig::default());
    assert_eq!(ctrl.config().turnaround_max_dx, 6_000);

    match ctrl.make_turnaround_command(OceanSide::Left) {
        CoastalPatrolCommand::Turnaround {
            turn_sign,
            max_total_dx,
            ..
        } => {
            assert_eq!(
                turn_sign,
                OceanSide::Left.seaward_sign(),
                "Left ocean must sweep seaward (-1) across open ocean"
            );
            assert_eq!(turn_sign, -1);
            assert_eq!(max_total_dx, 6_000);
        }
        other => panic!("expected Turnaround, got {other:?}"),
    }

    match ctrl.make_turnaround_command(OceanSide::Right) {
        CoastalPatrolCommand::Turnaround {
            turn_sign,
            max_total_dx,
            ..
        } => {
            assert_eq!(
                turn_sign,
                OceanSide::Right.seaward_sign(),
                "Right ocean must sweep seaward (+1) across open ocean"
            );
            assert_eq!(turn_sign, 1);
            assert_eq!(max_total_dx, 6_000);
        }
        other => panic!("expected Turnaround, got {other:?}"),
    }
}

#[test]
fn pr14_coastal_aim_sets_inland_cancel_pull_dx_for_right_ocean() {
    // Verify that CoastalPhase::Aim configures `cancel_pull_dx = ocean_side.inland_sign() * 240`
    // (-240 when ocean is on the Right) so cancelled coastal casts pull shoreward onto dry sand.
    let tmp = make_temp_dir("pr14_coastal_cancel_pull_dx");
    let clock = Arc::new(MockClock::new());
    let stop = Arc::new(StopSignal::new());
    let input = make_mock_input();

    let frames = ReactiveFrameSource::new(
        Arc::clone(&clock),
        Arc::clone(&stop),
        Duration::from_millis(32),
        move |_seq| {
            let mut img = textured_coastal_scene(0, 0);
            draw_tool_tab(&mut img);
            draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
            img
        },
    );
    let (ctx, _diag) = make_ctx(
        frames,
        Arc::clone(&input),
        Arc::clone(&stop),
        Arc::clone(&clock),
        tmp.0.clone(),
    );

    let right_seg = make_straight_ocean_seg(OceanSide::Right);
    let fish = make_fish(940.0, 360.0, 0.90, false);
    let mut backend = MockCoastalBackend {
        seg_fn: Box::new(move |_| right_seg.clone()),
        fish_fn: Box::new(move |_, _| vec![fish.clone()]),
        reticle_fn: Box::new(|_, _, _| ReticleClassification {
            label: ReticleClass::None,
            confidence: 0.95,
            probs: [0.95, 0.02, 0.02, 0.01],
        }),
    };

    let cfg = CoastalFishingConfig {
        max_catches: 1,
        no_catch_timeout_min: 5,
        ..CoastalFishingConfig::default()
    };
    let mut rt_cfg = CoastalRuntimeConfig::from_coastal_config(&cfg);
    rt_cfg.pitch.steps = 1;
    rt_cfg.pitch.step_delay_ms = 0;
    rt_cfg.pitch.settle_ms = 0;
    rt_cfg.max_approach_pulses = 0;
    rt_cfg.cast.missing_cancel_streak = 2;
    rt_cfg.cast.initial_appear_wait_ms = 10;
    rt_cfg.cast.step_settle_ms = 10;
    rt_cfg.cast.water_cancel_settle_ms = 30;
    rt_cfg.max_patrol_ticks = Some(1);

    let summary = run_coastal_fishing_with_backend(
        &cfg,
        &ctx,
        &mut backend,
        CalibrationStore::memory_only(),
        &rt_cfg,
    )
    .expect("cancelled coastal aim must exit cleanly");

    assert_eq!(summary.ocean_side, Some(OceanSide::Right));
    assert!(summary.phases_visited.contains(&CoastalPhase::Aim));
    let recorded = input.recorded();
    let shoreward_pulls = recorded
        .iter()
        .filter(|ev| {
            matches!(
                ev,
                RecordedInput::Action(InputAction::MoveRel3d { dx: -240, dy: 240 })
            )
        })
        .count();
    assert_eq!(
        shoreward_pulls, 5,
        "Right-ocean coastal cancel must emit 5 shoreward (-240, 240) cancel pull moves"
    );
    assert_walk_only_no_right_sprint_and_zero_move_abs(&recorded);
}

#[test]
fn pr14_r1_dual_fish_school_never_ping_pongs_in_transition_zone_or_vetoes_solid_release() {
    use crate::tasks::coastal::runner::CoastalAimVisionProvider;
    use crate::tasks::fishing::calibration::{AdaptiveFlickTracker, DEFAULT_PX_PER_MICKEY};
    use crate::tasks::fishing::cast::{
        flick_cast_with_provider, FlickCastConfig, FlickCastOutcome,
    };
    use crate::tasks::fishing::guard::{FishingStopGuard, FishingStopPolicy};
    use crate::tasks::fishing::vision::FishingVisionBundle;

    // Two same-quality coastal fish 80 px apart (`80 > FISH_EXCLUDE_ELLIPSE_RY (54)` and
    // `80 <= COASTAL_AIM_TRACK_SNAP_RADIUS_PX (150)`):
    //   Fish A (target): (920, 340)
    //   Fish B (neighbor): (920, 420)
    let fish_a = make_fish(920.0, 340.0, 0.92, false);
    let fish_b = make_fish(920.0, 420.0, 0.90, false);
    let right_seg = make_straight_ocean_seg(OceanSide::Right);
    let bundle = FishingVisionBundle::new().expect("load embedded fishing vision bundle");

    // -----------------------------------------------------------------------
    // Path A: Reticle starts far -> first_snap locks Fish A (`first_snap = false`) ->
    // enters the 29..54 px self-occlusion transition zone above Fish A at (920, 300)
    // (hiding Fish A inside 78×54 while Fish B at (920, 420) stays visible 120 px away
    // from reticle and 80 px from anchor_xy) -> converges onto Fish A (920, 340) and
    // releases `CastReleased` with ZERO A <-> B ping-pong!
    // -----------------------------------------------------------------------
    {
        let tmp = make_temp_dir("pr14_r1_dual_fish_transition");
        let clock = Arc::new(MockClock::new());
        let stop = Arc::new(StopSignal::new());
        let input = make_mock_input();
        let reticle_pos = Arc::new(Mutex::new((760.0_f64, 300.0_f64)));
        let rpos_frame = Arc::clone(&reticle_pos);
        let applied_moves = Arc::new(Mutex::new(0usize));
        let input_frame = Arc::clone(&input);
        let entered_transition = Arc::new(AtomicBool::new(false));
        let entered_transition_f = Arc::clone(&entered_transition);
        let move_history = Arc::new(Mutex::new(Vec::<(i32, i32)>::new()));
        let move_hist_f = Arc::clone(&move_history);

        let frames = ReactiveFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&stop),
            Duration::from_millis(32),
            move |_seq| {
                let rec = input_frame.recorded();
                let mut seen = applied_moves.lock().unwrap();
                let mut pos = rpos_frame.lock().unwrap();
                for item in rec.iter().skip(*seen) {
                    if let RecordedInput::Action(InputAction::MoveRel3d { dx, dy }) = item {
                        move_hist_f.lock().unwrap().push((*dx, *dy));
                        if !entered_transition_f.load(Ordering::SeqCst) {
                            // Step 1: place reticle in the 29..54 px self-occlusion transition
                            // zone above Fish A: (920, 300) is 40 px from Fish A (<= 54 masked,
                            // > 28 tolerance) while Fish B (920, 420) is 120 px away (unmasked!).
                            *pos = (920.0, 300.0);
                            entered_transition_f.store(true, Ordering::SeqCst);
                        } else {
                            pos.0 = (pos.0 + f64::from(*dx) * DEFAULT_PX_PER_MICKEY)
                                .clamp(160.0, 1120.0);
                            pos.1 = (pos.1 + f64::from(*dy) * DEFAULT_PX_PER_MICKEY)
                                .clamp(120.0, 600.0);
                        }
                    }
                }
                *seen = rec.len();

                let mut img = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [95, 72, 32]).unwrap();
                if input_frame.held_inputs().left_mouse {
                    // `detect_cast_reticle_template_with_hint` returns `cy + 8` as `center.y`;
                    // offset draw center by -8 so detected center lands on exact `pos`.
                    let draw_pt = RefPoint::new(
                        pos.0.round() as u32,
                        (pos.1.round() as u32).saturating_sub(8),
                    );
                    draw_reticle_template(&mut img, draw_pt);
                } else {
                    draw_tool_tab(&mut img);
                    draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                }
                img
            },
        );
        let (ctx, _diag) = make_ctx(
            frames,
            Arc::clone(&input),
            Arc::clone(&stop),
            Arc::clone(&clock),
            tmp.0.clone(),
        );

        let seg_a = right_seg.clone();
        let fa = fish_a.clone();
        let fb = fish_b.clone();
        let mut backend = MockCoastalBackend {
            seg_fn: Box::new(move |_| seg_a.clone()),
            // Respect `hud_mask` just like real `run_fish_det_with_lighting_norm` so Fish A
            // actually gets masked when covered by reticle's 78×54 ellipse while Fish B remains!
            fish_fn: Box::new(move |_, opts| {
                [fa.clone(), fb.clone()]
                    .into_iter()
                    .filter(|f| {
                        opts.hud_mask.is_none_or(|m| {
                            let idx = (f.cy.round() as usize) * (REF_WIDTH as usize)
                                + (f.cx.round() as usize);
                            m.get(idx).copied().unwrap_or(0) == 0
                        })
                    })
                    .collect()
            }),
            reticle_fn: Box::new(|_, cx, cy| {
                // Solid when within 26 px of either Fish A (920, 340) or Fish B (920, 420);
                // Miss (conf 0.95 >= 0.50 veto) in the transition zone (920, 300).
                let da = (f64::from(cx) - 920.0).hypot(f64::from(cy) - 340.0);
                let db = (f64::from(cx) - 920.0).hypot(f64::from(cy) - 420.0);
                if da <= 26.0 || db <= 26.0 {
                    ReticleClassification {
                        label: ReticleClass::Solid,
                        confidence: 0.95,
                        probs: [0.01, 0.02, 0.95, 0.02],
                    }
                } else {
                    ReticleClassification {
                        label: ReticleClass::Miss,
                        confidence: 0.95,
                        probs: [0.01, 0.95, 0.02, 0.02],
                    }
                }
            }),
        };

        let mut provider = CoastalAimVisionProvider {
            backend: &mut backend,
            min_fish_confidence: 0.36,
            target_quality: TargetFishQuality::All,
            target_is_gold: false,
            first_snap: true,
            known_lighting: None,
            last_tracked_xy: None,
        };
        let mut guard = FishingStopGuard::new(
            FishingStopPolicy {
                save_safety_diagnostics: false,
                ..Default::default()
            },
            clock.now(),
        );
        let mut tracker = AdaptiveFlickTracker::new(CalibrationStore::memory_only());
        let cfg = FlickCastConfig {
            target: RefPoint::new(920, 340),
            tolerance_px: 28.0,
            max_steps: 12,
            initial_appear_wait_ms: 20,
            step_settle_ms: 20,
            ..Default::default()
        };

        let outcome = flick_cast_with_provider(
            &ctx,
            &bundle.fishing,
            &bundle.stamina,
            &mut guard,
            &mut provider,
            &mut tracker,
            &cfg,
        )
        .expect("dual-fish transition-zone aim must succeed");

        assert!(
            entered_transition.load(Ordering::SeqCst),
            "test must exercise the 29..54 px self-occlusion transition zone above Fish A"
        );
        match outcome {
            FlickCastOutcome::CastReleased { drop_xy, steps, .. } => {
                let err_a = (f64::from(drop_xy.x) - 920.0).hypot(f64::from(drop_xy.y) - 340.0);
                let err_b = (f64::from(drop_xy.x) - 920.0).hypot(f64::from(drop_xy.y) - 420.0);
                assert!(
                    err_a <= 28.0 && err_a < err_b,
                    "must release on Fish A (920,340) instead of hijacking to Fish B (920,420); got drop={drop_xy:?} (err_a={err_a:.1}, err_b={err_b:.1})"
                );
                assert!(
                    steps <= 3,
                    "must converge cleanly without A <-> B ping-pong (steps={steps}, moves={:?})",
                    *move_history.lock().unwrap()
                );
            }
            other => panic!("expected CastReleased on Fish A, got {other:?}"),
        }
        assert_walk_only_no_right_sprint_and_zero_move_abs(&input.recorded());
    }

    // -----------------------------------------------------------------------
    // Path B: Direct `Solid` lock on Fish A (920, 340) on frame 0 while `first_snap == true`
    // and Fish B sits 80 px away at (920, 420). `cast.rs`'s `locked_solid_on_target` guard
    // MUST skip `provider.track_target` and release immediately in 0 steering steps without
    // hijacking `target_xy` to Fish B or vetoing `Solid`!
    // -----------------------------------------------------------------------
    {
        let tmp = make_temp_dir("pr14_r1_dual_fish_direct_solid");
        let clock = Arc::new(MockClock::new());
        let stop = Arc::new(StopSignal::new());
        let input = make_mock_input();
        let input_frame = Arc::clone(&input);

        let frames = ReactiveFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&stop),
            Duration::from_millis(32),
            move |_seq| {
                let mut img = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [95, 72, 32]).unwrap();
                if input_frame.held_inputs().left_mouse {
                    draw_reticle_template(&mut img, RefPoint::new(920, 332));
                } else {
                    draw_tool_tab(&mut img);
                    draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                }
                img
            },
        );
        let (ctx, _diag) = make_ctx(
            frames,
            Arc::clone(&input),
            Arc::clone(&stop),
            Arc::clone(&clock),
            tmp.0.clone(),
        );

        let seg_b = right_seg;
        let fa = fish_a;
        let fb = fish_b;
        let track_fish_calls = Arc::new(AtomicUsize::new(0));
        let track_fish_calls_c = Arc::clone(&track_fish_calls);
        let mut backend = MockCoastalBackend {
            seg_fn: Box::new(move |_| seg_b.clone()),
            fish_fn: Box::new(move |_, opts| {
                track_fish_calls_c.fetch_add(1, Ordering::SeqCst);
                [fa.clone(), fb.clone()]
                    .into_iter()
                    .filter(|f| {
                        opts.hud_mask.is_none_or(|m| {
                            let idx = (f.cy.round() as usize) * (REF_WIDTH as usize)
                                + (f.cx.round() as usize);
                            m.get(idx).copied().unwrap_or(0) == 0
                        })
                    })
                    .collect()
            }),
            reticle_fn: Box::new(|_, _, _| ReticleClassification {
                label: ReticleClass::Solid,
                confidence: 0.95,
                probs: [0.01, 0.02, 0.95, 0.02],
            }),
        };

        let mut provider = CoastalAimVisionProvider {
            backend: &mut backend,
            min_fish_confidence: 0.36,
            target_quality: TargetFishQuality::All,
            target_is_gold: false,
            first_snap: true,
            known_lighting: None,
            last_tracked_xy: None,
        };
        let mut guard = FishingStopGuard::new(
            FishingStopPolicy {
                save_safety_diagnostics: false,
                ..Default::default()
            },
            clock.now(),
        );
        let mut tracker = AdaptiveFlickTracker::new(CalibrationStore::memory_only());
        let cfg = FlickCastConfig {
            target: RefPoint::new(920, 340),
            tolerance_px: 28.0,
            max_steps: 12,
            initial_appear_wait_ms: 20,
            step_settle_ms: 20,
            ..Default::default()
        };

        let outcome = flick_cast_with_provider(
            &ctx,
            &bundle.fishing,
            &bundle.stamina,
            &mut guard,
            &mut provider,
            &mut tracker,
            &cfg,
        )
        .expect("direct Solid lock on Fish A must release immediately");

        match outcome {
            FlickCastOutcome::CastReleased { drop_xy, steps, .. } => {
                let err_a = (f64::from(drop_xy.x) - 920.0).hypot(f64::from(drop_xy.y) - 340.0);
                assert!(
                    err_a <= 28.0,
                    "must release on Fish A (920,340), got drop={drop_xy:?} (err_a={err_a:.1})"
                );
                assert_eq!(steps, 0, "direct Solid lock on target must release in 0 steps");
            }
            other => panic!("expected immediate CastReleased on Fish A, got {other:?}"),
        }
        assert_eq!(
            track_fish_calls.load(Ordering::SeqCst),
            0,
            "locked_solid_on_target must skip provider.track_target so locked Fish A cannot be hijacked to Fish B"
        );
        assert_walk_only_no_right_sprint_and_zero_move_abs(&input.recorded());
    }
}

#[test]
fn pr3_coastal_auto_eat_recovers_with_light_pitch_and_respects_disable() {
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

    let run_coastal_case = |auto_eat: bool| {
        let tmp = make_temp_dir("coastal_auto_eat");
        let clock = Arc::new(MockClock::new());
        let stop = Arc::new(StopSignal::new());
        let input = make_mock_input();
        let z_seen = Arc::new(AtomicBool::new(false));
        let anim_frames = Arc::new(AtomicUsize::new(0));
        let input_for_f = Arc::clone(&input);
        let z_seen_f = Arc::clone(&z_seen);
        let anim_f = Arc::clone(&anim_frames);
        let z_tpl_f = z_tpl.clone();
        let zero_tpl_f = zero_tpl.clone();

        let frames = ReactiveFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&stop),
            Duration::from_millis(25),
            move |seq| {
                if input_for_f.recorded().iter().any(|r| {
                    matches!(r, RecordedInput::Action(InputAction::KeyDown(LogicalKey::QuickFood)))
                }) {
                    z_seen_f.store(true, Ordering::SeqCst);
                }
                let mut img = textured_coastal_scene(0, 0);
                if !z_seen_f.load(Ordering::SeqCst) {
                    draw_tool_tab(&mut img);
                    draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                    if seq >= 3 {
                        for y in 0..zero_tpl_f.height() {
                            for x in 0..zero_tpl_f.width() {
                                if zero_tpl_f.pixel(x, y).unwrap_or(0) > 128 {
                                    img.set_pixel(
                                        HUNGER_ZERO_ROI.x + 12 + x,
                                        HUNGER_ZERO_ROI.y + 6 + y,
                                        [25, 130, 245],
                                    );
                                }
                            }
                        }
                        paste_bgr(&mut img, &z_tpl_f, 1081, 595);
                        fill_rect(&mut img, RefRect::new(1076, 560, 28, 28), [40, 180, 230]);
                    }
                } else if anim_f.fetch_add(1, Ordering::SeqCst) >= 2 {
                    draw_tool_tab(&mut img);
                    draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                }
                img
            },
        );
        let (ctx, _diag) = make_ctx(
            Arc::clone(&frames) as Arc<dyn FrameSource>,
            Arc::clone(&input),
            Arc::clone(&stop),
            Arc::clone(&clock),
            tmp.0.clone(),
        );

        let mut ocean_left = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
        fill_mask_rect(&mut ocean_left, 0, 0, 585, REF_HEIGHT);
        let seg_left = make_coastal_seg(ocean_left, vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize]);
        let mut backend = MockCoastalBackend {
            seg_fn: Box::new(move |_| seg_left.clone()),
            fish_fn: Box::new(|_, _| Vec::new()),
            reticle_fn: Box::new(|_, _, _| ReticleClassification {
                label: ReticleClass::None,
                confidence: 1.0,
                probs: [1.0, 0.0, 0.0, 0.0],
            }),
        };

        let cfg = CoastalFishingConfig {
            max_catches: 5,
            no_catch_timeout_min: 5,
            auto_eat,
            ..CoastalFishingConfig::default()
        };
        let mut rt_cfg = CoastalRuntimeConfig::from_coastal_config(&cfg);
        rt_cfg.pitch.steps = 1;
        rt_cfg.pitch.step_delay_ms = 0;
        rt_cfg.pitch.settle_ms = 0;
        rt_cfg.light_pitch.steps = 2;
        rt_cfg.light_pitch.step_delay_ms = 0;
        rt_cfg.light_pitch.settle_ms = 0;
        rt_cfg.auto_eat.poll_interval_ms = 50;
        rt_cfg.max_patrol_ticks = Some(2);
        rt_cfg.save_safety_diagnostics = false;

        let res = run_coastal_fishing_with_backend(
            &cfg,
            &ctx,
            &mut backend,
            CalibrationStore::memory_only(),
            &rt_cfg,
        );
        (res, input.recorded(), input.held_inputs())
    };

    // 1. `auto_eat: true`: recovers via short Z, runs lightweight 2-step pitch, finishes patrol cleanly.
    let (ok_res, ok_recs, ok_held) = run_coastal_case(true);
    let summary = ok_res.expect("coastal auto_eat=true must recover and resume patrol");
    assert_eq!(summary.core.stats.auto_eats, 1);
    assert!(ok_held.is_empty());
    assert_walk_only_no_right_sprint_and_zero_move_abs(&ok_recs);
    let z_presses = ok_recs
        .iter()
        .filter(|r| matches!(r, RecordedInput::Action(InputAction::KeyDown(LogicalKey::QuickFood))))
        .count();
    assert_eq!(z_presses, 1, "coastal auto_eat must emit exactly one Z short press");
    let downward_pitches = ok_recs
        .iter()
        .filter(|r| matches!(r, RecordedInput::Action(InputAction::MoveRel3d { dx: 0, dy }) if *dy > 0))
        .count();
    assert!(
        downward_pitches >= 3,
        "expected startup pitch (1) + post-eat light pitch (2), got {downward_pitches}"
    );

    // 2. `auto_eat: false`: preserves immediate SafetyStop with ZERO Z presses.
    let (off_res, off_recs, off_held) = run_coastal_case(false);
    let err = off_res.expect_err("coastal auto_eat=false must immediately SafetyStop");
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
fn pr3_r4_coastal_auto_eat_mid_return_completes_remaining_return_steps() {
    use crate::tasks::fishing::vision::HUNGER_ZERO_ROI;

    // Approach takes 2 MoveLeft steps off the coastline toward a fish; Aim cancels on Red reticle;
    // return step 1 (MoveRight #1) succeeds and pops pulse 2, then `zero_hunger` triggers before
    // return step 2 -> `auto_eat` recovers + light pitch -> next loop iteration MUST resume and
    // complete ONLY the 1 remaining MoveRight pulse (total MoveRight == 2, `summary.return_steps == 2`)
    // without losing the trace or double-reversing!
    let z_tpl = load_template_bgr_bytes(include_bytes!(
        "../../../../assets/templates/fishing/food_z_key.png"
    ))
    .unwrap();
    let zero_tpl = load_template_gray_bytes(include_bytes!(
        "../../../../assets/templates/fishing/food_zero_mask.png"
    ))
    .unwrap();

    let tmp = make_temp_dir("r4_coastal_return_after_eat");
    let clock = Arc::new(MockClock::new());
    let stop = Arc::new(StopSignal::new());
    let input = make_mock_input();

    let shift_x = Arc::new(Mutex::new(0i32));
    let shift_x_at_return_complete = Arc::new(Mutex::new(None::<i32>));
    let left_before_return = Arc::new(AtomicUsize::new(0));
    let left_seen = Arc::new(AtomicUsize::new(0));
    let right_seen = Arc::new(AtomicUsize::new(0));
    let z_seen = Arc::new(AtomicBool::new(false));
    let anim_frames = Arc::new(AtomicUsize::new(0));

    let inp_f = Arc::clone(&input);
    let sx_f = Arc::clone(&shift_x);
    let sx_ret_f = Arc::clone(&shift_x_at_return_complete);
    let l_before_f = Arc::clone(&left_before_return);
    let l_f = Arc::clone(&left_seen);
    let r_f = Arc::clone(&right_seen);
    let z_f = Arc::clone(&z_seen);
    let anim_f = Arc::clone(&anim_frames);

    let frames = ReactiveFrameSource::new(
        Arc::clone(&clock),
        Arc::clone(&stop),
        Duration::from_millis(25),
        move |_seq| {
            let recs = inp_f.recorded();
            let l = recorded_key_down_count(&recs, LogicalKey::MoveLeft);
            let r = recorded_key_down_count(&recs, LogicalKey::MoveRight);
            let z = recorded_key_down_count(&recs, LogicalKey::QuickFood);
            let prev_l = l_f.swap(l, Ordering::SeqCst);
            let prev_r = r_f.swap(r, Ordering::SeqCst);
            if l > prev_l {
                *sx_f.lock().unwrap() += ((l - prev_l) as i32) * 32;
                if r == 0 {
                    l_before_f.store(l, Ordering::SeqCst);
                }
            }
            if r > prev_r {
                *sx_f.lock().unwrap() -= ((r - prev_r) as i32) * 32;
                if r == 2 {
                    *sx_ret_f.lock().unwrap() = Some(*sx_f.lock().unwrap());
                }
            }
            if z > 0 {
                z_f.store(true, Ordering::SeqCst);
            }
            let sx = *sx_f.lock().unwrap();
            let mut img = textured_coastal_scene(sx, 0);
            if inp_f.held_inputs().left_mouse {
                draw_reticle_template(&mut img, RefPoint::new(420, 380));
            } else if z_f.load(Ordering::SeqCst) {
                if anim_f.fetch_add(1, Ordering::SeqCst) >= 2 {
                    draw_tool_tab(&mut img);
                    draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                }
            } else {
                draw_tool_tab(&mut img);
                draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                // Trigger `zero_hunger` right after return step #1 (MoveRight #1) completes!
                if r >= 1 {
                    for y in 0..zero_tpl.height() {
                        for x in 0..zero_tpl.width() {
                            if zero_tpl.pixel(x, y).unwrap_or(0) > 128 {
                                img.set_pixel(
                                    HUNGER_ZERO_ROI.x + 12 + x,
                                    HUNGER_ZERO_ROI.y + 6 + y,
                                    [25, 130, 245],
                                );
                            }
                        }
                    }
                    paste_bgr(&mut img, &z_tpl, 1081, 595);
                    fill_rect(&mut img, RefRect::new(1076, 560, 28, 28), [40, 180, 230]);
                }
            }
            img
        },
    );

    let (ctx, _diag) = make_ctx(
        Arc::clone(&frames) as Arc<dyn FrameSource>,
        Arc::clone(&input),
        Arc::clone(&stop),
        Arc::clone(&clock),
        tmp.0.clone(),
    );

    let sx_seg = Arc::clone(&shift_x);
    let sx_fish = Arc::clone(&shift_x);
    let r_b = Arc::clone(&right_seen);
    let mut backend = MockCoastalBackend {
        seg_fn: Box::new(move |_| {
            let sx = *sx_seg.lock().unwrap();
            // Ocean starts at x=420 (220 px left of player -> contour lane ~475, player off-shore
            // enough to require 2 Approach MoveLeft pulses of 32 px).
            let shore_x = (420 + sx).clamp(180, 560) as u32;
            let mut ocean = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
            fill_mask_rect(&mut ocean, 0, 0, shore_x, REF_HEIGHT);
            make_coastal_seg(ocean, vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize])
        }),
        fish_fn: Box::new(move |_, _| {
            if r_b.load(Ordering::SeqCst) == 0 {
                let sx = *sx_fish.lock().unwrap();
                vec![make_fish((390 + sx) as f64, 380.0, 0.92, false)]
            } else {
                Vec::new()
            }
        }),
        reticle_fn: Box::new(|_, _, _| ReticleClassification {
            label: ReticleClass::Red,
            confidence: 0.95,
            probs: [0.01, 0.02, 0.02, 0.95],
        }),
    };

    let cfg = CoastalFishingConfig {
        max_catches: 1,
        no_catch_timeout_min: 5,
        auto_eat: true,
        ..CoastalFishingConfig::default()
    };
    let mut rt_cfg = CoastalRuntimeConfig::from_coastal_config(&cfg);
    rt_cfg.pitch.steps = 1;
    rt_cfg.pitch.step_delay_ms = 0;
    rt_cfg.pitch.settle_ms = 0;
    rt_cfg.light_pitch.steps = 1;
    rt_cfg.light_pitch.step_delay_ms = 0;
    rt_cfg.light_pitch.settle_ms = 0;
    rt_cfg.max_approach_pulses = 2;
    rt_cfg.cast.initial_appear_wait_ms = 10;
    rt_cfg.cast.step_settle_ms = 10;
    rt_cfg.cast.max_steps = 1;
    rt_cfg.cast.cancel_pull_steps = 1;
    rt_cfg.auto_eat.poll_interval_ms = 40;
    rt_cfg.auto_eat.pre_eat_settle_ms = 20;
    rt_cfg.max_patrol_ticks = Some(1);
    rt_cfg.save_safety_diagnostics = false;

    let summary = run_coastal_fishing_with_backend(
        &cfg,
        &ctx,
        &mut backend,
        CalibrationStore::memory_only(),
        &rt_cfg,
    )
    .expect("R4 coastal: auto_eat mid-return must recover and complete remaining return steps");

    let recs = input.recorded();
    assert_eq!(summary.core.stats.auto_eats, 1);
    assert_eq!(
        left_before_return.load(Ordering::SeqCst),
        2,
        "Approach must take 2 left steps before returning"
    );
    assert_eq!(
        recorded_key_down_count(&recs, LogicalKey::MoveRight),
        2,
        "R4 coastal: must finish remaining 2nd MoveRight step after auto_eat without dropping or duplicating step 1"
    );
    assert_eq!(summary.return_steps, 2);
    assert_eq!(
        *shift_x_at_return_complete.lock().unwrap(),
        Some(0),
        "avatar must return to original coastal x=0 upon completing the 2nd return pulse"
    );
    assert!(input.held_inputs().is_empty());
    assert_walk_only_no_right_sprint_and_zero_move_abs(&recs);
}

#[test]
fn p0_r6_coastal_patrol_hud_occluded_and_rod_missing_guardrails_write_json_sidecar() {
    let make_left_seg = || {
        let mut ocean = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
        fill_mask_rect(&mut ocean, 0, 120, 520, 660);
        make_coastal_seg(ocean, vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize])
    };

    // Part A: Persistent non-dialogue HUD occlusion converges to `SafetyStop("hud_occluded")`
    // with UID-masked PNG + sibling `.json` sidecar (ZERO MoveAbs, ZERO Esc).
    {
        let clock = Arc::new(MockClock::new());
        let input = make_mock_input();
        input.arm(1).unwrap();
        let stop = Arc::new(StopSignal::new());
        let tmp = make_temp_dir("p0_r6_coastal_hud");
        let frames = ReactiveFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&stop),
            Duration::from_millis(20),
            move |seq| {
                let mut img = textured_coastal_scene(0, 0);
                // Startup frame 1..=2 has equipped rod so equip + pitch succeed; patrol frames
                // omit idle HUD completely (simulating non-dialogue modal/menu occlusion).
                if seq <= 2 {
                    draw_tool_tab(&mut img);
                    draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                }
                img
            },
        );
        let (ctx, diag) = make_ctx(
            frames,
            Arc::clone(&input),
            stop,
            Arc::clone(&clock),
            tmp.0.clone(),
        );
        let seg_left = make_left_seg();
        let mut backend = MockCoastalBackend {
            seg_fn: Box::new(move |_| seg_left.clone()),
            fish_fn: Box::new(|_, _| Vec::new()),
            reticle_fn: Box::new(|_, _, _| ReticleClassification {
                label: ReticleClass::None,
                confidence: 0.9,
                probs: [0.9, 0.04, 0.03, 0.03],
            }),
        };
        let cfg = CoastalFishingConfig::default();
        let mut rt_cfg = CoastalRuntimeConfig::from_coastal_config(&cfg);
        rt_cfg.pitch.steps = 1;
        rt_cfg.pitch.step_delay_ms = 0;
        rt_cfg.pitch.settle_ms = 0;
        rt_cfg.hud_occlusion_timeout_ms = 120;
        rt_cfg.hud_occlusion_poll_ms = 30;
        rt_cfg.save_safety_diagnostics = true;

        let err = run_coastal_fishing_with_backend(
            &cfg,
            &ctx,
            &mut backend,
            CalibrationStore::memory_only(),
            &rt_cfg,
        )
        .expect_err("persistent non-dialogue HUD occlusion during coastal patrol must SafetyStop");
        diag.flush_and_shutdown();
        match err {
            RuntimeError::SafetyStop { code, .. } => assert_eq!(code, "hud_occluded"),
            other => panic!("expected SafetyStop(hud_occluded), got {other:?}"),
        }
        let entries: Vec<String> = fs::read_dir(&tmp.0)
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        let png = entries
            .iter()
            .find(|n| n.starts_with("petit_diag_fishing_hud_occluded_") && n.ends_with(".png"))
            .expect("coastal hud_occluded must save UID-masked PNG");
        let sidecar = png.replace(".png", ".json");
        assert!(
            entries.contains(&sidecar),
            "coastal hud_occluded must also save sibling JSON sidecar {sidecar}, got {entries:?}"
        );
        assert_walk_only_no_right_sprint_and_zero_move_abs(&input.recorded());
    }

    // Part B: Tool wheel visible without equipped rod for `>= rod_missing_confirm_frames` triggers
    // re-equip and converges to `SafetyStop("rod_equip_failed")` with JSON sidecar on repeated failure.
    {
        let clock = Arc::new(MockClock::new());
        let input = make_mock_input();
        input.arm(1).unwrap();
        let stop = Arc::new(StopSignal::new());
        let tmp = make_temp_dir("p0_r6_coastal_rod");
        let frames = ReactiveFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&stop),
            Duration::from_millis(20),
            move |seq| {
                let mut img = textured_coastal_scene(0, 0);
                draw_tool_tab(&mut img);
                if seq <= 2 {
                    // Startup has rod equipped so initial startup succeeds.
                    draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                }
                // Patrol frames keep tool tab visible without rod equipped/wheel rod -> fails re-equip.
                img
            },
        );
        let (ctx, diag) = make_ctx(
            frames,
            Arc::clone(&input),
            stop,
            Arc::clone(&clock),
            tmp.0.clone(),
        );
        let seg_left = make_left_seg();
        let mut backend = MockCoastalBackend {
            seg_fn: Box::new(move |_| seg_left.clone()),
            fish_fn: Box::new(|_, _| Vec::new()),
            reticle_fn: Box::new(|_, _, _| ReticleClassification {
                label: ReticleClass::None,
                confidence: 0.9,
                probs: [0.9, 0.04, 0.03, 0.03],
            }),
        };
        let cfg = CoastalFishingConfig::default();
        let mut rt_cfg = CoastalRuntimeConfig::from_coastal_config(&cfg);
        rt_cfg.pitch.steps = 1;
        rt_cfg.pitch.step_delay_ms = 0;
        rt_cfg.pitch.settle_ms = 0;
        rt_cfg.rod.wheel_open_wait_ms = 10;
        rt_cfg.rod.wheel_retry_wait_ms = 10;
        rt_cfg.rod.wheel_nudge_settle_ms = 10;
        rt_cfg.rod.max_attempts = 1;
        rt_cfg.rod_missing_confirm_frames = 2;
        rt_cfg.max_consecutive_rod_equip_failures = 1;
        rt_cfg.max_patrol_ticks = Some(8);
        rt_cfg.save_safety_diagnostics = true;

        let err = run_coastal_fishing_with_backend(
            &cfg,
            &ctx,
            &mut backend,
            CalibrationStore::memory_only(),
            &rt_cfg,
        )
        .expect_err("repeated coastal rod re-equip failure must converge to SafetyStop");
        diag.flush_and_shutdown();
        match err {
            RuntimeError::SafetyStop { code, .. } => assert_eq!(code, "rod_equip_failed"),
            other => panic!("expected SafetyStop(rod_equip_failed), got {other:?}"),
        }
        let entries: Vec<String> = fs::read_dir(&tmp.0)
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        let png = entries
            .iter()
            .find(|n| n.starts_with("petit_diag_fishing_rod_equip_failed_") && n.ends_with(".png"))
            .expect("coastal rod_equip_failed must save UID-masked PNG");
        assert!(
            entries.contains(&png.replace(".png", ".json")),
            "coastal rod_equip_failed must also save sibling JSON sidecar"
        );
        assert_walk_only_no_right_sprint_and_zero_move_abs(&input.recorded());
    }
}

#[test]
fn p1_coastal_same_spot_school_chaining_catches_two_fish_without_returning_to_route() {
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Stage {
        PatrolAndApproach,
        AimMiss,
        AimSolid,
        WaitBite,
        ReelPull,
        CatchDialogue,
        IdleDone,
    }

    let tmp = make_temp_dir("p1_coastal_school_chain");
    let clock = Arc::new(MockClock::new());
    let input = make_mock_input();
    let stop = Arc::new(StopSignal::new());

    let stage = Arc::new(Mutex::new(Stage::PatrolAndApproach));
    let world_shift = Arc::new(Mutex::new((0_i32, 0_i32)));
    let reticle_pos = Arc::new(Mutex::new(RefPoint::new(500, 360)));
    let processed_inputs = Arc::new(Mutex::new(0usize));
    let target_xy = RefPoint::new(450, 340);

    let st_f = Arc::clone(&stage);
    let sh_f = Arc::clone(&world_shift);
    let ret_f = Arc::clone(&reticle_pos);
    let proc_f = Arc::clone(&processed_inputs);
    let in_f = Arc::clone(&input);

    let frames = ReactiveFrameSource::new(
        Arc::clone(&clock),
        Arc::clone(&stop),
        Duration::from_millis(25),
        move |_seq| {
            let rec = in_f.recorded();
            let mut proc_len = proc_f.lock().unwrap();
            let prev_len = *proc_len;
            *proc_len = rec.len();
            drop(proc_len);

            let mut cur = st_f.lock().unwrap();
            for item in &rec[prev_len..] {
                match item {
                    RecordedInput::SetHeldDiff {
                        keys_down,
                        left_change,
                        ..
                    } => {
                        if keys_down.contains(&LogicalKey::MoveLeft)
                            && matches!(*cur, Stage::PatrolAndApproach | Stage::IdleDone)
                        {
                            *cur = Stage::PatrolAndApproach;
                            sh_f.lock().unwrap().0 += 36;
                        }
                        if *left_change == Some(true)
                            && matches!(*cur, Stage::PatrolAndApproach | Stage::IdleDone)
                        {
                            *ret_f.lock().unwrap() = RefPoint::new(500, 360);
                            *cur = Stage::AimMiss;
                        }
                        if *left_change == Some(false) && *cur == Stage::AimSolid {
                            *cur = Stage::WaitBite;
                        }
                        if *left_change == Some(true) && *cur == Stage::WaitBite {
                            *cur = Stage::ReelPull;
                        }
                    }
                    RecordedInput::Action(InputAction::MoveRel3d { dx, dy }) => {
                        if *cur == Stage::AimMiss && (*dx != 0 || *dy != 0) {
                            *ret_f.lock().unwrap() = target_xy;
                            *cur = Stage::AimSolid;
                        }
                    }
                    RecordedInput::Action(InputAction::KeyDown(LogicalKey::Interact)) => {
                        if *cur == Stage::CatchDialogue {
                            *cur = Stage::IdleDone;
                        }
                    }
                    _ => {}
                }
            }

            let render_stage = *cur;
            if *cur == Stage::ReelPull {
                *cur = Stage::CatchDialogue;
            }
            drop(cur);

            let (sx, sy) = *sh_f.lock().unwrap();
            let mut img = match render_stage {
                Stage::PatrolAndApproach | Stage::IdleDone => textured_coastal_scene(sx, sy),
                _ => BgrImage::filled(REF_WIDTH, REF_HEIGHT, [140, 100, 35]).unwrap(),
            };
            match render_stage {
                Stage::PatrolAndApproach | Stage::IdleDone => {
                    draw_tool_tab(&mut img);
                    draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                }
                Stage::AimMiss | Stage::AimSolid => {
                    draw_white_rod_icon(&mut img, ROD_ACTION_ACTIVE_ROI);
                    draw_reticle_template(&mut img, *ret_f.lock().unwrap());
                }
                Stage::WaitBite => {
                    draw_white_rod_icon(&mut img, ROD_ACTION_ACTIVE_ROI);
                    draw_bite(&mut img);
                }
                Stage::ReelPull => {
                    draw_white_rod_icon(&mut img, ROD_ACTION_ACTIVE_ROI);
                }
                Stage::CatchDialogue => {
                    draw_catch_dialogue_teardrop(&mut img);
                }
            }
            img
        },
    );

    let (ctx, _diag) = make_ctx(
        frames,
        Arc::clone(&input),
        Arc::clone(&stop),
        Arc::clone(&clock),
        tmp.0.clone(),
    );

    let st_b = Arc::clone(&stage);
    let sh_b = Arc::clone(&world_shift);
    let seg_far = {
        let mut oc = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
        fill_mask_rect(&mut oc, 0, 0, 480, REF_HEIGHT);
        make_coastal_seg(oc, vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize])
    };
    let seg_near = {
        let mut oc = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
        fill_mask_rect(&mut oc, 0, 0, 575, REF_HEIGHT);
        make_coastal_seg(oc, vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize])
    };

    let mut backend = MockCoastalBackend {
        seg_fn: Box::new(move |_| {
            if sh_b.lock().unwrap().0 > 0 {
                seg_near.clone()
            } else {
                seg_far.clone()
            }
        }),
        fish_fn: Box::new(|_, _| vec![make_fish(450.0, 340.0, 0.88, false)]),
        reticle_fn: Box::new(move |_, _, _| match *st_b.lock().unwrap() {
            Stage::AimSolid => ReticleClassification {
                label: ReticleClass::Solid,
                confidence: 0.95,
                probs: [0.01, 0.02, 0.95, 0.02],
            },
            Stage::AimMiss => ReticleClassification {
                label: ReticleClass::Miss,
                confidence: 0.90,
                probs: [0.02, 0.90, 0.05, 0.03],
            },
            _ => ReticleClassification {
                label: ReticleClass::None,
                confidence: 0.99,
                probs: [0.99, 0.01, 0.0, 0.0],
            },
        }),
    };

    let cfg = CoastalFishingConfig {
        max_catches: 2,
        no_catch_timeout_min: 5,
        ..CoastalFishingConfig::default()
    };
    let mut rt_cfg = CoastalRuntimeConfig::from_coastal_config(&cfg);
    rt_cfg.pitch.steps = 2;
    rt_cfg.pitch.step_delay_ms = 0;
    rt_cfg.pitch.settle_ms = 0;
    rt_cfg.cast.initial_appear_wait_ms = 20;
    rt_cfg.cast.step_settle_ms = 20;
    rt_cfg.cast.initial_hint = Some(RefPoint::new(500, 360));
    rt_cfg.wait_bite.poll_interval_ms = 10;
    rt_cfg.reel.poll_interval_ms = 10;
    rt_cfg.reel.dialogue.advance_settle_ms = 20;
    rt_cfg.reel.dialogue.clear_confirm_ms = 20;
    assert_eq!(rt_cfg.max_chained_school_catches, 8);

    let summary = run_coastal_fishing_with_backend(
        &cfg,
        &ctx,
        &mut backend,
        CalibrationStore::memory_only(),
        &rt_cfg,
    )
    .expect("coastal same-spot school chaining must succeed");

    assert_eq!(summary.core.stats.catches, 2);
    assert_eq!(
        summary.approach_attempts, 1,
        "second fish in the same school must chain in-place without a second shore approach"
    );
    assert_eq!(
        summary.return_steps, 0,
        "same-spot school chaining must skip return_to_coastal_route between chained catches"
    );
    assert_walk_only_no_right_sprint_and_zero_move_abs(&input.recorded());
}

#[test]
fn p1_r2_coastal_weak_golden_shadow_vetoes_early_escape_until_11_5s() {
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Stage {
        Patrol,
        AimSolid,
        WaitBite,
        IdleAfterRetract,
    }

    let tmp = make_temp_dir("p1_coastal_weak_gold_veto");
    let clock = Arc::new(MockClock::new());
    let input = make_mock_input();
    let stop = Arc::new(StopSignal::new());

    let stage = Arc::new(Mutex::new(Stage::Patrol));
    let cast_at = Arc::new(Mutex::new(None::<Instant>));
    let retract_at = Arc::new(Mutex::new(None::<Instant>));
    let saw_weak_gold_threshold = Arc::new(AtomicBool::new(false));
    let processed_inputs = Arc::new(Mutex::new(0usize));
    let target_xy = RefPoint::new(450, 340);

    let st_f = Arc::clone(&stage);
    let cast_f = Arc::clone(&cast_at);
    let ret_f = Arc::clone(&retract_at);
    let proc_f = Arc::clone(&processed_inputs);
    let in_f = Arc::clone(&input);
    let clk_f = Arc::clone(&clock);
    let stp_f = Arc::clone(&stop);

    let frames = ReactiveFrameSource::new(
        Arc::clone(&clock),
        Arc::clone(&stop),
        Duration::from_millis(50),
        move |_seq| {
            let rec = in_f.recorded();
            let mut proc_len = proc_f.lock().unwrap();
            let prev_len = *proc_len;
            *proc_len = rec.len();
            drop(proc_len);

            let mut cur = st_f.lock().unwrap();
            for item in &rec[prev_len..] {
                if let RecordedInput::SetHeldDiff { left_change, .. } = item {
                    if *left_change == Some(true) && *cur == Stage::Patrol {
                        *cur = Stage::AimSolid;
                    } else if *left_change == Some(false) && *cur == Stage::AimSolid {
                        *cast_f.lock().unwrap() = Some(clk_f.now());
                        *cur = Stage::WaitBite;
                    } else if *left_change == Some(true) && *cur == Stage::WaitBite {
                        *ret_f.lock().unwrap() = Some(clk_f.now());
                        *cur = Stage::IdleAfterRetract;
                        stp_f.trigger(StopReason::UserRequested);
                    }
                }
            }
            let render_stage = *cur;
            drop(cur);

            let mut img = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [140, 100, 35]).unwrap();
            match render_stage {
                Stage::Patrol | Stage::IdleAfterRetract => {
                    draw_tool_tab(&mut img);
                    draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                }
                Stage::AimSolid => {
                    draw_white_rod_icon(&mut img, ROD_ACTION_ACTIVE_ROI);
                    draw_reticle_template(&mut img, target_xy);
                }
                Stage::WaitBite => {
                    draw_white_rod_icon(&mut img, ROD_ACTION_ACTIVE_ROI);
                }
            }
            img
        },
    );

    let (ctx, _diag) = make_ctx(
        frames,
        Arc::clone(&input),
        Arc::clone(&stop),
        Arc::clone(&clock),
        tmp.0.clone(),
    );

    let st_b = Arc::clone(&stage);
    let st_b2 = Arc::clone(&stage);
    let weak_seen_b = Arc::clone(&saw_weak_gold_threshold);
    let seg_near = {
        let mut oc = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
        fill_mask_rect(&mut oc, 0, 0, 580, REF_HEIGHT);
        make_coastal_seg(oc, vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize])
    };

    let mut backend = MockCoastalBackend {
        seg_fn: Box::new(move |_| seg_near.clone()),
        fish_fn: Box::new(move |_, opts| {
            if *st_b2.lock().unwrap() == Stage::WaitBite {
                // Verify `conf_gold` is genuinely lowered to <= 0.16 in WaitBite weak-shadow check.
                if opts.conf_gold <= 0.161 {
                    weak_seen_b.store(true, Ordering::SeqCst);
                }
                // Return dimmed golden fish (0.22 < 0.35) ONLY when opts.conf_gold allows it!
                if 0.22 >= opts.conf_gold {
                    vec![make_fish(450.0, 340.0, 0.22, true)]
                } else {
                    vec![]
                }
            } else {
                vec![make_fish(450.0, 340.0, 0.88, true)]
            }
        }),
        reticle_fn: Box::new(move |_, _, _| match *st_b.lock().unwrap() {
            Stage::AimSolid => ReticleClassification {
                label: ReticleClass::Solid,
                confidence: 0.95,
                probs: [0.01, 0.02, 0.95, 0.02],
            },
            _ => ReticleClassification {
                label: ReticleClass::None,
                confidence: 0.99,
                probs: [0.99, 0.01, 0.0, 0.0],
            },
        }),
    };

    let cfg = CoastalFishingConfig {
        max_catches: 1,
        target_quality: TargetFishQuality::GoldOnly,
        no_catch_timeout_min: 5,
        ..CoastalFishingConfig::default()
    };
    let mut rt_cfg = CoastalRuntimeConfig::from_coastal_config(&cfg);
    rt_cfg.pitch.steps = 1;
    rt_cfg.pitch.step_delay_ms = 0;
    rt_cfg.pitch.settle_ms = 0;
    rt_cfg.cast.initial_appear_wait_ms = 20;
    rt_cfg.cast.step_settle_ms = 20;
    rt_cfg.cast.initial_hint = Some(target_xy);
    rt_cfg.wait_bite.timeout_ms = 20_000;
    rt_cfg.wait_bite.poll_interval_ms = 200;
    rt_cfg.escape_grace_ms = 3_000;
    rt_cfg.escape_check_interval_ms = 400;
    rt_cfg.escape_missing_checks = 2;

    let _ = run_coastal_fishing_with_backend(
        &cfg,
        &ctx,
        &mut backend,
        CalibrationStore::memory_only(),
        &rt_cfg,
    );

    assert!(
        saw_weak_gold_threshold.load(Ordering::SeqCst),
        "R2: coastal WaitBite weak-shadow check must pass conf_gold <= 0.16"
    );
    let cast_t = cast_at.lock().unwrap().expect("cast must have released");
    let ret_t = retract_at
        .lock()
        .unwrap()
        .expect("bobber must retract after 11.5 s weak-shadow grace expires");
    let held_ms = ret_t.saturating_duration_since(cast_t).as_millis();
    assert!(
        held_ms >= 11_500 && held_ms < 19_000,
        "R2: dimmed 0.22 golden fish must veto early escape until >= 11.5 s (not retract at 3.8 s) and retract before 20 s timeout; actual={held_ms} ms"
    );
}

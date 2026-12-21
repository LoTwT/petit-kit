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

fn textured_coastal_scene(shift_x: i32, shift_y: i32) -> BgrImage {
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

fn draw_tool_tab(img: &mut BgrImage) {
    let assets = CoastalTestAssets::shared();
    paste_bgr(img, &assets.tool_tab, TOOL_TAB_ROI.x + 20, TOOL_TAB_ROI.y + 20);
}

fn draw_white_rod_icon(img: &mut BgrImage, roi: RefRect) {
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

fn draw_reticle_template(img: &mut BgrImage, center: RefPoint) {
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

fn draw_bite(img: &mut BgrImage) {
    let assets = CoastalTestAssets::shared();
    paste_bgr(img, &assets.bite_icon, 560, 260);
}

fn draw_red_tension_line(img: &mut BgrImage) {
    draw_line(img, 540, 210, 740, 360, [30, 35, 250], 1);
}

fn draw_catch_dialogue_teardrop(img: &mut BgrImage) {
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

fn draw_no_stamina_toast(img: &mut BgrImage) {
    let assets = CoastalTestAssets::shared();
    fill_rect(img, RefRect::new(410, 162, 462, 46), [42, 44, 48]);
    for y in 0..assets.no_stamina.height() {
        for x in 0..assets.no_stamina.width() {
            let v = assets.no_stamina.pixel(x, y).unwrap_or(0);
            img.set_pixel(LOW_STAMINA_TOAST_ROI.x + 52 + x, 173 + y, [v, v, v]);
        }
    }
}

fn fill_mask_rect(mask: &mut [u8], x0: u32, y0: u32, x1: u32, y1: u32) {
    let w = REF_WIDTH as usize;
    for y in y0.min(REF_HEIGHT)..y1.min(REF_HEIGHT) {
        let row = &mut mask[(y as usize) * w..(y as usize + 1) * w];
        row[(x0.min(REF_WIDTH) as usize)..(x1.min(REF_WIDTH) as usize)].fill(255);
    }
}

fn make_coastal_seg(ocean: Vec<u8>, pier: Vec<u8>) -> CoastalSegResult {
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

fn make_straight_ocean_seg(side: OceanSide) -> CoastalSegResult {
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

fn make_cliff_end_ocean_seg(side: OceanSide) -> CoastalSegResult {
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

fn make_fish(cx: f64, cy: f64, confidence: f32, is_gold: bool) -> FishDetection {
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
fn assert_walk_only_no_right_sprint_and_zero_move_abs(recorded: &[RecordedInput]) {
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
struct ReactiveFrameSource {
    clock: Arc<MockClock>,
    stop: Arc<StopSignal>,
    closed: AtomicBool,
    next_seq: AtomicU64,
    latest: Mutex<Option<Arc<Frame>>>,
    producer: Box<dyn Fn(u64) -> BgrImage + Send + Sync>,
    frame_step: Duration,
}

impl ReactiveFrameSource {
    fn new(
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

fn make_ctx(
    frames: Arc<dyn FrameSource>,
    input: Arc<MockInputController>,
    stop: Arc<StopSignal>,
    clock: Arc<MockClock>,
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

fn make_mock_input() -> Arc<MockInputController> {
    Arc::new(MockInputController::with_window(WindowState {
        hwnd: 1,
        client_origin: [0, 0],
        client_size: [REF_WIDTH, REF_HEIGHT],
        is_foreground: true,
        is_minimized: false,
        geometry_epoch: 1,
    }))
}

struct MockCoastalBackend {
    seg_fn: Box<dyn FnMut(&BgrImage) -> CoastalSegResult + Send>,
    fish_fn: Box<dyn FnMut(&BgrImage, &FishDetOptions<'_>) -> Vec<FishDetection> + Send>,
    reticle_fn: Box<dyn FnMut(&BgrImage, i32, i32) -> ReticleClassification + Send>,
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

    // Track simulated world shift driven by actual walk inputs:
    // - First 2 forward patrol walks stall against a rock (shift stays 0).
    // - Inland strafe (`MoveRight`) moves world left (`dx = -28`), clearing the rock.
    // - Subsequent `MoveForward` probe moves world down (`dy = +28`), confirming clearance!
    let world_shift = Arc::new(Mutex::new((0i32, 0i32)));
    let cleared_rock = Arc::new(AtomicBool::new(false));
    let input_for_frames = Arc::clone(&input);
    let shift_for_frames = Arc::clone(&world_shift);
    let rock_for_frames = Arc::clone(&cleared_rock);
    let last_recorded_len = Arc::new(AtomicUsize::new(0));

    let frames = ReactiveFrameSource::new(
        Arc::clone(&clock),
        Arc::clone(&stop),
        Duration::from_millis(32),
        move |_seq| {
            let rec = input_for_frames.recorded();
            let prev_len = last_recorded_len.swap(rec.len(), Ordering::SeqCst);
            for item in &rec[prev_len..] {
                if let RecordedInput::SetHeldDiff { keys_down, .. } = item {
                    let mut sh = shift_for_frames.lock().unwrap();
                    if keys_down.contains(&LogicalKey::MoveRight) {
                        sh.0 -= 28;
                        rock_for_frames.store(true, Ordering::SeqCst);
                    } else if keys_down.contains(&LogicalKey::MoveForward)
                        && rock_for_frames.load(Ordering::SeqCst)
                    {
                        sh.1 += 28;
                    }
                }
            }
            let (sx, sy) = *shift_for_frames.lock().unwrap();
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

    let input_for_seg = Arc::clone(&input);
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

    let cliff_left = make_cliff_end_ocean_seg(OceanSide::Left);
    let straight_right = make_straight_ocean_seg(OceanSide::Right);
    let mut backend = MockCoastalBackend {
        seg_fn: Box::new(move |_| {
            let yaw = total_abs_move_rel_dx(&input_for_seg.recorded());
            if yaw >= 900 {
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

    // Approach walks left -> scenery shifts right (+40, -15), then return walks right (-40, +15).
    skip.shift(40.0, -15.0);
    assert!(skip.is_skipped(500.0, 325.0, t0 + Duration::from_secs(2)));
    skip.shift(-40.0, 15.0);
    assert!(
        skip.is_skipped(460.0, 340.0, t0 + Duration::from_secs(4)),
        "after roundtrip shift, original unreachable spot must stay suppressed"
    );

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
                            && *cur == Stage::PatrolAndApproach
                        {
                            sh_f.lock().unwrap().0 += 36;
                        }
                        if *left_change == Some(true) && *cur == Stage::PatrolAndApproach {
                            *cur = Stage::AimMiss;
                        }
                        if *left_change == Some(false) && *cur == Stage::AimSolid {
                            *cur = Stage::WaitBite;
                        }
                        if *left_change == Some(true) && *cur == Stage::WaitBite {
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

    let cfg = CoastalFishingConfig {
        max_catches: 1,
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
        Some(FishingStopTrigger::MaxCatches(1))
    );
    assert_eq!(summary.core.stats.catches, 1);
    assert_eq!(summary.core.stats.casts, 1);
    assert!(
        summary.core.stats.red_line_releases >= 1,
        "Q5 red-line fast release must have triggered during reel"
    );
    assert!(
        summary.core.stats.dialogues_dismissed >= 1,
        "catch dialogue must have been dismissed via zero-OCR detector"
    );
    assert!(summary.approach_attempts >= 1);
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
//    Timeout, Mid-Walk E-Stop, Retract Fail-Closed, Config Serde)
// ===========================================================================

#[test]
fn stamina_pre_emit_hook_transient_alert_triggers_safety_stop_with_uid_masked_diagnostic() {
    let tmp = make_temp_dir("stamina_hook");
    let clock = Arc::new(MockClock::new());
    let stop = Arc::new(StopSignal::new());
    let input = make_mock_input();

    // Emit the stamina toast ONLY on frame 3 (right when the first patrol walk press fires)
    // to verify the shared `FishingPreEmitGuard` latches the exact transient triggering frame!
    let frames = ReactiveFrameSource::new(
        Arc::clone(&clock),
        Arc::clone(&stop),
        Duration::from_millis(25),
        move |seq| {
            let mut img = textured_coastal_scene(0, 0);
            draw_tool_tab(&mut img);
            draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
            if seq == 3 {
                draw_no_stamina_toast(&mut img);
            }
            img
        },
    );

    let (ctx, diag) = make_ctx(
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
        max_catches: 5,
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
    match res {
        Err(RuntimeError::SafetyStop { code, .. }) => {
            assert!(
                code.starts_with("stamina_"),
                "expected stamina_* safety stop code, got {code}"
            );
        }
        other => panic!("expected SafetyStop on stamina toast, got {other:?}"),
    }

    assert!(input.held_inputs().is_empty());
    assert_walk_only_no_right_sprint_and_zero_move_abs(&input.recorded());

    // Flush async diagnostic writer and verify saved PNG has zeroed UID region.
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
    let clock = Arc::new(MockClock::new());
    let stop = Arc::new(StopSignal::new());
    let input = make_mock_input();

    // Trigger Hotkey stop as soon as the runner begins holding walk keys.
    let stop_f = Arc::clone(&stop);
    let input_f = Arc::clone(&input);
    let frames = ReactiveFrameSource::new(
        Arc::clone(&clock),
        Arc::clone(&stop),
        Duration::from_millis(25),
        move |_seq| {
            if !input_f.held_inputs().is_empty()
                || recorded_key_down_count(&input_f.recorded(), LogicalKey::MoveForward) >= 1
            {
                stop_f.trigger(StopReason::Hotkey);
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
        matches!(res, Err(RuntimeError::Stopped(Some(StopReason::Hotkey)))),
        "expected Hotkey Stopped error, got {res:?}"
    );
    assert!(
        input.held_inputs().is_empty(),
        "RAII exit guard must release every held key on emergency stop"
    );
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

//! Comprehensive offline responsive-mock state-machine tests for Stage 2 PR-6 shared fishing core.
//!
//! Strictly zero `.onnx` weights, zero real sleep (`MockClock`), zero external absolute paths,
//! and 100% deterministic across macOS and Windows.

use crate::game::{ClientPoint, LogicalKey, RefPoint, RefRect, REF_HEIGHT, REF_WIDTH};
use crate::platform::{
    decode_png_to_bgr24, Clock, Frame, FrameSource, HeldInputs, InputAction, InputController,
    InputIntent, MockClock, MockInputController, PlatformError, RecordedInput, WindowState,
    MIN_KEY_PULSE_MS,
};
use crate::runtime::{
    DiagnosticWriter, EmitGuardDecision, RuntimeError, StopReason, StopSignal, TaskContext,
    DEFAULT_INTENT_TTL,
};
use crate::tasks::coastal::CoastalFishingConfig;
use crate::tasks::fishing::ai::{FishDetection, ReticleClass, ReticleClassification};
use crate::tasks::fishing::auto_eat::{
    recover_stamina_via_auto_eat, AutoEatConfig, AutoEatTracker,
};
use crate::tasks::fishing::calibration::{
    calibration_path_beside, AdaptiveFlickTracker, CalibrationConfidence, CalibrationStore,
    FlickCalibration, DEFAULT_CALIBRATION_FILENAME, DEFAULT_PX_PER_MICKEY,
};
use crate::tasks::fishing::cast::{
    flick_cast, FlickCancelReason, FlickCastConfig, FlickCastOutcome,
};
use crate::tasks::fishing::guard::{
    FishingPreEmitGuard, FishingStopGuard, FishingStopPolicy, FishingStopTrigger,
    StaminaGuardPolicy, TargetFishQuality,
};
use crate::tasks::fishing::reel::{
    dismiss_catch_dialogue, run_reel_loop, wait_for_bite, BiteOutcome, DialogueDismissConfig,
    DialogueDismissOutcome, InlandBobberEscapeMonitor, ReelConfig, ReelOutcome, WaitBiteConfig,
};
use crate::tasks::fishing::rod::{
    ensure_fishing_rod_equipped, ensure_fishing_rod_equipped_with_guard, pitch_to_top_down,
    reset_active_rod, retract_cast_and_wait, retract_cast_and_wait_with_guard, PitchConfig,
    RodEquipConfig, RodEquipOutcome,
};
use crate::tasks::fishing::vision::{
    DialogueDetector, DialogueKind, FishingVision, StaminaVision, ARROW_ROI, BUBBLE_INTERIOR_ROI,
    DOTS_ROI, FOOD_SLOT_ROI, HUNGER_ZERO_ROI, LOW_STAMINA_TOAST_ROI, QUOTE_ROI,
    ROD_ACTION_ACTIVE_ROI, ROD_ACTION_ROI, TOOL_TAB_ROI,
};
use crate::tasks::pond::PondFishingConfig;
use crate::vision::cv::{
    load_template_bgr_bytes, load_template_gray_bytes, load_template_rgba_bytes, BgrImage,
    FrameView, GrayImage, RgbaTemplate,
};
use crate::vision::probe_metrics::verify_uid_mask_zeroed;
use crate::vision::VisionError;
use std::fs;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

// ===========================================================================
// Shared Synthetic Frame Builders (reusing embedded templates)
// ===========================================================================

struct FishingTestAssets {
    rod_action: GrayImage,
    tool_tab: BgrImage,
    wheel_rod: GrayImage,
    bite_icon: BgrImage,
    bobber_hit: GrayImage,
    quote: RgbaTemplate,
    continue_cream: RgbaTemplate,
    continue_dots: RgbaTemplate,
    zero_mask: GrayImage,
    no_stamina: GrayImage,
    food_empty: BgrImage,
    food_z_key: BgrImage,
    food_ui_blocked: GrayImage,
}

impl FishingTestAssets {
    fn shared() -> &'static Self {
        static ASSETS: OnceLock<FishingTestAssets> = OnceLock::new();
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
            continue_dots: load_template_rgba_bytes(include_bytes!(
                "../../../../assets/templates/fishing/continue_dots.png"
            ))
            .unwrap(),
            zero_mask: load_template_gray_bytes(include_bytes!(
                "../../../../assets/templates/fishing/food_zero_mask.png"
            ))
            .unwrap(),
            no_stamina: load_template_gray_bytes(include_bytes!(
                "../../../../assets/templates/fishing/food_no_stamina.png"
            ))
            .unwrap(),
            food_empty: load_template_bgr_bytes(include_bytes!(
                "../../../../assets/templates/fishing/food_empty.png"
            ))
            .unwrap(),
            food_z_key: load_template_bgr_bytes(include_bytes!(
                "../../../../assets/templates/fishing/food_z_key.png"
            ))
            .unwrap(),
            food_ui_blocked: load_template_gray_bytes(include_bytes!(
                "../../../../assets/templates/fishing/food_ui_blocked.png"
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
        "petit_fishing_core_{tag}_{}_{seq}_{nanos}",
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

fn base_water_scene() -> BgrImage {
    static BASE: OnceLock<BgrImage> = OnceLock::new();
    BASE.get_or_init(|| {
        let mut img = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [140, 105, 40]).unwrap();
        // Subtle ocean texture so ReelBackgroundModel phase correlation always locks cleanly.
        for y in 0..REF_HEIGHT {
            for x in 0..REF_WIDTH {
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
        img
    })
    .clone()
}

fn draw_tool_tab(img: &mut BgrImage) {
    let assets = FishingTestAssets::shared();
    paste_bgr(img, &assets.tool_tab, TOOL_TAB_ROI.x + 20, TOOL_TAB_ROI.y + 20);
}

fn draw_white_rod_icon(img: &mut BgrImage, roi: RefRect) {
    let assets = FishingTestAssets::shared();
    let ox = roi.x + 24;
    let oy = roi.y + 20;
    for y in 0..assets.rod_action.height() {
        for x in 0..assets.rod_action.width() {
            if assets.rod_action.pixel(x, y).unwrap_or(0) > 128 {
                img.set_pixel(ox + x, oy + y, [240, 240, 240]);
            }
        }
    }
}

fn draw_wheel_with_rod(img: &mut BgrImage, slot_center: RefPoint, highlighted: bool) {
    let assets = FishingTestAssets::shared();
    let wedge_color = if highlighted {
        [30, 210, 245] // bright golden highlight (H in 14..=36, S >= 95, V >= 185)
    } else {
        [205, 215, 220] // light cream unselected wheel wedge (V >= 170, low saturation)
    };
    fill_rect(
        img,
        RefRect::new(
            slot_center.x.saturating_sub(45),
            slot_center.y.saturating_sub(45),
            90,
            90,
        ),
        wedge_color,
    );
    let ox = slot_center.x.saturating_sub(assets.wheel_rod.width() / 2);
    let oy = slot_center.y.saturating_sub(assets.wheel_rod.height() / 2);
    for y in 0..assets.wheel_rod.height() {
        for x in 0..assets.wheel_rod.width() {
            if assets.wheel_rod.pixel(x, y).unwrap_or(0) > 128 {
                img.set_pixel(ox + x, oy + y, [40, 45, 50]);
            }
        }
    }
}

fn draw_cast_reticle(img: &mut BgrImage, center: RefPoint, dashed: bool) {
    let assets = FishingTestAssets::shared();
    let cx = center.x as i32;
    let cy = center.y as i32;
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
        if dashed && (deg / 10) % 2 == 1 {
            continue;
        }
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

fn draw_bite_icon(img: &mut BgrImage, x: u32, y: u32) {
    let assets = FishingTestAssets::shared();
    paste_bgr(img, &assets.bite_icon, x, y);
}

fn draw_dynamic_red_line(img: &mut BgrImage) {
    draw_line(img, 540, 210, 740, 360, [30, 35, 250], 1);
}

fn draw_inland_bobber(img: &mut BgrImage, cx: u32, cy: u32) {
    fill_rect(
        img,
        RefRect::new(cx.saturating_sub(6), cy.saturating_sub(6), 12, 12),
        [25, 35, 240],
    );
    fill_rect(
        img,
        RefRect::new(cx.saturating_sub(8), cy + 6, 16, 10),
        [235, 240, 245],
    );
}

#[derive(Clone, Copy)]
enum SynthDialogue {
    Waiting,
    Teardrop,
    Choice,
}

fn draw_dialogue(img: &mut BgrImage, kind: SynthDialogue) {
    let assets = FishingTestAssets::shared();
    fill_rect(img, BUBBLE_INTERIOR_ROI, [212, 234, 236]);
    fill_rect(img, RefRect::new(420, 580, 260, 18), [60, 75, 95]);
    paste_rgba(img, &assets.quote, QUOTE_ROI.x + 8, QUOTE_ROI.y + 8);
    match kind {
        SynthDialogue::Waiting => {
            paste_rgba(img, &assets.continue_dots, DOTS_ROI.x + 10, DOTS_ROI.y + 6);
        }
        SynthDialogue::Teardrop => {
            paste_rgba(
                img,
                &assets.continue_cream,
                ARROW_ROI.x + 10,
                ARROW_ROI.y + 8,
            );
        }
        SynthDialogue::Choice => {
            fill_rect(img, RefRect::new(860, 320, 140, 46), [42, 46, 53]);
            fill_rect(img, RefRect::new(880, 336, 60, 12), [235, 235, 235]);
        }
    }
}

fn draw_zero_hunger(img: &mut BgrImage) {
    let assets = FishingTestAssets::shared();
    for y in 0..assets.zero_mask.height() {
        for x in 0..assets.zero_mask.width() {
            if assets.zero_mask.pixel(x, y).unwrap_or(0) > 128 {
                img.set_pixel(
                    HUNGER_ZERO_ROI.x + 12 + x,
                    HUNGER_ZERO_ROI.y + 6 + y,
                    [25, 130, 245],
                );
            }
        }
    }
}

fn draw_no_stamina_toast(img: &mut BgrImage) {
    let assets = FishingTestAssets::shared();
    fill_rect(img, RefRect::new(410, 162, 462, 46), [42, 44, 48]);
    for y in 0..assets.no_stamina.height() {
        for x in 0..assets.no_stamina.width() {
            let v = assets.no_stamina.pixel(x, y).unwrap_or(0);
            img.set_pixel(LOW_STAMINA_TOAST_ROI.x + 52 + x, 173 + y, [v, v, v]);
        }
    }
}

fn draw_center_toast_pill(img: &mut BgrImage) {
    fill_rect(img, RefRect::new(410, 162, 462, 46), [40, 42, 46]);
    fill_rect(img, RefRect::new(500, 178, 120, 10), [235, 235, 235]);
}

fn draw_food_z_key(img: &mut BgrImage) {
    let assets = FishingTestAssets::shared();
    paste_bgr(img, &assets.food_z_key, 1081, 595);
}

fn draw_food_equipped(img: &mut BgrImage) {
    draw_food_z_key(img);
    fill_rect(img, RefRect::new(1076, 560, 28, 28), [40, 180, 230]);
}

fn draw_food_ui_blocked_toast(img: &mut BgrImage) {
    let assets = FishingTestAssets::shared();
    fill_rect(img, RefRect::new(410, 162, 462, 46), [42, 44, 48]);
    for y in 0..assets.food_ui_blocked.height() {
        for x in 0..assets.food_ui_blocked.width() {
            let v = assets.food_ui_blocked.pixel(x, y).unwrap_or(0);
            img.set_pixel(LOW_STAMINA_TOAST_ROI.x + 120 + x, 172 + y, [v, v, v]);
        }
    }
}

fn draw_empty_food_slot(img: &mut BgrImage) {
    let assets = FishingTestAssets::shared();
    draw_food_z_key(img);
    paste_bgr(img, &assets.food_empty, FOOD_SLOT_ROI.x + 8, FOOD_SLOT_ROI.y + 8);
}

fn make_cls(label: ReticleClass) -> ReticleClassification {
    let mut probs = [0.02_f32; 4];
    let idx = match label {
        ReticleClass::None => 0,
        ReticleClass::Miss => 1,
        ReticleClass::Solid => 2,
        ReticleClass::Red => 3,
    };
    probs[idx] = 0.94;
    ReticleClassification {
        label,
        confidence: 0.94,
        probs,
    }
}

// ===========================================================================
// Responsive Mock Game World (FrameSource + Timed InputController)
// ===========================================================================

type FrameProducer = Box<dyn FnMut(u64, Instant, &HeldInputs) -> Frame + Send>;
type InputObserver = Box<dyn FnMut(&RecordedInput, Duration) + Send>;

struct ResponsiveFrameSource {
    clock: Arc<MockClock>,
    input: Arc<dyn InputController>,
    seq: AtomicU64,
    latest: Mutex<Option<Arc<Frame>>>,
    producer: Mutex<FrameProducer>,
}

impl ResponsiveFrameSource {
    fn new(
        clock: Arc<MockClock>,
        input: Arc<dyn InputController>,
        producer: FrameProducer,
    ) -> Arc<Self> {
        Arc::new(Self {
            clock,
            input,
            seq: AtomicU64::new(0),
            latest: Mutex::new(None),
            producer: Mutex::new(producer),
        })
    }

    fn produce_next(&self) -> Arc<Frame> {
        let seq = self.seq.fetch_add(1, Ordering::SeqCst) + 1;
        let now = self.clock.now();
        let held = self.input.held_inputs();
        let frame = {
            let mut prod = self.producer.lock().unwrap();
            prod(seq, now, &held)
        };
        let arc = Arc::new(frame);
        *self.latest.lock().unwrap() = Some(Arc::clone(&arc));
        arc
    }
}

impl FrameSource for ResponsiveFrameSource {
    fn latest_frame(&self) -> Option<Arc<Frame>> {
        let existing = self.latest.lock().unwrap().clone();
        if existing.is_some() {
            return existing;
        }
        Some(self.produce_next())
    }

    fn wait_frame_after_seq(
        &self,
        prev_seq: u64,
        _timeout: Duration,
    ) -> Result<Arc<Frame>, PlatformError> {
        loop {
            let next = self.produce_next();
            if next.seq > prev_seq {
                return Ok(next);
            }
        }
    }

    fn capture_fresh_after(
        &self,
        after: Instant,
        _timeout: Duration,
    ) -> Result<Arc<Frame>, PlatformError> {
        if self.clock.now() <= after {
            self.clock.advance(Duration::from_millis(16));
        }
        Ok(self.produce_next())
    }
}

/// Wraps `MockInputController` to attach `MockClock` timestamps to every recorded input and
/// forward each event to a responsive game-world callback (e.g. moving reticle on `MoveRel3d`).
struct TimedMockInput {
    inner: Arc<MockInputController>,
    clock: Arc<MockClock>,
    timed_log: Mutex<Vec<(Duration, RecordedInput)>>,
    observer: Mutex<Option<InputObserver>>,
}

impl TimedMockInput {
    fn new(clock: Arc<MockClock>) -> Arc<Self> {
        let inner = Arc::new(MockInputController::new());
        inner.arm(1).unwrap();
        Arc::new(Self {
            inner,
            clock,
            timed_log: Mutex::new(Vec::new()),
            observer: Mutex::new(None),
        })
    }

    fn set_observer(&self, obs: InputObserver) {
        *self.observer.lock().unwrap() = Some(obs);
    }

    fn sync_new_records(&self) {
        let all = self.inner.recorded();
        let mut timed = self.timed_log.lock().unwrap();
        let start = timed.len();
        let t = self.clock.elapsed_since_base();
        let mut obs = self.observer.lock().unwrap();
        for rec in all.into_iter().skip(start) {
            if let Some(ref mut f) = *obs {
                f(&rec, t);
            }
            timed.push((t, rec));
        }
    }

    fn timed_records(&self) -> Vec<(Duration, RecordedInput)> {
        self.sync_new_records();
        self.timed_log.lock().unwrap().clone()
    }

    fn assert_zero_move_abs(&self) {
        for (_, rec) in self.timed_records() {
            if let RecordedInput::Action(action) = rec {
                assert!(
                    !matches!(
                        action,
                        InputAction::MoveAbs(_)
                            | InputAction::MouseLeftDown(_)
                            | InputAction::MouseRightDown(_)
                    ),
                    "FORBIDDEN 3D absolute mouse event emitted: {action:?}"
                );
            }
        }
    }
}

impl InputController for TimedMockInput {
    fn arm(&self, run_id: u64) -> Result<(), PlatformError> {
        self.inner.arm(run_id)
    }

    fn disarm(&self) {
        self.inner.disarm();
    }

    fn is_armed(&self) -> bool {
        self.inner.is_armed()
    }

    fn active_run_id(&self) -> u64 {
        self.inner.active_run_id()
    }

    fn live_window_state(&self) -> Result<WindowState, PlatformError> {
        self.inner.live_window_state()
    }

    fn execute_intent(&self, intent: &InputIntent) -> Result<(), PlatformError> {
        let res = self.inner.execute_intent(intent);
        self.sync_new_records();
        res
    }

    fn set_held_inputs(
        &self,
        run_id: u64,
        geometry_epoch: u64,
        desired: &HeldInputs,
    ) -> Result<(), PlatformError> {
        let res = self.inner.set_held_inputs(run_id, geometry_epoch, desired);
        self.sync_new_records();
        res
    }

    fn release_held_inputs_not_in(
        &self,
        run_id: u64,
        geometry_epoch: u64,
        keep: &HeldInputs,
    ) -> Result<(), PlatformError> {
        let res = self
            .inner
            .release_held_inputs_not_in(run_id, geometry_epoch, keep);
        self.sync_new_records();
        res
    }

    fn held_inputs(&self) -> HeldInputs {
        self.inner.held_inputs()
    }

    fn emergency_release_all(&self) {
        self.inner.emergency_release_all();
        self.sync_new_records();
    }
}

fn frame_from_bgr(seq: u64, captured_at: Instant, img: &BgrImage) -> Frame {
    Frame {
        seq,
        captured_at,
        captured_at_reliable: true,
        system_relative_time_100ns: Some((seq as i64) * 300_000),
        geometry_epoch: 1,
        width: img.width(),
        height: img.height(),
        bgr: img.data().to_vec(),
    }
}

// ===========================================================================
// Test 1: Rod Equipped / Tab Tool Wheel Switch / Fail-Closed Zero Residual
// ===========================================================================

#[test]
fn rod_equip_already_equipped_wheel_switch_and_fail_closed() {
    let vision = FishingVision::new().unwrap();
    let cfg = RodEquipConfig::default();

    // 1A: Already equipped -> immediate return with 0 inputs.
    {
        let clock = Arc::new(MockClock::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        let frames = ResponsiveFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&input) as Arc<dyn InputController>,
            Box::new(|seq, now, _held| {
                let mut img = base_water_scene();
                draw_tool_tab(&mut img);
                draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                frame_from_bgr(seq, now, &img)
            }),
        );
        let ctx = TaskContext::new(
            1,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            clock,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );
        let outcome = ensure_fishing_rod_equipped(&ctx, &vision, &cfg).unwrap();
        assert_eq!(outcome, RodEquipOutcome::AlreadyEquipped);
        assert!(input.timed_records().is_empty());
    }

    // 1B: Unequipped -> Tab wheel opens -> move_rel highlights rod -> Tab release -> post-action frame verifies equipped.
    {
        #[derive(Default)]
        struct WheelState {
            rod_equipped: bool,
            rod_highlighted: bool,
            tab_was_held: bool,
        }
        let state = Arc::new(Mutex::new(WheelState::default()));
        let clock = Arc::new(MockClock::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        let st_obs = Arc::clone(&state);
        input.set_observer(Box::new(move |rec, _t| {
            let mut st = st_obs.lock().unwrap();
            match rec {
                RecordedInput::SetHeldDiff {
                    keys_down, keys_up, ..
                } => {
                    if keys_down.contains(&LogicalKey::ToolWheel) {
                        st.tab_was_held = true;
                    }
                    if keys_up.contains(&LogicalKey::ToolWheel) && st.rod_highlighted {
                        st.rod_equipped = true;
                    }
                }
                RecordedInput::Action(InputAction::MoveRel3d { dx, dy }) => {
                    if st.tab_was_held && *dy < -80 && dx.abs() <= 40 {
                        st.rod_highlighted = true;
                    }
                }
                _ => {}
            }
        }));
        let st_prod = Arc::clone(&state);
        let frames = ResponsiveFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&input) as Arc<dyn InputController>,
            Box::new(move |seq, now, held| {
                let st = st_prod.lock().unwrap();
                let mut img = base_water_scene();
                if held.keys.contains(&LogicalKey::ToolWheel) {
                    draw_wheel_with_rod(&mut img, RefPoint::new(640, 220), st.rod_highlighted);
                } else {
                    draw_tool_tab(&mut img);
                    if st.rod_equipped {
                        draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                    }
                }
                frame_from_bgr(seq, now, &img)
            }),
        );
        let ctx = TaskContext::new(
            1,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            clock,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );
        let outcome = ensure_fishing_rod_equipped(&ctx, &vision, &cfg).unwrap();
        assert_eq!(outcome, RodEquipOutcome::SwitchedViaWheel { attempts: 1 });
        assert!(input.held_inputs().is_empty(), "Tab must be cleanly released");
        input.assert_zero_move_abs();
    }

    // 1C: Wheel never shows rod slot -> retries max_attempts (3), fails closed, zero residual keys.
    {
        let clock = Arc::new(MockClock::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        let frames = ResponsiveFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&input) as Arc<dyn InputController>,
            Box::new(|seq, now, _held| {
                let mut img = base_water_scene();
                draw_tool_tab(&mut img);
                frame_from_bgr(seq, now, &img)
            }),
        );
        let ctx = TaskContext::new(
            1,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            clock,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );
        let err = ensure_fishing_rod_equipped(&ctx, &vision, &cfg).unwrap_err();
        assert!(matches!(err, RuntimeError::Other(_)));
        assert!(
            input.held_inputs().is_empty(),
            "fail-closed must leave zero held inputs"
        );
        let tab_downs = input
            .timed_records()
            .iter()
            .filter(|(_, r)| {
                matches!(r, RecordedInput::SetHeldDiff { keys_down, .. } if keys_down.contains(&LogicalKey::ToolWheel))
            })
            .count();
        assert_eq!(tab_downs, 3, "should attempt Tab wheel exactly 3 times");
        input.assert_zero_move_abs();
    }
}

// ===========================================================================
// Test 2: `reset_active_rod` Recovers Active Aiming & Active Cast Line
// ===========================================================================

#[test]
fn reset_active_rod_recovers_aiming_and_cast_in_water_without_move_abs() {
    let vision = FishingVision::new().unwrap();
    let cfg = RodEquipConfig::default();

    // Active line cast in water -> requires 3D pure LMB pulse retract -> returns to idle rod.
    let active_in_water = Arc::new(Mutex::new(true));
    let clock = Arc::new(MockClock::new());
    let input = TimedMockInput::new(Arc::clone(&clock));
    let st_obs = Arc::clone(&active_in_water);
    input.set_observer(Box::new(move |rec, _t| {
        if let RecordedInput::SetHeldDiff {
            left_change: Some(true),
            ..
        } = rec
        {
            *st_obs.lock().unwrap() = false;
        }
    }));
    let st_prod = Arc::clone(&active_in_water);
    let frames = ResponsiveFrameSource::new(
        Arc::clone(&clock),
        Arc::clone(&input) as Arc<dyn InputController>,
        Box::new(move |seq, now, _held| {
            let mut img = base_water_scene();
            if *st_prod.lock().unwrap() {
                draw_white_rod_icon(&mut img, ROD_ACTION_ACTIVE_ROI);
            } else {
                draw_tool_tab(&mut img);
                draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
            }
            frame_from_bgr(seq, now, &img)
        }),
    );
    let ctx = TaskContext::new(
        1,
        frames,
        Arc::clone(&input) as Arc<dyn InputController>,
        Arc::new(StopSignal::new()),
        clock,
        Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
        None,
    );

    assert!(reset_active_rod(&ctx, &vision, &cfg).unwrap());
    assert!(input.held_inputs().is_empty());
    input.assert_zero_move_abs();
}

// ===========================================================================
// Test 3: `pitch_to_top_down` Pure MoveRel3d & Stop Interrupt
// ===========================================================================

#[test]
fn pitch_to_top_down_emits_only_move_rel_and_respects_stop_signal() {
    let clock = Arc::new(MockClock::new());
    let input = TimedMockInput::new(Arc::clone(&clock));
    let stop = Arc::new(StopSignal::new());
    let base_img = base_water_scene();
    let frame = frame_from_bgr(1, clock.now(), &base_img);
    let frames = ResponsiveFrameSource::new(
        Arc::clone(&clock),
        Arc::clone(&input) as Arc<dyn InputController>,
        Box::new(move |seq, now, _| frame_from_bgr(seq, now, &base_img)),
    );
    let ctx = TaskContext::new(
        1,
        frames,
        Arc::clone(&input) as Arc<dyn InputController>,
        Arc::clone(&stop),
        Arc::clone(&clock) as Arc<dyn Clock>,
        Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
        None,
    );

    let steps = pitch_to_top_down(&ctx, &frame, &PitchConfig::default()).unwrap();
    assert_eq!(steps, 12);
    let rel_moves: Vec<_> = input
        .timed_records()
        .into_iter()
        .filter_map(|(_, r)| match r {
            RecordedInput::Action(InputAction::MoveRel3d { dx, dy }) => Some((dx, dy)),
            _ => None,
        })
        .collect();
    assert_eq!(rel_moves.len(), 12);
    assert!(rel_moves.iter().all(|&(dx, dy)| dx == 0 && dy == 240));
    input.assert_zero_move_abs();

    // Mid-pitch stop interrupt
    let stop_after = Arc::clone(&stop);
    let seen = Arc::new(AtomicU64::new(0));
    input.set_observer(Box::new(move |rec, _| {
        if matches!(rec, RecordedInput::Action(InputAction::MoveRel3d { .. })) {
            if seen.fetch_add(1, Ordering::SeqCst) + 1 >= 3 {
                stop_after.trigger(StopReason::Hotkey);
            }
        }
    }));
    let fresh = frame_from_bgr(2, clock.now(), &base_water_scene());
    let err = pitch_to_top_down(&ctx, &fresh, &PitchConfig::default()).unwrap_err();
    assert!(matches!(err, RuntimeError::Stopped(Some(StopReason::Hotkey))));
}

// ===========================================================================
// Test 4: `flick_cast` Convergence + Calibration Atomic Persistence + Corrupt + ReadOnly
// ===========================================================================

#[test]
fn flick_cast_converges_persists_atomically_recovers_corrupt_and_respects_readonly() {
    let vision = FishingVision::new().unwrap();
    let stamina = StaminaVision::new().unwrap();
    let tmp = make_temp_dir("cal");
    let config_path = tmp.0.join("petit-kit.json");
    let cal_path = calibration_path_beside(&config_path);
    assert_eq!(cal_path, tmp.0.join(DEFAULT_CALIBRATION_FILENAME));

    // 4A: Responsive 2D reticle physics with true gain 0.25 px/mickey (vs default 0.3125).
    let reticle_pos = Arc::new(Mutex::new((500.0_f64, 280.0_f64)));
    let target = RefPoint::new(640, 340);
    let clock = Arc::new(MockClock::new());
    let input = TimedMockInput::new(Arc::clone(&clock));
    let rp_obs = Arc::clone(&reticle_pos);
    input.set_observer(Box::new(move |rec, _| {
        if let RecordedInput::Action(InputAction::MoveRel3d { dx, dy }) = rec {
            let mut pos = rp_obs.lock().unwrap();
            pos.0 = (pos.0 + f64::from(*dx) * 0.25).clamp(120.0, 1160.0);
            pos.1 = (pos.1 + f64::from(*dy) * 0.25).clamp(120.0, 600.0);
        }
    }));
    let rp_prod = Arc::clone(&reticle_pos);
    let frames = ResponsiveFrameSource::new(
        Arc::clone(&clock),
        Arc::clone(&input) as Arc<dyn InputController>,
        Box::new(move |seq, now, held| {
            let mut img = base_water_scene();
            if held.left_mouse {
                let (rx, ry) = *rp_prod.lock().unwrap();
                draw_cast_reticle(&mut img, RefPoint::new(rx.round() as u32, ry.round() as u32), false);
            } else {
                draw_tool_tab(&mut img);
            }
            frame_from_bgr(seq, now, &img)
        }),
    );
    let ctx = TaskContext::new(
        1,
        frames,
        Arc::clone(&input) as Arc<dyn InputController>,
        Arc::new(StopSignal::new()),
        Arc::clone(&clock) as Arc<dyn Clock>,
        Arc::new(DiagnosticWriter::with_defaults(tmp.0.clone())),
        None,
    );

    let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
    let mut tracker = AdaptiveFlickTracker::new(CalibrationStore::read_write(&cal_path));
    let mut classifier = |_bgr: &BgrImage, cx: i32, cy: i32| -> Result<ReticleClassification, VisionError> {
        let dist = f64::from(cx - target.x as i32).hypot(f64::from(cy - target.y as i32));
        if dist <= 28.0 {
            Ok(make_cls(ReticleClass::Solid))
        } else {
            Ok(make_cls(ReticleClass::Miss))
        }
    };
    let cast_cfg = FlickCastConfig {
        target,
        tolerance_px: 20.0,
        ..Default::default()
    };

    let outcome = flick_cast(
        &ctx,
        &vision,
        &stamina,
        &mut guard,
        &mut classifier,
        &mut tracker,
        &cast_cfg,
    )
    .unwrap();
    match outcome {
        FlickCastOutcome::CastReleased {
            drop_xy,
            steps,
            calibration_saved,
        } => {
            assert!(steps >= 2, "should steer across >= 2 steps to confirm gain");
            assert!(calibration_saved, "ReadWrite mode must persist calibration");
            let err = f64::from(drop_xy.x as i32 - target.x as i32)
                .hypot(f64::from(drop_xy.y as i32 - target.y as i32));
            assert!(err <= 20.0, "drop_xy {drop_xy:?} should converge within tolerance");
        }
        other => panic!("expected CastReleased, got {other:?}"),
    }
    assert!(input.held_inputs().is_empty(), "LMB must be released after cast");
    input.assert_zero_move_abs();

    // Reload from disk and verify exact confirmed calibration + zero stale .tmp files.
    assert!(cal_path.exists());
    let entries: Vec<_> = fs::read_dir(&tmp.0)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().to_string())
        .collect();
    assert!(
        entries.iter().all(|n| !n.ends_with(".tmp")),
        "atomic write must leave zero .tmp files, found {entries:?}"
    );
    let reloaded = CalibrationStore::read_only(Some(cal_path.clone())).load();
    assert_eq!(reloaded.x.confidence, CalibrationConfidence::Confirmed);
    assert!(
        (reloaded.x.px_per_mickey - 0.25).abs() < 0.03,
        "expected calibrated X gain ~0.25, got {}",
        reloaded.x.px_per_mickey
    );

    // 4B: Corrupt JSON degrades gracefully to default without panicking.
    fs::write(&cal_path, "{ not valid json !!!").unwrap();
    let recovered = CalibrationStore::read_write(&cal_path).load();
    assert_eq!(recovered, FlickCalibration::default());
    assert!((recovered.x.px_per_mickey - DEFAULT_PX_PER_MICKEY).abs() < 1e-9);

    // Out-of-range gain also degrades gracefully.
    fs::write(
        &cal_path,
        r#"{"version":1,"x":{"px_per_mickey":999.0,"ema_px_per_mickey":999.0,"sample_count":3,"confidence":"confirmed","recent_samples":[]},"y":{"px_per_mickey":0.3125,"ema_px_per_mickey":0.3125,"sample_count":0,"confidence":"cold","recent_samples":[]}}"#,
    )
    .unwrap();
    assert_eq!(
        CalibrationStore::read_only(Some(cal_path.clone())).load(),
        FlickCalibration::default()
    );

    // 4C: ReadOnly mode NEVER writes to disk even after a successful cast.
    let readonly_dir = make_temp_dir("cal_ro");
    let ro_path = readonly_dir.0.join("fishing_calibration.json");
    *reticle_pos.lock().unwrap() = (640.0, 340.0);
    let mut ro_tracker = AdaptiveFlickTracker::new(CalibrationStore::read_only(Some(ro_path.clone())));
    let ro_cfg = FlickCastConfig {
        initial_hint: Some(target),
        ..cast_cfg
    };
    let ro_out = flick_cast(
        &ctx,
        &vision,
        &stamina,
        &mut guard,
        &mut classifier,
        &mut ro_tracker,
        &ro_cfg,
    )
    .unwrap();
    assert!(matches!(
        ro_out,
        FlickCastOutcome::CastReleased {
            calibration_saved: false,
            ..
        }
    ));
    assert!(
        !ro_path.exists(),
        "ReadOnly replay mode must NEVER write calibration file to disk"
    );
}

// ===========================================================================
// Test 5: `flick_cast` Red Out-of-Range Cancel & Timeout Cancel Pull
// ===========================================================================

#[test]
fn flick_cast_red_cancel_and_timeout_cancel_pull_leave_zero_held_and_zero_move_abs() {
    let vision = FishingVision::new().unwrap();
    let stamina = StaminaVision::new().unwrap();

    // 5A: Consecutive Red -> immediate cancel, calibration discarded.
    {
        let clock = Arc::new(MockClock::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        let frames = ResponsiveFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&input) as Arc<dyn InputController>,
            Box::new(|seq, now, held| {
                let mut img = base_water_scene();
                if held.left_mouse {
                    draw_cast_reticle(&mut img, RefPoint::new(640, 260), true);
                } else {
                    draw_tool_tab(&mut img);
                }
                frame_from_bgr(seq, now, &img)
            }),
        );
        let ctx = TaskContext::new(
            1,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );
        let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
        let mut tracker = AdaptiveFlickTracker::new(CalibrationStore::memory_only());
        let mut red_cls = |_: &BgrImage, _: i32, _: i32| Ok(make_cls(ReticleClass::Red));
        let out = flick_cast(
            &ctx,
            &vision,
            &stamina,
            &mut guard,
            &mut red_cls,
            &mut tracker,
            &FlickCastConfig {
                initial_hint: Some(RefPoint::new(640, 320)),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(
            matches!(
                out,
                FlickCastOutcome::Cancelled {
                    reason: FlickCancelReason::OutOfRangeRed,
                    on_red: true,
                    steps,
                } if steps >= 1
            ),
            "stuck Red reticle must attempt relative push then cancel safely with OutOfRangeRed, got {out:?}"
        );
        assert_eq!(guard.stats().cancelled, 1);
        assert!(input.held_inputs().is_empty());
        input.assert_zero_move_abs();
    }

    // 5B: Timeout while stuck on Miss -> shoreward cancel pull onto Red -> safe cancel.
    {
        let pulled_to_red = Arc::new(Mutex::new(false));
        let clock = Arc::new(MockClock::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        let p_obs = Arc::clone(&pulled_to_red);
        input.set_observer(Box::new(move |rec, _| {
            if let RecordedInput::Action(InputAction::MoveRel3d { dx: 0, dy }) = rec {
                if *dy >= 200 {
                    *p_obs.lock().unwrap() = true;
                }
            }
        }));
        let frames = ResponsiveFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&input) as Arc<dyn InputController>,
            Box::new(|seq, now, held| {
                let mut img = base_water_scene();
                if held.left_mouse {
                    draw_cast_reticle(&mut img, RefPoint::new(500, 320), true);
                } else {
                    draw_tool_tab(&mut img);
                }
                frame_from_bgr(seq, now, &img)
            }),
        );
        let ctx = TaskContext::new(
            1,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );
        let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
        let mut tracker = AdaptiveFlickTracker::new(CalibrationStore::memory_only());
        let p_cls = Arc::clone(&pulled_to_red);
        let mut cls = move |_: &BgrImage, _: i32, _: i32| {
            if *p_cls.lock().unwrap() {
                Ok(make_cls(ReticleClass::Red))
            } else {
                Ok(make_cls(ReticleClass::Miss))
            }
        };
        let cfg = FlickCastConfig {
            target: RefPoint::new(640, 320),
            timeout_ms: 140,
            initial_appear_wait_ms: 40,
            step_settle_ms: 60,
            cancel_pull_steps: 2,
            initial_hint: Some(RefPoint::new(500, 320)),
            ..Default::default()
        };
        let out = flick_cast(
            &ctx,
            &vision,
            &stamina,
            &mut guard,
            &mut cls,
            &mut tracker,
            &cfg,
        )
        .unwrap();
        assert!(matches!(
            out,
            FlickCastOutcome::Cancelled {
                reason: FlickCancelReason::Timeout,
                on_red: true,
                ..
            }
        ));
        assert!(input.held_inputs().is_empty());
        input.assert_zero_move_abs();
    }
}

// ===========================================================================
// Test 6: `wait_for_bite` Normal Bite, Bobber Escape Early Retract, Timeout
// ===========================================================================

#[test]
fn wait_for_bite_handles_bite_bobber_escape_and_timeout() {
    let vision = FishingVision::new().unwrap();
    let dialogue = DialogueDetector::new().unwrap();
    let stamina = StaminaVision::new().unwrap();

    // 6A: Normal bite detected on frame 4.
    {
        let clock = Arc::new(MockClock::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        let frames = ResponsiveFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&input) as Arc<dyn InputController>,
            Box::new(|seq, now, _| {
                let mut img = base_water_scene();
                if seq >= 3 {
                    draw_bite_icon(&mut img, 540, 260);
                }
                frame_from_bgr(seq, now, &img)
            }),
        );
        let ctx = TaskContext::new(
            1,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );
        let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
        let out = wait_for_bite::<fn(&FrameView<'_>, Instant, Instant) -> bool>(
            &ctx,
            &vision,
            &dialogue,
            &stamina,
            &mut guard,
            &WaitBiteConfig::default(),
            None,
        )
        .unwrap();
        assert!(matches!(out, BiteOutcome::Bitten { .. }));
        input.assert_zero_move_abs();
    }

    // 6B: Inland bobber visible initially then vanishes after grace -> early escape + 3D retract!
    {
        let mut water_mask = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
        for y in 180..540usize {
            for x in 200..600usize {
                water_mask[y * (REF_WIDTH as usize) + x] = 255;
            }
        }
        let retracted_flag = Arc::new(Mutex::new(false));
        let clock = Arc::new(MockClock::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        let r_obs = Arc::clone(&retracted_flag);
        input.set_observer(Box::new(move |rec, _| {
            if let RecordedInput::SetHeldDiff {
                left_change: Some(true),
                ..
            } = rec
            {
                *r_obs.lock().unwrap() = true;
            }
        }));
        let r_prod = Arc::clone(&retracted_flag);
        let frames = ResponsiveFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&input) as Arc<dyn InputController>,
            Box::new(move |seq, now, _| {
                let mut img = base_water_scene();
                if *r_prod.lock().unwrap() {
                    draw_tool_tab(&mut img);
                    draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                } else if seq <= 3 {
                    draw_inland_bobber(&mut img, 360, 340);
                }
                frame_from_bgr(seq, now, &img)
            }),
        );
        let ctx = TaskContext::new(
            1,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );
        let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
        let mut monitor = InlandBobberEscapeMonitor::new(&vision, &water_mask, 100, 2);
        let cfg = WaitBiteConfig {
            timeout_ms: 10_000,
            poll_interval_ms: 60,
            ..Default::default()
        };
        let out = wait_for_bite(
            &ctx,
            &vision,
            &dialogue,
            &stamina,
            &mut guard,
            &cfg,
            Some(|view: &FrameView<'_>, now, start| monitor.check_escaped(view, now, start)),
        )
        .unwrap();
        assert!(matches!(out, BiteOutcome::Escaped { retracted: true }));
        assert_eq!(guard.stats().escaped, 1);
        assert!(clock.elapsed_since_base() < Duration::from_secs(2));
        input.assert_zero_move_abs();
    }

    // 6C: Bite timeout -> safe retract + timed_out counter incremented.
    {
        let retracted_flag = Arc::new(Mutex::new(false));
        let clock = Arc::new(MockClock::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        let r_obs = Arc::clone(&retracted_flag);
        input.set_observer(Box::new(move |rec, _| {
            if let RecordedInput::SetHeldDiff {
                left_change: Some(true),
                ..
            } = rec
            {
                *r_obs.lock().unwrap() = true;
            }
        }));
        let r_prod = Arc::clone(&retracted_flag);
        let frames = ResponsiveFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&input) as Arc<dyn InputController>,
            Box::new(move |seq, now, _| {
                let mut img = base_water_scene();
                if *r_prod.lock().unwrap() {
                    draw_tool_tab(&mut img);
                }
                frame_from_bgr(seq, now, &img)
            }),
        );
        let ctx = TaskContext::new(
            1,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );
        let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
        let cfg = WaitBiteConfig {
            timeout_ms: 120,
            poll_interval_ms: 60,
            ..Default::default()
        };
        let out = wait_for_bite::<fn(&FrameView<'_>, Instant, Instant) -> bool>(
            &ctx,
            &vision,
            &dialogue,
            &stamina,
            &mut guard,
            &cfg,
            None,
        )
        .unwrap();
        assert!(matches!(out, BiteOutcome::TimedOut { retracted: true }));
        assert_eq!(guard.stats().timed_out, 1);
        input.assert_zero_move_abs();
    }
}

// ===========================================================================
// Test 7: `run_reel_loop` Q5 < 70 ms (45 ms / >= 2 Frames) Fast Release + Catch Dialogue
// ===========================================================================

#[test]
fn reel_loop_q5_sub_70ms_red_release_recovery_and_zero_ocr_dialogue_dismissal() {
    let vision = FishingVision::new().unwrap();
    let dialogue = Arc::new(DialogueDetector::new().unwrap());
    let stamina = Arc::new(StaminaVision::new().unwrap());

    // State machine sequence:
    // - seq 1 (initial): water (LMB pressed at t=0ms)
    // - seq 2 (t=22ms): red line frame #1 (still held; timestamp intentionally stale > 250ms TTL!)
    // - seq 3 (t=44ms): red line frame #2 -> IMMEDIATE pure LMB release at <= 45ms (< 70ms!)
    // - seq 4..6: red cleared + cooldown >= 45ms -> LMB re-engaged!
    // - seq 7: catch dialogue Waiting (dots -> must NOT press F)
    // - seq 8: catch dialogue Teardrop (taps F -> advances to Choice)
    // - seq 9: catch dialogue Choice (taps F -> clears to idle HUD)
    // - seq 10+: idle HUD
    let dialogue_stage = Arc::new(Mutex::new(0usize)); // 0=reel, 1=waiting, 2=teardrop, 3=choice, 4=done
    let saw_rehold = Arc::new(Mutex::new(false));
    let clock = Arc::new(MockClock::new());
    let input = TimedMockInput::new(Arc::clone(&clock));

    let ds_obs = Arc::clone(&dialogue_stage);
    let rh_obs = Arc::clone(&saw_rehold);
    let press_count = Arc::new(AtomicU64::new(0));
    input.set_observer(Box::new(move |rec, _| match rec {
        RecordedInput::SetHeldDiff {
            left_change: Some(true),
            ..
        } => {
            if press_count.fetch_add(1, Ordering::SeqCst) >= 1 {
                *rh_obs.lock().unwrap() = true;
            }
        }
        RecordedInput::Action(InputAction::KeyUp(LogicalKey::Interact)) => {
            let mut st = ds_obs.lock().unwrap();
            if *st == 2 || *st == 3 {
                *st += 1;
            }
        }
        _ => {}
    }));

    let ds_prod = Arc::clone(&dialogue_stage);
    let rh_prod = Arc::clone(&saw_rehold);
    let frames = ResponsiveFrameSource::new(
        Arc::clone(&clock),
        Arc::clone(&input) as Arc<dyn InputController>,
        Box::new(move |seq, now, _held| {
            let mut img = base_water_scene();
            let mut st = ds_prod.lock().unwrap();
            if *st == 0 {
                if seq == 2 || seq == 3 {
                    draw_dynamic_red_line(&mut img);
                    // Simulate stale frame older than DEFAULT_INTENT_TTL (250ms) to prove
                    // Q5 pure release is exempt from TTL expiration!
                    let stale_ts = now
                        .checked_sub(DEFAULT_INTENT_TTL + Duration::from_millis(120))
                        .unwrap_or(now);
                    return frame_from_bgr(seq, stale_ts, &img);
                }
                if *rh_prod.lock().unwrap() {
                    *st = 1; // enter Waiting dialogue after re-hold succeeded
                }
            }
            match *st {
                1 => {
                    draw_dialogue(&mut img, SynthDialogue::Waiting);
                    *st = 2; // next frame transitions to Teardrop without needing F
                }
                2 => draw_dialogue(&mut img, SynthDialogue::Teardrop),
                3 => draw_dialogue(&mut img, SynthDialogue::Choice),
                4 => {
                    draw_tool_tab(&mut img);
                    draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                }
                _ => {}
            }
            frame_from_bgr(seq, now, &img)
        }),
    );

    let ctx = TaskContext::new(
        1,
        frames,
        Arc::clone(&input) as Arc<dyn InputController>,
        Arc::new(StopSignal::new()),
        Arc::clone(&clock) as Arc<dyn Clock>,
        Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
        None,
    );

    // Mount press-only PreEmitHook safety guard to verify dialogue press blocking + permit + pure-release bypass.
    let pre_emit = FishingPreEmitGuard::new(
        Arc::clone(&dialogue),
        Arc::clone(&stamina),
        StaminaGuardPolicy::default(),
    );
    pre_emit.register_on(&ctx);

    let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
    let reel_cfg = ReelConfig::default();

    let outcome = run_reel_loop(
        &ctx,
        &vision,
        &dialogue,
        &stamina,
        &mut guard,
        Some(&pre_emit),
        &reel_cfg,
    )
    .unwrap();

    assert_eq!(
        outcome,
        ReelOutcome::Caught {
            is_new_dialogue: true,
            red_releases: 1,
            dialogue_steps: 2,
        }
    );
    assert_eq!(guard.stats().catches, 1);
    assert_eq!(guard.stats().new_catches, 1);
    assert_eq!(guard.stats().red_line_releases, 1);
    assert_eq!(guard.stats().dialogues_dismissed, 1);

    // Verify Q5 core timing invariant: first LMB press -> first LMB release took < MIN_KEY_PULSE_MS (70ms)!
    let recs = input.timed_records();
    let first_down_t = recs
        .iter()
        .find_map(|(t, r)| match r {
            RecordedInput::SetHeldDiff {
                left_change: Some(true),
                ..
            } => Some(*t),
            _ => None,
        })
        .expect("expected initial LMB down");
    let first_up_t = recs
        .iter()
        .find_map(|(t, r)| match r {
            RecordedInput::SetHeldDiff {
                left_change: Some(false),
                ..
            } => Some(*t),
            _ => None,
        })
        .expect("expected Q5 red-line fast LMB up");
    let hold_dur = first_up_t.saturating_sub(first_down_t);
    assert!(
        hold_dur < Duration::from_millis(MIN_KEY_PULSE_MS),
        "Q5 VIOLATION: red-line release took {hold_dur:?}, must be strictly < MIN_KEY_PULSE_MS ({MIN_KEY_PULSE_MS}ms)"
    );

    // Verify LMB resumed pulling after red cleared and cooldown elapsed.
    let rehold_t = recs
        .iter()
        .skip_while(|(_, r)| {
            !matches!(
                r,
                RecordedInput::SetHeldDiff {
                    left_change: Some(false),
                    ..
                }
            )
        })
        .find_map(|(t, r)| match r {
            RecordedInput::SetHeldDiff {
                left_change: Some(true),
                ..
            } => Some(*t),
            _ => None,
        })
        .expect("expected LMB pull to resume after red cleared");
    assert!(
        rehold_t.saturating_sub(first_up_t) >= Duration::from_millis(45),
        "resume pull must respect 45ms safe cooldown"
    );

    assert!(input.held_inputs().is_empty());
    input.assert_zero_move_abs();

    // Also verify PreEmitHook blocks stray press during dialogue when permit is NOT held.
    let mut dlg_img = base_water_scene();
    draw_dialogue(&mut dlg_img, SynthDialogue::Teardrop);
    let dlg_frame = frame_from_bgr(99, clock.now(), &dlg_img);
    assert!(matches!(
        pre_emit.evaluate(&dlg_frame, &InputAction::KeyDown(LogicalKey::MoveForward)),
        EmitGuardDecision::Abort(_)
    ));
    {
        let _permit = pre_emit
            .allow_dialogue_advance_for_frame(dlg_frame.seq, DialogueKind::Teardrop)
            .expect("Teardrop should be advanceable");
        assert_eq!(
            pre_emit.evaluate(&dlg_frame, &InputAction::KeyDown(LogicalKey::Interact)),
            EmitGuardDecision::Allow
        );
        assert!(matches!(
            pre_emit.evaluate(&dlg_frame, &InputAction::KeyDown(LogicalKey::MoveForward)),
            EmitGuardDecision::Abort(_)
        ));
    }
    // Bounded step limit on stubborn dialogue (never infinite loops).
    let stub_clock = Arc::new(MockClock::new());
    let stub_input = TimedMockInput::new(Arc::clone(&stub_clock));
    let stub_frames = ResponsiveFrameSource::new(
        Arc::clone(&stub_clock),
        Arc::clone(&stub_input) as Arc<dyn InputController>,
        Box::new(|seq, now, _| {
            let mut img = base_water_scene();
            draw_dialogue(&mut img, SynthDialogue::Teardrop);
            frame_from_bgr(seq, now, &img)
        }),
    );
    let stub_ctx = TaskContext::new(
        1,
        stub_frames,
        Arc::clone(&stub_input) as Arc<dyn InputController>,
        Arc::new(StopSignal::new()),
        stub_clock,
        Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
        None,
    );
    let stub_out = dismiss_catch_dialogue(
        &stub_ctx,
        &vision,
        &dialogue,
        None,
        None,
        &DialogueDismissConfig {
            max_steps: 3,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(stub_out, DialogueDismissOutcome::StepLimitReached { steps: 3 });
}

// ===========================================================================
// Test 8: Stamina Exhaustion -> Immediate Release + UID-Masked Diag + SafetyStop
// ===========================================================================

#[test]
fn stamina_exhaustion_releases_all_inputs_saves_uid_masked_diag_and_safety_stops() {
    let vision = FishingVision::new().unwrap();
    let dialogue = DialogueDetector::new().unwrap();
    let stamina = StaminaVision::new().unwrap();
    let diag_dir = make_temp_dir("stamina_diag");

    // 8A: Zero hunger mid-reel while LMB is held -> immediate LMB release + UID-masked diag + SafetyStop.
    {
        let clock = Arc::new(MockClock::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        let frames = ResponsiveFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&input) as Arc<dyn InputController>,
            Box::new(|seq, now, _| {
                let mut img = base_water_scene();
                // Fill bottom-right UID corner with bright non-zero pixels to prove masking!
                fill_rect(&mut img, RefRect::new(1120, 692, 160, 28), [220, 230, 240]);
                if seq >= 3 {
                    draw_zero_hunger(&mut img);
                }
                frame_from_bgr(seq, now, &img)
            }),
        );
        let diag_writer = Arc::new(DiagnosticWriter::with_defaults(diag_dir.0.clone()));
        let ctx = TaskContext::new(
            1,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::clone(&diag_writer),
            None,
        );
        let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
        let err = run_reel_loop(
            &ctx,
            &vision,
            &dialogue,
            &stamina,
            &mut guard,
            None,
            &ReelConfig::default(),
        )
        .unwrap_err();
        match err {
            RuntimeError::SafetyStop { code, .. } => assert_eq!(code, "stamina_zero_hunger"),
            other => panic!("expected SafetyStop(stamina_zero_hunger), got {other:?}"),
        }
        assert!(
            input.held_inputs().is_empty(),
            "stamina SafetyStop must release all held inputs immediately"
        );
        input.assert_zero_move_abs();

        // Flush async diagnostic writer by dropping ctx & writer, then verify UID mask is 100% zeroed.
        drop(ctx);
        drop(diag_writer);
        let pngs: Vec<PathBuf> = fs::read_dir(&diag_dir.0)
            .unwrap()
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("png"))
            .collect();
        assert!(!pngs.is_empty(), "expected UID-masked diagnostic PNG to be saved");
        let (w, h, bgr) = decode_png_to_bgr24(&pngs[0]).unwrap();
        let (_, residual) = verify_uid_mask_zeroed(&bgr, w, h);
        assert_eq!(residual, 0, "persisted diagnostic PNG must have zeroed UID mask");
    }

    // 8B: Verify all 4 StaminaVision signals (no_stamina_icon, center_toast_pill, empty_food_slot).
    {
        let clock = Arc::new(MockClock::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        let frames = ResponsiveFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&input) as Arc<dyn InputController>,
            Box::new(|seq, now, _| frame_from_bgr(seq, now, &base_water_scene())),
        );
        let ctx = TaskContext::new(
            1,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );
        let default_guard = FishingStopGuard::new(
            FishingStopPolicy {
                save_safety_diagnostics: false,
                ..Default::default()
            },
            clock.now(),
        );
        let strict_guard = FishingStopGuard::new(
            FishingStopPolicy {
                stamina_policy: StaminaGuardPolicy::all_signals(),
                save_safety_diagnostics: false,
                ..Default::default()
            },
            clock.now(),
        );

        let mut img_toast = base_water_scene();
        draw_no_stamina_toast(&mut img_toast);
        let f_toast = Arc::new(frame_from_bgr(10, clock.now(), &img_toast));
        let err = default_guard
            .check_stamina(&ctx, &stamina, &f_toast, &FrameView::new(&f_toast).unwrap())
            .unwrap_err();
        assert!(matches!(err, RuntimeError::SafetyStop { ref code, .. } if code == "stamina_no_stamina_icon"));

        let mut img_pill = base_water_scene();
        draw_center_toast_pill(&mut img_pill);
        let f_pill = Arc::new(frame_from_bgr(11, clock.now(), &img_pill));
        let v_pill = FrameView::new(&f_pill).unwrap();
        // Default policy does NOT halt solely on top-center dark toast pill (avoids false stops on
        // brown farmland + white patrol lines passing through LOW_STAMINA_TOAST_ROI).
        let snap_pill = default_guard
            .check_stamina(&ctx, &stamina, &f_pill, &v_pill)
            .unwrap();
        assert!(snap_pill.center_toast_pill);
        assert!(!snap_pill.no_stamina_icon);
        assert!(!snap_pill.zero_hunger);
        // Explicit opt-in policy (`stop_on_center_toast_pill: true`) still triggers SafetyStop.
        let opt_in_pill_guard = FishingStopGuard::new(
            FishingStopPolicy {
                stamina_policy: StaminaGuardPolicy {
                    stop_on_center_toast_pill: true,
                    ..Default::default()
                },
                save_safety_diagnostics: false,
                ..Default::default()
            },
            clock.now(),
        );
        let err = opt_in_pill_guard
            .check_stamina(&ctx, &stamina, &f_pill, &v_pill)
            .unwrap_err();
        assert!(matches!(err, RuntimeError::SafetyStop { ref code, .. } if code == "stamina_center_toast"));
        // Strict all_signals policy also triggers on center_toast_pill.
        let err = strict_guard
            .check_stamina(&ctx, &stamina, &f_pill, &v_pill)
            .unwrap_err();
        assert!(matches!(err, RuntimeError::SafetyStop { ref code, .. } if code == "stamina_center_toast"));

        let mut img_empty = base_water_scene();
        draw_empty_food_slot(&mut img_empty);
        let f_empty = Arc::new(frame_from_bgr(12, clock.now(), &img_empty));
        let v_empty = FrameView::new(&f_empty).unwrap();
        // Default policy allows fishing with full stamina and empty quick-food slot.
        let snap = default_guard
            .check_stamina(&ctx, &stamina, &f_empty, &v_empty)
            .unwrap();
        assert!(snap.food_slot_empty);
        // Strict all_signals policy stops on standalone empty food slot.
        let err = strict_guard
            .check_stamina(&ctx, &stamina, &f_empty, &v_empty)
            .unwrap_err();
        assert!(matches!(err, RuntimeError::SafetyStop { ref code, .. } if code == "stamina_food_slot_empty"));
    }
}

// ===========================================================================
// Test 9: FishingStopGuard Limits, TargetFishQuality, Config Compat & Panic Unwind Cleanup
// ===========================================================================

#[test]
fn stop_guard_limits_target_quality_config_compat_and_panic_release() {
    // 9A: PondFishingConfig & CoastalFishingConfig backwards-compatible JSON deserialization.
    let old_pond_json = r#"{"max_catches": 10, "no_catch_timeout_min": 5}"#;
    let pond_cfg: PondFishingConfig = serde_json::from_str(old_pond_json).unwrap();
    assert_eq!(pond_cfg.target_quality, TargetFishQuality::All);
    assert_eq!(pond_cfg.max_catches, 10);
    assert!(pond_cfg.auto_eat, "legacy PondFishingConfig JSON must default auto_eat=true");

    let gold_coastal_json = r#"{"target_quality": "gold_only", "max_duration_min": 30}"#;
    let coastal_cfg: CoastalFishingConfig = serde_json::from_str(gold_coastal_json).unwrap();
    assert_eq!(coastal_cfg.target_quality, TargetFishQuality::GoldOnly);
    assert!(coastal_cfg.auto_eat, "legacy CoastalFishingConfig JSON must default auto_eat=true");

    let disabled_pond: PondFishingConfig =
        serde_json::from_str(r#"{"auto_eat": false, "max_catches": 5}"#).unwrap();
    assert!(!disabled_pond.auto_eat);
    let disabled_coastal: CoastalFishingConfig =
        serde_json::from_str(r#"{"auto_eat": false, "max_catches": 5}"#).unwrap();
    assert!(!disabled_coastal.auto_eat);

    assert!(serde_json::from_str::<PondFishingConfig>(r#"{"unknown_field": 1}"#).is_err());
    assert!(serde_json::from_str::<CoastalFishingConfig>(r#"{"unknown_field": 1}"#).is_err());

    // 9B: TargetFishQuality filtering against FishDetection.
    let dets = vec![
        FishDetection {
            cx: 400.0,
            cy: 300.0,
            box_rect: [380, 280, 40, 40],
            area_px: 1600,
            confidence: 0.85,
            is_gold: false,
            dist_to_player: 200.0,
        },
        FishDetection {
            cx: 500.0,
            cy: 310.0,
            box_rect: [480, 290, 40, 40],
            area_px: 1600,
            confidence: 0.90,
            is_gold: true,
            dist_to_player: 220.0,
        },
    ];
    assert_eq!(TargetFishQuality::All.filter_detections(&dets).len(), 2);
    let gold = TargetFishQuality::GoldOnly.filter_detections(&dets);
    assert_eq!(gold.len(), 1);
    assert!(gold[0].is_gold);
    let normal = TargetFishQuality::NormalOnly.filter_detections(&dets);
    assert_eq!(normal.len(), 1);
    assert!(!normal[0].is_gold);

    // 9C: FishingStopGuard limits (max_catches, max_duration_min, no_catch_timeout_min).
    let t0 = Instant::now();
    let policy = FishingStopPolicy {
        max_catches: 2,
        max_duration_min: 10,
        no_catch_timeout_min: 5,
        ..Default::default()
    };
    let mut guard = FishingStopGuard::new(policy, t0);
    assert_eq!(guard.check_limits(t0 + Duration::from_secs(299)), None);
    assert_eq!(
        guard.check_limits(t0 + Duration::from_secs(300)),
        Some(FishingStopTrigger::NoCatchTimeoutMin(5))
    );
    // Catch at 4 min resets no-catch timer to 9 min.
    guard.note_catch(t0 + Duration::from_secs(240), false);
    assert_eq!(guard.check_limits(t0 + Duration::from_secs(480)), None);
    assert_eq!(
        guard.check_limits(t0 + Duration::from_secs(540)),
        Some(FishingStopTrigger::NoCatchTimeoutMin(5))
    );
    assert_eq!(
        guard.check_limits(t0 + Duration::from_secs(600)),
        Some(FishingStopTrigger::MaxDurationMin(10))
    );
    guard.note_catch(t0 + Duration::from_secs(300), true);
    assert_eq!(
        guard.check_limits(t0 + Duration::from_secs(301)),
        Some(FishingStopTrigger::MaxCatches(2))
    );

    // 9D: Panic mid-flick_cast (while LMB held) must unwind cleanly with ZERO residual inputs.
    let _hook_lock = crate::platform::emergency::lock_global_hook_tests();
    let vision = FishingVision::new().unwrap();
    let stamina = StaminaVision::new().unwrap();
    let clock = Arc::new(MockClock::new());
    let input = TimedMockInput::new(Arc::clone(&clock));
    let frames = ResponsiveFrameSource::new(
        Arc::clone(&clock),
        Arc::clone(&input) as Arc<dyn InputController>,
        Box::new(|seq, now, _| {
            let mut img = base_water_scene();
            draw_cast_reticle(&mut img, RefPoint::new(640, 320), false);
            frame_from_bgr(seq, now, &img)
        }),
    );
    let ctx = TaskContext::new(
        1,
        frames,
        Arc::clone(&input) as Arc<dyn InputController>,
        Arc::new(StopSignal::new()),
        Arc::clone(&clock) as Arc<dyn Clock>,
        Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
        None,
    );
    let mut g2 = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
    let mut tracker = AdaptiveFlickTracker::new(CalibrationStore::memory_only());
    let mut panicking_cls = |_: &BgrImage, _: i32, _: i32| -> Result<ReticleClassification, VisionError> {
        panic!("simulated mid-aim classifier panic");
    };
    let panicked = catch_unwind(AssertUnwindSafe(|| {
        let _ = flick_cast(
            &ctx,
            &vision,
            &stamina,
            &mut g2,
            &mut panicking_cls,
            &mut tracker,
            &FlickCastConfig {
                initial_hint: Some(RefPoint::new(640, 320)),
                ..Default::default()
            },
        );
    }));
    assert!(panicked.is_err());
    assert!(
        input.held_inputs().is_empty(),
        "panic during flick_cast must release LMB via RAII guard with zero residual inputs"
    );
}

// ===========================================================================
// Test 10: Full End-to-End 3D Pipeline Zero-MoveAbs Invariant Verification
// ===========================================================================

#[test]
fn full_3d_fishing_pipeline_emits_zero_move_abs_events() {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Phase {
        NeedRod,
        ReadyToCast,
        WaitingBite,
        Reeling,
        Caught,
    }
    struct World {
        phase: Phase,
        wheel_highlighted: bool,
        reticle: (f64, f64),
        bite_ticks: u32,
        reel_ticks: u32,
    }

    let vision = FishingVision::new().unwrap();
    let dialogue = DialogueDetector::new().unwrap();
    let stamina = StaminaVision::new().unwrap();
    let target = RefPoint::new(640, 320);

    let world = Arc::new(Mutex::new(World {
        phase: Phase::NeedRod,
        wheel_highlighted: false,
        reticle: (560.0, 290.0),
        bite_ticks: 0,
        reel_ticks: 0,
    }));

    let clock = Arc::new(MockClock::new());
    let input = TimedMockInput::new(Arc::clone(&clock));
    let w_obs = Arc::clone(&world);
    input.set_observer(Box::new(move |rec, _| {
        let mut w = w_obs.lock().unwrap();
        match rec {
            RecordedInput::Action(InputAction::MoveRel3d { dx, dy }) => match w.phase {
                Phase::NeedRod if *dy < -80 => w.wheel_highlighted = true,
                Phase::ReadyToCast => {
                    w.reticle.0 = (w.reticle.0 + f64::from(*dx) * 0.3125).clamp(120.0, 1160.0);
                    w.reticle.1 = (w.reticle.1 + f64::from(*dy) * 0.3125).clamp(120.0, 600.0);
                }
                _ => {}
            },
            RecordedInput::SetHeldDiff {
                keys_up,
                left_change,
                ..
            } => {
                if w.phase == Phase::NeedRod
                    && keys_up.contains(&LogicalKey::ToolWheel)
                    && w.wheel_highlighted
                {
                    w.phase = Phase::ReadyToCast;
                }
                if w.phase == Phase::ReadyToCast && *left_change == Some(false) {
                    w.phase = Phase::WaitingBite;
                }
                if w.phase == Phase::WaitingBite && *left_change == Some(true) {
                    w.phase = Phase::Reeling;
                }
            }
            _ => {}
        }
    }));

    let w_prod = Arc::clone(&world);
    let frames = ResponsiveFrameSource::new(
        Arc::clone(&clock),
        Arc::clone(&input) as Arc<dyn InputController>,
        Box::new(move |seq, now, held| {
            let mut w = w_prod.lock().unwrap();
            let mut img = base_water_scene();
            match w.phase {
                Phase::NeedRod => {
                    if held.keys.contains(&LogicalKey::ToolWheel) {
                        draw_wheel_with_rod(&mut img, RefPoint::new(640, 220), w.wheel_highlighted);
                    } else {
                        draw_tool_tab(&mut img);
                    }
                }
                Phase::ReadyToCast => {
                    if held.left_mouse {
                        draw_cast_reticle(
                            &mut img,
                            RefPoint::new(w.reticle.0.round() as u32, w.reticle.1.round() as u32),
                            false,
                        );
                    } else {
                        draw_tool_tab(&mut img);
                        draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                    }
                }
                Phase::WaitingBite => {
                    w.bite_ticks += 1;
                    if w.bite_ticks >= 2 {
                        draw_bite_icon(&mut img, 560, 260);
                    }
                }
                Phase::Reeling => {
                    w.reel_ticks += 1;
                    if w.reel_ticks == 2 || w.reel_ticks == 3 {
                        draw_dynamic_red_line(&mut img);
                    } else if w.reel_ticks >= 8 {
                        w.phase = Phase::Caught;
                        draw_tool_tab(&mut img);
                        draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                        draw_catch_toast_pill(&mut img);
                    }
                }
                Phase::Caught => {
                    draw_tool_tab(&mut img);
                    draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                    draw_catch_toast_pill(&mut img);
                }
            }
            frame_from_bgr(seq, now, &img)
        }),
    );

    let ctx = TaskContext::new(
        1,
        frames,
        Arc::clone(&input) as Arc<dyn InputController>,
        Arc::new(StopSignal::new()),
        Arc::clone(&clock) as Arc<dyn Clock>,
        Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
        None,
    );

    let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
    let mut tracker = AdaptiveFlickTracker::new(CalibrationStore::memory_only());

    // Stage 1: Equip rod via Tab wheel
    let eq = ensure_fishing_rod_equipped(&ctx, &vision, &RodEquipConfig::default()).unwrap();
    assert_eq!(eq, RodEquipOutcome::SwitchedViaWheel { attempts: 1 });

    // Stage 2: Pitch camera top-down
    let pitch_frame = ctx.latest_frame().unwrap();
    assert_eq!(
        pitch_to_top_down(&ctx, &pitch_frame, &PitchConfig::default()).unwrap(),
        12
    );

    // Stage 3: Flick cast onto target water
    let mut cls = |_: &BgrImage, cx: i32, cy: i32| {
        let dist = f64::from(cx - target.x as i32).hypot(f64::from(cy - target.y as i32));
        if dist <= 28.0 {
            Ok(make_cls(ReticleClass::Solid))
        } else {
            Ok(make_cls(ReticleClass::Miss))
        }
    };
    let cast = flick_cast(
        &ctx,
        &vision,
        &stamina,
        &mut guard,
        &mut cls,
        &mut tracker,
        &FlickCastConfig {
            target,
            initial_hint: Some(RefPoint::new(560, 290)),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(matches!(cast, FlickCastOutcome::CastReleased { .. }));

    // Stage 4: Wait for bite
    let bite = wait_for_bite::<fn(&FrameView<'_>, Instant, Instant) -> bool>(
        &ctx,
        &vision,
        &dialogue,
        &stamina,
        &mut guard,
        &WaitBiteConfig::default(),
        None,
    )
    .unwrap();
    assert!(matches!(bite, BiteOutcome::Bitten { .. }));

    // Stage 5: Reel with Q5 red-line protection until caught
    let reel = run_reel_loop(
        &ctx,
        &vision,
        &dialogue,
        &stamina,
        &mut guard,
        None,
        &ReelConfig {
            idle_confirm_grace_ms: 0,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        reel,
        ReelOutcome::Caught {
            is_new_dialogue: false,
            red_releases: 1,
            dialogue_steps: 0,
        }
    );
    assert_eq!(guard.stats().casts, 1);
    assert_eq!(guard.stats().catches, 1);
    assert_eq!(guard.stats().red_line_releases, 1);
    assert!(input.held_inputs().is_empty());

    // EXPLICIT INVARIANT ASSERTION: ZERO MoveAbs / absolute mouse events across entire 3D loop!
    let records = input.timed_records();
    let move_abs_count = records
        .iter()
        .filter(|(_, r)| {
            matches!(
                r,
                RecordedInput::Action(
                    InputAction::MoveAbs(_)
                        | InputAction::MouseLeftDown(_)
                        | InputAction::MouseRightDown(_)
                )
            )
        })
        .count();
    assert_eq!(
        move_abs_count, 0,
        "entire 3D fishing pipeline MUST emit 0 MoveAbs / absolute-coordinate mouse events"
    );
}

// ===========================================================================
// Astra Round 1 Regression Tests (R1 – R10)
// ===========================================================================

/// R1: Cancel-pull exhaustion over water (`on_red == false`) followed by failed retraction MUST
/// return `Err` (never `Ok(Cancelled)` with an active line left in water), and water cancel
/// must wait up to `water_cancel_settle_ms` (~1.05 s default) before retracting.
#[test]
fn r1_flick_cast_cancel_failure_propagates_error_and_respects_water_settle() {
    let vision = FishingVision::new().unwrap();
    let stamina = StaminaVision::new().unwrap();

    // Case A: Persistent Miss -> 2 cancel pulls never hit Red -> LMB releases onto water ->
    // HUD never returns to idle (both retract retries fail) -> MUST return Err, NOT Cancelled!
    {
        let clock = Arc::new(MockClock::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        let frames = ResponsiveFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&input) as Arc<dyn InputController>,
            Box::new(|seq, now, held| {
                let mut img = base_water_scene();
                if held.left_mouse {
                    draw_cast_reticle(&mut img, RefPoint::new(520, 320), false);
                }
                // Deliberately omit idle HUD / Tab so line remains stuck in water forever.
                frame_from_bgr(seq, now, &img)
            }),
        );
        let ctx = TaskContext::new(
            1,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );
        let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
        let mut tracker = AdaptiveFlickTracker::new(CalibrationStore::memory_only());
        let mut always_miss = |_: &BgrImage, _: i32, _: i32| Ok(make_cls(ReticleClass::Miss));
        let cfg = FlickCastConfig {
            target: RefPoint::new(640, 320),
            timeout_ms: 80,
            initial_appear_wait_ms: 20,
            step_settle_ms: 40,
            cancel_pull_steps: 2,
            water_cancel_settle_ms: 1050,
            retract_timeout_ms: 300,
            initial_hint: Some(RefPoint::new(520, 320)),
            ..Default::default()
        };
        assert_eq!(FlickCastConfig::default().water_cancel_settle_ms, 1050);

        let err = flick_cast(
            &ctx,
            &vision,
            &stamina,
            &mut guard,
            &mut always_miss,
            &mut tracker,
            &cfg,
        )
        .unwrap_err();
        assert!(
            matches!(err, RuntimeError::Other(ref m) if m.contains("failed to confirm idle HUD")),
            "failed cancel reset must return Err, got {err:?}"
        );
        // Verify water settle window (~1050 ms) elapsed before retracting.
        assert!(
            clock.elapsed_since_base() >= Duration::from_millis(1050),
            "water cancel must wait water_cancel_settle_ms before retracting, elapsed={:?}",
            clock.elapsed_since_base()
        );
        assert!(input.held_inputs().is_empty());
        input.assert_zero_move_abs();
    }

    // Case B: Non-red water cancel where retract succeeds -> returns Ok(Cancelled { on_red: false }).
    {
        let retracted = Arc::new(Mutex::new(false));
        let left_presses = Arc::new(AtomicU64::new(0));
        let clock = Arc::new(MockClock::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        let r_obs = Arc::clone(&retracted);
        let lp_obs = Arc::clone(&left_presses);
        input.set_observer(Box::new(move |rec, _| {
            if let RecordedInput::SetHeldDiff {
                left_change: Some(true),
                ..
            } = rec
            {
                // Press #1 is flick_cast charge; Press #2 is retract_cast_and_wait pulse!
                if lp_obs.fetch_add(1, Ordering::SeqCst) >= 1 {
                    *r_obs.lock().unwrap() = true;
                }
            }
        }));
        let r_prod = Arc::clone(&retracted);
        let frames = ResponsiveFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&input) as Arc<dyn InputController>,
            Box::new(move |seq, now, held| {
                let mut img = base_water_scene();
                if *r_prod.lock().unwrap() {
                    draw_tool_tab(&mut img);
                    draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                } else if held.left_mouse {
                    draw_cast_reticle(&mut img, RefPoint::new(520, 320), false);
                }
                frame_from_bgr(seq, now, &img)
            }),
        );
        let ctx = TaskContext::new(
            1,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );
        let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
        let mut tracker = AdaptiveFlickTracker::new(CalibrationStore::memory_only());
        let mut always_miss = |_: &BgrImage, _: i32, _: i32| Ok(make_cls(ReticleClass::Miss));
        let cfg = FlickCastConfig {
            target: RefPoint::new(640, 320),
            timeout_ms: 80,
            initial_appear_wait_ms: 20,
            step_settle_ms: 40,
            cancel_pull_steps: 1,
            water_cancel_settle_ms: 300,
            retract_timeout_ms: 600,
            initial_hint: Some(RefPoint::new(520, 320)),
            ..Default::default()
        };
        let out = flick_cast(
            &ctx,
            &vision,
            &stamina,
            &mut guard,
            &mut always_miss,
            &mut tracker,
            &cfg,
        )
        .unwrap();
        assert!(matches!(
            out,
            FlickCastOutcome::Cancelled {
                reason: FlickCancelReason::Timeout,
                on_red: false,
                ..
            }
        ));
        assert!(input.held_inputs().is_empty());
        input.assert_zero_move_abs();
    }
}

/// FrameSource that explicitly pre-buffers a stale frame (`seq > prev_seq`, `captured_at <= after`)
/// ahead of the real post-action frame so tests verify causal `capture_fresh_after` filtering.
struct PreBufferedCausalSource {
    clock: Arc<MockClock>,
    queue: Mutex<std::collections::VecDeque<Arc<Frame>>>,
    latest: Mutex<Option<Arc<Frame>>>,
    fallback: Mutex<FrameProducer>,
    input: Arc<dyn InputController>,
    next_seq: AtomicU64,
}

impl PreBufferedCausalSource {
    fn new(
        clock: Arc<MockClock>,
        input: Arc<dyn InputController>,
        fallback: FrameProducer,
    ) -> Arc<Self> {
        Arc::new(Self {
            clock,
            queue: Mutex::new(std::collections::VecDeque::new()),
            latest: Mutex::new(None),
            fallback: Mutex::new(fallback),
            input,
            next_seq: AtomicU64::new(0),
        })
    }

    fn push_stale_cached_frame(&self, captured_at: Instant, img: &BgrImage) {
        let seq = self.next_seq.fetch_add(1, Ordering::SeqCst) + 1;
        let frame = Arc::new(frame_from_bgr(seq, captured_at, img));
        self.queue.lock().unwrap().push_back(Arc::clone(&frame));
        *self.latest.lock().unwrap() = Some(frame);
    }

    fn produce_fresh(&self, after: Instant) -> Arc<Frame> {
        if self.clock.now() <= after {
            self.clock.advance(Duration::from_millis(16));
        }
        let seq = self.next_seq.fetch_add(1, Ordering::SeqCst) + 1;
        let now = self.clock.now();
        let held = self.input.held_inputs();
        let frame = Arc::new((self.fallback.lock().unwrap())(seq, now, &held));
        *self.latest.lock().unwrap() = Some(Arc::clone(&frame));
        frame
    }
}

impl FrameSource for PreBufferedCausalSource {
    fn latest_frame(&self) -> Option<Arc<Frame>> {
        if let Some(f) = self.latest.lock().unwrap().clone() {
            return Some(f);
        }
        let now = self.clock.now();
        let seq = self.next_seq.fetch_add(1, Ordering::SeqCst) + 1;
        let held = self.input.held_inputs();
        let frame = Arc::new((self.fallback.lock().unwrap())(seq, now, &held));
        *self.latest.lock().unwrap() = Some(Arc::clone(&frame));
        Some(frame)
    }

    fn wait_frame_after_seq(
        &self,
        prev_seq: u64,
        _timeout: Duration,
    ) -> Result<Arc<Frame>, PlatformError> {
        let mut q = self.queue.lock().unwrap();
        while let Some(f) = q.pop_front() {
            if f.seq > prev_seq {
                *self.latest.lock().unwrap() = Some(Arc::clone(&f));
                return Ok(f);
            }
        }
        drop(q);
        Ok(self.produce_fresh(self.clock.now()))
    }

    fn capture_fresh_after(
        &self,
        after: Instant,
        _timeout: Duration,
    ) -> Result<Arc<Frame>, PlatformError> {
        let mut q = self.queue.lock().unwrap();
        while let Some(f) = q.pop_front() {
            if f.captured_at_reliable && f.captured_at > after {
                *self.latest.lock().unwrap() = Some(Arc::clone(&f));
                return Ok(f);
            }
            // Discard stale pre-action frames (`captured_at <= after`) even though `seq > prev_seq`!
        }
        drop(q);
        Ok(self.produce_fresh(after))
    }
}

/// R2: Cached frames with higher `seq` published BEFORE action completion MUST NOT satisfy
/// post-action verification in `ensure_fishing_rod_equipped` or `flick_cast` cancel-pull.
#[test]
fn r2_causal_post_action_frames_ignore_pre_action_cached_frames() {
    let vision = FishingVision::new().unwrap();
    let stamina = StaminaVision::new().unwrap();

    // Case A (`ensure_fishing_rod_equipped`): right before Tab releases, background capture
    // buffers a stale frame (`seq > prev_seq`, `captured_at < tab_released_at`) that falsely
    // displays the equipped rod, while actual post-release frames are STILL unequipped.
    // `ensure_fishing_rod_equipped` MUST reject the pre-release cached frame and NOT falsely succeed!
    {
        let clock = Arc::new(MockClock::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        let highlighted = Arc::new(Mutex::new(false));
        let h_prod = Arc::clone(&highlighted);
        let source = PreBufferedCausalSource::new(
            Arc::clone(&clock),
            Arc::clone(&input) as Arc<dyn InputController>,
            Box::new(move |seq, now, held| {
                let mut img = base_water_scene();
                if held.keys.contains(&LogicalKey::ToolWheel) {
                    draw_wheel_with_rod(&mut img, RefPoint::new(640, 220), *h_prod.lock().unwrap());
                } else {
                    // Actual post-release world NEVER equips the rod!
                    draw_tool_tab(&mut img);
                }
                frame_from_bgr(seq, now, &img)
            }),
        );
        let src_obs = Arc::clone(&source);
        let clk_obs = Arc::clone(&clock);
        let h_obs = Arc::clone(&highlighted);
        input.set_observer(Box::new(move |rec, _| match rec {
            RecordedInput::Action(InputAction::MoveRel3d { dy, .. }) if *dy < -80 => {
                *h_obs.lock().unwrap() = true;
            }
            RecordedInput::SetHeldDiff { keys_up, .. }
                if keys_up.contains(&LogicalKey::ToolWheel) =>
            {
                // Inject a stale pre-release cached frame (`captured_at = now - 5ms`) that
                // falsely displays an equipped rod; `wait_frame_after_seq` would accept it,
                // whereas causal `capture_fresh_after(tab_released_at)` MUST ignore it!
                let mut fake_equipped = base_water_scene();
                draw_tool_tab(&mut fake_equipped);
                draw_white_rod_icon(&mut fake_equipped, ROD_ACTION_ROI);
                let stale_ts = clk_obs
                    .now()
                    .checked_sub(Duration::from_millis(5))
                    .unwrap_or_else(|| clk_obs.now());
                src_obs.push_stale_cached_frame(stale_ts, &fake_equipped);
            }
            _ => {}
        }));

        let ctx = TaskContext::new(
            1,
            source,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );
        let cfg = RodEquipConfig {
            max_attempts: 1,
            ..Default::default()
        };
        assert!(
            ensure_fishing_rod_equipped(&ctx, &vision, &cfg).is_err(),
            "stale pre-release cached frame must NOT satisfy post-Tab rod equip verification"
        );
        assert!(input.held_inputs().is_empty());
        input.assert_zero_move_abs();
    }

    // Case B (`flick_cast` cancel-pull): before cancel-pull completes, a stale cached frame
    // (`captured_at < pull_at`, marked with a distinctive sentinel pixel) would classify as `Red`,
    // while actual post-pull frames stay `Miss` (over water). Causal `capture_fresh_after(pull_at)`
    // MUST ignore the pre-pull frame and report `on_red == false`!
    {
        let clock = Arc::new(MockClock::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        let retracted = Arc::new(Mutex::new(false));
        let r_prod = Arc::clone(&retracted);
        let source = PreBufferedCausalSource::new(
            Arc::clone(&clock),
            Arc::clone(&input) as Arc<dyn InputController>,
            Box::new(move |seq, now, held| {
                let mut img = base_water_scene();
                if *r_prod.lock().unwrap() {
                    draw_tool_tab(&mut img);
                    draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                } else if held.left_mouse {
                    draw_cast_reticle(&mut img, RefPoint::new(520, 320), false);
                }
                frame_from_bgr(seq, now, &img)
            }),
        );
        let src_obs = Arc::clone(&source);
        let clk_obs = Arc::clone(&clock);
        let r_obs = Arc::clone(&retracted);
        let presses = Arc::new(AtomicU64::new(0));
        input.set_observer(Box::new(move |rec, _| match rec {
            RecordedInput::Action(InputAction::MoveRel3d { dx: 0, dy }) if *dy >= 200 => {
                // Inject a stale pre-pull frame marked with pixel (0,0) = [1, 2, 255] (`Red`).
                let mut stale_red = base_water_scene();
                draw_cast_reticle(&mut stale_red, RefPoint::new(520, 320), false);
                stale_red.set_pixel(0, 0, [1, 2, 255]);
                let stale_ts = clk_obs
                    .now()
                    .checked_sub(Duration::from_millis(5))
                    .unwrap_or_else(|| clk_obs.now());
                src_obs.push_stale_cached_frame(stale_ts, &stale_red);
            }
            RecordedInput::SetHeldDiff {
                left_change: Some(true),
                ..
            } => {
                if presses.fetch_add(1, Ordering::SeqCst) >= 1 {
                    *r_obs.lock().unwrap() = true;
                }
            }
            _ => {}
        }));

        let ctx = TaskContext::new(
            1,
            source,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );
        let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
        let mut tracker = AdaptiveFlickTracker::new(CalibrationStore::memory_only());
        let mut cls = |bgr: &BgrImage, _: i32, _: i32| {
            if bgr.pixel(0, 0) == Some([1, 2, 255]) {
                Ok(make_cls(ReticleClass::Red))
            } else {
                Ok(make_cls(ReticleClass::Miss))
            }
        };
        let cfg = FlickCastConfig {
            target: RefPoint::new(640, 320),
            timeout_ms: 80,
            initial_appear_wait_ms: 20,
            step_settle_ms: 40,
            cancel_pull_steps: 1,
            water_cancel_settle_ms: 200,
            retract_timeout_ms: 600,
            initial_hint: Some(RefPoint::new(520, 320)),
            ..Default::default()
        };
        let out = flick_cast(
            &ctx,
            &vision,
            &stamina,
            &mut guard,
            &mut cls,
            &mut tracker,
            &cfg,
        )
        .unwrap();
        assert!(
            matches!(
                out,
                FlickCastOutcome::Cancelled {
                    reason: FlickCancelReason::Timeout,
                    on_red: false,
                    ..
                }
            ),
            "stale pre-pull Red frame must be ignored so on_red remains false, got {out:?}"
        );
        assert!(input.held_inputs().is_empty());
        input.assert_zero_move_abs();
    }
}

/// R3: Unsettled dialogue (`Waiting` timeout or `Teardrop` step limit) inside `run_reel_loop`
/// MUST return `ReelOutcome::DialogueUnsettled` without incrementing catches or resetting
/// the no-catch timer; clear confirmation failures MUST NOT return `Dismissed`.
#[test]
fn r3_unsettled_dialogue_in_reel_loop_never_counts_as_caught_and_clear_confirm_never_fakes_dismissed() {
    let vision = FishingVision::new().unwrap();
    let dialogue = DialogueDetector::new().unwrap();
    let stamina = StaminaVision::new().unwrap();

    // Case A: Persistent `Waiting` dialogue inside `run_reel_loop` -> 0 F taps -> DialogueUnsettled, 0 catches.
    {
        let clock = Arc::new(MockClock::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        let frames = ResponsiveFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&input) as Arc<dyn InputController>,
            Box::new(|seq, now, _| {
                let mut img = base_water_scene();
                if seq >= 2 {
                    draw_dialogue(&mut img, SynthDialogue::Waiting);
                }
                frame_from_bgr(seq, now, &img)
            }),
        );
        let ctx = TaskContext::new(
            1,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );
        let started = clock.now();
        let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), started);
        clock.advance(Duration::from_secs(120));
        let reel_cfg = ReelConfig {
            dialogue: DialogueDismissConfig {
                max_wait_polls: 3,
                waiting_poll_ms: 50,
                timeout_ms: 5_000,
                ..Default::default()
            },
            ..Default::default()
        };
        let out = run_reel_loop(
            &ctx,
            &vision,
            &dialogue,
            &stamina,
            &mut guard,
            None,
            &reel_cfg,
        )
        .unwrap();
        assert_eq!(
            out,
            ReelOutcome::DialogueUnsettled {
                outcome: DialogueDismissOutcome::TimedOut { steps: 0 },
                red_releases: 0,
            }
        );
        assert_eq!(guard.stats().catches, 0);
        assert_eq!(guard.stats().new_catches, 0);
        assert!(
            guard.since_last_catch(clock.now()) >= Duration::from_secs(120),
            "unsettled dialogue must NOT reset no-catch timer"
        );
        let f_taps = input
            .timed_records()
            .iter()
            .filter(|(_, r)| matches!(r, RecordedInput::Action(InputAction::KeyDown(LogicalKey::Interact))))
            .count();
        assert_eq!(f_taps, 0, "Waiting dialogue must never press F");
    }

    // Case B: Persistent `Teardrop` dialogue hitting `max_steps` inside `run_reel_loop` -> DialogueUnsettled.
    {
        let clock = Arc::new(MockClock::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        let frames = ResponsiveFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&input) as Arc<dyn InputController>,
            Box::new(|seq, now, _| {
                let mut img = base_water_scene();
                draw_dialogue(&mut img, SynthDialogue::Teardrop);
                frame_from_bgr(seq, now, &img)
            }),
        );
        let ctx = TaskContext::new(
            1,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );
        let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
        let reel_cfg = ReelConfig {
            dialogue: DialogueDismissConfig {
                max_steps: 2,
                advance_settle_ms: 40,
                ..Default::default()
            },
            ..Default::default()
        };
        let out = run_reel_loop(
            &ctx,
            &vision,
            &dialogue,
            &stamina,
            &mut guard,
            None,
            &reel_cfg,
        )
        .unwrap();
        assert_eq!(
            out,
            ReelOutcome::DialogueUnsettled {
                outcome: DialogueDismissOutcome::StepLimitReached { steps: 2 },
                red_releases: 0,
            }
        );
        assert_eq!(guard.stats().catches, 0);
    }

    // Case C: Dialogue disappears while `!is_idle_hud`, then confirmation deadline expires -> TimedOut (NOT Dismissed!).
    {
        let clock = Arc::new(MockClock::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        let frames = ResponsiveFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&input) as Arc<dyn InputController>,
            Box::new(|seq, now, _| frame_from_bgr(seq, now, &base_water_scene())),
        );
        let ctx = TaskContext::new(
            1,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );
        let out = dismiss_catch_dialogue(
            &ctx,
            &vision,
            &dialogue,
            None,
            None,
            &DialogueDismissConfig {
                timeout_ms: 100,
                clear_confirm_ms: 150,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            out,
            DialogueDismissOutcome::TimedOut { steps: 0 },
            "expired clear confirmation without idle HUD must return TimedOut, not Dismissed"
        );
    }
}

/// R4: Brief stamina alert caught by `FishingPreEmitGuard` right before LMB resume MUST NOT be
/// swallowed as a retryable `EmitBlocked`, even if the next frame clears the toast — it MUST
/// release all inputs, save a UID-masked diagnostic of the triggering frame, and return `SafetyStop`.
#[test]
fn r4_pre_emit_hook_stamina_alert_is_never_swallowed_and_saves_trigger_frame_diag() {
    let vision = FishingVision::new().unwrap();
    let dialogue = Arc::new(DialogueDetector::new().unwrap());
    let stamina = Arc::new(StaminaVision::new().unwrap());
    let diag_dir = make_temp_dir("r4_stamina_hook");

    // FrameSource where `latest_frame()` switches to a brief `no_stamina_icon` toast (seq 101)
    // right when `PreEmitHook` evaluates the LMB resume press, while `wait_frame_after_seq`
    // returns healthy frames (seq 100 before, seq 102 after)!
    struct BriefToastFrameSource {
        clock: Arc<MockClock>,
        seq: AtomicU64,
        latest: Mutex<Option<Arc<Frame>>>,
        inject_toast_on_next_latest: Mutex<bool>,
    }

    impl FrameSource for BriefToastFrameSource {
        fn latest_frame(&self) -> Option<Arc<Frame>> {
            let mut flag = self.inject_toast_on_next_latest.lock().unwrap();
            if *flag {
                *flag = false;
                let seq = self.seq.fetch_add(1, Ordering::SeqCst) + 1;
                let mut img = base_water_scene();
                // Non-zero bottom-right UID pixels to verify mandatory UID masking on saved diag!
                fill_rect(&mut img, RefRect::new(1120, 692, 160, 28), [210, 220, 230]);
                draw_no_stamina_toast(&mut img);
                let frame = Arc::new(frame_from_bgr(seq, self.clock.now(), &img));
                *self.latest.lock().unwrap() = Some(Arc::clone(&frame));
                return Some(frame);
            }
            drop(flag);
            let existing = self.latest.lock().unwrap().clone();
            if existing.is_some() {
                return existing;
            }
            let seq = self.seq.fetch_add(1, Ordering::SeqCst) + 1;
            let frame = Arc::new(frame_from_bgr(seq, self.clock.now(), &base_water_scene()));
            *self.latest.lock().unwrap() = Some(Arc::clone(&frame));
            Some(frame)
        }

        fn wait_frame_after_seq(
            &self,
            _prev_seq: u64,
            _timeout: Duration,
        ) -> Result<Arc<Frame>, PlatformError> {
            let seq = self.seq.fetch_add(1, Ordering::SeqCst) + 1;
            let mut img = base_water_scene();
            if seq == 2 || seq == 3 {
                draw_dynamic_red_line(&mut img);
            }
            // Frame 5 is the 2nd clean frame after red release (triggers LMB re-hold); arm the
            // brief toast on `latest_frame()` so ONLY `PreEmitHook` sees it before seq 6 clears!
            if seq == 6 {
                *self.inject_toast_on_next_latest.lock().unwrap() = true;
            }
            let frame = Arc::new(frame_from_bgr(seq, self.clock.now(), &img));
            *self.latest.lock().unwrap() = Some(Arc::clone(&frame));
            Ok(frame)
        }

        fn capture_fresh_after(
            &self,
            after: Instant,
            timeout: Duration,
        ) -> Result<Arc<Frame>, PlatformError> {
            if self.clock.now() <= after {
                self.clock.advance(Duration::from_millis(16));
            }
            self.wait_frame_after_seq(0, timeout)
        }
    }

    let clock = Arc::new(MockClock::new());
    let input = TimedMockInput::new(Arc::clone(&clock));
    let source = Arc::new(BriefToastFrameSource {
        clock: Arc::clone(&clock),
        seq: AtomicU64::new(0),
        latest: Mutex::new(None),
        inject_toast_on_next_latest: Mutex::new(false),
    });
    let diag_writer = Arc::new(DiagnosticWriter::with_defaults(diag_dir.0.clone()));
    let ctx = TaskContext::new(
        1,
        source,
        Arc::clone(&input) as Arc<dyn InputController>,
        Arc::new(StopSignal::new()),
        Arc::clone(&clock) as Arc<dyn Clock>,
        Arc::clone(&diag_writer),
        None,
    );

    let pre_emit = FishingPreEmitGuard::new(
        Arc::clone(&dialogue),
        Arc::clone(&stamina),
        StaminaGuardPolicy::default(),
    );
    pre_emit.register_on(&ctx);

    let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
    let err = run_reel_loop(
        &ctx,
        &vision,
        &dialogue,
        &stamina,
        &mut guard,
        Some(&pre_emit),
        &ReelConfig::default(),
    )
    .unwrap_err();

    match err {
        RuntimeError::SafetyStop { code, .. } => assert_eq!(code, "stamina_no_stamina_icon"),
        other => panic!("hook-caught brief stamina alert must trigger SafetyStop, got {other:?}"),
    }
    assert!(input.held_inputs().is_empty());
    input.assert_zero_move_abs();

    drop(ctx);
    drop(diag_writer);
    let pngs: Vec<PathBuf> = fs::read_dir(&diag_dir.0)
        .unwrap()
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("png"))
        .collect();
    assert!(
        !pngs.is_empty(),
        "hook-caught stamina alert must persist UID-masked diagnostic PNG of triggering frame"
    );
    let (w, h, bgr) = decode_png_to_bgr24(&pngs[0]).unwrap();
    let (_, residual) = verify_uid_mask_zeroed(&bgr, w, h);
    assert_eq!(residual, 0);
}

/// R5: Under simulated 35 ms vision processing latency before pure LMB release, the 45 ms
/// cooldown MUST be measured strictly AFTER release completes so actual release duration >= 45 ms.
#[test]
fn r5_red_line_cooldown_starts_after_release_under_vision_latency() {
    let vision = FishingVision::new().unwrap();
    let dialogue = DialogueDetector::new().unwrap();
    let stamina = StaminaVision::new().unwrap();

    // Custom InputController that advances `MockClock` by 35 ms right BEFORE executing the pure
    // release (modeling 35 ms vision processing latency between frame capture and release!).
    struct LatencyMockInput {
        inner: Arc<TimedMockInput>,
        clock: Arc<MockClock>,
        injected_release_latency: Mutex<bool>,
    }

    impl InputController for LatencyMockInput {
        fn arm(&self, run_id: u64) -> Result<(), PlatformError> {
            self.inner.arm(run_id)
        }
        fn disarm(&self) {
            self.inner.disarm();
        }
        fn is_armed(&self) -> bool {
            self.inner.is_armed()
        }
        fn active_run_id(&self) -> u64 {
            self.inner.active_run_id()
        }
        fn live_window_state(&self) -> Result<WindowState, PlatformError> {
            self.inner.live_window_state()
        }
        fn execute_intent(&self, intent: &InputIntent) -> Result<(), PlatformError> {
            self.inner.execute_intent(intent)
        }
        fn set_held_inputs(
            &self,
            run_id: u64,
            geometry_epoch: u64,
            desired: &HeldInputs,
        ) -> Result<(), PlatformError> {
            self.inner.set_held_inputs(run_id, geometry_epoch, desired)
        }
        fn release_held_inputs_not_in(
            &self,
            run_id: u64,
            geometry_epoch: u64,
            keep: &HeldInputs,
        ) -> Result<(), PlatformError> {
            let mut flag = self.injected_release_latency.lock().unwrap();
            if !*flag && !keep.left_mouse && self.inner.held_inputs().left_mouse {
                *flag = true;
                // Simulate 35 ms spent in vision between `wait_frame_after_seq` and actual release.
                self.clock.advance(Duration::from_millis(35));
            }
            drop(flag);
            self.inner
                .release_held_inputs_not_in(run_id, geometry_epoch, keep)
        }
        fn held_inputs(&self) -> HeldInputs {
            self.inner.held_inputs()
        }
        fn emergency_release_all(&self) {
            self.inner.emergency_release_all();
        }
    }

    let clock = Arc::new(MockClock::new());
    let timed = TimedMockInput::new(Arc::clone(&clock));
    let reheld = Arc::new(Mutex::new(false));
    let press_cnt = Arc::new(AtomicU64::new(0));
    let rh_obs = Arc::clone(&reheld);
    timed.set_observer(Box::new(move |rec, _| {
        if let RecordedInput::SetHeldDiff {
            left_change: Some(true),
            ..
        } = rec
        {
            if press_cnt.fetch_add(1, Ordering::SeqCst) >= 1 {
                *rh_obs.lock().unwrap() = true;
            }
        }
    }));
    let input = Arc::new(LatencyMockInput {
        inner: Arc::clone(&timed),
        clock: Arc::clone(&clock),
        injected_release_latency: Mutex::new(false),
    });
    let rh_prod = Arc::clone(&reheld);
    let frames = ResponsiveFrameSource::new(
        Arc::clone(&clock),
        Arc::clone(&input) as Arc<dyn InputController>,
        Box::new(move |seq, now, _| {
            let mut img = base_water_scene();
            if *rh_prod.lock().unwrap() {
                draw_tool_tab(&mut img);
                draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                draw_catch_toast_pill(&mut img);
            } else if seq == 2 || seq == 3 {
                draw_dynamic_red_line(&mut img);
            }
            frame_from_bgr(seq, now, &img)
        }),
    );

    let ctx = TaskContext::new(
        1,
        frames,
        Arc::clone(&input) as Arc<dyn InputController>,
        Arc::new(StopSignal::new()),
        Arc::clone(&clock) as Arc<dyn Clock>,
        Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
        None,
    );
    let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
    let out = run_reel_loop(
        &ctx,
        &vision,
        &dialogue,
        &stamina,
        &mut guard,
        None,
        &ReelConfig {
            idle_confirm_grace_ms: 0,
            poll_interval_ms: 15,
            red_cooldown_ms: 45,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        out,
        ReelOutcome::Caught {
            is_new_dialogue: false,
            red_releases: 1,
            dialogue_steps: 0,
        }
    );

    let recs = timed.timed_records();
    let release_t = recs
        .iter()
        .find_map(|(t, r)| match r {
            RecordedInput::SetHeldDiff {
                left_change: Some(false),
                ..
            } => Some(*t),
            _ => None,
        })
        .expect("expected red-line LMB release");
    let resume_t = recs
        .iter()
        .skip_while(|(_, r)| {
            !matches!(
                r,
                RecordedInput::SetHeldDiff {
                    left_change: Some(false),
                    ..
                }
            )
        })
        .find_map(|(t, r)| match r {
            RecordedInput::SetHeldDiff {
                left_change: Some(true),
                ..
            } => Some(*t),
            _ => None,
        })
        .expect("expected LMB resume after cooldown");

    let actual_released = resume_t.saturating_sub(release_t);
    assert!(
        actual_released >= Duration::from_millis(45),
        "actual release duration was {actual_released:?}, must be >= 45ms even with 35ms vision latency"
    );
    timed.assert_zero_move_abs();
}

/// R6: Under `ReelConfig::default()` verbatim (NO `initial_lift_ms` override), a real red line
/// at 500..900 ms MUST trigger release AND MUST NOT pollute `ReelBackgroundModel` so a second
/// red line at 1200 ms also triggers release.
#[test]
fn r6_default_reel_config_triggers_red_release_at_500ms_without_polluting_bg_model() {
    let vision = FishingVision::new().unwrap();
    let dialogue = DialogueDetector::new().unwrap();
    let stamina = StaminaVision::new().unwrap();

    let clock = Arc::new(MockClock::new());
    let input = TimedMockInput::new(Arc::clone(&clock));
    let clk_prod = Arc::clone(&clock);
    let frames = ResponsiveFrameSource::new(
        Arc::clone(&clock),
        Arc::clone(&input) as Arc<dyn InputController>,
        Box::new(move |seq, now, _| {
            let ms = clk_prod.elapsed_since_base().as_millis();
            let mut img = base_water_scene();
            if (500..=620).contains(&ms) || (1150..=1270).contains(&ms) {
                draw_dynamic_red_line(&mut img);
            } else if ms >= 1450 {
                draw_tool_tab(&mut img);
                draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                draw_catch_toast_pill(&mut img);
            }
            frame_from_bgr(seq, now, &img)
        }),
    );
    let ctx = TaskContext::new(
        1,
        frames,
        Arc::clone(&input) as Arc<dyn InputController>,
        Arc::new(StopSignal::new()),
        Arc::clone(&clock) as Arc<dyn Clock>,
        Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
        None,
    );
    let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());

    // Use `ReelConfig::default()` verbatim — ZERO overrides!
    let out = run_reel_loop(
        &ctx,
        &vision,
        &dialogue,
        &stamina,
        &mut guard,
        None,
        &ReelConfig::default(),
    )
    .unwrap();
    assert_eq!(
        out,
        ReelOutcome::Caught {
            is_new_dialogue: false,
            red_releases: 2,
            dialogue_steps: 0,
        },
        "default ReelConfig must release on both 500ms and 1150ms red lines without polluting bg_model"
    );
    assert!(input.held_inputs().is_empty());
    input.assert_zero_move_abs();
}

/// R7: `DialogueDismissPermit` binds strictly to `(frame.seq, advanceable DialogueKind)`:
/// - Rejects `Waiting` creation (`None`) and blocks `F` if live frame transitions `Teardrop -> Waiting`.
/// - Blocks `F` if dialogue vanishes before key press (never leaks overworld `[F]`).
/// - Nested permits remove only their own token on drop without revoking outer permits.
#[test]
fn r7_dialogue_permit_binds_single_frame_kind_blocks_waiting_and_vanished_and_supports_nesting() {
    let vision = FishingVision::new().unwrap();
    let dialogue = Arc::new(DialogueDetector::new().unwrap());
    let stamina = Arc::new(StaminaVision::new().unwrap());
    let pre_emit = FishingPreEmitGuard::new(
        Arc::clone(&dialogue),
        Arc::clone(&stamina),
        StaminaGuardPolicy::default(),
    );

    // 7A: Waiting is never permitted; frame-mismatch & vanished dialogue are rejected; nested permits isolate tokens.
    let mut tear_img = base_water_scene();
    draw_dialogue(&mut tear_img, SynthDialogue::Teardrop);
    let mut wait_img = base_water_scene();
    draw_dialogue(&mut wait_img, SynthDialogue::Waiting);
    let plain_img = base_water_scene();

    let now = Instant::now();
    let f100_tear = frame_from_bgr(100, now, &tear_img);
    let f101_wait = frame_from_bgr(101, now, &wait_img);
    let f101_plain = frame_from_bgr(101, now, &plain_img);

    assert!(pre_emit
        .allow_dialogue_advance_for_frame(100, DialogueKind::Waiting)
        .is_none());

    {
        let outer = pre_emit
            .allow_dialogue_advance_for_frame(100, DialogueKind::Teardrop)
            .expect("outer Teardrop permit");
        // Frame switched to seq 101 Waiting -> Abort (does NOT consume outer)!
        assert!(matches!(
            pre_emit.evaluate(&f101_wait, &InputAction::KeyDown(LogicalKey::Interact)),
            EmitGuardDecision::Abort(_)
        ));
        // Dialogue vanished on seq 101 -> Abort (never leak overworld F; does NOT consume outer)!
        assert!(matches!(
            pre_emit.evaluate(&f101_plain, &InputAction::KeyDown(LogicalKey::Interact)),
            EmitGuardDecision::Abort(_)
        ));
        // Nested inner permit dropped WITHOUT consumption must NOT revoke unconsumed outer permit!
        {
            let inner = pre_emit
                .allow_dialogue_advance_for_frame(100, DialogueKind::Teardrop)
                .expect("inner permit");
            drop(inner);
        }
        // First exact match on seq 100 Teardrop -> Allow AND atomically consume outer permit!
        assert_eq!(
            pre_emit.evaluate(&f100_tear, &InputAction::KeyDown(LogicalKey::Interact)),
            EmitGuardDecision::Allow,
            "dropping nested unconsumed inner permit must keep outer permit alive for its single use"
        );
        // Second evaluate on the SAME still-in-scope outer permit MUST Abort (single-use consumed)!
        assert!(
            matches!(
                pre_emit.evaluate(&f100_tear, &InputAction::KeyDown(LogicalKey::Interact)),
                EmitGuardDecision::Abort(_)
            ),
            "consumed single-use DialogueDismissPermit must NOT authorize a second press"
        );
        drop(outer);
    }

    // Nested active permits: 1st match consumes inner, 2nd match consumes outer, 3rd aborts.
    {
        let _outer = pre_emit
            .allow_dialogue_advance_for_frame(100, DialogueKind::Teardrop)
            .expect("outer permit");
        let _inner = pre_emit
            .allow_dialogue_advance_for_frame(100, DialogueKind::Teardrop)
            .expect("inner permit");
        assert_eq!(
            pre_emit.evaluate(&f100_tear, &InputAction::KeyDown(LogicalKey::Interact)),
            EmitGuardDecision::Allow
        );
        assert_eq!(
            pre_emit.evaluate(&f100_tear, &InputAction::KeyDown(LogicalKey::Interact)),
            EmitGuardDecision::Allow
        );
        assert!(matches!(
            pre_emit.evaluate(&f100_tear, &InputAction::KeyDown(LogicalKey::Interact)),
            EmitGuardDecision::Abort(_)
        ));
    }

    // 7B: End-to-end inside `dismiss_catch_dialogue`: seq 1 shows Teardrop, but right when
    // `key_tap` checks `latest_frame()`, live frame has already transitioned to seq 2 (vanished
    // dialogue with idle HUD) -> hook blocks `[F]`, 0 `[F]` sent, exits `Dismissed { steps: 0 }`!
    struct VanishBeforeTapSource {
        clock: Arc<MockClock>,
        seq: AtomicU64,
        first_given: Mutex<bool>,
        latest: Mutex<Option<Arc<Frame>>>,
    }
    impl FrameSource for VanishBeforeTapSource {
        fn latest_frame(&self) -> Option<Arc<Frame>> {
            let mut fg = self.first_given.lock().unwrap();
            if !*fg {
                *fg = true;
                let mut img = base_water_scene();
                draw_dialogue(&mut img, SynthDialogue::Teardrop);
                let f = Arc::new(frame_from_bgr(1, self.clock.now(), &img));
                *self.latest.lock().unwrap() = Some(Arc::clone(&f));
                return Some(f);
            }
            // Subsequent `latest_frame()` call inside `PreEmitHook` sees dialogue already vanished!
            let seq = self.seq.fetch_add(1, Ordering::SeqCst) + 2;
            let mut img = base_water_scene();
            draw_tool_tab(&mut img);
            draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
            let f = Arc::new(frame_from_bgr(seq, self.clock.now(), &img));
            *self.latest.lock().unwrap() = Some(Arc::clone(&f));
            Some(f)
        }
        fn wait_frame_after_seq(
            &self,
            _prev_seq: u64,
            _timeout: Duration,
        ) -> Result<Arc<Frame>, PlatformError> {
            Ok(self.latest_frame().unwrap())
        }
        fn capture_fresh_after(
            &self,
            after: Instant,
            _timeout: Duration,
        ) -> Result<Arc<Frame>, PlatformError> {
            if self.clock.now() <= after {
                self.clock.advance(Duration::from_millis(16));
            }
            Ok(self.latest_frame().unwrap())
        }
    }

    let clock = Arc::new(MockClock::new());
    let input = TimedMockInput::new(Arc::clone(&clock));
    let source = Arc::new(VanishBeforeTapSource {
        clock: Arc::clone(&clock),
        seq: AtomicU64::new(0),
        first_given: Mutex::new(false),
        latest: Mutex::new(None),
    });
    let ctx = TaskContext::new(
        1,
        source,
        Arc::clone(&input) as Arc<dyn InputController>,
        Arc::new(StopSignal::new()),
        Arc::clone(&clock) as Arc<dyn Clock>,
        Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
        None,
    );
    pre_emit.register_on(&ctx);

    let out = dismiss_catch_dialogue(
        &ctx,
        &vision,
        &dialogue,
        Some(&pre_emit),
        None,
        &DialogueDismissConfig::default(),
    )
    .unwrap();
    assert_eq!(out, DialogueDismissOutcome::Dismissed { steps: 0 });
    assert!(
        input.timed_records().is_empty(),
        "vanished dialogue must block Interact key so zero overworld [F] leaks"
    );
}

/// R8: If timeout or `StopSignal` occurs DURING frame capture / classification while classifier
/// returns `Solid` on target, `flick_cast` MUST NOT return `CastReleased` or commit calibration.
#[test]
fn r8_flick_cast_timeout_or_stop_during_classification_cancels_without_committing_calibration() {
    let vision = FishingVision::new().unwrap();
    let stamina = StaminaVision::new().unwrap();
    let target = RefPoint::new(640, 320);

    // Case A: Classification consumes 200 ms past the 50 ms deadline while returning Solid ->
    // MUST cancel (NOT CastReleased) and NOT persist calibration to disk!
    {
        let tmp = make_temp_dir("r8_timeout");
        let cal_path = tmp.0.join(DEFAULT_CALIBRATION_FILENAME);
        let clock = Arc::new(MockClock::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        let pulled_to_red = Arc::new(Mutex::new(false));
        let p_obs = Arc::clone(&pulled_to_red);
        input.set_observer(Box::new(move |rec, _| {
            if let RecordedInput::Action(InputAction::MoveRel3d { dx: 0, dy }) = rec {
                if *dy >= 200 {
                    *p_obs.lock().unwrap() = true;
                }
            }
        }));
        let frames = ResponsiveFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&input) as Arc<dyn InputController>,
            Box::new(|seq, now, held| {
                let mut img = base_water_scene();
                if held.left_mouse {
                    draw_cast_reticle(&mut img, RefPoint::new(640, 320), false);
                } else {
                    draw_tool_tab(&mut img);
                }
                frame_from_bgr(seq, now, &img)
            }),
        );
        let ctx = TaskContext::new(
            1,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(tmp.0.clone())),
            None,
        );
        let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
        let mut tracker = AdaptiveFlickTracker::new(CalibrationStore::read_write(&cal_path));
        let clk_cls = Arc::clone(&clock);
        let p_cls = Arc::clone(&pulled_to_red);
        let mut slow_solid_cls = move |_: &BgrImage, _: i32, _: i32| {
            if *p_cls.lock().unwrap() {
                return Ok(make_cls(ReticleClass::Red));
            }
            // Simulate 200 ms inference exceeding the 50 ms deadline!
            clk_cls.advance(Duration::from_millis(200));
            Ok(make_cls(ReticleClass::Solid))
        };
        let cfg = FlickCastConfig {
            target,
            timeout_ms: 50,
            initial_appear_wait_ms: 10,
            step_settle_ms: 20,
            initial_hint: Some(target),
            ..Default::default()
        };
        let out = flick_cast(
            &ctx,
            &vision,
            &stamina,
            &mut guard,
            &mut slow_solid_cls,
            &mut tracker,
            &cfg,
        )
        .unwrap();
        assert!(
            matches!(
                out,
                FlickCastOutcome::Cancelled {
                    reason: FlickCancelReason::Timeout,
                    on_red: true,
                    ..
                }
            ),
            "post-classification deadline expiry must cancel instead of CastReleased, got {out:?}"
        );
        assert!(
            !cal_path.exists(),
            "timed-out classification must NEVER commit/persist calibration"
        );
        assert!(input.held_inputs().is_empty());
    }

    // Case B: StopSignal triggers DURING classification -> returns Err(Stopped), zero disk write.
    {
        let tmp = make_temp_dir("r8_stop");
        let cal_path = tmp.0.join(DEFAULT_CALIBRATION_FILENAME);
        let clock = Arc::new(MockClock::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        let stop = Arc::new(StopSignal::new());
        let frames = ResponsiveFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&input) as Arc<dyn InputController>,
            Box::new(|seq, now, _| {
                let mut img = base_water_scene();
                draw_cast_reticle(&mut img, RefPoint::new(640, 320), false);
                frame_from_bgr(seq, now, &img)
            }),
        );
        let ctx = TaskContext::new(
            1,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::clone(&stop),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(tmp.0.clone())),
            None,
        );
        let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
        let mut tracker = AdaptiveFlickTracker::new(CalibrationStore::read_write(&cal_path));
        let stop_cls = Arc::clone(&stop);
        let mut stopping_cls = move |_: &BgrImage, _: i32, _: i32| {
            stop_cls.trigger(StopReason::Hotkey);
            Ok(make_cls(ReticleClass::Solid))
        };
        let err = flick_cast(
            &ctx,
            &vision,
            &stamina,
            &mut guard,
            &mut stopping_cls,
            &mut tracker,
            &FlickCastConfig {
                target,
                initial_appear_wait_ms: 10,
                initial_hint: Some(target),
                ..Default::default()
            },
        )
        .unwrap_err();
        assert!(matches!(err, RuntimeError::Stopped(Some(StopReason::Hotkey))));
        assert!(!cal_path.exists());
        assert!(input.held_inputs().is_empty());
    }
}

/// R9: A single mouse move landing on target followed by consecutive `Miss -> Solid` frames
/// with NO intervening move MUST be observed at most once (stays `Probing`, never falsely `Confirmed`).
#[test]
fn r9_adaptive_calibration_consumes_each_move_once_across_miss_to_solid() {
    let vision = FishingVision::new().unwrap();
    let stamina = StaminaVision::new().unwrap();
    let target = RefPoint::new(640, 320);

    // Start at (540, 320): 1st move (`dx = +320`) moves reticle to exact target (640, 320)
    // with true gain 100 / 320 = 0.3125. Next frame at (640, 320) classifies `Miss` (so dx=0,
    // no new move emitted); following frame at (640, 320) classifies `Solid` -> cast releases!
    let reticle_pos = Arc::new(Mutex::new((540.0_f64, 320.0_f64)));
    let clock = Arc::new(MockClock::new());
    let input = TimedMockInput::new(Arc::clone(&clock));
    let rp_obs = Arc::clone(&reticle_pos);
    input.set_observer(Box::new(move |rec, _| {
        if let RecordedInput::Action(InputAction::MoveRel3d { dx, dy }) = rec {
            let mut pos = rp_obs.lock().unwrap();
            pos.0 = (pos.0 + f64::from(*dx) * 0.3125).clamp(120.0, 1160.0);
            pos.1 = (pos.1 + f64::from(*dy) * 0.3125).clamp(120.0, 600.0);
        }
    }));
    let rp_prod = Arc::clone(&reticle_pos);
    let frames = ResponsiveFrameSource::new(
        Arc::clone(&clock),
        Arc::clone(&input) as Arc<dyn InputController>,
        Box::new(move |seq, now, held| {
            let mut img = base_water_scene();
            if held.left_mouse {
                let (rx, ry) = *rp_prod.lock().unwrap();
                draw_cast_reticle(
                    &mut img,
                    RefPoint::new(rx.round() as u32, ry.round() as u32),
                    false,
                );
            } else {
                draw_tool_tab(&mut img);
            }
            frame_from_bgr(seq, now, &img)
        }),
    );
    let ctx = TaskContext::new(
        1,
        frames,
        Arc::clone(&input) as Arc<dyn InputController>,
        Arc::new(StopSignal::new()),
        Arc::clone(&clock) as Arc<dyn Clock>,
        Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
        None,
    );

    let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
    let mut tracker = AdaptiveFlickTracker::new(CalibrationStore::memory_only());
    let on_target_calls = Arc::new(AtomicU64::new(0));
    let ot_cls = Arc::clone(&on_target_calls);
    let mut cls = move |_: &BgrImage, cx: i32, cy: i32| {
        let dist = f64::from(cx - target.x as i32).hypot(f64::from(cy - target.y as i32));
        if dist <= 6.0 {
            let call = ot_cls.fetch_add(1, Ordering::SeqCst);
            if call == 0 {
                // First on-target frame: `Miss` (records candidate #1, emits 0 move).
                Ok(make_cls(ReticleClass::Miss))
            } else {
                // Second on-target frame (NO move occurred between!): `Solid`.
                Ok(make_cls(ReticleClass::Solid))
            }
        } else {
            Ok(make_cls(ReticleClass::Miss))
        }
    };

    let out = flick_cast(
        &ctx,
        &vision,
        &stamina,
        &mut guard,
        &mut cls,
        &mut tracker,
        &FlickCastConfig {
            target,
            tolerance_px: 12.0,
            initial_appear_wait_ms: 20,
            step_settle_ms: 20,
            initial_hint: Some(RefPoint::new(540, 320)),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(matches!(
        out,
        FlickCastOutcome::CastReleased { steps: 1, .. }
    ));
    assert_eq!(
        tracker.committed().x.confidence,
        CalibrationConfidence::Probing,
        "a single mouse move followed by Miss -> Solid must stay Probing, NOT falsely Confirmed"
    );
    assert_eq!(tracker.committed().x.sample_count, 0);
}

/// R10: `CalibrationStore::save` must retry on `AlreadyExists` and MUST NOT delete pre-existing
/// temp files owned by another writer even when creation collides or exhausts retries.
#[test]
fn r10_calibration_save_retries_already_exists_without_deleting_other_writer_file() {
    let tmp = make_temp_dir("r10_tmp_collision");
    let target = tmp.0.join(DEFAULT_CALIBRATION_FILENAME);
    let store = CalibrationStore::read_write(&target);
    let cal = FlickCalibration::default();
    let pid = std::process::id();

    let collider_1 = tmp
        .0
        .join(format!(".{DEFAULT_CALIBRATION_FILENAME}.{pid}.1001.tmp"));
    let collider_2 = tmp
        .0
        .join(format!(".{DEFAULT_CALIBRATION_FILENAME}.{pid}.1002.tmp"));
    fs::write(&collider_1, b"other-writer-1").unwrap();
    fs::write(&collider_2, b"other-writer-2").unwrap();

    let mut seq = 1000u64;
    let saved = store
        .save_with_seq(&cal, || {
            seq += 1;
            seq
        })
        .unwrap();
    assert!(saved);
    assert!(target.exists());
    // Both pre-existing colliding files MUST remain completely untouched!
    assert_eq!(fs::read(&collider_1).unwrap(), b"other-writer-1");
    assert_eq!(fs::read(&collider_2).unwrap(), b"other-writer-2");

    // Exhausting all 64 attempts on a single colliding path must fail WITHOUT deleting it!
    let err = store.save_with_seq(&cal, || 1001).unwrap_err();
    assert!(matches!(err, RuntimeError::ConfigIo(_)));
    assert_eq!(
        fs::read(&collider_1).unwrap(),
        b"other-writer-1",
        "failed create_new(AlreadyExists) must NEVER delete another writer's temp file"
    );
}

// ===========================================================================
// Astra Round 2 Regression Tests (R4, R1, R2)
// ===========================================================================

/// R4 (Round 2): Transient stamina alerts caught by `FishingPreEmitGuard` during rod switching
/// (`ensure_fishing_rod_equipped_with_guard`), line retraction (`retract_cast_and_wait_with_guard`),
/// and `flick_cast` MUST ALL route through the shared consumable alert context:
/// - Return unified `RuntimeError::SafetyStop` (never raw `EmitBlocked`);
/// - Persist a UID-masked diagnostic PNG of the EXACT triggering frame (even if the next
///   `latest_frame()` has already cleared the toast!);
/// - Consume the latched `StaminaAlertEvent` exactly ONCE so a later call does not duplicate-stop.
#[test]
fn r4_round2_transient_stamina_alerts_across_rod_retract_and_flick_cast_consume_once_with_trigger_frame() {
    let vision = FishingVision::new().unwrap();
    let dialogue = Arc::new(DialogueDetector::new().unwrap());
    let stamina = Arc::new(StaminaVision::new().unwrap());

    // FrameSource delivering a healthy frame on call 1, a transient `no_stamina_icon` toast frame
    // marked with sentinel BGR pixel `[11, 22, 233]` at `(10, 10)` on call 2 (when PreEmitHook
    // runs!), and healthy normal frames (pixel `(10, 10)` != `[11, 22, 233]`) on call 3+.
    struct TransientPressToastSource {
        clock: Arc<MockClock>,
        calls: AtomicU64,
        first_has_tab: bool,
    }
    impl FrameSource for TransientPressToastSource {
        fn latest_frame(&self) -> Option<Arc<Frame>> {
            let n = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
            let mut img = base_water_scene();
            if n == 2 {
                // Triggering frame: sentinel pixel at (10, 10) + non-zero UID + no_stamina_icon toast!
                img.set_pixel(10, 10, [11, 22, 233]);
                fill_rect(&mut img, RefRect::new(1120, 692, 160, 28), [200, 210, 220]);
                draw_no_stamina_toast(&mut img);
            } else if n == 1 && self.first_has_tab {
                draw_tool_tab(&mut img);
            }
            Some(Arc::new(frame_from_bgr(n, self.clock.now(), &img)))
        }
        fn wait_frame_after_seq(
            &self,
            _prev_seq: u64,
            _timeout: Duration,
        ) -> Result<Arc<Frame>, PlatformError> {
            Ok(self.latest_frame().unwrap())
        }
        fn capture_fresh_after(
            &self,
            after: Instant,
            _timeout: Duration,
        ) -> Result<Arc<Frame>, PlatformError> {
            if self.clock.now() <= after {
                self.clock.advance(Duration::from_millis(16));
            }
            Ok(self.latest_frame().unwrap())
        }
    }

    let verify_trigger_diag = |dir: &std::path::Path| {
        let pngs: Vec<PathBuf> = fs::read_dir(dir)
            .unwrap()
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("png"))
            .collect();
        assert_eq!(pngs.len(), 1, "expected exactly 1 triggering-frame diagnostic PNG");
        let (w, h, bgr) = decode_png_to_bgr24(&pngs[0]).unwrap();
        let (_, residual) = verify_uid_mask_zeroed(&bgr, w, h);
        assert_eq!(residual, 0, "diagnostic PNG UID region must be 100% zeroed");
        let off = ((10 * w + 10) * 3) as usize;
        assert_eq!(
            &bgr[off..off + 3],
            &[11, 22, 233],
            "diagnostic PNG MUST preserve the exact triggering toast frame, NOT the later cleared frame"
        );
    };

    // Case A: `ensure_fishing_rod_equipped_with_guard` (Tab press blocked by transient toast)
    {
        let diag_dir = make_temp_dir("r4_r2_rod");
        let clock = Arc::new(MockClock::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        let source = Arc::new(TransientPressToastSource {
            clock: Arc::clone(&clock),
            calls: AtomicU64::new(0),
            first_has_tab: true,
        });
        let diag_writer = Arc::new(DiagnosticWriter::with_defaults(diag_dir.0.clone()));
        let ctx = TaskContext::new(
            1,
            source,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::clone(&diag_writer),
            None,
        );
        let pre_emit = FishingPreEmitGuard::new(
            Arc::clone(&dialogue),
            Arc::clone(&stamina),
            StaminaGuardPolicy::default(),
        );
        pre_emit.register_on(&ctx);
        let guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now())
            .with_pre_emit_guard(Arc::clone(&pre_emit));

        let err = ensure_fishing_rod_equipped_with_guard(
            &ctx,
            &vision,
            Some(&guard),
            None,
            &RodEquipConfig::default(),
        )
        .unwrap_err();
        assert!(
            matches!(err, RuntimeError::SafetyStop { ref code, .. } if code == "stamina_no_stamina_icon"),
            "rod equip stamina block must convert to SafetyStop, got {err:?}"
        );
        assert!(
            !pre_emit.has_latched_stamina_alert(),
            "latched StaminaAlertEvent must be consumed once"
        );
        assert!(input.held_inputs().is_empty());
        drop(ctx);
        drop(diag_writer);
        verify_trigger_diag(&diag_dir.0);
    }

    // Case B: `retract_cast_and_wait_with_guard` (LMB retract pulse blocked by transient toast)
    {
        let diag_dir = make_temp_dir("r4_r2_retract");
        let clock = Arc::new(MockClock::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        let source = Arc::new(TransientPressToastSource {
            clock: Arc::clone(&clock),
            calls: AtomicU64::new(0),
            first_has_tab: false,
        });
        let diag_writer = Arc::new(DiagnosticWriter::with_defaults(diag_dir.0.clone()));
        let ctx = TaskContext::new(
            1,
            source,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::clone(&diag_writer),
            None,
        );
        let pre_emit = FishingPreEmitGuard::new(
            Arc::clone(&dialogue),
            Arc::clone(&stamina),
            StaminaGuardPolicy::default(),
        );
        pre_emit.register_on(&ctx);
        let guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now())
            .with_pre_emit_guard(Arc::clone(&pre_emit));

        let err = retract_cast_and_wait_with_guard(
            &ctx,
            &vision,
            Some(&guard),
            None,
            Duration::from_millis(600),
            1,
        )
        .unwrap_err();
        assert!(
            matches!(err, RuntimeError::SafetyStop { ref code, .. } if code == "stamina_no_stamina_icon"),
            "retract stamina block must convert to SafetyStop, got {err:?}"
        );
        assert!(!pre_emit.has_latched_stamina_alert());
        assert!(input.held_inputs().is_empty());
        drop(ctx);
        drop(diag_writer);
        verify_trigger_diag(&diag_dir.0);
    }

    // Case C: `flick_cast` (with_mouse_left_held press blocked by transient toast on seq 2,
    // while seq 3+ is normal) -> saves EXACT seq 2 frame, consumes latch ONCE so subsequent
    // `run_reel_loop` does NOT trigger a duplicate stop!
    {
        let diag_dir = make_temp_dir("r4_r2_flick");
        let clock = Arc::new(MockClock::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        let source = Arc::new(TransientPressToastSource {
            clock: Arc::clone(&clock),
            calls: AtomicU64::new(0),
            first_has_tab: true,
        });
        let diag_writer = Arc::new(DiagnosticWriter::with_defaults(diag_dir.0.clone()));
        let ctx = TaskContext::new(
            1,
            source,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::clone(&diag_writer),
            None,
        );
        let pre_emit = FishingPreEmitGuard::new(
            Arc::clone(&dialogue),
            Arc::clone(&stamina),
            StaminaGuardPolicy::default(),
        );
        pre_emit.register_on(&ctx);
        let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now())
            .with_pre_emit_guard(Arc::clone(&pre_emit));
        let mut tracker = AdaptiveFlickTracker::new(CalibrationStore::memory_only());
        let mut cls = |_: &BgrImage, _: i32, _: i32| Ok(make_cls(ReticleClass::Solid));

        let err = flick_cast(
            &ctx,
            &vision,
            &stamina,
            &mut guard,
            &mut cls,
            &mut tracker,
            &FlickCastConfig::default(),
        )
        .unwrap_err();
        assert!(
            matches!(err, RuntimeError::SafetyStop { ref code, .. } if code == "stamina_no_stamina_icon"),
            "flick_cast transient stamina block must convert to SafetyStop, got {err:?}"
        );
        assert!(
            !pre_emit.has_latched_stamina_alert(),
            "flick_cast must consume the latched alert so subsequent run_reel_loop will not re-trigger"
        );
        assert!(input.held_inputs().is_empty());
        drop(ctx);
        drop(diag_writer);
        verify_trigger_diag(&diag_dir.0);
    }
}

/// R1 (Round 2): `retract_cast_and_wait` MUST check idle HUD before attempt 0 (emitting 0 LMB
/// pulses when already idle), and during secondary `Tab` fade-in settle verification MUST
/// propagate capture errors and reject if the rod becomes active again.
#[test]
fn r1_round2_retract_checks_idle_on_first_attempt_and_hardens_secondary_settle() {
    let vision = FishingVision::new().unwrap();

    // Case A: Already idle on attempt 0 -> returns Ok(true) with ZERO left-mouse presses!
    {
        let clock = Arc::new(MockClock::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        let frames = ResponsiveFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&input) as Arc<dyn InputController>,
            Box::new(|seq, now, _| {
                let mut img = base_water_scene();
                draw_tool_tab(&mut img);
                draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                frame_from_bgr(seq, now, &img)
            }),
        );
        let ctx = TaskContext::new(
            1,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );
        assert!(retract_cast_and_wait(&ctx, &vision, Duration::from_millis(600), 2).unwrap());
        assert!(
            input.timed_records().is_empty(),
            "retract_cast_and_wait must NOT emit any LMB pulse when HUD is already idle on attempt 0"
        );
    }

    // Case B: First post-retract frame shows idle rod WITHOUT Tab (enters secondary settle),
    // then next frame flips back to ACTIVE rod (`ROD_ACTION_ACTIVE_ROI`) and stays active ->
    // MUST NOT falsely return Ok(true)!
    {
        let clock = Arc::new(MockClock::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        let frames = ResponsiveFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&input) as Arc<dyn InputController>,
            Box::new(|seq, now, _| {
                let mut img = base_water_scene();
                if seq == 2 {
                    // Transient single-frame idle rod without Tab -> enters secondary settle.
                    draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                } else {
                    // Active cast rod on frame 1 and frames 3+ (re-activated during settle!).
                    draw_white_rod_icon(&mut img, ROD_ACTION_ACTIVE_ROI);
                }
                frame_from_bgr(seq, now, &img)
            }),
        );
        let ctx = TaskContext::new(
            1,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );
        let ok = retract_cast_and_wait(&ctx, &vision, Duration::from_millis(350), 1).unwrap();
        assert!(
            !ok,
            "secondary settle must reject re-activated rod instead of returning Ok(true)"
        );
        input.assert_zero_move_abs();
    }

    // Case C: Capture error during secondary settle verification MUST propagate (never Ok(true)).
    {
        struct FailOnThirdFrameSource {
            clock: Arc<MockClock>,
            seq: AtomicU64,
            latest: Mutex<Option<Arc<Frame>>>,
        }
        impl FrameSource for FailOnThirdFrameSource {
            fn latest_frame(&self) -> Option<Arc<Frame>> {
                if let Some(f) = self.latest.lock().unwrap().clone() {
                    return Some(f);
                }
                let mut img = base_water_scene();
                draw_white_rod_icon(&mut img, ROD_ACTION_ACTIVE_ROI);
                let f = Arc::new(frame_from_bgr(1, self.clock.now(), &img));
                self.seq.store(1, Ordering::SeqCst);
                *self.latest.lock().unwrap() = Some(Arc::clone(&f));
                Some(f)
            }
            fn wait_frame_after_seq(
                &self,
                _prev_seq: u64,
                timeout: Duration,
            ) -> Result<Arc<Frame>, PlatformError> {
                self.capture_fresh_after(self.clock.now(), timeout)
            }
            fn capture_fresh_after(
                &self,
                after: Instant,
                _timeout: Duration,
            ) -> Result<Arc<Frame>, PlatformError> {
                if self.clock.now() <= after {
                    self.clock.advance(Duration::from_millis(16));
                }
                let next = self.seq.fetch_add(1, Ordering::SeqCst) + 1;
                if next == 2 {
                    // Idle rod without Tab -> enters secondary settle loop.
                    let mut img = base_water_scene();
                    draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                    let f = Arc::new(frame_from_bgr(next, self.clock.now(), &img));
                    *self.latest.lock().unwrap() = Some(Arc::clone(&f));
                    return Ok(f);
                }
                Err(PlatformError::DeviceLost("simulated capture failure during settle".into()))
            }
        }

        let clock = Arc::new(MockClock::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        let source = Arc::new(FailOnThirdFrameSource {
            clock: Arc::clone(&clock),
            seq: AtomicU64::new(0),
            latest: Mutex::new(None),
        });
        let ctx = TaskContext::new(
            1,
            source,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );
        let err = retract_cast_and_wait(&ctx, &vision, Duration::from_millis(600), 1).unwrap_err();
        assert!(
            matches!(err, RuntimeError::Platform(PlatformError::DeviceLost(_))),
            "capture failure during secondary settle must propagate, got {err:?}"
        );
    }
}

/// R2 (Round 2): Frames captured AFTER `action_done_at` but BEFORE `action_done_at + settle`
/// (i.e. mid-render-settle frames) MUST be rejected by `capture_fresh_after(action_done_at + settle)`.
#[test]
fn r2_round2_settle_lower_bound_rejects_frames_captured_before_action_done_plus_settle() {
    let vision = FishingVision::new().unwrap();
    let dialogue = DialogueDetector::new().unwrap();
    let stamina = StaminaVision::new().unwrap();

    // Case A (`flick_cast` steering):
    // - At t=0: `move_rel` moves reticle from (540, 320) -> (640, 320) (`step_settle_ms = 70 ms`).
    // - A mid-settle frame captured at `move_at + 5 ms` (STRICTLY AFTER `move_at`, BEFORE `move_at + 70 ms`)
    //   is pre-buffered with the OLD unmoved reticle at (540, 320)!
    // - `flick_cast` MUST reject the `t + 5 ms` frame and wait for the `> t + 70 ms` settled frame
    //   at (640, 320), completing in EXACTLY 1 steering step without duplicate correction!
    {
        let target = RefPoint::new(640, 320);
        let reticle_pos = Arc::new(Mutex::new((540.0_f64, 320.0_f64)));
        let clock = Arc::new(MockClock::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        let rp_prod = Arc::clone(&reticle_pos);
        let source = PreBufferedCausalSource::new(
            Arc::clone(&clock),
            Arc::clone(&input) as Arc<dyn InputController>,
            Box::new(move |seq, now, held| {
                let mut img = base_water_scene();
                if held.left_mouse {
                    let (rx, ry) = *rp_prod.lock().unwrap();
                    draw_cast_reticle(
                        &mut img,
                        RefPoint::new(rx.round() as u32, ry.round() as u32),
                        false,
                    );
                } else {
                    draw_tool_tab(&mut img);
                }
                frame_from_bgr(seq, now, &img)
            }),
        );
        let rp_obs = Arc::clone(&reticle_pos);
        let src_obs = Arc::clone(&source);
        let clk_obs = Arc::clone(&clock);
        input.set_observer(Box::new(move |rec, _| {
            if let RecordedInput::Action(InputAction::MoveRel3d { dx, dy }) = rec {
                // Inject a mid-settle frame captured 5 ms AFTER `move_rel` (before 70 ms settle!)
                // still showing the UNMOVED reticle at (540, 320).
                let (old_x, old_y) = *rp_obs.lock().unwrap();
                let mut pre_render = base_water_scene();
                draw_cast_reticle(
                    &mut pre_render,
                    RefPoint::new(old_x.round() as u32, old_y.round() as u32),
                    false,
                );
                src_obs.push_stale_cached_frame(
                    clk_obs.now() + Duration::from_millis(5),
                    &pre_render,
                );
                // Actual post-settle world reflects the moved reticle at (640, 320).
                let mut pos = rp_obs.lock().unwrap();
                pos.0 = (pos.0 + f64::from(*dx) * 0.3125).clamp(120.0, 1160.0);
                pos.1 = (pos.1 + f64::from(*dy) * 0.3125).clamp(120.0, 600.0);
            }
        }));

        let ctx = TaskContext::new(
            1,
            source,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );
        let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
        let mut tracker = AdaptiveFlickTracker::new(CalibrationStore::memory_only());
        let mut cls = |_: &BgrImage, cx: i32, cy: i32| {
            let dist = f64::from(cx - target.x as i32).hypot(f64::from(cy - target.y as i32));
            if dist <= 12.0 {
                Ok(make_cls(ReticleClass::Solid))
            } else {
                Ok(make_cls(ReticleClass::Miss))
            }
        };
        let out = flick_cast(
            &ctx,
            &vision,
            &stamina,
            &mut guard,
            &mut cls,
            &mut tracker,
            &FlickCastConfig {
                target,
                tolerance_px: 12.0,
                initial_appear_wait_ms: 20,
                step_settle_ms: 70,
                initial_hint: Some(RefPoint::new(540, 320)),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            out,
            FlickCastOutcome::CastReleased {
                drop_xy: target,
                steps: 1,
                calibration_saved: false,
            },
            "mid-settle frame (move_at + 5ms) must be rejected so flick_cast converges in 1 step without duplicate move"
        );
    }

    // Case B (`dismiss_catch_dialogue` `clear_confirm_ms = 200 ms`):
    // - Frame 1 (t=0): no dialogue and no idle HUD (between page 1 and page 2).
    // - A mid-settle frame captured at `t + 10 ms` (after `clear_check_at`, before `t + 200 ms`)
    //   also has no dialogue; the real settled frame at `> t + 200 ms` shows Page 2 (`Teardrop`)!
    // - `dismiss_catch_dialogue` MUST reject the `t + 10 ms` transition frame, detect Page 2,
    //   press `F` once to clear it, and return `Dismissed { steps: 1 }` (NOT `steps: 0`)!
    {
        let clock = Arc::new(MockClock::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        let page2_cleared = Arc::new(Mutex::new(false));
        let p2_obs = Arc::clone(&page2_cleared);
        input.set_observer(Box::new(move |rec, _| {
            if matches!(rec, RecordedInput::Action(InputAction::KeyUp(LogicalKey::Interact))) {
                *p2_obs.lock().unwrap() = true;
            }
        }));
        let p2_prod = Arc::clone(&page2_cleared);
        let source = PreBufferedCausalSource::new(
            Arc::clone(&clock),
            Arc::clone(&input) as Arc<dyn InputController>,
            Box::new(move |seq, now, _| {
                let mut img = base_water_scene();
                if *p2_prod.lock().unwrap() {
                    draw_tool_tab(&mut img);
                    draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                } else {
                    draw_dialogue(&mut img, SynthDialogue::Teardrop);
                }
                frame_from_bgr(seq, now, &img)
            }),
        );
        // Queue initial transition frame (t=0, blank water) AND a mid-settle blank frame at t+10ms
        // (< clear_confirm_ms = 200ms). Only settled frames > t+200ms come from fallback (Page 2!).
        let t0 = clock.now();
        let blank_initial = Arc::new(frame_from_bgr(1, t0, &base_water_scene()));
        source.push_stale_cached_frame(t0 + Duration::from_millis(10), &base_water_scene());

        let ctx = TaskContext::new(
            1,
            source,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );
        let out = dismiss_catch_dialogue(
            &ctx,
            &vision,
            &dialogue,
            None,
            Some(blank_initial),
            &DialogueDismissConfig {
                clear_confirm_ms: 200,
                advance_settle_ms: 40,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            out,
            DialogueDismissOutcome::Dismissed { steps: 1 },
            "mid-settle clear-confirm frame (t+10ms < 200ms) must be rejected so Page 2 is detected and dismissed"
        );
    }
}

// ===========================================================================
// Astra Round 3 Regression Tests (R4 standalone dialogue, R11 strict-timeout 31 FPS)
// ===========================================================================

/// R4 (Round 3): Calling public `dismiss_catch_dialogue` directly (e.g. standalone
/// `BiteOutcome::EarlyDialogue` handling with a registered `FishingPreEmitGuard` and no
/// `FishingStopGuard`) MUST convert a transient hook-caught stamina alert into unified
/// `RuntimeError::SafetyStop` (never leaking raw `EmitBlocked`), persist exactly ONE UID-masked
/// diagnostic PNG of the original triggering frame, release all inputs, and consume/clear the
/// latch so subsequent calls on clean frames do not re-trigger.
#[test]
fn r4_round3_standalone_dismiss_catch_dialogue_consumes_transient_stamina_alert() {
    let vision = FishingVision::new().unwrap();
    let dialogue = Arc::new(DialogueDetector::new().unwrap());
    let stamina = Arc::new(StaminaVision::new().unwrap());

    struct TransientDialogueHookSource {
        clock: Arc<MockClock>,
        calls: AtomicU64,
    }
    impl FrameSource for TransientDialogueHookSource {
        fn latest_frame(&self) -> Option<Arc<Frame>> {
            let n = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
            let mut img = base_water_scene();
            if n == 1 {
                // First hook check: transient `no_stamina_icon` toast frame carrying sentinel BGR
                // `[13, 24, 244]` at `(10, 10)` and non-zero bottom-right UID pixels.
                img.set_pixel(10, 10, [13, 24, 244]);
                fill_rect(&mut img, RefRect::new(1120, 692, 160, 28), [205, 215, 225]);
                draw_no_stamina_toast(&mut img);
            } else {
                // Subsequent frames have already cleared the transient toast and show clean idle HUD.
                draw_tool_tab(&mut img);
                draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
            }
            Some(Arc::new(frame_from_bgr(n + 1, self.clock.now(), &img)))
        }
        fn wait_frame_after_seq(
            &self,
            _prev_seq: u64,
            _timeout: Duration,
        ) -> Result<Arc<Frame>, PlatformError> {
            Ok(self.latest_frame().unwrap())
        }
        fn capture_fresh_after(
            &self,
            after: Instant,
            _timeout: Duration,
        ) -> Result<Arc<Frame>, PlatformError> {
            if self.clock.now() <= after {
                self.clock.advance(Duration::from_millis(16));
            }
            Ok(self.latest_frame().unwrap())
        }
    }

    let diag_dir = make_temp_dir("r4_r3_standalone_dialogue");
    let clock = Arc::new(MockClock::new());
    let input = TimedMockInput::new(Arc::clone(&clock));
    let source = Arc::new(TransientDialogueHookSource {
        clock: Arc::clone(&clock),
        calls: AtomicU64::new(0),
    });
    let diag_writer = Arc::new(DiagnosticWriter::with_defaults(diag_dir.0.clone()));
    let ctx = TaskContext::new(
        1,
        source,
        Arc::clone(&input) as Arc<dyn InputController>,
        Arc::new(StopSignal::new()),
        Arc::clone(&clock) as Arc<dyn Clock>,
        Arc::clone(&diag_writer),
        None,
    );

    let pre_emit = FishingPreEmitGuard::new(
        Arc::clone(&dialogue),
        Arc::clone(&stamina),
        StaminaGuardPolicy::default(),
    );
    pre_emit.register_on(&ctx);

    let mut initial_img = base_water_scene();
    draw_dialogue(&mut initial_img, SynthDialogue::Teardrop);
    let initial_frame = Arc::new(frame_from_bgr(1, clock.now(), &initial_img));

    let err = dismiss_catch_dialogue(
        &ctx,
        &vision,
        &dialogue,
        Some(&pre_emit),
        Some(initial_frame),
        &DialogueDismissConfig::default(),
    )
    .unwrap_err();

    assert!(
        matches!(err, RuntimeError::SafetyStop { ref code, .. } if code == "stamina_no_stamina_icon"),
        "standalone dismiss_catch_dialogue must convert hook stamina block to SafetyStop, got {err:?}"
    );
    assert!(
        !pre_emit.has_latched_stamina_alert(),
        "latched StaminaAlertEvent must be consumed and cleared"
    );
    assert!(input.held_inputs().is_empty());
    input.assert_zero_move_abs();

    // Subsequent call on clean idle frames must NOT re-trigger the already-consumed alert.
    let clean_out = dismiss_catch_dialogue(
        &ctx,
        &vision,
        &dialogue,
        Some(&pre_emit),
        None,
        &DialogueDismissConfig::default(),
    )
    .unwrap();
    assert_eq!(clean_out, DialogueDismissOutcome::Dismissed { steps: 0 });

    drop(ctx);
    drop(diag_writer);

    let pngs: Vec<PathBuf> = fs::read_dir(&diag_dir.0)
        .unwrap()
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("png"))
        .collect();
    assert_eq!(
        pngs.len(),
        1,
        "expected exactly 1 triggering-frame diagnostic PNG"
    );
    let (w, h, bgr) = decode_png_to_bgr24(&pngs[0]).unwrap();
    let (_, residual) = verify_uid_mask_zeroed(&bgr, w, h);
    assert_eq!(residual, 0, "diagnostic PNG UID region must be 100% zeroed");
    let off = ((10 * w + 10) * 3) as usize;
    assert_eq!(
        &bgr[off..off + 3],
        &[13, 24, 244],
        "diagnostic PNG MUST preserve the exact triggering toast frame, NOT a later cleared frame"
    );
}

/// R11 (Round 3): Strict-timeout ~31 FPS frame source proving that `retract_cast_and_wait`'s
/// secondary `Tab` fade-in settle verification separates its settle window from its capture
/// timeout budget:
/// - Normal ~31.25 FPS (32 ms period) idle HUD without `Tab` across the full 300 ms secondary
///   settle window returns `Ok(true)` with ZERO false `FrozenFrame`;
/// - Genuine capture stalls (`FrozenFrame`), `DeviceLost`, `StopSignal`, and rods flipping back
///   to active during secondary settle still propagate / reject strictly.
#[test]
fn r11_round3_retract_secondary_settle_strict_timeout_31fps_and_error_propagation() {
    let vision = FishingVision::new().unwrap();

    #[derive(Clone, Copy)]
    enum PacedBehavior {
        IdleNoTab,
        StallAfterIdle,
        DeviceLostAfterIdle,
        StopAfterIdle,
        ReactivateAfterIdle,
    }

    struct StrictPacedFrameSource {
        clock: Arc<MockClock>,
        stop: Arc<StopSignal>,
        origin: Instant,
        period: Duration,
        behavior: PacedBehavior,
        seq: AtomicU64,
        latest: Mutex<Option<Arc<Frame>>>,
        fresh_captures: AtomicU64,
    }

    impl StrictPacedFrameSource {
        fn new(
            clock: Arc<MockClock>,
            stop: Arc<StopSignal>,
            period_ms: u64,
            behavior: PacedBehavior,
        ) -> Arc<Self> {
            let origin = clock.now();
            Arc::new(Self {
                clock,
                stop,
                origin,
                period: Duration::from_millis(period_ms),
                behavior,
                seq: AtomicU64::new(0),
                latest: Mutex::new(None),
                fresh_captures: AtomicU64::new(0),
            })
        }

        fn next_grid_after(&self, after: Instant) -> Instant {
            let period_ns = self.period.as_nanos();
            let elapsed_ns = after.saturating_duration_since(self.origin).as_nanos();
            let next_step = (elapsed_ns / period_ns) + 1;
            let total_ns = next_step * period_ns;
            self.origin + Duration::from_nanos(total_ns as u64)
        }

        fn produce_frame(&self, capture_index: u64, captured_at: Instant) -> Result<Arc<Frame>, PlatformError> {
            let mut img = base_water_scene();
            if capture_index == 1 {
                // First post-retract frame: idle rod without Tab -> enters secondary settle loop.
                draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
            } else {
                match self.behavior {
                    PacedBehavior::IdleNoTab => {
                        draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                    }
                    PacedBehavior::StallAfterIdle => {
                        unreachable!("stall handled before produce_frame");
                    }
                    PacedBehavior::DeviceLostAfterIdle => {
                        return Err(PlatformError::DeviceLost(
                            "simulated device loss during secondary settle".into(),
                        ));
                    }
                    PacedBehavior::StopAfterIdle => {
                        self.stop.trigger(StopReason::Hotkey);
                        draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                    }
                    PacedBehavior::ReactivateAfterIdle => {
                        draw_white_rod_icon(&mut img, ROD_ACTION_ACTIVE_ROI);
                    }
                }
            }
            let seq = self.seq.fetch_add(1, Ordering::SeqCst) + 1;
            let f = Arc::new(frame_from_bgr(seq, captured_at, &img));
            *self.latest.lock().unwrap() = Some(Arc::clone(&f));
            Ok(f)
        }
    }

    impl FrameSource for StrictPacedFrameSource {
        fn latest_frame(&self) -> Option<Arc<Frame>> {
            if let Some(f) = self.latest.lock().unwrap().clone() {
                return Some(f);
            }
            // Initial frame before retract: active rod in water.
            let mut img = base_water_scene();
            draw_white_rod_icon(&mut img, ROD_ACTION_ACTIVE_ROI);
            let seq = self.seq.fetch_add(1, Ordering::SeqCst) + 1;
            let f = Arc::new(frame_from_bgr(seq, self.clock.now(), &img));
            *self.latest.lock().unwrap() = Some(Arc::clone(&f));
            Some(f)
        }

        fn wait_frame_after_seq(
            &self,
            _prev_seq: u64,
            timeout: Duration,
        ) -> Result<Arc<Frame>, PlatformError> {
            self.capture_fresh_after(self.clock.now(), timeout)
        }

        fn capture_fresh_after(
            &self,
            after: Instant,
            timeout: Duration,
        ) -> Result<Arc<Frame>, PlatformError> {
            let now = self.clock.now();
            let deadline = now + timeout;
            let idx = self.fresh_captures.fetch_add(1, Ordering::SeqCst) + 1;

            if matches!(self.behavior, PacedBehavior::StallAfterIdle) && idx >= 2 {
                self.clock.advance(timeout);
                return Err(PlatformError::FrozenFrame(timeout));
            }

            // Strictly enforce frame arrival grid (32 ms = 31.25 FPS) against `timeout`!
            let next_tick = self.next_grid_after(after);
            if next_tick > deadline {
                self.clock.advance(timeout);
                return Err(PlatformError::FrozenFrame(timeout));
            }
            if next_tick > now {
                self.clock.advance(next_tick.saturating_duration_since(now));
            }
            self.produce_frame(idx, next_tick)
        }
    }

    // Case A: Normal ~31.25 FPS (32 ms period) idle rod without Tab across full 300 ms secondary
    // settle window -> MUST succeed (`Ok(true)`) with zero false `FrozenFrame`!
    {
        let clock = Arc::new(MockClock::new());
        let stop = Arc::new(StopSignal::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        let source = StrictPacedFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&stop),
            32,
            PacedBehavior::IdleNoTab,
        );
        let ctx = TaskContext::new(
            1,
            Arc::clone(&source) as Arc<dyn FrameSource>,
            Arc::clone(&input) as Arc<dyn InputController>,
            stop,
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );
        let ok = retract_cast_and_wait(&ctx, &vision, Duration::from_millis(2400), 1).unwrap();
        assert!(
            ok,
            "normal ~31 FPS idle rod across full 300 ms secondary settle must return Ok(true)"
        );
        assert!(
            source.fresh_captures.load(Ordering::SeqCst) >= 4,
            "expected multiple settled frames during secondary verification, got {}",
            source.fresh_captures.load(Ordering::SeqCst)
        );
        input.assert_zero_move_abs();
    }

    // Case B: Genuine capture freeze during secondary settle MUST still propagate `FrozenFrame`.
    {
        let clock = Arc::new(MockClock::new());
        let stop = Arc::new(StopSignal::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        let source = StrictPacedFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&stop),
            32,
            PacedBehavior::StallAfterIdle,
        );
        let ctx = TaskContext::new(
            1,
            source,
            Arc::clone(&input) as Arc<dyn InputController>,
            stop,
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );
        let err = retract_cast_and_wait(&ctx, &vision, Duration::from_millis(2400), 1).unwrap_err();
        assert!(
            matches!(err, RuntimeError::Platform(PlatformError::FrozenFrame(_))),
            "genuine capture freeze during secondary settle must propagate FrozenFrame, got {err:?}"
        );
    }

    // Case C: Real `DeviceLost` during secondary settle MUST propagate.
    {
        let clock = Arc::new(MockClock::new());
        let stop = Arc::new(StopSignal::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        let source = StrictPacedFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&stop),
            32,
            PacedBehavior::DeviceLostAfterIdle,
        );
        let ctx = TaskContext::new(
            1,
            source,
            Arc::clone(&input) as Arc<dyn InputController>,
            stop,
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );
        let err = retract_cast_and_wait(&ctx, &vision, Duration::from_millis(2400), 1).unwrap_err();
        assert!(
            matches!(err, RuntimeError::Platform(PlatformError::DeviceLost(_))),
            "DeviceLost during secondary settle must propagate, got {err:?}"
        );
    }

    // Case D: `StopSignal` triggered during secondary settle MUST propagate `Stopped`.
    {
        let clock = Arc::new(MockClock::new());
        let stop = Arc::new(StopSignal::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        let source = StrictPacedFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&stop),
            32,
            PacedBehavior::StopAfterIdle,
        );
        let ctx = TaskContext::new(
            1,
            source,
            Arc::clone(&input) as Arc<dyn InputController>,
            stop,
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );
        let err = retract_cast_and_wait(&ctx, &vision, Duration::from_millis(2400), 1).unwrap_err();
        assert!(
            matches!(err, RuntimeError::Stopped(Some(StopReason::Hotkey))),
            "StopSignal during secondary settle must propagate Stopped, got {err:?}"
        );
    }

    // Case E: Rod flipping back to active during secondary settle MUST NOT return `Ok(true)`.
    {
        let clock = Arc::new(MockClock::new());
        let stop = Arc::new(StopSignal::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        let source = StrictPacedFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&stop),
            32,
            PacedBehavior::ReactivateAfterIdle,
        );
        let ctx = TaskContext::new(
            1,
            source,
            Arc::clone(&input) as Arc<dyn InputController>,
            stop,
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );
        let ok = retract_cast_and_wait(&ctx, &vision, Duration::from_millis(450), 1).unwrap();
        assert!(
            !ok,
            "rod flipping back to active during secondary settle must NOT return Ok(true)"
        );
    }
}

// ===========================================================================
// Stage 2 Follow-up Hardening Regression Tests (PR-9)
// ===========================================================================

/// PR-9 (Group 2): Latched stamina alerts MUST be consumed BEFORE fetching a fresh frame across
/// `dismiss_catch_dialogue_with_guard`, `retract_cast_and_wait_with_guard`,
/// `reset_active_rod_with_guard`, and `ensure_fishing_rod_equipped_with_guard`, so a simultaneous
/// `DeviceLost` capture error never masks an already-latched stamina `SafetyStop`.
#[test]
fn followup_latched_stamina_precedes_device_lost_on_guarded_entries() {
    use crate::tasks::fishing::{dismiss_catch_dialogue_with_guard, reset_active_rod_with_guard};
    let vision = FishingVision::new().unwrap();
    let dialogue = Arc::new(DialogueDetector::new().unwrap());
    let stamina = Arc::new(StaminaVision::new().unwrap());

    struct AlwaysDeviceLostSource;
    impl FrameSource for AlwaysDeviceLostSource {
        fn latest_frame(&self) -> Option<Arc<Frame>> {
            None
        }
        fn wait_frame_after_seq(
            &self,
            _prev_seq: u64,
            _timeout: Duration,
        ) -> Result<Arc<Frame>, PlatformError> {
            Err(PlatformError::DeviceLost("simulated GPU device lost".into()))
        }
        fn capture_fresh_after(
            &self,
            _after: Instant,
            _timeout: Duration,
        ) -> Result<Arc<Frame>, PlatformError> {
            Err(PlatformError::DeviceLost("simulated GPU device lost".into()))
        }
    }

    let make_latched_setup = || {
        let clock = Arc::new(MockClock::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        let pre_emit = FishingPreEmitGuard::new(
            Arc::clone(&dialogue),
            Arc::clone(&stamina),
            StaminaGuardPolicy::default(),
        );
        // Latch a real stamina alert on a triggering toast frame.
        let mut toast_img = base_water_scene();
        draw_no_stamina_toast(&mut toast_img);
        let toast_frame = frame_from_bgr(42, clock.now(), &toast_img);
        let decision = pre_emit.evaluate(&toast_frame, &InputAction::KeyDown(LogicalKey::Interact));
        assert!(matches!(decision, EmitGuardDecision::Abort(_)));
        assert!(pre_emit.has_latched_stamina_alert());

        let mut policy = FishingStopPolicy::default();
        policy.save_safety_diagnostics = false;
        let stop_guard = FishingStopGuard::new(policy, clock.now())
            .with_pre_emit_guard(Arc::clone(&pre_emit));
        let ctx = TaskContext::new(
            1,
            Arc::new(AlwaysDeviceLostSource),
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );
        (ctx, stop_guard, pre_emit)
    };

    // 1. dismiss_catch_dialogue_with_guard (with initial_frame = None -> would hit DeviceLost)
    {
        let (ctx, stop_guard, pre_emit) = make_latched_setup();
        let err = dismiss_catch_dialogue_with_guard(
            &ctx,
            &vision,
            &dialogue,
            Some(&stop_guard),
            Some(&pre_emit),
            None,
            &DialogueDismissConfig::default(),
        )
        .unwrap_err();
        assert!(
            matches!(err, RuntimeError::SafetyStop { ref code, .. } if code == "stamina_no_stamina_icon"),
            "dismiss_catch_dialogue_with_guard must return SafetyStop over DeviceLost, got {err:?}"
        );
        assert!(!pre_emit.has_latched_stamina_alert());
    }

    // 2. retract_cast_and_wait_with_guard
    {
        let (ctx, stop_guard, pre_emit) = make_latched_setup();
        let err = retract_cast_and_wait_with_guard(
            &ctx,
            &vision,
            Some(&stop_guard),
            Some(&pre_emit),
            Duration::from_millis(600),
            2,
        )
        .unwrap_err();
        assert!(
            matches!(err, RuntimeError::SafetyStop { ref code, .. } if code == "stamina_no_stamina_icon"),
            "retract_cast_and_wait_with_guard must return SafetyStop over DeviceLost, got {err:?}"
        );
        assert!(!pre_emit.has_latched_stamina_alert());
    }

    // 3. reset_active_rod_with_guard
    {
        let (ctx, stop_guard, pre_emit) = make_latched_setup();
        let err = reset_active_rod_with_guard(
            &ctx,
            &vision,
            Some(&stop_guard),
            Some(&pre_emit),
            &RodEquipConfig::default(),
        )
        .unwrap_err();
        assert!(
            matches!(err, RuntimeError::SafetyStop { ref code, .. } if code == "stamina_no_stamina_icon"),
            "reset_active_rod_with_guard must return SafetyStop over DeviceLost, got {err:?}"
        );
        assert!(!pre_emit.has_latched_stamina_alert());
    }

    // 4. ensure_fishing_rod_equipped_with_guard
    {
        let (ctx, stop_guard, pre_emit) = make_latched_setup();
        let err = ensure_fishing_rod_equipped_with_guard(
            &ctx,
            &vision,
            Some(&stop_guard),
            Some(&pre_emit),
            &RodEquipConfig::default(),
        )
        .unwrap_err();
        assert!(
            matches!(err, RuntimeError::SafetyStop { ref code, .. } if code == "stamina_no_stamina_icon"),
            "ensure_fishing_rod_equipped_with_guard must return SafetyStop over DeviceLost, got {err:?}"
        );
        assert!(!pre_emit.has_latched_stamina_alert());
    }
}

/// PR-9 (Group 2): If `StopSignal(Hotkey)` arrives simultaneously with the final secondary-settle
/// frame that restores the `Tab` badge in `retract_cast_and_wait_with_guard`, the function MUST
/// return `Err(RuntimeError::Stopped(Some(StopReason::Hotkey)))` instead of `Ok(true)`.
#[test]
fn followup_retract_secondary_settle_reports_stopped_on_final_tab_frame() {
    let vision = FishingVision::new().unwrap();

    struct TabAndHotkeyOnFinalSettleSource {
        clock: Arc<MockClock>,
        stop: Arc<StopSignal>,
        seq: AtomicU64,
        latest: Mutex<Option<Arc<Frame>>>,
        fresh_captures: AtomicU64,
    }
    impl FrameSource for TabAndHotkeyOnFinalSettleSource {
        fn latest_frame(&self) -> Option<Arc<Frame>> {
            if let Some(f) = self.latest.lock().unwrap().clone() {
                return Some(f);
            }
            let mut img = base_water_scene();
            draw_white_rod_icon(&mut img, ROD_ACTION_ACTIVE_ROI);
            let seq = self.seq.fetch_add(1, Ordering::SeqCst) + 1;
            let f = Arc::new(frame_from_bgr(seq, self.clock.now(), &img));
            *self.latest.lock().unwrap() = Some(Arc::clone(&f));
            Some(f)
        }
        fn wait_frame_after_seq(
            &self,
            _prev_seq: u64,
            timeout: Duration,
        ) -> Result<Arc<Frame>, PlatformError> {
            self.capture_fresh_after(self.clock.now(), timeout)
        }
        fn capture_fresh_after(
            &self,
            after: Instant,
            _timeout: Duration,
        ) -> Result<Arc<Frame>, PlatformError> {
            if self.clock.now() <= after {
                self.clock
                    .advance(after.saturating_duration_since(self.clock.now()) + Duration::from_millis(16));
            } else {
                self.clock.advance(Duration::from_millis(16));
            }
            let idx = self.fresh_captures.fetch_add(1, Ordering::SeqCst) + 1;
            let mut img = base_water_scene();
            draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
            if idx >= 2 {
                // Final secondary-settle frame restores `Tab` AND fires `Hotkey` stop simultaneously!
                draw_tool_tab(&mut img);
                self.stop.trigger(StopReason::Hotkey);
            }
            let seq = self.seq.fetch_add(1, Ordering::SeqCst) + 1;
            let f = Arc::new(frame_from_bgr(seq, self.clock.now(), &img));
            *self.latest.lock().unwrap() = Some(Arc::clone(&f));
            Ok(f)
        }
    }

    let clock = Arc::new(MockClock::new());
    let stop = Arc::new(StopSignal::new());
    let input = TimedMockInput::new(Arc::clone(&clock));
    let source = Arc::new(TabAndHotkeyOnFinalSettleSource {
        clock: Arc::clone(&clock),
        stop: Arc::clone(&stop),
        seq: AtomicU64::new(0),
        latest: Mutex::new(None),
        fresh_captures: AtomicU64::new(0),
    });
    let ctx = TaskContext::new(
        1,
        source,
        Arc::clone(&input) as Arc<dyn InputController>,
        stop,
        Arc::clone(&clock) as Arc<dyn Clock>,
        Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
        None,
    );

    let err = retract_cast_and_wait_with_guard(
        &ctx,
        &vision,
        None,
        None,
        Duration::from_millis(2400),
        1,
    )
    .expect_err("Hotkey arriving with final Tab frame must return Stopped, not Ok(true)");
    assert!(
        matches!(err, RuntimeError::Stopped(Some(StopReason::Hotkey))),
        "expected Stopped(Hotkey), got {err:?}"
    );
}

/// PR-9 (Group 2): Initial unlocked red-line detection MUST respect custom `red_line_bounds`
/// (both inside `run_reel_loop` and via `FishingVision::detect_red_line` with `RoundLineLock`),
/// detecting a line inside custom bounds outside default `RED_LINE_ROI` while ignoring lines
/// outside custom bounds.
#[test]
fn followup_unlocked_red_line_detection_respects_custom_red_line_bounds() {
    use crate::tasks::fishing::vision::RoundLineLock;
    let vision = FishingVision::new().unwrap();
    let dialogue = DialogueDetector::new().unwrap();
    let stamina = StaminaVision::new().unwrap();

    // Custom bounds sitting ABOVE default `RED_LINE_ROI` (`y = 100..580`): `y = 10..96`.
    let custom_top_bounds = RefRect::new(200, 10, 400, 86);
    let mut top_red_img = base_water_scene();
    draw_line(&mut top_red_img, 240, 50, 560, 50, [30, 35, 250], 1);

    // Direct `detect_red_line` check: default `RED_LINE_ROI` misses the top line, while unlocked
    // `RoundLineLock::new(custom_top_bounds)` detects it on the very first call.
    let f_top = frame_from_bgr(1, Instant::now(), &top_red_img);
    let v_top = FrameView::new(&f_top).unwrap();
    assert!(
        vision.detect_red_line(&v_top, None, None).is_none(),
        "default RED_LINE_ROI must not cover y=50"
    );
    let mut custom_lock = RoundLineLock::new(custom_top_bounds);
    assert!(
        vision
            .detect_red_line(&v_top, None, Some(&mut custom_lock))
            .is_some(),
        "unlocked detect_red_line must respect RoundLineLock custom bounds on first frame"
    );

    // Case A (`run_reel_loop`): red line at y=50 inside `custom_top_bounds` triggers Q5 fast release.
    {
        let clock = Arc::new(MockClock::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        let frames = ResponsiveFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&input) as Arc<dyn InputController>,
            Box::new(move |seq, now, _| {
                let mut img = base_water_scene();
                if seq == 2 || seq == 3 {
                    draw_line(&mut img, 240, 50, 560, 50, [30, 35, 250], 1);
                } else if seq >= 8 {
                    draw_tool_tab(&mut img);
                    draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                    draw_catch_toast_pill(&mut img);
                }
                frame_from_bgr(seq, now, &img)
            }),
        );
        let ctx = TaskContext::new(
            1,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );
        let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
        let cfg = ReelConfig {
            red_line_bounds: custom_top_bounds,
            idle_confirm_grace_ms: 100,
            idle_confirm_frames: 2,
            poll_interval_ms: 20,
            ..Default::default()
        };
        let out = run_reel_loop(&ctx, &vision, &dialogue, &stamina, &mut guard, None, &cfg)
            .expect("reel loop should succeed");
        assert_eq!(
            out,
            ReelOutcome::Caught {
                is_new_dialogue: false,
                red_releases: 1,
                dialogue_steps: 0,
            },
            "run_reel_loop must detect red line inside custom red_line_bounds on unlocked frames"
        );
    }

    // Case B (`run_reel_loop`): red line at y=300 (inside default RED_LINE_ROI, OUTSIDE
    // `custom_top_bounds`) must NOT trigger a release when custom bounds exclude it.
    {
        let clock = Arc::new(MockClock::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        let frames = ResponsiveFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&input) as Arc<dyn InputController>,
            Box::new(move |seq, now, _| {
                let mut img = base_water_scene();
                if seq == 2 || seq == 3 {
                    draw_line(&mut img, 300, 300, 620, 300, [30, 35, 250], 1);
                } else if seq >= 6 {
                    draw_tool_tab(&mut img);
                    draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                    draw_catch_toast_pill(&mut img);
                }
                frame_from_bgr(seq, now, &img)
            }),
        );
        let ctx = TaskContext::new(
            1,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );
        let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
        let cfg = ReelConfig {
            red_line_bounds: custom_top_bounds,
            idle_confirm_grace_ms: 80,
            idle_confirm_frames: 2,
            poll_interval_ms: 20,
            ..Default::default()
        };
        let out = run_reel_loop(&ctx, &vision, &dialogue, &stamina, &mut guard, None, &cfg)
            .expect("reel loop should succeed");
        assert_eq!(
            out,
            ReelOutcome::Caught {
                is_new_dialogue: false,
                red_releases: 0,
                dialogue_steps: 0,
            },
            "run_reel_loop must ignore red lines outside custom red_line_bounds even on unlocked frames"
        );
    }
}

/// Draw a synthetic left-side catch notification pill inside `CATCH_TOAST_ROI` (dark charcoal
/// bar + left colored fish badge + right high-contrast white text strokes).
fn draw_catch_toast_pill(img: &mut BgrImage) {
    let x0 = 36u32;
    let y0 = 320u32;
    let w = 232u32;
    let h = 44u32;
    for y in y0..(y0 + h) {
        for x in x0..(x0 + w) {
            img.set_pixel(x, y, [38, 34, 32]);
        }
    }
    // Colored golden-cyan fish badge on the left end of the pill.
    for y in (y0 + 8)..(y0 + 36) {
        for x in (x0 + 10)..(x0 + 42) {
            let dx = x as i32 - (x0 + 26) as i32;
            let dy = y as i32 - (y0 + 22) as i32;
            if dx * dx + dy * dy * 2 <= 160 {
                img.set_pixel(x, y, [40, 175, 240]);
            }
        }
    }
    // High-contrast bright white text strokes on the right side of the pill.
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

/// Draw a synthetic hollow red land cast reticle (`rx=34, ry=26`, center dot `5x5`) in BGR24.
fn draw_hollow_red_cast_reticle(img: &mut BgrImage, center: RefPoint) {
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
fn detect_red_cast_reticle_candidates_hits_hollow_ring_and_rejects_solid_and_hud() {
    let vision = FishingVision::new().unwrap();
    let now = Instant::now();

    // 1. Valid hollow red ring in open playfield -> detected accurately (full-frame & local hint).
    let mut img = base_water_scene();
    let target_pt = RefPoint::new(560, 440);
    draw_hollow_red_cast_reticle(&mut img, target_pt);
    let f = frame_from_bgr(1, now, &img);
    let view = FrameView::new(&f).unwrap();
    assert!(
        vision.detect_cast_reticle_template_with_hint(&view, None).is_none(),
        "white bobber template must not match a crimson hollow land ring"
    );
    let full_cands = vision.detect_red_cast_reticle_candidates(&view, None);
    assert!(
        !full_cands.is_empty(),
        "expected hollow red ring candidate in full-frame scan"
    );
    assert!(
        full_cands[0].x.abs_diff(target_pt.x) <= 3 && full_cands[0].y.abs_diff(target_pt.y) <= 3,
        "expected center near {target_pt:?}, got {:?}",
        full_cands[0]
    );
    let hint_cands = vision.detect_red_cast_reticle_candidates(&view, Some(RefPoint::new(600, 460)));
    assert!(
        !hint_cands.is_empty()
            && hint_cands[0].x.abs_diff(target_pt.x) <= 3
            && hint_cands[0].y.abs_diff(target_pt.y) <= 3,
        "local hint path must hit hollow red ring, got {hint_cands:?}"
    );

    // 2. Solid filled red rectangle -> rejected (high fill ratio & filled interior).
    let mut solid_img = base_water_scene();
    for y in 400..460 {
        for x in 520..600 {
            solid_img.set_pixel(x, y, [20, 25, 240]);
        }
    }
    let f_solid = frame_from_bgr(2, now, &solid_img);
    let view_solid = FrameView::new(&f_solid).unwrap();
    assert!(
        vision
            .detect_red_cast_reticle_candidates(&view_solid, None)
            .is_empty(),
        "solid red block must be rejected"
    );

    // 3. Hollow red ring inside masked HUD area (top bar y < 90 & bottom-right x >= 1150, y >= 515) -> rejected.
    let mut hud_img = base_water_scene();
    draw_hollow_red_cast_reticle(&mut hud_img, RefPoint::new(640, 45));
    draw_hollow_red_cast_reticle(&mut hud_img, RefPoint::new(1215, 620));
    let f_hud = frame_from_bgr(3, now, &hud_img);
    let view_hud = FrameView::new(&f_hud).unwrap();
    assert!(
        vision
            .detect_red_cast_reticle_candidates(&view_hud, None)
            .is_empty(),
        "hollow red rings inside HUD mask must be rejected"
    );
}

#[test]
fn flick_cast_pushes_red_land_reticle_into_water_and_casts_with_zero_move_abs() {
    let vision = FishingVision::new().unwrap();
    let stamina = StaminaVision::new().unwrap();

    // Case A: Starts on dry land (hollow red ring at y=500, water starts at y <= 400, target at (640, 320)).
    // Pushes via MoveRel3d: Red -> Miss -> Solid -> CastReleased with ZERO MoveAbs!
    {
        let clock = Arc::new(MockClock::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        let reticle_xy = Arc::new(Mutex::new((640.0_f64, 500.0_f64)));
        let r_obs = Arc::clone(&reticle_xy);
        input.set_observer(Box::new(move |rec, _| {
            if let RecordedInput::Action(InputAction::MoveRel3d { dx, dy }) = rec {
                let mut pos = r_obs.lock().unwrap();
                pos.0 = (pos.0 + f64::from(*dx) / 1.8).clamp(80.0, 1200.0);
                pos.1 = (pos.1 + f64::from(*dy) / 1.8).clamp(110.0, 620.0);
            }
        }));
        let r_frame = Arc::clone(&reticle_xy);
        let frames = ResponsiveFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&input) as Arc<dyn InputController>,
            Box::new(move |seq, now, held| {
                let mut img = base_water_scene();
                if held.left_mouse {
                    let (rx, ry) = *r_frame.lock().unwrap();
                    let pt = RefPoint::new(rx.round() as u32, ry.round() as u32);
                    if ry > 400.0 {
                        // On dry land: only hollow red ring is drawn (NO white bobber template).
                        draw_hollow_red_cast_reticle(&mut img, pt);
                    } else {
                        let solid = (rx - 640.0).hypot(ry - 320.0) <= 30.0;
                        draw_cast_reticle(&mut img, pt, solid);
                    }
                } else {
                    draw_tool_tab(&mut img);
                }
                frame_from_bgr(seq, now, &img)
            }),
        );
        let ctx = TaskContext::new(
            1,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );
        let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
        let mut tracker = AdaptiveFlickTracker::new(CalibrationStore::memory_only());
        let r_cls = Arc::clone(&reticle_xy);
        let mut cls = move |_: &BgrImage, cx: i32, cy: i32| {
            let (rx, ry) = *r_cls.lock().unwrap();
            if (f64::from(cx) - rx).hypot(f64::from(cy) - ry) > 25.0 {
                return Ok(make_cls(ReticleClass::None));
            }
            if ry > 400.0 {
                Ok(make_cls(ReticleClass::Red))
            } else if (rx - 640.0).hypot(ry - 320.0) <= 30.0 {
                Ok(make_cls(ReticleClass::Solid))
            } else {
                Ok(make_cls(ReticleClass::Miss))
            }
        };

        let out = flick_cast(
            &ctx,
            &vision,
            &stamina,
            &mut guard,
            &mut cls,
            &mut tracker,
            &FlickCastConfig {
                target: RefPoint::new(640, 320),
                initial_hint: None,
                initial_appear_wait_ms: 40,
                step_settle_ms: 40,
                ..Default::default()
            },
        )
        .unwrap();

        assert!(
            matches!(out, FlickCastOutcome::CastReleased { steps, .. } if steps >= 1),
            "starting on Red land ring must push into water and release Solid cast, got {out:?}"
        );
        assert_eq!(guard.stats().casts, 1);
        assert!(input.held_inputs().is_empty());
        input.assert_zero_move_abs();
    }

    // Case B: Hollow red ring stuck against land boundary (ignores MoveRel3d) -> cancels safely with OutOfRangeRed.
    {
        let clock = Arc::new(MockClock::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        let frames = ResponsiveFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&input) as Arc<dyn InputController>,
            Box::new(|seq, now, held| {
                let mut img = base_water_scene();
                if held.left_mouse {
                    draw_hollow_red_cast_reticle(&mut img, RefPoint::new(640, 500));
                } else {
                    draw_tool_tab(&mut img);
                }
                frame_from_bgr(seq, now, &img)
            }),
        );
        let ctx = TaskContext::new(
            1,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );
        let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
        let mut tracker = AdaptiveFlickTracker::new(CalibrationStore::memory_only());
        let mut cls = |_: &BgrImage, cx: i32, cy: i32| {
            if (f64::from(cx) - 640.0).hypot(f64::from(cy) - 500.0) <= 25.0 {
                Ok(make_cls(ReticleClass::Red))
            } else {
                Ok(make_cls(ReticleClass::None))
            }
        };

        let out = flick_cast(
            &ctx,
            &vision,
            &stamina,
            &mut guard,
            &mut cls,
            &mut tracker,
            &FlickCastConfig {
                target: RefPoint::new(640, 320),
                initial_hint: None,
                red_cancel_streak: 2,
                initial_appear_wait_ms: 40,
                step_settle_ms: 40,
                ..Default::default()
            },
        )
        .unwrap();

        assert!(
            matches!(
                out,
                FlickCastOutcome::Cancelled {
                    reason: FlickCancelReason::OutOfRangeRed,
                    on_red: true,
                    steps,
                } if steps >= 1
            ),
            "stalled hollow red ring must cancel safely with OutOfRangeRed, got {out:?}"
        );
        assert_eq!(guard.stats().cancelled, 1);
        input.assert_zero_move_abs();
    }
}

#[test]
fn r3_local_hint_clutter_falls_back_to_full_frame_and_post_push_centerless_red_never_skips_water_cancel()
{
    use crate::tasks::fishing::cast::probe_cast_reticle;

    let vision = FishingVision::new().unwrap();
    let stamina = StaminaVision::new().unwrap();
    let now = Instant::now();

    // Part A: Local hint window contains red shore clutter that passes geometry but is rejected by
    // `reticle_cls`; real hollow red reticle is far outside `hint ± (180, 140)`.
    // `probe_cast_reticle` MUST fall back to full-frame scan and localize the real red ring!
    {
        let mut img = base_water_scene();
        let clutter_pt = RefPoint::new(300, 260);
        let real_red_pt = RefPoint::new(860, 500);
        draw_hollow_red_cast_reticle(&mut img, clutter_pt);
        draw_hollow_red_cast_reticle(&mut img, real_red_pt);
        let f = frame_from_bgr(1, now, &img);
        let view = FrameView::new(&f).unwrap();

        let mut cls = |_: &BgrImage, cx: i32, cy: i32| {
            if (f64::from(cx) - 860.0).hypot(f64::from(cy) - 500.0) <= 20.0 {
                Ok(make_cls(ReticleClass::Red))
            } else {
                Ok(make_cls(ReticleClass::None))
            }
        };
        let probe = probe_cast_reticle(
            &vision,
            &view,
            Some(RefPoint::new(310, 265)),
            RefPoint::new(640, 320),
            &mut cls,
        )
        .unwrap();
        assert_eq!(probe.cls.label, ReticleClass::Red);
        let found = probe
            .detected_center
            .expect("full-frame fallback must find real red reticle outside hint window");
        assert!(
            found.x.abs_diff(real_red_pt.x) <= 3 && found.y.abs_diff(real_red_pt.y) <= 3,
            "expected real red ring near {real_red_pt:?}, got {found:?}"
        );
    }

    // Part B: Occluded centerless Red between stuck Red frames (`Some(pos) -> None -> Some(pos)`)
    // preserves `prev_red_center` so stall streak still accumulates and cancels cleanly.
    {
        let clock = Arc::new(MockClock::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        let poll_count = Arc::new(AtomicU64::new(0));
        let pc_frame = Arc::clone(&poll_count);
        let frames = ResponsiveFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&input) as Arc<dyn InputController>,
            Box::new(move |seq, now, held| {
                let mut img = base_water_scene();
                if held.left_mouse {
                    let n = pc_frame.fetch_add(1, Ordering::SeqCst);
                    // Odd frames hide the red ring (simulating occlusion), even frames show it stuck at (640, 500).
                    if n % 2 == 0 {
                        draw_hollow_red_cast_reticle(&mut img, RefPoint::new(640, 500));
                    }
                } else {
                    draw_tool_tab(&mut img);
                }
                frame_from_bgr(seq, now, &img)
            }),
        );
        let ctx = TaskContext::new(
            1,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );
        let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
        let mut tracker = AdaptiveFlickTracker::new(CalibrationStore::memory_only());
        // Low-confidence 0.30 fallback on occluded frames must NOT reset `prev_red_center`.
        let mut cls = |bgr: &BgrImage, cx: i32, cy: i32| {
            let is_red_px = bgr
                .pixel(cx as u32, cy as u32)
                .is_some_and(|px| px[2] > 200 && px[0] < 60);
            if is_red_px {
                Ok(make_cls(ReticleClass::Red))
            } else {
                Ok(ReticleClassification {
                    label: ReticleClass::Red,
                    confidence: 0.30,
                    probs: [0.25, 0.22, 0.23, 0.30],
                })
            }
        };
        let out = flick_cast(
            &ctx,
            &vision,
            &stamina,
            &mut guard,
            &mut cls,
            &mut tracker,
            &FlickCastConfig {
                target: RefPoint::new(640, 320),
                red_cancel_streak: 2,
                missing_cancel_streak: 6,
                max_steps: 10,
                initial_appear_wait_ms: 40,
                step_settle_ms: 40,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(
            matches!(
                out,
                FlickCastOutcome::Cancelled {
                    reason: FlickCancelReason::OutOfRangeRed,
                    on_red: true,
                    steps,
                } if steps <= 3
            ),
            "occluded frames must not reset prev_red_center; stuck ring must cancel early as OutOfRangeRed, got {out:?}"
        );
    }

    // Part C: After pushing Red toward water, if the next frames lose the reticle center and
    // fallback classifies stale pre-push land `hint` as Red, MUST NOT trust `already_on_red=true`
    // (must run cancel_pull_steps and water_cancel_settle_ms / retract, returning `on_red: false`).
    {
        let clock = Arc::new(MockClock::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        let pushed = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let p_obs = Arc::clone(&pushed);
        let pull_moves = Arc::new(AtomicU64::new(0));
        let pm_obs = Arc::clone(&pull_moves);
        input.set_observer(Box::new(move |rec, _| {
            if let RecordedInput::Action(InputAction::MoveRel3d { dx: _, dy }) = rec {
                if *dy < 0 {
                    p_obs.store(true, Ordering::SeqCst);
                } else if *dy >= 200 {
                    pm_obs.fetch_add(1, Ordering::SeqCst);
                }
            }
        }));
        let p_frame = Arc::clone(&pushed);
        let frames = ResponsiveFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&input) as Arc<dyn InputController>,
            Box::new(move |seq, now, held| {
                let mut img = base_water_scene();
                if held.left_mouse {
                    // Before push: draw hollow red ring on land. After push: reticle temporarily unseen!
                    if !p_frame.load(Ordering::SeqCst) {
                        draw_hollow_red_cast_reticle(&mut img, RefPoint::new(640, 500));
                    }
                } else {
                    draw_tool_tab(&mut img);
                    draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                }
                frame_from_bgr(seq, now, &img)
            }),
        );
        let ctx = TaskContext::new(
            1,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );
        let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
        let mut tracker = AdaptiveFlickTracker::new(CalibrationStore::memory_only());
        // Always returns high-confidence Red even on centerless fallback (stale pre-push hint).
        let mut cls = |_: &BgrImage, _: i32, _: i32| Ok(make_cls(ReticleClass::Red));

        let out = flick_cast(
            &ctx,
            &vision,
            &stamina,
            &mut guard,
            &mut cls,
            &mut tracker,
            &FlickCastConfig {
                target: RefPoint::new(640, 320),
                red_cancel_streak: 2,
                cancel_pull_steps: 2,
                initial_appear_wait_ms: 40,
                step_settle_ms: 40,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(
            matches!(
                out,
                FlickCastOutcome::Cancelled {
                    reason: FlickCancelReason::OutOfRangeRed,
                    on_red: false,
                    steps: 1,
                }
            ),
            "post-push centerless fallback must NOT trust stale hint as on_red=true, got {out:?}"
        );
        assert!(
            pull_moves.load(Ordering::SeqCst) >= 2,
            "cancel_pull_steps must execute when on_red is false after post-push centerless cancel"
        );
    }
}

#[test]
fn r4_retract_cast_and_wait_uses_1200ms_frame_timeout_instead_of_600ms() {
    use crate::tasks::fishing::rod::DEFAULT_FISHING_FRAME_TIMEOUT_MS;

    assert_eq!(DEFAULT_FISHING_FRAME_TIMEOUT_MS, 1200);
    assert_eq!(RodEquipConfig::default().frame_timeout_ms, 1200);
    assert_eq!(FlickCastConfig::default().frame_timeout_ms, 1200);
    assert_eq!(WaitBiteConfig::default().frame_timeout_ms, 1200);
    assert_eq!(ReelConfig::default().frame_timeout_ms, 1200);
    assert_eq!(DialogueDismissConfig::default().frame_timeout_ms, 1200);

    struct TimeoutRecordingFrameSource {
        clock: Arc<MockClock>,
        observed_timeouts: Arc<Mutex<Vec<Duration>>>,
        seq: Mutex<u64>,
    }

    impl FrameSource for TimeoutRecordingFrameSource {
        fn latest_frame(&self) -> Option<Arc<Frame>> {
            None
        }
        fn wait_frame_after_seq(
            &self,
            _prev_seq: u64,
            timeout: Duration,
        ) -> Result<Arc<Frame>, PlatformError> {
            self.observed_timeouts.lock().unwrap().push(timeout);
            let mut img = base_water_scene();
            draw_tool_tab(&mut img);
            draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
            let mut s = self.seq.lock().unwrap();
            *s += 1;
            Ok(Arc::new(frame_from_bgr(*s, self.clock.now(), &img)))
        }
        fn capture_fresh_after(
            &self,
            _after: Instant,
            timeout: Duration,
        ) -> Result<Arc<Frame>, PlatformError> {
            self.observed_timeouts.lock().unwrap().push(timeout);
            let mut img = base_water_scene();
            draw_tool_tab(&mut img);
            draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
            let mut s = self.seq.lock().unwrap();
            *s += 1;
            Ok(Arc::new(frame_from_bgr(*s, self.clock.now(), &img)))
        }
    }

    let vision = FishingVision::new().unwrap();
    let clock = Arc::new(MockClock::new());
    let input = TimedMockInput::new(Arc::clone(&clock));
    let observed = Arc::new(Mutex::new(Vec::new()));
    let frames: Arc<dyn FrameSource> = Arc::new(TimeoutRecordingFrameSource {
        clock: Arc::clone(&clock),
        observed_timeouts: Arc::clone(&observed),
        seq: Mutex::new(0),
    });
    let ctx = TaskContext::new(
        1,
        frames,
        Arc::clone(&input) as Arc<dyn InputController>,
        Arc::new(StopSignal::new()),
        Arc::clone(&clock) as Arc<dyn Clock>,
        Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
        None,
    );

    let ok = retract_cast_and_wait_with_guard(
        &ctx,
        &vision,
        None,
        None,
        Duration::from_millis(2400),
        2,
    )
    .expect("retract should confirm idle HUD");
    assert!(ok);
    let recorded = observed.lock().unwrap().clone();
    assert!(
        !recorded.is_empty() && recorded.iter().all(|&d| d == Duration::from_millis(1200)),
        "retract_cast_and_wait_with_guard must use 1200ms frame_timeout (not 600ms), got {recorded:?}"
    );
}

#[test]
fn pr14_reticle_solid_lock_combines_threshold_072_and_ring_continuity() {
    use crate::tasks::fishing::cast::{
        effective_reticle_label, is_reticle_solid_lock, ReticleProbeResult,
    };
    use crate::tasks::fishing::vision::{ReticleTemplateHit, ReticleTemplateKind};

    let default_cfg = FlickCastConfig::default();
    assert!((default_cfg.min_solid_confidence - 0.72).abs() < 1e-6);
    assert_eq!(default_cfg.cancel_pull_steps, 5);
    assert_eq!(default_cfg.cancel_pull_dx, 0);

    let make_hit = |kind: ReticleTemplateKind| ReticleTemplateHit {
        kind,
        center: RefPoint::new(640, 320),
        scale: 1.0,
        score: 0.90,
        coverage: if kind == ReticleTemplateKind::Hit { 0.80 } else { 0.35 },
        transitions: if kind == ReticleTemplateKind::Hit { 2 } else { 18 },
        inner_bright: 200,
        relaxed_bright_water: false,
    };
    let make_probe = |tpl_hit: Option<ReticleTemplateHit>, label: ReticleClass, confidence: f32| {
        ReticleProbeResult {
            cls: ReticleClassification {
                label,
                confidence,
                probs: [0.0; 4],
            },
            detected_center: tpl_hit.map(|h| h.center),
            from_white_template: tpl_hit.is_some(),
            tpl_hit,
            detected_scale: tpl_hit.map(|h| h.scale),
            best_tpl_score: tpl_hit.map_or(0.0, |h| h.score),
            best_tpl_xy: tpl_hit.map(|h| h.center),
            red_cands_count: 0,
            ood_white_override: false,
            ood_red_override: false,
        }
    };

    let solid_ring = Some(make_hit(ReticleTemplateKind::Hit));
    let dashed_ring = Some(make_hit(ReticleTemplateKind::Miss));
    assert!(solid_ring.unwrap().is_solid());
    assert!(!dashed_ring.unwrap().is_solid());

    // 1. Solid ring (`is_solid == true`): strong Solid or non-vetoed cls -> Solid lock.
    let p_solid_hi = make_probe(solid_ring, ReticleClass::Solid, 0.72);
    assert!(is_reticle_solid_lock(&p_solid_hi, 0.72));
    assert_eq!(effective_reticle_label(&p_solid_hi, 0.72), ReticleClass::Solid);

    let p_solid_lo = make_probe(solid_ring, ReticleClass::Solid, 0.55);
    assert!(is_reticle_solid_lock(&p_solid_lo, 0.72));
    assert_eq!(effective_reticle_label(&p_solid_lo, 0.72), ReticleClass::Solid);

    let p_weak_miss = make_probe(solid_ring, ReticleClass::Miss, 0.45);
    assert!(is_reticle_solid_lock(&p_weak_miss, 0.72));
    assert_eq!(effective_reticle_label(&p_weak_miss, 0.72), ReticleClass::Solid);

    let p_veto_miss = make_probe(solid_ring, ReticleClass::Miss, 0.50);
    assert!(!is_reticle_solid_lock(&p_veto_miss, 0.72));
    assert_eq!(effective_reticle_label(&p_veto_miss, 0.72), ReticleClass::Miss);

    let p_weak_none = make_probe(solid_ring, ReticleClass::None, 0.75);
    assert!(is_reticle_solid_lock(&p_weak_none, 0.72));
    assert_eq!(effective_reticle_label(&p_weak_none, 0.72), ReticleClass::Solid);

    let p_veto_none = make_probe(solid_ring, ReticleClass::None, 0.80);
    assert!(!is_reticle_solid_lock(&p_veto_none, 0.72));
    assert_eq!(effective_reticle_label(&p_veto_none, 0.72), ReticleClass::None);

    let p_weak_red = make_probe(solid_ring, ReticleClass::Red, 0.75);
    assert!(is_reticle_solid_lock(&p_weak_red, 0.72));
    assert_eq!(effective_reticle_label(&p_weak_red, 0.72), ReticleClass::Solid);

    let p_veto_red = make_probe(solid_ring, ReticleClass::Red, 0.78);
    assert!(!is_reticle_solid_lock(&p_veto_red, 0.72));
    assert_eq!(effective_reticle_label(&p_veto_red, 0.72), ReticleClass::Red);

    // 2. Dashed ring (`is_solid == false`): weak Solid (< 0.72) must NOT lock!
    let p_dashed_weak_solid = make_probe(dashed_ring, ReticleClass::Solid, 0.65);
    assert!(!is_reticle_solid_lock(&p_dashed_weak_solid, 0.72));
    assert_eq!(
        effective_reticle_label(&p_dashed_weak_solid, 0.72),
        ReticleClass::Miss
    );

    let p_dashed_strong_solid = make_probe(dashed_ring, ReticleClass::Solid, 0.72);
    assert!(is_reticle_solid_lock(&p_dashed_strong_solid, 0.72));
    assert_eq!(
        effective_reticle_label(&p_dashed_strong_solid, 0.72),
        ReticleClass::Solid
    );

    // 3. No white template hit: weak Solid (< 0.85) is rejected.
    let p_notpl_mid = make_probe(None, ReticleClass::Solid, 0.80);
    assert!(!is_reticle_solid_lock(&p_notpl_mid, 0.72));
    let p_notpl_hi = make_probe(None, ReticleClass::Solid, 0.85);
    assert!(is_reticle_solid_lock(&p_notpl_hi, 0.72));
}

#[test]
fn pr14_flick_cast_with_tracker_tracks_moving_target_and_applies_lateral_cancel_pull() {
    use crate::tasks::fishing::cast::flick_cast_with_tracker;
    use std::sync::atomic::AtomicUsize;

    let vision = FishingVision::new().unwrap();
    let stamina = StaminaVision::new().unwrap();

    // Part A: Live target tracker shifts target from pre-hold (600, 320) to live (740, 300);
    // servo must steer onto the live (740, 300) target and release there.
    {
        let clock = Arc::new(MockClock::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        let reticle_pos = Arc::new(Mutex::new((520.0_f64, 340.0_f64)));
        let rpos_obs = Arc::clone(&reticle_pos);
        input.set_observer(Box::new(move |rec, _| {
            if let RecordedInput::Action(InputAction::MoveRel3d { dx, dy }) = rec {
                let mut pos = rpos_obs.lock().unwrap();
                pos.0 = (pos.0 + f64::from(*dx) * DEFAULT_PX_PER_MICKEY).clamp(160.0, 1120.0);
                pos.1 = (pos.1 + f64::from(*dy) * DEFAULT_PX_PER_MICKEY).clamp(120.0, 580.0);
            }
        }));
        let rpos_prod = Arc::clone(&reticle_pos);
        let frames = ResponsiveFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&input) as Arc<dyn InputController>,
            Box::new(move |seq, now, held| {
                let mut img = base_water_scene();
                if held.left_mouse {
                    let pos = *rpos_prod.lock().unwrap();
                    draw_cast_reticle(
                        &mut img,
                        RefPoint::new(pos.0.round() as u32, pos.1.round() as u32),
                        false,
                    );
                } else {
                    draw_tool_tab(&mut img);
                }
                frame_from_bgr(seq, now, &img)
            }),
        );
        let ctx = TaskContext::new(
            1,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );
        let mut guard = FishingStopGuard::new(
            FishingStopPolicy {
                save_safety_diagnostics: false,
                ..Default::default()
            },
            clock.now(),
        );
        let mut tracker = AdaptiveFlickTracker::new(CalibrationStore::memory_only());
        let live_target = RefPoint::new(740, 300);
        let mut classifier = move |_bgr: &BgrImage, cx: i32, cy: i32| {
            let dist = (f64::from(cx) - f64::from(live_target.x))
                .hypot(f64::from(cy) - f64::from(live_target.y));
            if dist <= 30.0 {
                Ok(make_cls(ReticleClass::Solid))
            } else {
                Ok(make_cls(ReticleClass::Miss))
            }
        };
        let cfg = FlickCastConfig {
            target: RefPoint::new(600, 320), // stale pre-hold coordinate
            tolerance_px: 26.0,
            max_steps: 10,
            step_settle_ms: 40,
            initial_appear_wait_ms: 40,
            ..Default::default()
        };
        let tracker_calls = Arc::new(AtomicUsize::new(0));
        let tc = Arc::clone(&tracker_calls);
        let outcome = flick_cast_with_tracker(
            &ctx,
            &vision,
            &stamina,
            &mut guard,
            &mut classifier,
            &mut tracker,
            &cfg,
            move |_view, _reticle, _anchor| {
                tc.fetch_add(1, Ordering::SeqCst);
                Ok(Some(live_target))
            },
        )
        .expect("live-tracked flick_cast must succeed");

        match outcome {
            FlickCastOutcome::CastReleased { drop_xy, steps, .. } => {
                let err = (f64::from(drop_xy.x) - f64::from(live_target.x))
                    .hypot(f64::from(drop_xy.y) - f64::from(live_target.y));
                assert!(
                    err <= 26.0,
                    "must release on live tracked target (740,300), got drop={drop_xy:?} (err={err:.1})"
                );
                assert!(steps >= 1);
            }
            other => panic!("expected CastReleased, got {other:?}"),
        }
        assert!(tracker_calls.load(Ordering::SeqCst) >= 1);
        input.assert_zero_move_abs();
    }

    // Part B: Cancel pull with non-zero `cancel_pull_dx = -240` emits diagonal shoreward
    // `MoveRel3d { dx: -240, dy: 240 }` steps and respects 5-step default.
    {
        let clock = Arc::new(MockClock::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        let pull_moves = Arc::new(Mutex::new(Vec::<(i32, i32)>::new()));
        let pull_moves_obs = Arc::clone(&pull_moves);
        input.set_observer(Box::new(move |rec, _| {
            if let RecordedInput::Action(InputAction::MoveRel3d { dx, dy }) = rec {
                pull_moves_obs.lock().unwrap().push((*dx, *dy));
            }
        }));
        let frames = ResponsiveFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&input) as Arc<dyn InputController>,
            Box::new(move |seq, now, _| {
                let mut img = base_water_scene();
                draw_tool_tab(&mut img);
                draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                frame_from_bgr(seq, now, &img)
            }),
        );
        let ctx = TaskContext::new(
            1,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );
        let mut guard = FishingStopGuard::new(
            FishingStopPolicy {
                save_safety_diagnostics: false,
                ..Default::default()
            },
            clock.now(),
        );
        let mut tracker = AdaptiveFlickTracker::new(CalibrationStore::memory_only());
        let mut always_none = |_: &BgrImage, _: i32, _: i32| Ok(make_cls(ReticleClass::None));
        let cfg = FlickCastConfig {
            target: RefPoint::new(820, 300),
            missing_cancel_streak: 2,
            cancel_pull_dx: -240,
            cancel_pull_dy: 240,
            step_settle_ms: 20,
            initial_appear_wait_ms: 20,
            water_cancel_settle_ms: 40,
            ..Default::default() // default cancel_pull_steps == 5
        };
        let outcome = flick_cast(
            &ctx,
            &vision,
            &stamina,
            &mut guard,
            &mut always_none,
            &mut tracker,
            &cfg,
        )
        .expect("cancelled flick_cast must finish cleanly");
        assert!(matches!(
            outcome,
            FlickCastOutcome::Cancelled {
                reason: FlickCancelReason::ReticleLost,
                on_red: false,
                ..
            }
        ));
        let recorded_pulls = pull_moves.lock().unwrap().clone();
        assert_eq!(
            recorded_pulls,
            vec![(-240, 240); 5],
            "default 5 cancel pull steps must emit exact lateral+downward (-240, 240) moves"
        );
        input.assert_zero_move_abs();
    }
}

/// PR-2: Zero-OCR catch-toast visual evidence & line-snap discrimination:
/// - `detect_catch_toast` detects day & night left catch toast pills and rejects plain/monochrome scenes.
/// - Idle HUD return WITHOUT catch toast or dialogue returns `ReelOutcome::LineSnapped` and MUST NOT
///   increment `catches` or refresh `last_catch_at` (allowing `no_catch_timeout_min` to expire).
/// - Delayed left catch toast pill OR delayed catch dialogue inside `catch_evidence_window_ms`
///   confirms `ReelOutcome::Caught`, increments `catches`, and refreshes `last_catch_at`.
#[test]
fn pr2_reel_line_snap_vs_catch_toast_and_delayed_dialogue() {
    let vision = FishingVision::new().unwrap();
    let dialogue = DialogueDetector::new().unwrap();
    let stamina = StaminaVision::new().unwrap();

    // Part A: Pure-Rust zero-OCR `detect_catch_toast` unit verification.
    {
        let mut day_toast = base_water_scene();
        draw_catch_toast_pill(&mut day_toast);
        let f_day = frame_from_bgr(1, Instant::now(), &day_toast);
        let v_day = FrameView::new(&f_day).unwrap();
        assert!(
            vision.detect_catch_toast(&v_day).is_some(),
            "daytime left catch toast pill must be detected"
        );

        let mut night_toast = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [26, 28, 30]).unwrap();
        draw_catch_toast_pill(&mut night_toast);
        let f_night = frame_from_bgr(2, Instant::now(), &night_toast);
        let v_night = FrameView::new(&f_night).unwrap();
        assert!(
            vision.detect_catch_toast(&v_night).is_some(),
            "nighttime left catch toast pill must be detected"
        );

        let plain_day = frame_from_bgr(3, Instant::now(), &base_water_scene());
        assert!(vision.detect_catch_toast(&FrameView::new(&plain_day).unwrap()).is_none());

        // Night dark scene + white patrol line (no chromatic fish badge) must NOT false-trigger.
        let mut night_white_line = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [28, 28, 30]).unwrap();
        for x in 40..300u32 {
            for y in 334..346u32 {
                if x % 8 < 4 {
                    night_white_line.set_pixel(x, y, [240, 240, 240]);
                }
            }
        }
        let f_nwl = frame_from_bgr(4, Instant::now(), &night_white_line);
        assert!(
            vision.detect_catch_toast(&FrameView::new(&f_nwl).unwrap()).is_none(),
            "monochrome white line on dark night background without fish badge must not trigger catch toast"
        );
    }

    // Part B: Line snap (idle HUD returns with neither catch toast nor dialogue) -> `LineSnapped`,
    // `catches == 0`, `last_catch_at` NOT refreshed.
    {
        let clock = Arc::new(MockClock::new());
        let started_at = clock.now();
        // Simulate 4 min 59 s already elapsed without catch before reeling starts.
        clock.advance(Duration::from_secs(299));
        let input = TimedMockInput::new(Arc::clone(&clock));
        let frames = ResponsiveFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&input) as Arc<dyn InputController>,
            Box::new(move |seq, now, _| {
                let mut img = base_water_scene();
                if seq >= 4 {
                    draw_tool_tab(&mut img);
                    draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                }
                frame_from_bgr(seq, now, &img)
            }),
        );
        let ctx = TaskContext::new(
            1,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );
        let mut guard = FishingStopGuard::new(
            FishingStopPolicy {
                no_catch_timeout_min: 5,
                save_safety_diagnostics: false,
                ..Default::default()
            },
            started_at,
        );
        let cfg = ReelConfig {
            idle_confirm_grace_ms: 40,
            idle_confirm_frames: 2,
            catch_evidence_window_ms: 1_200,
            poll_interval_ms: 40,
            ..Default::default()
        };
        let out = run_reel_loop(&ctx, &vision, &dialogue, &stamina, &mut guard, None, &cfg)
            .expect("line snap reel must exit cleanly");
        assert_eq!(out, ReelOutcome::LineSnapped { red_releases: 0 });
        assert_eq!(guard.stats().catches, 0, "line snap must NOT increment catches");
        assert_eq!(guard.stats().escaped, 1, "line snap should count as escaped");
        assert!(
            guard.since_last_catch(clock.now()) >= Duration::from_secs(300),
            "line snap must NOT refresh last_catch_at"
        );
        assert_eq!(
            guard.check_limits(clock.now()),
            Some(FishingStopTrigger::NoCatchTimeoutMin(5)),
            "no_catch_timeout_min must expire normally after line snap"
        );
        input.assert_zero_move_abs();
    }

    // Part C: Delayed left catch toast appearing inside `catch_evidence_window_ms` after idle HUD.
    {
        let clock = Arc::new(MockClock::new());
        let started_at = clock.now();
        clock.advance(Duration::from_secs(120));
        let input = TimedMockInput::new(Arc::clone(&clock));
        let frames = ResponsiveFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&input) as Arc<dyn InputController>,
            Box::new(move |seq, now, _| {
                let mut img = base_water_scene();
                if seq >= 4 {
                    draw_tool_tab(&mut img);
                    draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                }
                if seq >= 7 {
                    draw_catch_toast_pill(&mut img);
                }
                frame_from_bgr(seq, now, &img)
            }),
        );
        let ctx = TaskContext::new(
            1,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );
        let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), started_at);
        let cfg = ReelConfig {
            idle_confirm_grace_ms: 40,
            idle_confirm_frames: 2,
            catch_evidence_window_ms: 600,
            poll_interval_ms: 30,
            ..Default::default()
        };
        let out = run_reel_loop(&ctx, &vision, &dialogue, &stamina, &mut guard, None, &cfg)
            .expect("delayed toast catch must succeed");
        assert_eq!(
            out,
            ReelOutcome::Caught {
                is_new_dialogue: false,
                red_releases: 0,
                dialogue_steps: 0,
            }
        );
        assert_eq!(guard.stats().catches, 1);
        assert!(
            guard.since_last_catch(clock.now()) < Duration::from_secs(5),
            "confirmed catch must refresh last_catch_at"
        );
        input.assert_zero_move_abs();
    }

    // Part D: Delayed catch dialogue appearing inside `catch_evidence_window_ms` after idle HUD.
    {
        let clock = Arc::new(MockClock::new());
        let started_at = clock.now();
        clock.advance(Duration::from_secs(120));
        let input = TimedMockInput::new(Arc::clone(&clock));
        let dismissed = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let dis_obs = Arc::clone(&dismissed);
        input.set_observer(Box::new(move |rec, _| {
            if matches!(rec, RecordedInput::Action(InputAction::KeyDown(LogicalKey::Interact))) {
                dis_obs.store(true, Ordering::SeqCst);
            }
        }));
        let dis_prod = Arc::clone(&dismissed);
        let frames = ResponsiveFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&input) as Arc<dyn InputController>,
            Box::new(move |seq, now, _| {
                let mut img = base_water_scene();
                if seq >= 7 && !dis_prod.load(Ordering::SeqCst) {
                    draw_dialogue(&mut img, SynthDialogue::Teardrop);
                } else if seq >= 4 {
                    draw_tool_tab(&mut img);
                    draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                }
                frame_from_bgr(seq, now, &img)
            }),
        );
        let ctx = TaskContext::new(
            1,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );
        let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), started_at);
        let cfg = ReelConfig {
            idle_confirm_grace_ms: 40,
            idle_confirm_frames: 2,
            catch_evidence_window_ms: 600,
            poll_interval_ms: 30,
            ..Default::default()
        };
        let out = run_reel_loop(&ctx, &vision, &dialogue, &stamina, &mut guard, None, &cfg)
            .expect("delayed dialogue catch must succeed");
        assert_eq!(
            out,
            ReelOutcome::Caught {
                is_new_dialogue: true,
                red_releases: 0,
                dialogue_steps: 1,
            }
        );
        assert_eq!(guard.stats().catches, 1);
        assert_eq!(guard.stats().new_catches, 1);
        assert!(guard.since_last_catch(clock.now()) < Duration::from_secs(5));
        input.assert_zero_move_abs();
    }
}

/// Draw a realistic alpha-blended translucent left catch-toast pill over the existing scene pixels.
fn draw_alpha_catch_toast_pill(img: &mut BgrImage, tint_bgr: [u8; 3], alpha: f64) {
    let x0 = 36u32;
    let y0 = 320u32;
    let w = 232u32;
    let h = 44u32;
    for y in y0..(y0 + h) {
        for x in x0..(x0 + w) {
            let bg = img.pixel(x, y).unwrap();
            let blend = |c: usize| -> u8 {
                (alpha * f64::from(tint_bgr[c]) + (1.0 - alpha) * f64::from(bg[c]))
                    .round()
                    .clamp(0.0, 255.0) as u8
            };
            img.set_pixel(x, y, [blend(0), blend(1), blend(2)]);
        }
    }
    // Colored fish badge on the left end of the pill.
    for y in (y0 + 8)..(y0 + 36) {
        for x in (x0 + 10)..(x0 + 42) {
            let dx = x as i32 - (x0 + 26) as i32;
            let dy = y as i32 - (y0 + 22) as i32;
            if dx * dx + dy * dy * 2 <= 160 {
                img.set_pixel(x, y, [40, 175, 240]);
            }
        }
    }
    // High-contrast white text glyphs on the right side of the pill.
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

/// PR-2 Fix Round 1 (R1 + R2):
/// - R1: Alpha-blended translucent catch toast pills over high-saturation cyan water, warm sunset
///   water, bright sandy beach, and dark night soil MUST be detected; dark night soil + night
///   water/bush patch + continuous white patrol line MUST be rejected.
/// - R2a: Leftover catch toast seen early in reeling (before `idle_grace`) or stale (`> 1.5 s`
///   before idle return) MUST NOT falsely confirm a later line snap as `Caught`.
/// - R2b: True catch returning to idle right near `timeout_ms` MUST receive the full independent
///   `catch_evidence_window_ms` without being truncated by `reel_deadline`.
#[test]
fn pr2_r1_r2_alpha_catch_toast_illumination_and_reel_recency_deadline_independence() {
    let vision = FishingVision::new().unwrap();
    let dialogue = DialogueDetector::new().unwrap();
    let stamina = StaminaVision::new().unwrap();

    // R1 Positive cases: translucent alpha-blended pills on cyan water, sunset water, bright beach,
    // night soil, pure-black rgba(0,0,0,0.65) over high-saturation water/grass, straddling bright/dark
    // shoreline shadow boundary, and deep-night near-fixed-point background `[22, 24, 26]`.
    for (label, scene_bgr, tint_bgr, alpha) in [
        ("cyan_water", [220u8, 175, 55], [22u8, 22, 24], 0.65),
        ("cyan_water_pure_black", [220u8, 175, 55], [0u8, 0, 0], 0.65),
        ("sunset_water", [60u8, 140, 235], [22u8, 22, 24], 0.65),
        ("sunset_water_pure_black", [60u8, 140, 235], [0u8, 0, 0], 0.65),
        ("vivid_sea_dark_tint", [215u8, 165, 30], [12u8, 12, 14], 0.60),
        ("day_grass_dark_tint", [35u8, 160, 80], [12u8, 12, 14], 0.60),
        ("bright_beach", [225u8, 235, 240], [22u8, 22, 24], 0.55),
        ("night_soil", [38u8, 42, 40], [18u8, 18, 22], 0.65),
        ("deep_night_fixed_point", [22u8, 24, 26], [18u8, 18, 22], 0.65),
    ] {
        let mut img = BgrImage::filled(REF_WIDTH, REF_HEIGHT, scene_bgr).unwrap();
        draw_alpha_catch_toast_pill(&mut img, tint_bgr, alpha);
        let f = frame_from_bgr(1, Instant::now(), &img);
        let v = FrameView::new(&f).unwrap();
        assert!(
            vision.detect_catch_toast(&v).is_some(),
            "R1: alpha-blended translucent catch toast on {label} must be detected"
        );
    }

    // R1 Positive straddle case: pill straddling bright upper water (`y < 342`) and dark lower
    // shoreline shadow (`y >= 342`, `bot_med ≈ 36`) must NOT be rejected by dual-edge darkening.
    {
        let mut straddle = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [34, 38, 36]).unwrap();
        for y in 0..342u32 {
            for x in 0..REF_WIDTH {
                straddle.set_pixel(x, y, [180, 145, 70]);
            }
        }
        draw_alpha_catch_toast_pill(&mut straddle, [18, 18, 22], 0.65);
        let f = frame_from_bgr(1, Instant::now(), &straddle);
        assert!(
            vision.detect_catch_toast(&FrameView::new(&f).unwrap()).is_some(),
            "R1: translucent catch toast straddling bright-water/dark-shadow seam must be detected"
        );
    }

    // R1 Negative cases: night dark soil + dim 12x12 night water/bush color patch (`max V = 90`)
    // + continuous OR multi-row dashed white patrol line must NOT false-trigger.
    {
        let mut night_false = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [38, 42, 40]).unwrap();
        // 12x12 night blue water / bush color patch on the left (`max V = 90 < 125`).
        for y in 334..346u32 {
            for x in 50..62u32 {
                night_false.set_pixel(x, y, [90, 65, 35]);
            }
        }
        // 100x5 continuous white patrol line to the right.
        for y in 338..343u32 {
            for x in 104..204u32 {
                night_false.set_pixel(x, y, [210, 210, 210]);
            }
        }
        let f = frame_from_bgr(2, Instant::now(), &night_false);
        assert!(
            vision.detect_catch_toast(&FrameView::new(&f).unwrap()).is_none(),
            "R1: night dark soil + dim water patch + continuous white patrol line must NOT false-trigger catch toast"
        );

        // Dashed/glint variant on the same night dark soil + dim night water (`max V = 90`).
        let mut night_dashed = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [38, 42, 40]).unwrap();
        for y in 334..346u32 {
            for x in 50..62u32 {
                night_dashed.set_pixel(x, y, [90, 65, 35]);
            }
        }
        for dash in 0..8u32 {
            let dx0 = 104 + dash * 16;
            for y in 332..346u32 {
                for x in dx0..(dx0 + 4) {
                    night_dashed.set_pixel(x, y, [215, 215, 215]);
                }
            }
        }
        let f2 = frame_from_bgr(3, Instant::now(), &night_dashed);
        assert!(
            vision.detect_catch_toast(&FrameView::new(&f2).unwrap()).is_none(),
            "R1: night dark soil + dim water patch (max V=90) + dashed white glints must NOT false-trigger catch toast"
        );
    }

    // R2a: Lingering previous-cast toast during early reel (< idle_grace) AND stale toast (> 1.5 s
    // before idle return) must NOT falsely turn a subsequent line snap into `Caught`.
    {
        let clock = Arc::new(MockClock::new());
        let started_at = clock.now();
        clock.advance(Duration::from_secs(200));
        let input = TimedMockInput::new(Arc::clone(&clock));
        let clk_prod = Arc::clone(&clock);
        let reel_t0 = clock.now();
        let frames = ResponsiveFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&input) as Arc<dyn InputController>,
            Box::new(move |seq, now, _| {
                let elapsed_ms = clk_prod.now().saturating_duration_since(reel_t0).as_millis();
                let mut img = base_water_scene();
                // Show leftover toast early (0..250 ms) AND a stale hit at 500..650 ms, then
                // clear toast completely and snap to idle HUD at >= 2500 ms (> 1500 ms later).
                if elapsed_ms <= 250 || (500..=650).contains(&elapsed_ms) {
                    draw_catch_toast_pill(&mut img);
                } else if elapsed_ms >= 2_500 {
                    draw_tool_tab(&mut img);
                    draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                }
                frame_from_bgr(seq, now, &img)
            }),
        );
        let ctx = TaskContext::new(
            1,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );
        let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), started_at);
        let cfg = ReelConfig {
            idle_confirm_grace_ms: 400,
            idle_confirm_frames: 2,
            catch_evidence_window_ms: 400,
            poll_interval_ms: 80,
            ..Default::default()
        };
        let out = run_reel_loop(&ctx, &vision, &dialogue, &stamina, &mut guard, None, &cfg)
            .expect("stale-toast line snap must finish cleanly");
        assert_eq!(
            out,
            ReelOutcome::LineSnapped { red_releases: 0 },
            "R2a: early/stale catch toast must NOT falsely confirm a later line snap"
        );
        assert_eq!(guard.stats().catches, 0);
        assert!(guard.since_last_catch(clock.now()) >= Duration::from_secs(200));
        input.assert_zero_move_abs();
    }

    // R2b: True catch reaching idle HUD right near `timeout_ms` MUST NOT truncate the independent
    // `catch_evidence_window_ms` at `reel_deadline`.
    {
        let clock = Arc::new(MockClock::new());
        let started_at = clock.now();
        let input = TimedMockInput::new(Arc::clone(&clock));
        let clk_prod = Arc::clone(&clock);
        let reel_t0 = clock.now();
        let frames = ResponsiveFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&input) as Arc<dyn InputController>,
            Box::new(move |seq, now, _| {
                let elapsed_ms = clk_prod.now().saturating_duration_since(reel_t0).as_millis();
                let mut img = base_water_scene();
                // Idle HUD returns at 500 ms (just before `timeout_ms = 600 ms`); delayed catch
                // toast appears at 720 ms (PAST `reel_deadline`, inside independent 500 ms window).
                if elapsed_ms >= 500 {
                    draw_tool_tab(&mut img);
                    draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                }
                if elapsed_ms >= 720 {
                    draw_catch_toast_pill(&mut img);
                }
                frame_from_bgr(seq, now, &img)
            }),
        );
        let ctx = TaskContext::new(
            1,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );
        let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), started_at);
        let cfg = ReelConfig {
            timeout_ms: 600,
            idle_confirm_grace_ms: 400,
            idle_confirm_frames: 2,
            catch_evidence_window_ms: 500,
            poll_interval_ms: 40,
            ..Default::default()
        };
        let out = run_reel_loop(&ctx, &vision, &dialogue, &stamina, &mut guard, None, &cfg)
            .expect("near-timeout catch must complete post-idle evidence window");
        assert_eq!(
            out,
            ReelOutcome::Caught {
                is_new_dialogue: false,
                red_releases: 0,
                dialogue_steps: 0,
            },
            "R2b: post-idle evidence window must be independent of reel_deadline"
        );
        assert_eq!(guard.stats().catches, 1);
        input.assert_zero_move_abs();
    }
}

// ===========================================================================
// PR-3 Tests: FishingPreEmitGuard AutoEat Permits, Toast Fade-Out Guard,
// Consecutive Ineffective Cap, Empty/Blocked/Timeout Diagnostics & Full Recovery
// ===========================================================================

#[test]
fn pr3_pre_emit_guard_auto_eat_permits_resolve_deadlock_and_block_abuse() {
    let dialogue = Arc::new(DialogueDetector::new().unwrap());
    let stamina = Arc::new(StaminaVision::new().unwrap());
    let guard = FishingPreEmitGuard::new(dialogue, stamina, StaminaGuardPolicy::default());
    let now = Instant::now();

    // Clean frame, low-stamina frame, low-stamina + dialogue frame.
    let clean_f = frame_from_bgr(1, now, &base_water_scene());

    let mut low_img = base_water_scene();
    draw_zero_hunger(&mut low_img);
    let low_f10 = frame_from_bgr(10, now, &low_img);
    let low_f11 = frame_from_bgr(11, now, &low_img);

    let mut low_dlg_img = low_img.clone();
    draw_dialogue(&mut low_dlg_img, SynthDialogue::Teardrop);
    let low_dlg_f20 = frame_from_bgr(20, now, &low_dlg_img);
    let low_dlg_f21 = frame_from_bgr(21, now, &low_dlg_img);

    let mut low_wait_img = low_img.clone();
    draw_dialogue(&mut low_wait_img, SynthDialogue::Waiting);
    let low_wait_f22 = frame_from_bgr(22, now, &low_wait_img);

    // 1. `QuickFood` WITHOUT permit is ALWAYS blocked (even on a clean frame!).
    assert!(matches!(
        guard.evaluate(&clean_f, &InputAction::KeyDown(LogicalKey::QuickFood)),
        EmitGuardDecision::Abort(_)
    ));
    assert!(matches!(
        guard.evaluate(&low_f10, &InputAction::KeyDown(LogicalKey::QuickFood)),
        EmitGuardDecision::Abort(_)
    ));
    assert!(!guard.has_latched_stamina_alert());

    // 2. Low stamina + `QuickFoodEatPermit` on matching dialogue-free frame:
    //    - First press allowed without latching stamina.
    //    - Reuse of same permit strictly blocked.
    //    - Wrong frame seq strictly blocked.
    //    - Dialogue-occluded frame strictly blocked.
    {
        let _p = guard.allow_quick_food_eat_for_frame(10);
        assert_eq!(
            guard.evaluate(&low_f10, &InputAction::KeyDown(LogicalKey::QuickFood)),
            EmitGuardDecision::Allow
        );
        assert!(
            !guard.has_latched_stamina_alert(),
            "QuickFoodEatPermit must not latch stamina stop alert"
        );
        assert!(
            matches!(
                guard.evaluate(&low_f10, &InputAction::KeyDown(LogicalKey::QuickFood)),
                EmitGuardDecision::Abort(_)
            ),
            "single-use QuickFoodEatPermit must reject second press"
        );
    }
    {
        let _p_wrong_frame = guard.allow_quick_food_eat_for_frame(10);
        assert!(matches!(
            guard.evaluate(&low_f11, &InputAction::KeyDown(LogicalKey::QuickFood)),
            EmitGuardDecision::Abort(_)
        ));
    }
    {
        let _p_dlg = guard.allow_quick_food_eat_for_frame(20);
        assert!(matches!(
            guard.evaluate(&low_dlg_f20, &InputAction::KeyDown(LogicalKey::QuickFood)),
            EmitGuardDecision::Abort(_)
        ));
    }

    // 3. Low stamina + dialogue:
    //    - Outside recovery (`auto_eat == false`), DialogueDismissPermit is STILL blocked by stamina_alert.
    {
        let _dp = guard
            .allow_dialogue_advance_for_frame(20, DialogueKind::Teardrop)
            .unwrap();
        assert!(matches!(
            guard.evaluate(&low_dlg_f20, &InputAction::KeyDown(LogicalKey::Interact)),
            EmitGuardDecision::Abort(_)
        ));
        assert!(guard.take_latched_stamina_alert().is_some());
    }
    //    - Inside recovery, DialogueDismissPermit on matching `(seq, kind != Waiting)` is allowed
    //      once without latching stamina; frame change, Waiting, or reuse is rejected.
    {
        let _rec = guard.enter_auto_eat_recovery();
        let _dp = guard
            .allow_dialogue_advance_for_frame(20, DialogueKind::Teardrop)
            .unwrap();
        assert_eq!(
            guard.evaluate(&low_dlg_f20, &InputAction::KeyDown(LogicalKey::Interact)),
            EmitGuardDecision::Allow
        );
        assert!(!guard.has_latched_stamina_alert());
        // Reuse blocked (now falls through to stamina_alert since permit consumed).
        assert!(matches!(
            guard.evaluate(&low_dlg_f20, &InputAction::KeyDown(LogicalKey::Interact)),
            EmitGuardDecision::Abort(_)
        ));
        let _ = guard.take_latched_stamina_alert();

        // Wrong frame seq rejected.
        let _dp2 = guard
            .allow_dialogue_advance_for_frame(20, DialogueKind::Teardrop)
            .unwrap();
        assert!(matches!(
            guard.evaluate(&low_dlg_f21, &InputAction::KeyDown(LogicalKey::Interact)),
            EmitGuardDecision::Abort(_)
        ));
        // Waiting dialogue rejected even with permit on another frame.
        assert!(guard
            .allow_dialogue_advance_for_frame(22, DialogueKind::Waiting)
            .is_none());
        assert!(matches!(
            guard.evaluate(&low_wait_f22, &InputAction::KeyDown(LogicalKey::Interact)),
            EmitGuardDecision::Abort(_)
        ));
    }

    // 4. Low stamina + active-rod 3D retract (`MouseLeftDown`):
    //    - Without recovery/permit -> blocked by stamina_alert.
    assert!(matches!(
        guard.evaluate(&low_f10, &InputAction::MouseLeftDown(ClientPoint { x: 0, y: 0 })),
        EmitGuardDecision::Abort(_)
    ));
    assert!(guard.take_latched_stamina_alert().is_some());

    //    - Inside recovery + frame-bound `StaminaRecoveryRetractPermit` -> allowed once on
    //      dialogue-free matching frame without latching; wrong frame, dialogue, or reuse blocked.
    //    - Arbitrary movement (`MoveForward`) remains blocked even inside recovery!
    {
        let _rec = guard.enter_auto_eat_recovery();
        let _rp = guard.allow_stamina_recovery_retract_for_frame(10);
        assert_eq!(
            guard.evaluate(&low_f10, &InputAction::MouseLeftDown(ClientPoint { x: 0, y: 0 })),
            EmitGuardDecision::Allow
        );
        assert!(!guard.has_latched_stamina_alert());
        // Reuse blocked.
        assert!(matches!(
            guard.evaluate(&low_f10, &InputAction::MouseLeftDown(ClientPoint { x: 0, y: 0 })),
            EmitGuardDecision::Abort(_)
        ));
        let _ = guard.take_latched_stamina_alert();

        // Wrong frame blocked.
        let _rp_wrong = guard.allow_stamina_recovery_retract_for_frame(10);
        assert!(matches!(
            guard.evaluate(&low_f11, &InputAction::MouseLeftDown(ClientPoint { x: 0, y: 0 })),
            EmitGuardDecision::Abort(_)
        ));
        drop(_rp_wrong);

        // Dialogue frame blocked.
        let _rp_dlg = guard.allow_stamina_recovery_retract_for_frame(20);
        assert!(matches!(
            guard.evaluate(&low_dlg_f20, &InputAction::MouseLeftDown(ClientPoint { x: 0, y: 0 })),
            EmitGuardDecision::Abort(_)
        ));
        drop(_rp_dlg);

        // Non-permitted movement key STILL blocked by stamina_alert!
        assert!(matches!(
            guard.evaluate(&low_f10, &InputAction::KeyDown(LogicalKey::MoveForward)),
            EmitGuardDecision::Abort(_)
        ));
        assert!(guard.take_latched_stamina_alert().is_some());
    }
}

#[test]
fn pr3_auto_eat_toast_fade_guard_and_consecutive_ineffective_cap() {
    let vision = FishingVision::new().unwrap();
    let dialogue = Arc::new(DialogueDetector::new().unwrap());
    let stamina = Arc::new(StaminaVision::new().unwrap());

    // Part A: `no_stamina_icon` fades naturally at ~850 ms (< toast_fade_guard_ms = 1200 ms) with
    // NO eating animation, then reappears before 1200 ms -> MUST NOT falsely declare recovery!
    {
        let tmp = make_temp_dir("auto_eat_toast_fade");
        let clock = Arc::new(MockClock::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        let z_press_at: Arc<Mutex<Option<Duration>>> = Arc::new(Mutex::new(None));
        let z_obs = Arc::clone(&z_press_at);
        input.set_observer(Box::new(move |rec, t| {
            if matches!(rec, RecordedInput::Action(InputAction::KeyDown(LogicalKey::QuickFood))) {
                *z_obs.lock().unwrap() = Some(t);
            }
        }));
        let clk_f = Arc::clone(&clock);
        let z_read = Arc::clone(&z_press_at);
        let frames = ResponsiveFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&input) as Arc<dyn InputController>,
            Box::new(move |seq, now, _| {
                let mut img = base_water_scene();
                draw_tool_tab(&mut img);
                draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                draw_food_equipped(&mut img);
                let elapsed_since_z = z_read
                    .lock()
                    .unwrap()
                    .map(|t0| clk_f.elapsed_since_base().saturating_sub(t0));
                // Toast naturally fades in [650ms, 1050ms), then low stamina persists/reappears.
                let show_toast = match elapsed_since_z {
                    None => true,
                    Some(d) if d >= Duration::from_millis(650) && d < Duration::from_millis(1050) => {
                        false
                    }
                    Some(_) => true,
                };
                if show_toast {
                    draw_no_stamina_toast(&mut img);
                }
                frame_from_bgr(seq, now, &img)
            }),
        );
        let diag = Arc::new(DiagnosticWriter::with_defaults(tmp.0.clone()));
        let ctx = TaskContext::new(
            1,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::clone(&diag),
            None,
        );
        let pre_emit = FishingPreEmitGuard::new(
            Arc::clone(&dialogue),
            Arc::clone(&stamina),
            StaminaGuardPolicy::default(),
        );
        pre_emit.register_on(&ctx);
        let mut stop_guard = FishingStopGuard::new(
            FishingStopPolicy {
                auto_eat: true,
                save_safety_diagnostics: true,
                ..Default::default()
            },
            clock.now(),
        )
        .with_pre_emit_guard(Arc::clone(&pre_emit));
        let mut tracker = AutoEatTracker::new();
        let cfg = AutoEatConfig {
            settle_timeout_ms: 1_800,
            toast_fade_guard_ms: 1_200,
            poll_interval_ms: 100,
            ..Default::default()
        };
        let f0 = ctx.latest_frame().unwrap();
        let err = recover_stamina_via_auto_eat(
            &ctx,
            &vision,
            &dialogue,
            &stamina,
            &mut stop_guard,
            &pre_emit,
            &mut tracker,
            &cfg,
            &f0,
            "stamina_no_stamina_icon",
        )
        .expect_err("brief <1.2s natural fade-out of no_stamina_icon must not fake recovery");
        assert!(
            matches!(err, RuntimeError::SafetyStop { ref code, .. } if code == "stamina_eat_failed"),
            "expected stamina_eat_failed, got {err:?}"
        );
        input.assert_zero_move_abs();
    }

    // Part B: Consecutive ineffective eats (2 recoveries with toast fade-out past 1.2s and NO
    // fishing progress) -> 3rd trigger immediately converges to `SafetyStop("stamina_eat_ineffective")`
    // with UID-masked diagnostic PNG and ZERO 3rd `Z` press. Calling `note_fishing_progress()` resets it.
    {
        let tmp = make_temp_dir("auto_eat_ineffective_cap");
        let clock = Arc::new(MockClock::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        let z_count = Arc::new(AtomicUsize::new(0));
        let z_obs = Arc::clone(&z_count);
        let last_z_at: Arc<Mutex<Option<Duration>>> = Arc::new(Mutex::new(None));
        let z_at_obs = Arc::clone(&last_z_at);
        input.set_observer(Box::new(move |rec, t| {
            if matches!(rec, RecordedInput::Action(InputAction::KeyDown(LogicalKey::QuickFood))) {
                z_obs.fetch_add(1, Ordering::SeqCst);
                *z_at_obs.lock().unwrap() = Some(t);
            }
        }));
        let clk_f = Arc::clone(&clock);
        let z_at_read = Arc::clone(&last_z_at);
        let frames = ResponsiveFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&input) as Arc<dyn InputController>,
            Box::new(move |seq, now, _| {
                let mut img = base_water_scene();
                draw_tool_tab(&mut img);
                draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                draw_food_equipped(&mut img);
                // Toast visible initially, fades naturally 300ms after Z without eating animation.
                let faded = z_at_read
                    .lock()
                    .unwrap()
                    .is_some_and(|t0| clk_f.elapsed_since_base().saturating_sub(t0) >= Duration::from_millis(300));
                if !faded {
                    draw_no_stamina_toast(&mut img);
                }
                frame_from_bgr(seq, now, &img)
            }),
        );
        let diag = Arc::new(DiagnosticWriter::with_defaults(tmp.0.clone()));
        let ctx = TaskContext::new(
            1,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::clone(&diag),
            None,
        );
        let pre_emit = FishingPreEmitGuard::new(
            Arc::clone(&dialogue),
            Arc::clone(&stamina),
            StaminaGuardPolicy::default(),
        );
        pre_emit.register_on(&ctx);
        let mut stop_guard = FishingStopGuard::new(
            FishingStopPolicy {
                auto_eat: true,
                save_safety_diagnostics: true,
                ..Default::default()
            },
            clock.now(),
        )
        .with_pre_emit_guard(Arc::clone(&pre_emit));
        let mut tracker = AutoEatTracker::new();
        let cfg = AutoEatConfig {
            settle_timeout_ms: 2_200,
            toast_fade_guard_ms: 600,
            poll_interval_ms: 100,
            max_consecutive_ineffective_eats: 2,
            ..Default::default()
        };

        // Recovery #1 -> consecutive = 1.
        let f0 = ctx.latest_frame().unwrap();
        let out1 = recover_stamina_via_auto_eat(
            &ctx, &vision, &dialogue, &stamina, &mut stop_guard, &pre_emit, &mut tracker, &cfg, &f0,
            "stamina_no_stamina_icon",
        )
        .expect("1st recovery should succeed");
        assert_eq!(out1.consecutive_ineffective_eats, 1);

        // Recovery #2 (no fishing progress in between) -> consecutive = 2.
        *last_z_at.lock().unwrap() = None;
        let out2 = recover_stamina_via_auto_eat(
            &ctx, &vision, &dialogue, &stamina, &mut stop_guard, &pre_emit, &mut tracker, &cfg,
            &out1.frame, "stamina_no_stamina_icon",
        )
        .expect("2nd recovery should succeed");
        assert_eq!(out2.consecutive_ineffective_eats, 2);
        assert_eq!(z_count.load(Ordering::SeqCst), 2);

        // 3rd immediate low-stamina trigger -> MUST converge to SafetyStop without pressing Z again!
        let err = recover_stamina_via_auto_eat(
            &ctx, &vision, &dialogue, &stamina, &mut stop_guard, &pre_emit, &mut tracker, &cfg,
            &out2.frame, "stamina_no_stamina_icon",
        )
        .expect_err("3rd ineffective eat must converge to SafetyStop");
        assert!(
            matches!(err, RuntimeError::SafetyStop { ref code, .. } if code == "stamina_eat_ineffective"),
            "expected stamina_eat_ineffective, got {err:?}"
        );
        assert_eq!(z_count.load(Ordering::SeqCst), 2, "must not emit a 3rd Z press after hitting cap");

        // Confirm fishing progress resets the consecutive streak.
        tracker.note_fishing_progress();
        assert_eq!(tracker.consecutive_ineffective_eats(), 0);

        drop(ctx);
        drop(diag);
        let pngs: Vec<PathBuf> = fs::read_dir(&tmp.0)
            .unwrap()
            .filter_map(|e| e.ok().map(|d| d.path()))
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("png"))
            .collect();
        assert!(!pngs.is_empty(), "stamina_eat_ineffective must persist UID-masked diagnostic PNG");
        let (w, h, bgr) = decode_png_to_bgr24(&pngs[0]).unwrap();
        assert_eq!(verify_uid_mask_zeroed(&bgr, w, h).1, 0);
    }
}

#[test]
fn pr3_auto_eat_empty_slot_blocked_dialogue_timeout_and_full_recovery() {
    let vision = FishingVision::new().unwrap();
    let dialogue = Arc::new(DialogueDetector::new().unwrap());
    let stamina = Arc::new(StaminaVision::new().unwrap());

    // Helper: run one auto-eat scenario and inspect diagnostic PNG UID zeroing.
    let assert_diag_uid_zeroed = |dir: &Path| {
        let pngs: Vec<PathBuf> = fs::read_dir(dir)
            .unwrap()
            .filter_map(|e| e.ok().map(|d| d.path()))
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("png"))
            .collect();
        assert!(!pngs.is_empty(), "expected UID-masked diagnostic PNG in {}", dir.display());
        let (w, h, bgr) = decode_png_to_bgr24(&pngs[0]).unwrap();
        assert_eq!(verify_uid_mask_zeroed(&bgr, w, h).1, 0, "UID mask must be all-zero");
    };

    // Case 1: Empty food slot (with [Z] visible) -> SafetyStop("stamina_food_slot_empty"), ZERO Z pressed.
    {
        let tmp = make_temp_dir("auto_eat_empty");
        let clock = Arc::new(MockClock::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        let frames = ResponsiveFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&input) as Arc<dyn InputController>,
            Box::new(|seq, now, _| {
                let mut img = base_water_scene();
                draw_tool_tab(&mut img);
                draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                draw_zero_hunger(&mut img);
                draw_empty_food_slot(&mut img);
                frame_from_bgr(seq, now, &img)
            }),
        );
        let diag = Arc::new(DiagnosticWriter::with_defaults(tmp.0.clone()));
        let ctx = TaskContext::new(
            1, frames, Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()), Arc::clone(&clock) as Arc<dyn Clock>, Arc::clone(&diag), None,
        );
        let pre_emit = FishingPreEmitGuard::new(Arc::clone(&dialogue), Arc::clone(&stamina), StaminaGuardPolicy::default());
        pre_emit.register_on(&ctx);
        let mut guard = FishingStopGuard::new(
            FishingStopPolicy { auto_eat: true, save_safety_diagnostics: true, ..Default::default() },
            clock.now(),
        ).with_pre_emit_guard(Arc::clone(&pre_emit));
        let mut tracker = AutoEatTracker::new();
        let f0 = ctx.latest_frame().unwrap();
        let err = recover_stamina_via_auto_eat(
            &ctx, &vision, &dialogue, &stamina, &mut guard, &pre_emit, &mut tracker,
            &AutoEatConfig::default(), &f0, "stamina_zero_hunger",
        ).unwrap_err();
        assert!(matches!(err, RuntimeError::SafetyStop { ref code, .. } if code == "stamina_food_slot_empty"));
        assert!(!input.timed_records().iter().any(|(_, r)| matches!(r, RecordedInput::Action(InputAction::KeyDown(LogicalKey::QuickFood)))));
        drop(ctx);
        drop(diag);
        assert_diag_uid_zeroed(&tmp.0);
    }

    // Case 2: Unexpected dialogue appears AFTER pressing Z -> NEVER press `F`, immediate SafetyStop("stamina_eat_blocked") + UID diag.
    {
        let tmp = make_temp_dir("auto_eat_post_z_dlg");
        let clock = Arc::new(MockClock::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        let z_pressed = Arc::new(AtomicBool::new(false));
        let z_obs = Arc::clone(&z_pressed);
        input.set_observer(Box::new(move |rec, _| {
            if matches!(rec, RecordedInput::Action(InputAction::KeyDown(LogicalKey::QuickFood))) {
                z_obs.store(true, Ordering::SeqCst);
            }
        }));
        let z_read = Arc::clone(&z_pressed);
        let frames = ResponsiveFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&input) as Arc<dyn InputController>,
            Box::new(move |seq, now, _| {
                let mut img = base_water_scene();
                draw_tool_tab(&mut img);
                draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                draw_zero_hunger(&mut img);
                draw_food_equipped(&mut img);
                if z_read.load(Ordering::SeqCst) {
                    draw_dialogue(&mut img, SynthDialogue::Choice);
                }
                frame_from_bgr(seq, now, &img)
            }),
        );
        let diag = Arc::new(DiagnosticWriter::with_defaults(tmp.0.clone()));
        let ctx = TaskContext::new(
            1, frames, Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()), Arc::clone(&clock) as Arc<dyn Clock>, Arc::clone(&diag), None,
        );
        let pre_emit = FishingPreEmitGuard::new(Arc::clone(&dialogue), Arc::clone(&stamina), StaminaGuardPolicy::default());
        pre_emit.register_on(&ctx);
        let mut guard = FishingStopGuard::new(
            FishingStopPolicy { auto_eat: true, save_safety_diagnostics: true, ..Default::default() },
            clock.now(),
        ).with_pre_emit_guard(Arc::clone(&pre_emit));
        let mut tracker = AutoEatTracker::new();
        let f0 = ctx.latest_frame().unwrap();
        let err = recover_stamina_via_auto_eat(
            &ctx, &vision, &dialogue, &stamina, &mut guard, &pre_emit, &mut tracker,
            &AutoEatConfig { poll_interval_ms: 80, ..Default::default() }, &f0, "stamina_zero_hunger",
        ).unwrap_err();
        assert!(matches!(err, RuntimeError::SafetyStop { ref code, .. } if code == "stamina_eat_blocked"));
        assert!(
            !input.timed_records().iter().any(|(_, r)| matches!(r, RecordedInput::Action(InputAction::KeyDown(LogicalKey::Interact)))),
            "must NEVER press F blindly on post-Z confirmation/unknown dialogue"
        );
        input.assert_zero_move_abs();
        drop(ctx);
        drop(diag);
        assert_diag_uid_zeroed(&tmp.0);
    }

    // Case 3: Post-Z `food_ui_blocked` toast -> SafetyStop("stamina_eat_blocked") + UID diag.
    {
        let tmp = make_temp_dir("auto_eat_ui_blocked");
        let clock = Arc::new(MockClock::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        let z_pressed = Arc::new(AtomicBool::new(false));
        let z_obs = Arc::clone(&z_pressed);
        input.set_observer(Box::new(move |rec, _| {
            if matches!(rec, RecordedInput::Action(InputAction::KeyDown(LogicalKey::QuickFood))) {
                z_obs.store(true, Ordering::SeqCst);
            }
        }));
        let z_read = Arc::clone(&z_pressed);
        let frames = ResponsiveFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&input) as Arc<dyn InputController>,
            Box::new(move |seq, now, _| {
                let mut img = base_water_scene();
                draw_tool_tab(&mut img);
                draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                draw_zero_hunger(&mut img);
                draw_food_equipped(&mut img);
                if z_read.load(Ordering::SeqCst) {
                    draw_food_ui_blocked_toast(&mut img);
                }
                frame_from_bgr(seq, now, &img)
            }),
        );
        let diag = Arc::new(DiagnosticWriter::with_defaults(tmp.0.clone()));
        let ctx = TaskContext::new(
            1, frames, Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()), Arc::clone(&clock) as Arc<dyn Clock>, Arc::clone(&diag), None,
        );
        let pre_emit = FishingPreEmitGuard::new(Arc::clone(&dialogue), Arc::clone(&stamina), StaminaGuardPolicy::default());
        pre_emit.register_on(&ctx);
        let mut guard = FishingStopGuard::new(
            FishingStopPolicy { auto_eat: true, save_safety_diagnostics: true, ..Default::default() },
            clock.now(),
        ).with_pre_emit_guard(Arc::clone(&pre_emit));
        let mut tracker = AutoEatTracker::new();
        let f0 = ctx.latest_frame().unwrap();
        let err = recover_stamina_via_auto_eat(
            &ctx, &vision, &dialogue, &stamina, &mut guard, &pre_emit, &mut tracker,
            &AutoEatConfig { poll_interval_ms: 80, ..Default::default() }, &f0, "stamina_zero_hunger",
        ).unwrap_err();
        assert!(matches!(err, RuntimeError::SafetyStop { ref code, .. } if code == "stamina_eat_blocked"));
        drop(ctx);
        drop(diag);
        assert_diag_uid_zeroed(&tmp.0);
    }

    // Case 4: Full recovery with pre-eat dialogue (`F`) + active rod retraction (3D LMB) + short `Z`
    // (70ms, never long hold) + eating animation (`!idle_hud`) -> settled full stamina (ZERO MoveAbs!).
    {
        let clock = Arc::new(MockClock::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Stage {
            DialogueAndActiveRod,
            ActiveRodOnly,
            IdleLowStamina,
            EatingAnim,
            Restored,
        }
        let stage = Arc::new(Mutex::new(Stage::DialogueAndActiveRod));
        let anim_ticks = Arc::new(AtomicUsize::new(0));
        let st_obs = Arc::clone(&stage);
        let z_down_t = Arc::new(Mutex::new(None::<Duration>));
        let z_up_t = Arc::new(Mutex::new(None::<Duration>));
        let zd_obs = Arc::clone(&z_down_t);
        let zu_obs = Arc::clone(&z_up_t);
        input.set_observer(Box::new(move |rec, t| {
            let mut st = st_obs.lock().unwrap();
            match rec {
                RecordedInput::Action(InputAction::KeyDown(LogicalKey::Interact))
                    if *st == Stage::DialogueAndActiveRod =>
                {
                    *st = Stage::ActiveRodOnly;
                }
                RecordedInput::SetHeldDiff {
                    left_change: Some(true),
                    ..
                } if *st == Stage::ActiveRodOnly =>
                {
                    *st = Stage::IdleLowStamina;
                }
                RecordedInput::Action(InputAction::KeyDown(LogicalKey::QuickFood))
                    if *st == Stage::IdleLowStamina =>
                {
                    *zd_obs.lock().unwrap() = Some(t);
                    *st = Stage::EatingAnim;
                }
                RecordedInput::Action(InputAction::KeyUp(LogicalKey::QuickFood)) => {
                    *zu_obs.lock().unwrap() = Some(t);
                }
                _ => {}
            }
        }));
        let st_read = Arc::clone(&stage);
        let anim_read = Arc::clone(&anim_ticks);
        let frames = ResponsiveFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&input) as Arc<dyn InputController>,
            Box::new(move |seq, now, _| {
                let mut st = st_read.lock().unwrap();
                let mut img = base_water_scene();
                match *st {
                    Stage::DialogueAndActiveRod => {
                        draw_white_rod_icon(&mut img, ROD_ACTION_ACTIVE_ROI);
                        draw_zero_hunger(&mut img);
                        draw_dialogue(&mut img, SynthDialogue::Teardrop);
                    }
                    Stage::ActiveRodOnly => {
                        draw_white_rod_icon(&mut img, ROD_ACTION_ACTIVE_ROI);
                        draw_zero_hunger(&mut img);
                    }
                    Stage::IdleLowStamina => {
                        draw_tool_tab(&mut img);
                        draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                        draw_zero_hunger(&mut img);
                        draw_food_equipped(&mut img);
                    }
                    Stage::EatingAnim => {
                        // HUD hides for 2 frames during eating animation, then returns full stamina!
                        if anim_read.fetch_add(1, Ordering::SeqCst) >= 2 {
                            *st = Stage::Restored;
                            draw_tool_tab(&mut img);
                            draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                        }
                    }
                    Stage::Restored => {
                        draw_tool_tab(&mut img);
                        draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                    }
                }
                frame_from_bgr(seq, now, &img)
            }),
        );
        let ctx = TaskContext::new(
            1, frames, Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()), Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())), None,
        );
        let pre_emit = FishingPreEmitGuard::new(Arc::clone(&dialogue), Arc::clone(&stamina), StaminaGuardPolicy::default());
        pre_emit.register_on(&ctx);
        let mut guard = FishingStopGuard::new(
            FishingStopPolicy { auto_eat: true, save_safety_diagnostics: false, ..Default::default() },
            clock.now(),
        ).with_pre_emit_guard(Arc::clone(&pre_emit));
        let mut tracker = AutoEatTracker::new();
        let f0 = ctx.latest_frame().unwrap();
        let outcome = recover_stamina_via_auto_eat(
            &ctx, &vision, &dialogue, &stamina, &mut guard, &pre_emit, &mut tracker,
            &AutoEatConfig { poll_interval_ms: 80, pre_eat_settle_ms: 40, ..Default::default() },
            &f0, "stamina_zero_hunger",
        ).expect("pre-eat dialogue + active rod + short Z must recover cleanly");
        assert!(outcome.saw_animation);
        assert_eq!(outcome.total_eats, 1);
        assert_eq!(guard.stats().auto_eats, 1);
        // Verify Z was a short pulse (~70 ms), NEVER long held.
        let hold = z_up_t.lock().unwrap().unwrap().saturating_sub(z_down_t.lock().unwrap().unwrap());
        assert_eq!(hold, Duration::from_millis(MIN_KEY_PULSE_MS));
        input.assert_zero_move_abs();
    }
}

#[test]
fn pr3_r2_auto_eat_retract_seq_tick_retry_dialogue_converge_and_late_active_rod() {
    let vision = FishingVision::new().unwrap();
    let dialogue = Arc::new(DialogueDetector::new().unwrap());
    let stamina = Arc::new(StaminaVision::new().unwrap());

    // Subcase A: Benign 1-frame live-capture `seq` tick right before `retract_cast_and_wait_with_guard`
    // emits LMB during `auto_eat` recovery -> retries on the newer frame, retracts rod cleanly,
    // short-presses `Z`, and recovers without leaking `RuntimeError::EmitBlocked`.
    {
        struct SeqTickOnFirstRetractFrames {
            clock: Arc<MockClock>,
            seq: AtomicU64,
            latest_calls: AtomicUsize,
            retracted: Arc<AtomicBool>,
            z_pressed: Arc<AtomicBool>,
            anim_frames: AtomicUsize,
            tick_injected: AtomicBool,
            latest: Mutex<Option<Arc<Frame>>>,
        }
        impl SeqTickOnFirstRetractFrames {
            fn build_frame(&self) -> Arc<Frame> {
                let s = self.seq.fetch_add(1, Ordering::SeqCst) + 1;
                let mut img = base_water_scene();
                if self.z_pressed.load(Ordering::SeqCst) {
                    if self.anim_frames.fetch_add(1, Ordering::SeqCst) >= 2 {
                        draw_tool_tab(&mut img);
                        draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                    }
                } else if self.retracted.load(Ordering::SeqCst) {
                    draw_tool_tab(&mut img);
                    draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                    draw_zero_hunger(&mut img);
                    draw_food_equipped(&mut img);
                } else {
                    draw_white_rod_icon(&mut img, ROD_ACTION_ACTIVE_ROI);
                    draw_zero_hunger(&mut img);
                }
                let f = Arc::new(frame_from_bgr(s, self.clock.now(), &img));
                *self.latest.lock().unwrap() = Some(Arc::clone(&f));
                f
            }
        }
        impl FrameSource for SeqTickOnFirstRetractFrames {
            fn latest_frame(&self) -> Option<Arc<Frame>> {
                // Call 0: test `f0`; Call 1: auto_eat Step 1; Call 2: auto_eat refresh;
                // Call 3: retract `pre`; Call 4: retract pre-align; Call 5: `run_pre_emit_hooks`
                // right as LMB retract fires -> inject a benign +1 live-capture seq tick here so
                // `FishingPreEmitGuard` returns `fishing_retract_permit_mismatch` and `rod.rs`
                // must retry on the newer frame!
                let call = self.latest_calls.fetch_add(1, Ordering::SeqCst);
                if call == 0 {
                    return Some(self.build_frame());
                }
                if call == 5
                    && !self.retracted.load(Ordering::SeqCst)
                    && !self.tick_injected.swap(true, Ordering::SeqCst)
                {
                    return Some(self.build_frame());
                }
                self.latest.lock().unwrap().clone()
            }
            fn wait_frame_after_seq(
                &self,
                _prev_seq: u64,
                _timeout: Duration,
            ) -> Result<Arc<Frame>, PlatformError> {
                self.clock.advance(Duration::from_millis(30));
                Ok(self.build_frame())
            }
            fn capture_fresh_after(
                &self,
                after: Instant,
                _timeout: Duration,
            ) -> Result<Arc<Frame>, PlatformError> {
                if self.clock.now() <= after {
                    self.clock.advance(
                        after.saturating_duration_since(self.clock.now())
                            + Duration::from_millis(10),
                    );
                }
                Ok(self.build_frame())
            }
            fn close(&self) {}
        }

        let clock = Arc::new(MockClock::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        let retracted = Arc::new(AtomicBool::new(false));
        let z_pressed = Arc::new(AtomicBool::new(false));
        let r_obs = Arc::clone(&retracted);
        let z_obs = Arc::clone(&z_pressed);
        input.set_observer(Box::new(move |rec, _| match rec {
            RecordedInput::SetHeldDiff {
                left_change: Some(true),
                ..
            } => r_obs.store(true, Ordering::SeqCst),
            RecordedInput::Action(InputAction::KeyDown(LogicalKey::QuickFood)) => {
                z_obs.store(true, Ordering::SeqCst);
            }
            _ => {}
        }));
        let frames = Arc::new(SeqTickOnFirstRetractFrames {
            clock: Arc::clone(&clock),
            seq: AtomicU64::new(0),
            latest_calls: AtomicUsize::new(0),
            retracted: Arc::clone(&retracted),
            z_pressed: Arc::clone(&z_pressed),
            anim_frames: AtomicUsize::new(0),
            tick_injected: AtomicBool::new(false),
            latest: Mutex::new(None),
        });
        let ctx = TaskContext::new(
            1,
            frames.clone(),
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );
        let pre_emit = FishingPreEmitGuard::new(
            Arc::clone(&dialogue),
            Arc::clone(&stamina),
            StaminaGuardPolicy::default(),
        );
        pre_emit.register_on(&ctx);
        let mut guard = FishingStopGuard::new(
            FishingStopPolicy {
                auto_eat: true,
                save_safety_diagnostics: false,
                ..Default::default()
            },
            clock.now(),
        )
        .with_pre_emit_guard(Arc::clone(&pre_emit));
        let mut tracker = AutoEatTracker::new();
        let f0 = ctx.latest_frame().unwrap();
        let outcome = recover_stamina_via_auto_eat(
            &ctx,
            &vision,
            &dialogue,
            &stamina,
            &mut guard,
            &pre_emit,
            &mut tracker,
            &AutoEatConfig {
                poll_interval_ms: 60,
                pre_eat_settle_ms: 40,
                ..Default::default()
            },
            &f0,
            "stamina_zero_hunger",
        )
        .expect("R2-A: benign 1-frame live seq tick during auto_eat retract must retry and recover");
        assert!(
            frames.tick_injected.load(Ordering::SeqCst),
            "test must have exercised the 1-frame live seq tick during retract"
        );
        assert!(retracted.load(Ordering::SeqCst));
        assert_eq!(outcome.total_eats, 1);
        input.assert_zero_move_abs();
    }

    // Subcase B: Dialogue pops up right as `retract_cast_and_wait_with_guard` emits LMB ->
    // MUST NOT leak raw `RuntimeError::EmitBlocked`; converges to UID-masked
    // `SafetyStop("stamina_eat_blocked")`.
    {
        struct DialoguePopupOnRetractFrames {
            clock: Arc<MockClock>,
            seq: AtomicU64,
            latest_calls: AtomicUsize,
            latest: Mutex<Option<Arc<Frame>>>,
        }
        impl DialoguePopupOnRetractFrames {
            fn build_frame(&self, with_dialogue: bool) -> Arc<Frame> {
                let s = self.seq.fetch_add(1, Ordering::SeqCst) + 1;
                let mut img = base_water_scene();
                // Bright sentinel inside UID rect to prove diagnostic masking zeroes it.
                fill_rect(&mut img, RefRect::new(1120, 692, 160, 28), [235, 225, 215]);
                draw_white_rod_icon(&mut img, ROD_ACTION_ACTIVE_ROI);
                draw_zero_hunger(&mut img);
                if with_dialogue {
                    draw_dialogue(&mut img, SynthDialogue::Teardrop);
                }
                let f = Arc::new(frame_from_bgr(s, self.clock.now(), &img));
                *self.latest.lock().unwrap() = Some(Arc::clone(&f));
                f
            }
        }
        impl FrameSource for DialoguePopupOnRetractFrames {
            fn latest_frame(&self) -> Option<Arc<Frame>> {
                let n = self.latest_calls.fetch_add(1, Ordering::SeqCst);
                // Call 0 (`f0`) through Call 4 (`rod.rs` pre-align): active rod without dialogue.
                // Call 5 (`run_pre_emit_hooks` inside `tap_mouse_left_3d`): dialogue pops up ONCE
                // and stays cached in `self.latest`!
                if n == 0 {
                    return Some(self.build_frame(false));
                }
                if n == 5 {
                    return Some(self.build_frame(true));
                }
                self.latest.lock().unwrap().clone()
            }
            fn wait_frame_after_seq(
                &self,
                _prev_seq: u64,
                _timeout: Duration,
            ) -> Result<Arc<Frame>, PlatformError> {
                self.clock.advance(Duration::from_millis(30));
                Ok(self.build_frame(true))
            }
            fn capture_fresh_after(
                &self,
                after: Instant,
                _timeout: Duration,
            ) -> Result<Arc<Frame>, PlatformError> {
                if self.clock.now() <= after {
                    self.clock.advance(
                        after.saturating_duration_since(self.clock.now())
                            + Duration::from_millis(20),
                    );
                }
                let show_dlg = self.latest_calls.load(Ordering::SeqCst) >= 5;
                Ok(self.build_frame(show_dlg))
            }
            fn close(&self) {}
        }

        let tmp = make_temp_dir("r2_retract_dlg_block");
        let clock = Arc::new(MockClock::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        let frames = Arc::new(DialoguePopupOnRetractFrames {
            clock: Arc::clone(&clock),
            seq: AtomicU64::new(0),
            latest_calls: AtomicUsize::new(0),
            latest: Mutex::new(None),
        });
        let diag = Arc::new(DiagnosticWriter::with_defaults(tmp.0.clone()));
        let ctx = TaskContext::new(
            1,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::clone(&diag),
            None,
        );
        let pre_emit = FishingPreEmitGuard::new(
            Arc::clone(&dialogue),
            Arc::clone(&stamina),
            StaminaGuardPolicy::default(),
        );
        pre_emit.register_on(&ctx);
        let mut guard = FishingStopGuard::new(
            FishingStopPolicy {
                auto_eat: true,
                save_safety_diagnostics: true,
                ..Default::default()
            },
            clock.now(),
        )
        .with_pre_emit_guard(Arc::clone(&pre_emit));
        let mut tracker = AutoEatTracker::new();
        let f0 = ctx.latest_frame().unwrap();
        let err = recover_stamina_via_auto_eat(
            &ctx,
            &vision,
            &dialogue,
            &stamina,
            &mut guard,
            &pre_emit,
            &mut tracker,
            &AutoEatConfig {
                poll_interval_ms: 60,
                pre_eat_settle_ms: 40,
                ..Default::default()
            },
            &f0,
            "stamina_zero_hunger",
        )
        .expect_err("R2-B: dialogue during retract must converge to SafetyStop");
        assert!(
            matches!(err, RuntimeError::SafetyStop { ref code, .. } if code == "stamina_eat_blocked"),
            "R2-B: must converge to SafetyStop(stamina_eat_blocked) and never leak EmitBlocked, got {err:?}"
        );
        assert!(input.held_inputs().is_empty());
        input.assert_zero_move_abs();
        drop(ctx);
        drop(diag);
        let pngs: Vec<PathBuf> = fs::read_dir(&tmp.0)
            .unwrap()
            .filter_map(|e| e.ok().map(|d| d.path()))
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("png"))
            .collect();
        assert!(
            !pngs.is_empty(),
            "R2-B: stamina_eat_blocked must persist UID-masked diagnostic PNG"
        );
        let (w, h, bgr) = decode_png_to_bgr24(&pngs[0]).unwrap();
        assert_eq!(verify_uid_mask_zeroed(&bgr, w, h).1, 0);
    }

    // Subcase C: Cast-release transition frame — Step 3b sees neither idle HUD nor active rod,
    // then during Step 4 polling `is_fishing_rod_active` appears -> Step 4 retracts via controlled
    // 3D LMB, returns to idle HUD with `[Z]`, short-presses `Z`, and recovers cleanly!
    {
        let clock = Arc::new(MockClock::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum LateRodStage {
            Transition,
            LateActiveRod,
            IdleLowStamina,
            EatingAnim,
            Restored,
        }
        let stage = Arc::new(Mutex::new(LateRodStage::Transition));
        let seen_frames = Arc::new(AtomicUsize::new(0));
        let anim_frames = Arc::new(AtomicUsize::new(0));
        let st_obs = Arc::clone(&stage);
        input.set_observer(Box::new(move |rec, _| {
            let mut st = st_obs.lock().unwrap();
            match rec {
                RecordedInput::SetHeldDiff {
                    left_change: Some(true),
                    ..
                } if *st == LateRodStage::LateActiveRod => {
                    *st = LateRodStage::IdleLowStamina;
                }
                RecordedInput::Action(InputAction::KeyDown(LogicalKey::QuickFood))
                    if *st == LateRodStage::IdleLowStamina =>
                {
                    *st = LateRodStage::EatingAnim;
                }
                _ => {}
            }
        }));
        let st_read = Arc::clone(&stage);
        let seen_read = Arc::clone(&seen_frames);
        let anim_read = Arc::clone(&anim_frames);
        let frames = ResponsiveFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&input) as Arc<dyn InputController>,
            Box::new(move |seq, now, _| {
                let mut st = st_read.lock().unwrap();
                let n = seen_read.fetch_add(1, Ordering::SeqCst);
                // First 2 frames (f0 + Step 3b check): cast-release transition (no idle HUD, no active rod).
                // Frame 3+: rod finishes casting and settles as `is_fishing_rod_active == true`!
                if *st == LateRodStage::Transition && n >= 2 {
                    *st = LateRodStage::LateActiveRod;
                }
                let mut img = base_water_scene();
                match *st {
                    LateRodStage::Transition => {
                        draw_zero_hunger(&mut img);
                    }
                    LateRodStage::LateActiveRod => {
                        draw_white_rod_icon(&mut img, ROD_ACTION_ACTIVE_ROI);
                        draw_zero_hunger(&mut img);
                    }
                    LateRodStage::IdleLowStamina => {
                        draw_tool_tab(&mut img);
                        draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                        draw_zero_hunger(&mut img);
                        draw_food_equipped(&mut img);
                    }
                    LateRodStage::EatingAnim => {
                        if anim_read.fetch_add(1, Ordering::SeqCst) >= 2 {
                            *st = LateRodStage::Restored;
                            draw_tool_tab(&mut img);
                            draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                        }
                    }
                    LateRodStage::Restored => {
                        draw_tool_tab(&mut img);
                        draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                    }
                }
                frame_from_bgr(seq, now, &img)
            }),
        );
        let ctx = TaskContext::new(
            1,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );
        let pre_emit = FishingPreEmitGuard::new(
            Arc::clone(&dialogue),
            Arc::clone(&stamina),
            StaminaGuardPolicy::default(),
        );
        pre_emit.register_on(&ctx);
        let mut guard = FishingStopGuard::new(
            FishingStopPolicy {
                auto_eat: true,
                save_safety_diagnostics: false,
                ..Default::default()
            },
            clock.now(),
        )
        .with_pre_emit_guard(Arc::clone(&pre_emit));
        let mut tracker = AutoEatTracker::new();
        let f0 = ctx.latest_frame().unwrap();
        let outcome = recover_stamina_via_auto_eat(
            &ctx,
            &vision,
            &dialogue,
            &stamina,
            &mut guard,
            &pre_emit,
            &mut tracker,
            &AutoEatConfig {
                poll_interval_ms: 60,
                pre_eat_settle_ms: 40,
                ..Default::default()
            },
            &f0,
            "stamina_zero_hunger",
        )
        .expect("R2-C: late active rod appearing during Step 4 must be retracted and recover");
        assert!(outcome.saw_animation);
        assert_eq!(outcome.total_eats, 1);
        assert!(
            input.timed_records().iter().any(|(_, r)| matches!(
                r,
                RecordedInput::SetHeldDiff {
                    left_change: Some(true),
                    ..
                }
            )),
            "R2-C: Step 4 must have emitted controlled 3D LMB retract pulse"
        );
        input.assert_zero_move_abs();
    }
}

#[test]
fn pr3_r2_1_reel_lmb_repress_and_hookset_settle_exhausting_catches_under_auto_eat() {
    let vision = FishingVision::new().unwrap();
    let dialogue = Arc::new(DialogueDetector::new().unwrap());
    let stamina = Arc::new(StaminaVision::new().unwrap());

    // Subcase A: Fast landing inside `idle_grace` (800 ms) AFTER early red-line release,
    // with `is_idle_hud + catch_toast + zero_hunger` -> MUST NOT re-press LMB on idle rod
    // (avoiding both false cast and PreEmitHook stamina_zero_hunger preemption), MUST settle
    // `Caught` and converge to `max_catches == 1`.
    {
        let clock = Arc::new(MockClock::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        let lmb_downs = Arc::new(AtomicUsize::new(0));
        let lmb_obs = Arc::clone(&lmb_downs);
        input.set_observer(Box::new(move |rec, _| {
            if matches!(
                rec,
                RecordedInput::SetHeldDiff {
                    left_change: Some(true),
                    ..
                }
            ) {
                lmb_obs.fetch_add(1, Ordering::SeqCst);
            }
        }));
        let frames = ResponsiveFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&input) as Arc<dyn InputController>,
            Box::new(|seq, now, _| {
                let mut img = base_water_scene();
                match seq {
                    1 => {}
                    2 | 3 => draw_dynamic_red_line(&mut img),
                    _ => {
                        // Fast landing inside 800 ms `idle_grace` with zero hunger + catch pill!
                        draw_tool_tab(&mut img);
                        draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                        draw_catch_toast_pill(&mut img);
                        draw_zero_hunger(&mut img);
                    }
                }
                frame_from_bgr(seq, now, &img)
            }),
        );
        let ctx = TaskContext::new(
            1,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );
        let pre_emit = FishingPreEmitGuard::new(
            Arc::clone(&dialogue),
            Arc::clone(&stamina),
            StaminaGuardPolicy::default(),
        );
        pre_emit.register_on(&ctx);
        let mut guard = FishingStopGuard::new(
            FishingStopPolicy {
                max_catches: 1,
                auto_eat: true,
                save_safety_diagnostics: false,
                ..Default::default()
            },
            clock.now(),
        )
        .with_pre_emit_guard(Arc::clone(&pre_emit));
        let cfg = ReelConfig {
            idle_confirm_grace_ms: 800,
            red_cooldown_ms: 45,
            red_clear_confirm_frames: 1,
            poll_interval_ms: 40,
            ..Default::default()
        };
        let outcome = run_reel_loop(
            &ctx,
            &vision,
            &dialogue,
            &stamina,
            &mut guard,
            Some(&pre_emit),
            &cfg,
        )
        .expect("R2-1A: fast landing inside idle_grace after red release must settle catch cleanly");
        assert_eq!(
            outcome,
            ReelOutcome::Caught {
                is_new_dialogue: false,
                red_releases: 1,
                dialogue_steps: 0,
            }
        );
        assert_eq!(
            lmb_downs.load(Ordering::SeqCst),
            1,
            "must NOT emit a 2nd LMB press once idle HUD is already visible inside idle_grace"
        );
        assert_eq!(guard.stats().catches, 1);
        assert_eq!(
            guard.check_limits(clock.now()),
            Some(FishingStopTrigger::MaxCatches(1))
        );
        assert!(!pre_emit.has_latched_stamina_alert());
        assert!(input.held_inputs().is_empty());
        input.assert_zero_move_abs();
    }

    // Subcase B: Red-line cooldown LMB re-press races with live frame transitioning to
    // catch dialogue (`Teardrop`) + `zero_hunger` -> PreEmitHook returns recoverable stamina
    // block, `run_reel_loop` inspects `latest_frame()`, clears latch, dismisses catch dialogue
    // via `F`, settles `Caught`, and converges to `max_catches == 1`.
    {
        struct RedRepressDialogueRaceFrames {
            clock: Arc<MockClock>,
            seq: AtomicU64,
            red_released: Arc<AtomicBool>,
            f_dismissed: Arc<AtomicBool>,
            race_injected: AtomicBool,
            wait_after_release: AtomicUsize,
            latest: Mutex<Option<Arc<Frame>>>,
        }
        impl RedRepressDialogueRaceFrames {
            fn build(&self, mode: u8) -> Arc<Frame> {
                // 0 = active water, 1 = red line, 2 = catch dialogue + zero_hunger, 3 = idle + zero_hunger
                let s = self.seq.fetch_add(1, Ordering::SeqCst) + 1;
                let mut img = base_water_scene();
                match mode {
                    1 => draw_dynamic_red_line(&mut img),
                    2 => {
                        draw_dialogue(&mut img, SynthDialogue::Teardrop);
                        draw_zero_hunger(&mut img);
                    }
                    3 => {
                        draw_tool_tab(&mut img);
                        draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                        draw_zero_hunger(&mut img);
                    }
                    _ => {}
                }
                let f = Arc::new(frame_from_bgr(s, self.clock.now(), &img));
                *self.latest.lock().unwrap() = Some(Arc::clone(&f));
                f
            }
        }
        impl FrameSource for RedRepressDialogueRaceFrames {
            fn latest_frame(&self) -> Option<Arc<Frame>> {
                if self.latest.lock().unwrap().is_none() {
                    return Some(self.build(0));
                }
                // Once red line has been released AND the post-cooldown clear frame was delivered
                // (`wait_after_release >= 1`), the very next `latest_frame()` call is inside
                // `run_pre_emit_hooks` for the LMB re-press -> inject dialogue + zero_hunger ONCE!
                if self.red_released.load(Ordering::SeqCst)
                    && self.wait_after_release.load(Ordering::SeqCst) >= 1
                    && !self.race_injected.swap(true, Ordering::SeqCst)
                {
                    return Some(self.build(2));
                }
                self.latest.lock().unwrap().clone()
            }
            fn wait_frame_after_seq(
                &self,
                _prev_seq: u64,
                _timeout: Duration,
            ) -> Result<Arc<Frame>, PlatformError> {
                if self.f_dismissed.load(Ordering::SeqCst) {
                    self.clock.advance(Duration::from_millis(30));
                    return Ok(self.build(3));
                }
                if self.red_released.load(Ordering::SeqCst) {
                    self.clock.advance(Duration::from_millis(60));
                    self.wait_after_release.fetch_add(1, Ordering::SeqCst);
                    // Deliver clean active water so Priority 4 enters `!lmb_held` LMB re-press.
                    return Ok(self.build(0));
                }
                self.clock.advance(Duration::from_millis(22));
                Ok(self.build(1))
            }
            fn capture_fresh_after(
                &self,
                after: Instant,
                _timeout: Duration,
            ) -> Result<Arc<Frame>, PlatformError> {
                if self.clock.now() <= after {
                    self.clock.advance(
                        after.saturating_duration_since(self.clock.now())
                            + Duration::from_millis(10),
                    );
                }
                let mode = if self.f_dismissed.load(Ordering::SeqCst) {
                    3
                } else {
                    2
                };
                Ok(self.build(mode))
            }
            fn close(&self) {}
        }

        let clock = Arc::new(MockClock::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        let red_released = Arc::new(AtomicBool::new(false));
        let f_dismissed = Arc::new(AtomicBool::new(false));
        let rr_obs = Arc::clone(&red_released);
        let fd_obs = Arc::clone(&f_dismissed);
        input.set_observer(Box::new(move |rec, _| match rec {
            RecordedInput::SetHeldDiff {
                left_change: Some(false),
                ..
            } => rr_obs.store(true, Ordering::SeqCst),
            RecordedInput::Action(InputAction::KeyDown(LogicalKey::Interact)) => {
                fd_obs.store(true, Ordering::SeqCst);
            }
            _ => {}
        }));
        let frames = Arc::new(RedRepressDialogueRaceFrames {
            clock: Arc::clone(&clock),
            seq: AtomicU64::new(0),
            red_released: Arc::clone(&red_released),
            f_dismissed: Arc::clone(&f_dismissed),
            race_injected: AtomicBool::new(false),
            wait_after_release: AtomicUsize::new(0),
            latest: Mutex::new(None),
        });
        let ctx = TaskContext::new(
            1,
            frames.clone(),
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );
        let pre_emit = FishingPreEmitGuard::new(
            Arc::clone(&dialogue),
            Arc::clone(&stamina),
            StaminaGuardPolicy::default(),
        );
        pre_emit.register_on(&ctx);
        let mut guard = FishingStopGuard::new(
            FishingStopPolicy {
                max_catches: 1,
                auto_eat: true,
                save_safety_diagnostics: false,
                ..Default::default()
            },
            clock.now(),
        )
        .with_pre_emit_guard(Arc::clone(&pre_emit));
        let cfg = ReelConfig {
            red_cooldown_ms: 45,
            red_clear_confirm_frames: 1,
            poll_interval_ms: 20,
            ..Default::default()
        };
        let outcome = run_reel_loop(
            &ctx,
            &vision,
            &dialogue,
            &stamina,
            &mut guard,
            Some(&pre_emit),
            &cfg,
        )
        .expect("R2-1B: red-line LMB re-press racing with dialogue+zero_hunger must settle catch");
        assert!(
            frames.race_injected.load(Ordering::SeqCst),
            "test must have exercised the LMB re-press live dialogue+zero_hunger race"
        );
        assert_eq!(
            outcome,
            ReelOutcome::Caught {
                is_new_dialogue: true,
                red_releases: 1,
                dialogue_steps: 1,
            }
        );
        assert_eq!(guard.stats().catches, 1);
        assert_eq!(guard.stats().new_catches, 1);
        assert_eq!(
            guard.check_limits(clock.now()),
            Some(FishingStopTrigger::MaxCatches(1))
        );
        assert!(!pre_emit.has_latched_stamina_alert());
        assert!(input.held_inputs().is_empty());
        input.assert_zero_move_abs();
    }

    // Subcase C: Initial hookset LMB press (`with_mouse_left_held`) races with live frame
    // transitioning to catch dialogue (`Teardrop`) + `zero_hunger`:
    // - `auto_eat == true`: settles catch dialogue via `F`, counts catch, hits `max_catches == 1`.
    // - `auto_eat == false`: preserves immediate `SafetyStop("stamina_zero_hunger")`.
    for auto_eat in [true, false] {
        struct HooksetDialogueRaceFrames {
            clock: Arc<MockClock>,
            seq: AtomicU64,
            latest_calls: AtomicUsize,
            f_dismissed: Arc<AtomicBool>,
            latest: Mutex<Option<Arc<Frame>>>,
        }
        impl HooksetDialogueRaceFrames {
            fn build(&self, mode: u8) -> Arc<Frame> {
                let s = self.seq.fetch_add(1, Ordering::SeqCst) + 1;
                let mut img = base_water_scene();
                match mode {
                    1 => {
                        draw_dialogue(&mut img, SynthDialogue::Teardrop);
                        draw_zero_hunger(&mut img);
                    }
                    2 => {
                        draw_tool_tab(&mut img);
                        draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                        draw_zero_hunger(&mut img);
                    }
                    _ => {}
                }
                let f = Arc::new(frame_from_bgr(s, self.clock.now(), &img));
                *self.latest.lock().unwrap() = Some(Arc::clone(&f));
                f
            }
        }
        impl FrameSource for HooksetDialogueRaceFrames {
            fn latest_frame(&self) -> Option<Arc<Frame>> {
                let n = self.latest_calls.fetch_add(1, Ordering::SeqCst);
                // Call 0 (`start_frame`): clean active water.
                // Call 1 (inside `with_mouse_left_held`'s `run_pre_emit_hooks`): dialogue + zero_hunger!
                if n == 0 {
                    return Some(self.build(0));
                }
                if n == 1 {
                    return Some(self.build(1));
                }
                self.latest.lock().unwrap().clone()
            }
            fn wait_frame_after_seq(
                &self,
                _prev_seq: u64,
                _timeout: Duration,
            ) -> Result<Arc<Frame>, PlatformError> {
                self.clock.advance(Duration::from_millis(30));
                let mode = if self.f_dismissed.load(Ordering::SeqCst) {
                    2
                } else {
                    1
                };
                Ok(self.build(mode))
            }
            fn capture_fresh_after(
                &self,
                after: Instant,
                _timeout: Duration,
            ) -> Result<Arc<Frame>, PlatformError> {
                if self.clock.now() <= after {
                    self.clock.advance(
                        after.saturating_duration_since(self.clock.now())
                            + Duration::from_millis(10),
                    );
                }
                let mode = if self.f_dismissed.load(Ordering::SeqCst) {
                    2
                } else {
                    1
                };
                Ok(self.build(mode))
            }
            fn close(&self) {}
        }

        let clock = Arc::new(MockClock::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        let f_dismissed = Arc::new(AtomicBool::new(false));
        let fd_obs = Arc::clone(&f_dismissed);
        input.set_observer(Box::new(move |rec, _| {
            if matches!(rec, RecordedInput::Action(InputAction::KeyDown(LogicalKey::Interact))) {
                fd_obs.store(true, Ordering::SeqCst);
            }
        }));
        let frames = Arc::new(HooksetDialogueRaceFrames {
            clock: Arc::clone(&clock),
            seq: AtomicU64::new(0),
            latest_calls: AtomicUsize::new(0),
            f_dismissed: Arc::clone(&f_dismissed),
            latest: Mutex::new(None),
        });
        let ctx = TaskContext::new(
            1,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );
        let pre_emit = FishingPreEmitGuard::new(
            Arc::clone(&dialogue),
            Arc::clone(&stamina),
            StaminaGuardPolicy::default(),
        );
        pre_emit.register_on(&ctx);
        let mut guard = FishingStopGuard::new(
            FishingStopPolicy {
                max_catches: 1,
                auto_eat,
                save_safety_diagnostics: false,
                ..Default::default()
            },
            clock.now(),
        )
        .with_pre_emit_guard(Arc::clone(&pre_emit));
        let res = run_reel_loop(
            &ctx,
            &vision,
            &dialogue,
            &stamina,
            &mut guard,
            Some(&pre_emit),
            &ReelConfig::default(),
        );
        if auto_eat {
            let outcome =
                res.expect("R2-1C(auto_eat=true): initial hookset dialogue+zero_hunger must settle");
            assert_eq!(
                outcome,
                ReelOutcome::Caught {
                    is_new_dialogue: true,
                    red_releases: 0,
                    dialogue_steps: 1,
                }
            );
            assert_eq!(guard.stats().catches, 1);
            assert_eq!(
                guard.check_limits(clock.now()),
                Some(FishingStopTrigger::MaxCatches(1))
            );
            assert!(!pre_emit.has_latched_stamina_alert());
        } else {
            let err = res.expect_err("R2-1C(auto_eat=false): must preserve immediate SafetyStop");
            assert!(
                matches!(err, RuntimeError::SafetyStop { ref code, .. } if code == "stamina_zero_hunger"),
                "expected SafetyStop(stamina_zero_hunger), got {err:?}"
            );
            assert_eq!(guard.stats().catches, 0);
        }
        assert!(input.held_inputs().is_empty());
        input.assert_zero_move_abs();
    }
}

/// PR-2 F4: `detect_catch_toast` compares `top_med` / `bot_med` against the pill's upper / lower
/// band background medians so bright-water / dark-shoreline seams skewed into the bottom (or top)
/// `~10–15 px` of the pill are detected without introducing false positives on un-pilled shoreline
/// seams or night scenes.
#[test]
fn pr2_f4_catch_toast_skewed_bottom_shoreline_seam_and_night_negatives() {
    let vision = FishingVision::new().unwrap();

    // Pill drawn by `draw_alpha_catch_toast_pill` spans `y = 320..364` (44 px tall):
    // - `seam_y = 354`: dark shoreline shadow covers only the bottom `10 px` (`354..364`)!
    // - `seam_y = 350`: dark shoreline shadow covers the bottom `14 px` (`350..364`)!
    for seam_y in [350u32, 354u32] {
        let mut skewed = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [34, 38, 36]).unwrap();
        for y in 0..seam_y {
            for x in 0..REF_WIDTH {
                skewed.set_pixel(x, y, [180, 145, 70]);
            }
        }
        // Without the translucent pill, the raw two-tone shoreline seam must NOT false-trigger.
        let raw_frame = frame_from_bgr(1, Instant::now(), &skewed);
        assert!(
            vision
                .detect_catch_toast(&FrameView::new(&raw_frame).unwrap())
                .is_none(),
            "un-pilled bright/dark shoreline seam at y={seam_y} must not false-trigger"
        );

        // With the translucent alpha-blended catch toast pill overlapping the narrow bottom band,
        // `detect_catch_toast` MUST succeed.
        draw_alpha_catch_toast_pill(&mut skewed, [18, 18, 22], 0.65);
        let pill_frame = frame_from_bgr(2, Instant::now(), &skewed);
        assert!(
            vision
                .detect_catch_toast(&FrameView::new(&pill_frame).unwrap())
                .is_some(),
            "catch toast with shoreline seam skewed to bottom {} px (seam_y={seam_y}) must be detected",
            364 - seam_y
        );
    }

    // Top-skewed overhang shadow (`y < 332`, top `12 px` dark shadow + bottom `32 px` bright water).
    {
        let mut top_skewed = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [180, 145, 70]).unwrap();
        for y in 0..332u32 {
            for x in 0..REF_WIDTH {
                top_skewed.set_pixel(x, y, [34, 38, 36]);
            }
        }
        draw_alpha_catch_toast_pill(&mut top_skewed, [18, 18, 22], 0.65);
        let f = frame_from_bgr(3, Instant::now(), &top_skewed);
        assert!(
            vision.detect_catch_toast(&FrameView::new(&f).unwrap()).is_some(),
            "catch toast with dark overhang shadow in top 12 px must be detected"
        );
    }

    // Two-tone dark night seam (`y < 350` dark soil `[40, 44, 42]`, `y >= 350` darker night water
    // `[24, 28, 30]`) + dim water patch (`max V = 90`) + dashed white glints (NO pill) must NOT trigger.
    {
        let mut night_seam = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [24, 28, 30]).unwrap();
        for y in 0..350u32 {
            for x in 0..REF_WIDTH {
                night_seam.set_pixel(x, y, [40, 44, 42]);
            }
        }
        for y in 334..346u32 {
            for x in 50..62u32 {
                night_seam.set_pixel(x, y, [90, 65, 35]);
            }
        }
        for dash in 0..8u32 {
            let dx0 = 104 + dash * 16;
            for y in 332..346u32 {
                for x in dx0..(dx0 + 4) {
                    night_seam.set_pixel(x, y, [215, 215, 215]);
                }
            }
        }
        let f = frame_from_bgr(4, Instant::now(), &night_seam);
        assert!(
            vision.detect_catch_toast(&FrameView::new(&f).unwrap()).is_none(),
            "two-tone dark night seam + dim water patch + dashed white glints must NOT trigger catch toast"
        );
    }
}

/// PR-3 F1: `StaminaVision::locate_z_keycap` runs 3-channel BGR ZNCC + SQDIFF directly over
/// `FOOD_KEY_SEARCH_ROI` (`1048, 575, 110×87`), accurately locating the real `[Z]` keycap even when
/// both a colored distractor (higher 1-channel grayscale ZNCC) and a scaled-contrast grayscale
/// distractor (higher 3-channel ZNCC, failing SQDIFF) coexist inside `FOOD_KEY_SEARCH_ROI`.
#[test]
fn pr3_f1_locate_z_keycap_resists_colored_and_high_contrast_gray_distractors_in_roi() {
    let stamina = StaminaVision::new().unwrap();
    let tpl = &FishingTestAssets::shared().food_z_key;

    let paint_distractors = |img: &mut BgrImage| {
        for y in 0..tpl.height() {
            for x in 0..tpl.width() {
                let px = tpl.pixel(x, y).unwrap();
                let luma = crate::vision::cv::bgr_pixel_to_gray(px[0], px[1], px[2]);
                // 1) Colored distractor at `(1050, 577)` inside `FOOD_KEY_SEARCH_ROI`:
                //    BT.601 luma `0.114*(255-L) + 0.587*L + 0.299*(255-L) = 105.3 + 0.174*L` has
                //    grayscale ZNCC > 0.99 against `tpl_gray`, while 3-channel BGR has inverted B/R.
                img.set_pixel(1050 + x, 577 + y, [255 - luma, luma, 255 - luma]);
                // 2) Scaled-contrast grayscale distractor at `(1125, 632)` inside `FOOD_KEY_SEARCH_ROI`:
                //    3-channel BGR ZNCC ~ 1.0, but fails absolute BGR SQDIFF (`< 0.78`).
                let scaled = luma / 4;
                img.set_pixel(1125 + x, 632 + y, [scaled, scaled, scaled]);
            }
        }
    };

    // Distractors alone (no real `[Z]` keycap) MUST return `None`.
    let mut distractors_only = base_water_scene();
    paint_distractors(&mut distractors_only);
    let f_neg = frame_from_bgr(1, Instant::now(), &distractors_only);
    assert_eq!(
        stamina.locate_z_keycap(&FrameView::new(&f_neg).unwrap()),
        None,
        "colored + scaled-contrast distractors without real [Z] keycap must return None"
    );

    // Real `[Z]` keycap at `(1081, 595)` with mild `±5` sensor noise (so its ZNCC < 0.999, strictly
    // below both the colored distractor's 1-ch gray ZNCC and the scaled decoy's 3-ch ZNCC) MUST
    // still be located accurately at center `(1081 + 11, 595 + 9) = (1092, 604)`.
    let mut with_real_z = distractors_only;
    for y in 0..tpl.height() {
        for x in 0..tpl.width() {
            let px = tpl.pixel(x, y).unwrap();
            let delta: i16 = if (x + y) % 2 == 0 { 5 } else { -5 };
            let jitter = |v: u8| -> u8 { (i16::from(v) + delta).clamp(0, 255) as u8 };
            with_real_z.set_pixel(
                1081 + x,
                595 + y,
                [jitter(px[0]), jitter(px[1]), jitter(px[2])],
            );
        }
    }
    let f_pos = frame_from_bgr(2, Instant::now(), &with_real_z);
    let hit = stamina
        .locate_z_keycap(&FrameView::new(&f_pos).unwrap())
        .expect("real [Z] keycap must be located despite coexisting colored & grayscale distractors");
    assert_eq!(hit, RefPoint::new(1081 + tpl.width() / 2, 595 + tpl.height() / 2));
}

/// PR-3 F2:
/// - Step 5 refreshes `eat_frame` via `current_or_fresh_frame` instead of reusing an aged cached
///   `latest_frame` beyond `FRESH_ACTION_FRAME_MAX_AGE` / `DEFAULT_INTENT_TTL`.
/// - Step 6 requires `!stamina.has_center_toast_pill(&view)` before confirming recovery whenever
///   `stop_guard.policy().stamina_policy.stop_on_center_toast_pill` is explicitly enabled.
#[test]
fn pr3_f2_auto_eat_step5_refreshes_stale_frame_and_step6_waits_for_center_toast_pill() {
    let vision = FishingVision::new().unwrap();
    let dialogue = Arc::new(DialogueDetector::new().unwrap());
    let stamina = Arc::new(StaminaVision::new().unwrap());

    // Subcase A: `stop_on_center_toast_pill == true` — Step 6 MUST NOT declare recovery while the
    // top-center dark toast pill remains on screen (even after eating animation hides/restores HUD
    // and `toast_fade_guard_ms` has passed), and succeeds once the pill actually clears for
    // `recovery_confirm_frames` consecutive frames (or fails with `stamina_eat_failed` if persistent).
    for pill_clears_after_polls in [None, Some(4usize)] {
        let clock = Arc::new(MockClock::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        let z_pressed = Arc::new(AtomicBool::new(false));
        let z_obs = Arc::clone(&z_pressed);
        input.set_observer(Box::new(move |rec, _| {
            if matches!(rec, RecordedInput::Action(InputAction::KeyDown(LogicalKey::QuickFood))) {
                z_obs.store(true, Ordering::SeqCst);
            }
        }));
        let post_z_polls = Arc::new(AtomicUsize::new(0));
        let polls_prod = Arc::clone(&post_z_polls);
        let z_prod = Arc::clone(&z_pressed);
        let frames = ResponsiveFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&input) as Arc<dyn InputController>,
            Box::new(move |seq, now, _| {
                let mut img = base_water_scene();
                if !z_prod.load(Ordering::SeqCst) {
                    draw_tool_tab(&mut img);
                    draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                    draw_food_equipped(&mut img);
                    draw_center_toast_pill(&mut img);
                } else {
                    let poll_idx = polls_prod.fetch_add(1, Ordering::SeqCst) + 1;
                    // Poll 1: eating animation hides idle HUD (`saw_animation = true`).
                    // Poll 2+: idle HUD returns, while center toast pill persists until `clear_at`.
                    if poll_idx >= 2 {
                        draw_tool_tab(&mut img);
                        draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                        draw_food_equipped(&mut img);
                    }
                    let keep_pill = match pill_clears_after_polls {
                        None => true,
                        Some(clear_at) => poll_idx <= clear_at,
                    };
                    if keep_pill {
                        draw_center_toast_pill(&mut img);
                    }
                }
                frame_from_bgr(seq, now, &img)
            }),
        );
        let ctx = TaskContext::new(
            1,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );
        let strict_policy = StaminaGuardPolicy {
            stop_on_center_toast_pill: true,
            ..Default::default()
        };
        let pre_emit =
            FishingPreEmitGuard::new(Arc::clone(&dialogue), Arc::clone(&stamina), strict_policy);
        pre_emit.register_on(&ctx);
        let mut guard = FishingStopGuard::new(
            FishingStopPolicy {
                auto_eat: true,
                stamina_policy: strict_policy,
                save_safety_diagnostics: false,
                ..Default::default()
            },
            clock.now(),
        )
        .with_pre_emit_guard(Arc::clone(&pre_emit));
        let mut tracker = AutoEatTracker::new();
        let f0 = ctx.latest_frame().unwrap();
        let res = recover_stamina_via_auto_eat(
            &ctx,
            &vision,
            &dialogue,
            &stamina,
            &mut guard,
            &pre_emit,
            &mut tracker,
            &AutoEatConfig {
                settle_timeout_ms: 900,
                poll_interval_ms: 100,
                toast_fade_guard_ms: 150,
                recovery_confirm_frames: 2,
                ..Default::default()
            },
            &f0,
            "stamina_center_toast",
        );

        match pill_clears_after_polls {
            None => {
                let err = res.expect_err(
                    "persistent center_toast_pill under stop_on_center_toast_pill=true must NOT be accepted as recovered",
                );
                assert!(
                    matches!(err, RuntimeError::SafetyStop { ref code, .. } if code == "stamina_eat_failed"),
                    "expected SafetyStop(stamina_eat_failed), got {err:?}"
                );
                assert_eq!(guard.stats().auto_eats, 0);
            }
            Some(clear_at) => {
                let out = res.expect(
                    "auto_eat must confirm recovery once center_toast_pill clears for 2 settled frames",
                );
                assert!(out.saw_animation);
                assert!(
                    post_z_polls.load(Ordering::SeqCst) >= clear_at + 2,
                    "must wait until center_toast_pill clears plus 2 confirm frames"
                );
                assert_eq!(guard.stats().auto_eats, 1);
            }
        }
        input.assert_zero_move_abs();
    }

    // Subcase B: Step 5 calls `current_or_fresh_frame(ctx, frame_timeout)` — if the clock stalls
    // by `300 ms` (`> DEFAULT_INTENT_TTL = 250 ms`) between Step 4's frame inspection and Step 5's
    // `latest_frame` lookup, Step 5 captures a fresh frame instead of handing the expired cached
    // frame to `ctx.key_tap(QuickFood, ...)`.
    {
        struct StaleBeforeStep5Frames {
            clock: Arc<MockClock>,
            seq: AtomicU64,
            latest_calls: AtomicUsize,
            stalled_once: AtomicBool,
            z_pressed: Arc<AtomicBool>,
            post_z: AtomicUsize,
            latest: Mutex<Option<Arc<Frame>>>,
        }
        impl StaleBeforeStep5Frames {
            fn build_frame(&self) -> Arc<Frame> {
                let s = self.seq.fetch_add(1, Ordering::SeqCst) + 1;
                let mut img = base_water_scene();
                if !self.z_pressed.load(Ordering::SeqCst) {
                    draw_tool_tab(&mut img);
                    draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                    draw_zero_hunger(&mut img);
                    draw_food_equipped(&mut img);
                } else if self.post_z.fetch_add(1, Ordering::SeqCst) >= 1 {
                    draw_tool_tab(&mut img);
                    draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                    draw_food_equipped(&mut img);
                }
                let f = Arc::new(frame_from_bgr(s, self.clock.now(), &img));
                *self.latest.lock().unwrap() = Some(Arc::clone(&f));
                f
            }
        }
        impl FrameSource for StaleBeforeStep5Frames {
            fn latest_frame(&self) -> Option<Arc<Frame>> {
                let call = self.latest_calls.fetch_add(1, Ordering::SeqCst);
                if call == 0 {
                    return Some(self.build_frame());
                }
                // Call 3 is Step 5's `current_or_fresh_frame` -> `ctx.latest_frame()`: simulate a
                // 300 ms scheduling/GC pause so the cached frame is older than `DEFAULT_INTENT_TTL`.
                if call == 3 && !self.stalled_once.swap(true, Ordering::SeqCst) {
                    self.clock.advance(Duration::from_millis(300));
                }
                self.latest.lock().unwrap().clone()
            }
            fn wait_frame_after_seq(&self, _: u64, _: Duration) -> Result<Arc<Frame>, PlatformError> {
                self.clock.advance(Duration::from_millis(20));
                Ok(self.build_frame())
            }
            fn capture_fresh_after(
                &self,
                after: Instant,
                _: Duration,
            ) -> Result<Arc<Frame>, PlatformError> {
                if self.clock.now() <= after {
                    self.clock.advance(
                        after.saturating_duration_since(self.clock.now())
                            + Duration::from_millis(10),
                    );
                }
                Ok(self.build_frame())
            }
            fn close(&self) {}
        }

        let clock = Arc::new(MockClock::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        let z_pressed = Arc::new(AtomicBool::new(false));
        let z_obs = Arc::clone(&z_pressed);
        input.set_observer(Box::new(move |rec, _| {
            if matches!(rec, RecordedInput::Action(InputAction::KeyDown(LogicalKey::QuickFood))) {
                z_obs.store(true, Ordering::SeqCst);
            }
        }));
        let frames = Arc::new(StaleBeforeStep5Frames {
            clock: Arc::clone(&clock),
            seq: AtomicU64::new(0),
            latest_calls: AtomicUsize::new(0),
            stalled_once: AtomicBool::new(false),
            z_pressed: Arc::clone(&z_pressed),
            post_z: AtomicUsize::new(0),
            latest: Mutex::new(None),
        });
        let ctx = TaskContext::new(
            1,
            frames.clone(),
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );
        let pre_emit = FishingPreEmitGuard::new(
            Arc::clone(&dialogue),
            Arc::clone(&stamina),
            StaminaGuardPolicy::default(),
        );
        pre_emit.register_on(&ctx);
        let mut guard = FishingStopGuard::new(
            FishingStopPolicy {
                auto_eat: true,
                save_safety_diagnostics: false,
                ..Default::default()
            },
            clock.now(),
        )
        .with_pre_emit_guard(Arc::clone(&pre_emit));
        let mut tracker = AutoEatTracker::new();
        let f0 = ctx.latest_frame().unwrap();
        let out = recover_stamina_via_auto_eat(
            &ctx,
            &vision,
            &dialogue,
            &stamina,
            &mut guard,
            &pre_emit,
            &mut tracker,
            &AutoEatConfig {
                poll_interval_ms: 60,
                ..Default::default()
            },
            &f0,
            "stamina_zero_hunger",
        )
        .expect("Step 5 must refresh an aged cached frame via current_or_fresh_frame and tap Z cleanly");
        assert!(frames.stalled_once.load(Ordering::SeqCst));
        assert_eq!(out.total_eats, 1);
        input.assert_zero_move_abs();
    }
}

/// PR-3 F3: `FishingStopGuard::trigger_stamina_safety_stop` logs `INFO` (not `WARN`) when
/// `auto_eat && is_recoverable_stamina_alert(alert)` routes internally to auto-eat, and logs
/// `WARN` only on a true safety stop (`auto_eat == false` or non-recoverable `FoodSlotEmpty`).
#[test]
fn pr3_f3_stamina_guard_logs_info_on_auto_eat_routing_and_warn_on_true_stop() {
    use crate::runtime::{LogRing, LogRingLayer};
    use crate::tasks::fishing::guard::{StaminaAlert, StaminaSnapshot};
    use tracing_subscriber::layer::SubscriberExt;

    let clock = Arc::new(MockClock::new());
    let input = TimedMockInput::new(Arc::clone(&clock));
    let frames = ResponsiveFrameSource::new(
        Arc::clone(&clock),
        Arc::clone(&input) as Arc<dyn InputController>,
        Box::new(|seq, now, _| frame_from_bgr(seq, now, &base_water_scene())),
    );
    let ctx = TaskContext::new(
        1,
        frames,
        Arc::clone(&input) as Arc<dyn InputController>,
        Arc::new(StopSignal::new()),
        Arc::clone(&clock) as Arc<dyn Clock>,
        Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
        None,
    );
    let f = ctx.latest_frame().unwrap();
    let ring = Arc::new(LogRing::new(32));
    let subscriber = tracing_subscriber::registry().with(LogRingLayer::new(Arc::clone(&ring)));

    tracing::subscriber::with_default(subscriber, || {
        let auto_eat_guard = FishingStopGuard::new(
            FishingStopPolicy {
                auto_eat: true,
                save_safety_diagnostics: false,
                ..Default::default()
            },
            clock.now(),
        );
        let _ = auto_eat_guard.trigger_stamina_safety_stop(
            &ctx,
            StaminaAlert::NoStaminaIcon,
            StaminaSnapshot::default(),
            &f,
        );
        let logs = ring.recent(10);
        assert_eq!(logs.len(), 1);
        assert_eq!(logs[0].level, "INFO");
        assert!(logs[0]
            .message
            .contains("routing to auto-eat recovery"));

        let _ = auto_eat_guard.trigger_stamina_safety_stop(
            &ctx,
            StaminaAlert::FoodSlotEmpty,
            StaminaSnapshot::default(),
            &f,
        );
        let logs = ring.recent(10);
        assert_eq!(logs.len(), 2);
        assert_eq!(logs[1].level, "WARN");
        assert!(logs[1]
            .message
            .contains("fishing stamina safety stop triggered"));
    });
}

#[test]
fn p0_bright_water_reticle_peak_recovers_via_reticle_cls_and_scaled_cancel_pull_moves_bankward() {
    use crate::tasks::fishing::cast::{
        execute_scaled_cancel_pull, probe_cast_reticle_with_scale, FlickCancelReason,
    };
    use crate::tasks::fishing::guard::FishingSessionStats;
    use crate::tasks::fishing::vision::ReticleTemplateMatch;

    let vision = FishingVision::new().unwrap();

    // Part A: Bright shallow water (V=215, S=20) washes out elliptical white ring contrast so
    // `classify_bobber_ring` returns None, while the high-pass bobber silhouette still matches
    // `score >= 0.72`. Verify `BrightWaterPeak` is surfaced and `probe_cast_reticle_with_scale`
    // recovers `Solid` when `reticle_cls >= 0.85` and rejects when `< 0.85`.
    let mut bright = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [215, 210, 198]).unwrap();
    let tpl = &FishingTestAssets::shared().bobber_hit;
    let cx = 640u32;
    let cy = 360u32;
    let ox = cx.saturating_sub(tpl.width() / 2);
    let oy = cy.saturating_sub(tpl.height() / 2);
    for y in 0..tpl.height() {
        for x in 0..tpl.width() {
            let v = tpl.pixel(x, y).unwrap_or(0);
            if v > 40 {
                let p = (210u32 + (u32::from(v) * 45) / 255).min(255) as u8;
                bright.set_pixel(ox + x, oy + y, [p, p, p]);
            }
        }
    }
    let frame = frame_from_bgr(1, Instant::now(), &bright);
    let view = FrameView::new(&frame).unwrap();

    let detailed = vision.detect_cast_reticle_template_detailed(&view, Some(RefPoint::new(cx, cy)), None);
    assert!(
        matches!(detailed, Some(ReticleTemplateMatch::BrightWaterPeak(_))),
        "bright water bobber peak must surface as BrightWaterPeak, got {detailed:?}"
    );
    assert!(
        vision
            .detect_cast_reticle_template_with_hint(&view, Some(RefPoint::new(cx, cy)))
            .is_none(),
        "strict ring-continuity API should remain None when ring contrast is washed out"
    );

    let mut high_conf_solid = |_: &BgrImage, _: i32, _: i32| {
        Ok(ReticleClassification {
            label: ReticleClass::Solid,
            confidence: 0.91,
            probs: [0.02, 0.03, 0.91, 0.04],
        })
    };
    let recovered = probe_cast_reticle_with_scale(
        &vision,
        &view,
        Some(RefPoint::new(cx, cy)),
        RefPoint::new(cx, cy),
        &mut high_conf_solid,
        None,
    )
    .unwrap();
    assert!(recovered.from_white_template);
    assert!(recovered.detected_center.is_some());
    assert!(recovered.detected_scale.is_some());

    let mut low_conf_solid = |_: &BgrImage, _: i32, _: i32| {
        Ok(ReticleClassification {
            label: ReticleClass::Solid,
            confidence: 0.72,
            probs: [0.10, 0.10, 0.72, 0.08],
        })
    };
    let rejected = probe_cast_reticle_with_scale(
        &vision,
        &view,
        Some(RefPoint::new(cx, cy)),
        RefPoint::new(cx, cy),
        &mut low_conf_solid,
        None,
    )
    .unwrap();
    assert!(!rejected.from_white_template);

    // Part B: Side-facing pond (`water_side_x = 340.0 < 560.0`, `explicit_pull_dx = 0`) pulls
    // right toward dry right bank (dx > 0) and stops immediately on confirmed Red (>= 0.55).
    let clock = Arc::new(MockClock::new());
    let input = TimedMockInput::new(Arc::clone(&clock));
    let pull_moves = Arc::new(Mutex::new(Vec::<(i32, i32)>::new()));
    let pm_obs = Arc::clone(&pull_moves);
    input.set_observer(Box::new(move |rec, _| {
        if let RecordedInput::Action(InputAction::MoveRel3d { dx, dy }) = rec {
            pm_obs.lock().unwrap().push((*dx, *dy));
        }
    }));
    let pm_cb = Arc::clone(&pull_moves);
    let frames = ResponsiveFrameSource::new(
        Arc::clone(&clock),
        Arc::clone(&input) as Arc<dyn InputController>,
        Box::new(move |seq, now, _| {
            let n_moves = pm_cb.lock().unwrap().len();
            let mut img = base_water_scene();
            draw_white_rod_icon(&mut img, ROD_ACTION_ACTIVE_ROI);
            if n_moves >= 2 {
                // Draw a hollow red ring on dry right bank after 2 bank-ward pull steps.
                draw_hollow_red_cast_reticle(&mut img, RefPoint::new(920, 520));
            }
            frame_from_bgr(seq, now, &img)
        }),
    );
    let ctx = TaskContext::new(
        1,
        frames,
        Arc::clone(&input) as Arc<dyn InputController>,
        Arc::new(StopSignal::new()),
        Arc::clone(&clock) as Arc<dyn Clock>,
        Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
        None,
    );
    let mut last_frame = ctx.latest_frame().unwrap();
    let mut red_cls = |_: &BgrImage, _: i32, _: i32| {
        Ok(ReticleClassification {
            label: ReticleClass::Red,
            confidence: 0.62, // >= 0.55 cancel pull threshold
            probs: [0.10, 0.14, 0.14, 0.62],
        })
    };
    let on_red = execute_scaled_cancel_pull(
        &ctx,
        &vision,
        &mut red_cls,
        &mut last_frame,
        Some(RefPoint::new(360, 340)),
        RefPoint::new(340, 340),
        340.0,
        0,
        240,
        2.2,
        2.2,
        5,
        20,
        0.72,
        Duration::from_millis(500),
        None,
    )
    .unwrap();
    assert!(on_red, "scaled bank-aware cancel pull must stop early upon Red confirmation");
    let moves = pull_moves.lock().unwrap();
    assert_eq!(moves.len(), 2, "must stop immediately after Red confirmed on step 2");
    assert!(
        moves[0].0 > 0,
        "left-water side pond must pull RIGHT (dx > 0) toward right bank, got {:?}",
        moves[0]
    );

    // Part C: `FishingSessionStats` cancel_reasons & approach_blocked delta/merge round-trip.
    let mut g = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
    g.note_cancelled_reason(FlickCancelReason::OutOfRangeRed.as_str());
    g.note_cancelled_reason(FlickCancelReason::ReticleLost.as_str());
    g.note_approach_blocked();
    let snap1 = g.stats().clone();
    assert_eq!(snap1.cancelled, 2);
    assert_eq!(snap1.approach_blocked, 1);
    assert_eq!(snap1.cancel_reasons.get("out_of_range_red"), Some(&1));
    let mut acc = FishingSessionStats::default();
    acc.add_assign_delta(&snap1.delta_since(&FishingSessionStats::default()));
    assert_eq!(acc, snap1);
}

#[test]
fn p1_v2_calibration_upgrades_v1_persists_grid_gain_and_plans_segmented_damped_moves() {
    use crate::tasks::fishing::calibration::{
        CalibrationConfidence, FlickCalibration, FLICK_CALIBRATION_VERSION,
    };

    let tmp = make_temp_dir("p1_cal_v2");
    let path = tmp.0.join("fishing_calibration.json");

    // 1. Legacy v1 JSON (no grid_gain / landing_bias) loads and upgrades transparently to v2.
    let v1_json = serde_json::json!({
        "version": 1,
        "x": {
            "px_per_mickey": 0.4,
            "ema_px_per_mickey": 0.4,
            "sample_count": 3,
            "confidence": "confirmed",
            "recent_samples": [0.4, 0.4]
        },
        "y": {
            "px_per_mickey": 0.4,
            "ema_px_per_mickey": 0.4,
            "sample_count": 3,
            "confidence": "confirmed",
            "recent_samples": [0.4, 0.4]
        }
    });
    fs::write(&path, serde_json::to_string_pretty(&v1_json).unwrap()).unwrap();

    let store = CalibrationStore::read_write(&path);
    let loaded = store.load();
    assert_eq!(loaded.version, FLICK_CALIBRATION_VERSION);
    assert_eq!(loaded.x.confidence, CalibrationConfidence::Confirmed);
    assert_eq!(loaded.grid_multiplier_at(RefPoint::new(200, 120)), 1.0);

    // 2. Position-aware observe updates the matching 3×3 grid cell and persists v2 atomically.
    let mut tracker = AdaptiveFlickTracker::new(store.clone());
    tracker.begin_attempt();
    // Sent 100 mickeys at 0.4 px/mickey -> expected 40 px; actual 32 px -> req_mul = 1.25.
    // Smooths from neutral 1.0 baseline via alpha = 0.20 -> 1.05.
    let _ = tracker.observe_move_at(100, 0, 32.0, 0.0, RefPoint::new(200, 120));
    let cell_mul = tracker.working().grid_multiplier_at(RefPoint::new(200, 120));
    assert!(
        (cell_mul - 1.05).abs() < 0.01,
        "3x3 grid cell (0,0) should smooth from 1.0 baseline toward 1.25 (expected ~1.05), got {cell_mul}"
    );
    assert_eq!(
        tracker.working().grid_multiplier_at(RefPoint::new(1100, 600)),
        1.0,
        "uncalibrated cell (2,2) must remain 1.0"
    );
    assert!(tracker.commit().unwrap());

    let reloaded = store.load();
    assert_eq!(reloaded.version, 2);
    assert!((reloaded.grid_multiplier_at(RefPoint::new(200, 120)) - 1.05).abs() < 0.01);

    // 3. Segmented braking & cold-start damping on long moves (> 105 px) vs 1.0 on <= 105 px.
    let cold_tracker = AdaptiveFlickTracker::new(CalibrationStore::memory_only());
    let (raw_long, _) = cold_tracker.plan_move(240.0, 0.0, 2000, 2000);
    let (damped_long, _) =
        cold_tracker.plan_move_damped(240.0, 0.0, RefPoint::new(640, 360), 2000, 2000);
    assert!(
        damped_long < raw_long && (f64::from(damped_long) / f64::from(raw_long) - 0.78).abs() < 0.03,
        "cold-start long flick must apply 0.78x damping (raw={raw_long}, damped={damped_long})"
    );
    let (raw_short, _) = cold_tracker.plan_move(80.0, 0.0, 2000, 2000);
    let (damped_short, _) =
        cold_tracker.plan_move_damped(80.0, 0.0, RefPoint::new(640, 360), 2000, 2000);
    assert_eq!(raw_short, damped_short, "precision <= 105 px move keeps 1.0 direct convergence");

    // 4. R3: Cold-start global DPI divergence (`0.22 px/mickey` vs default `0.3125`) must NOT
    //    pollute `grid_gain` during `Cold`/`Probing`; only once `Confirmed` does `observe_move_at`
    //    smooth local `grid_gain` from the neutral `1.0` baseline.
    let mut cold_div = AdaptiveFlickTracker::new(CalibrationStore::memory_only());
    cold_div.begin_attempt();
    let corner = RefPoint::new(150, 120);
    // Step 1 (`Cold -> Probing`) at 0.22 px/mickey:
    cold_div.observe_move_at(200, 0, 44.0, 0.0, corner);
    assert_eq!(
        cold_div.working().grid_multiplier_at(corner),
        1.0,
        "Cold move must not pollute 3x3 grid_gain with global DPI divergence"
    );
    // Step 2 (`Probing -> Confirmed`) at 0.22 px/mickey:
    cold_div.observe_move_at(200, 0, 44.0, 0.0, corner);
    assert_eq!(
        cold_div.working().x.confidence,
        CalibrationConfidence::Confirmed
    );
    assert_eq!(
        cold_div.working().grid_multiplier_at(corner),
        1.0,
        "Probing->Confirmed move must still keep grid_gain neutral"
    );
    // Step 3 (already `Confirmed`) with local perspective foreshortening (actual 35 px vs 44 px expected -> ratio ~1.257):
    cold_div.observe_move_at(200, 0, 35.0, 0.0, corner);
    let smoothed = cold_div.working().grid_multiplier_at(corner);
    assert!(
        smoothed > 1.02 && smoothed < 1.15,
        "Confirmed local foreshortening must smooth gently from 1.0 baseline (got {smoothed})"
    );

    // 5. F1: `landing_bias` EMA update and out-of-bounds validation.
    let mut cal_bias = FlickCalibration::default();
    cal_bias.observe_landing_bias(10.0, -8.0);
    assert!(cal_bias.landing_bias[0] > 0.0 && cal_bias.landing_bias[1] < 0.0);
    assert!(cal_bias.is_valid());
    cal_bias.landing_bias[0] = 30.0;
    assert!(!cal_bias.is_valid());

    // 6. Out-of-bounds grid_gain fails validation.
    let mut bad = FlickCalibration::default();
    bad.grid_gain[1][1] = 3.5;
    assert!(!bad.is_valid());
}

#[test]
fn p1_fast_bite_hint_and_hud_occlusion_pure_visual_classifier() {
    use crate::tasks::fishing::reel::{wait_for_bite_with_hint, BiteOutcome, WaitBiteConfig};
    use crate::tasks::fishing::vision::HudOcclusionKind;

    let vision = FishingVision::new().unwrap();
    let dialogue = DialogueDetector::new().unwrap();
    let stamina = StaminaVision::new().unwrap();

    // Part A: `detect_bite_with_hint` finds bite icon inside local 240x220 window AND
    // `wait_for_bite_with_hint` falls back to full BITE_SEARCH_ROI after 200 ms when bite is
    // outside the local hint window.
    let mut img_local = base_water_scene();
    draw_bite_icon(&mut img_local, 610, 250);
    let f_local = frame_from_bgr(1, Instant::now(), &img_local);
    let v_local = FrameView::new(&f_local).unwrap();
    assert!(
        vision
            .detect_bite_with_hint(&v_local, Some(RefPoint::new(630, 330)))
            .is_some(),
        "fast_bite local hint must detect bite icon above bobber"
    );
    assert!(
        vision
            .detect_bite_with_hint(&v_local, Some(RefPoint::new(260, 560)))
            .is_none(),
        "local hint far away from bite icon should miss locally until 200 ms full fallback"
    );

    let clock = Arc::new(MockClock::new());
    let input = TimedMockInput::new(Arc::clone(&clock));
    let frames = ResponsiveFrameSource::new(
        Arc::clone(&clock),
        Arc::clone(&input) as Arc<dyn InputController>,
        Box::new(move |seq, now, _| {
            let mut img = base_water_scene();
            draw_white_rod_icon(&mut img, ROD_ACTION_ACTIVE_ROI);
            draw_bite_icon(&mut img, 610, 250);
            frame_from_bgr(seq, now, &img)
        }),
    );
    let ctx = TaskContext::new(
        1,
        frames,
        Arc::clone(&input) as Arc<dyn InputController>,
        Arc::new(StopSignal::new()),
        Arc::clone(&clock) as Arc<dyn Clock>,
        Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
        None,
    );
    let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
    let out = wait_for_bite_with_hint(
        &ctx,
        &vision,
        &dialogue,
        &stamina,
        &mut guard,
        &WaitBiteConfig {
            timeout_ms: 1_000,
            poll_interval_ms: 40,
            ..Default::default()
        },
        Some(RefPoint::new(260, 560)), // deliberately far from (610, 250)
        None::<fn(&FrameView<'_>, Instant, Instant) -> bool>,
    )
    .unwrap();
    assert!(
        matches!(out, BiteOutcome::Bitten { .. }),
        "wait_for_bite_with_hint must catch distant bite via 200 ms full fallback, got {out:?}"
    );

    // Part B: Pure-visual `classify_hud_occlusion` distinguishes ModalDialog, IncomingCall,
    // MapOverlay, and Unknown without OCR.
    let mut modal_img = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [28, 30, 32]).unwrap();
    fill_rect(&mut modal_img, RefRect::new(400, 180, 480, 360), [215, 220, 228]);
    let f_modal = frame_from_bgr(2, Instant::now(), &modal_img);
    assert_eq!(
        vision.classify_hud_occlusion(&FrameView::new(&f_modal).unwrap()),
        HudOcclusionKind::ModalDialog
    );

    let mut call_img = base_water_scene();
    fill_rect(&mut call_img, RefRect::new(460, 60, 380, 110), [235, 238, 240]);
    fill_rect(&mut call_img, RefRect::new(720, 90, 44, 44), [40, 210, 50]); // green accept
    fill_rect(&mut call_img, RefRect::new(780, 90, 44, 44), [40, 45, 225]); // red decline
    let f_call = frame_from_bgr(3, Instant::now(), &call_img);
    assert_eq!(
        vision.classify_hud_occlusion(&FrameView::new(&f_call).unwrap()),
        HudOcclusionKind::IncomingCall
    );

    let map_img = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [145, 195, 225]).unwrap();
    let f_map = frame_from_bgr(4, Instant::now(), &map_img);
    assert_eq!(
        vision.classify_hud_occlusion(&FrameView::new(&f_map).unwrap()),
        HudOcclusionKind::MapOverlay
    );

    let f_water = frame_from_bgr(5, Instant::now(), &base_water_scene());
    assert_eq!(
        vision.classify_hud_occlusion(&FrameView::new(&f_water).unwrap()),
        HudOcclusionKind::Unknown
    );
}

#[test]
fn p1_is_clamped_early_exit_and_six_direction_micro_probing() {
    use crate::tasks::fishing::cast::FlickCancelReason;

    let vision = FishingVision::new().unwrap();
    let stamina = StaminaVision::new().unwrap();

    // Part A: `is_clamped` early exit — reticle stays frozen at (440, 320) despite large moves
    // toward (640, 320); must abort as `OutOfRangeRed` after 3 clamped moves instead of burning
    // all `max_steps = 12`.
    {
        let clock = Arc::new(MockClock::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        let frames = ResponsiveFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&input) as Arc<dyn InputController>,
            Box::new(move |seq, now, held| {
                let mut img = base_water_scene();
                if held.left_mouse {
                    draw_cast_reticle(&mut img, RefPoint::new(440, 320), true);
                } else {
                    draw_tool_tab(&mut img);
                    draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                }
                frame_from_bgr(seq, now, &img)
            }),
        );
        let ctx = TaskContext::new(
            1,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );
        let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
        let mut tracker = AdaptiveFlickTracker::new(CalibrationStore::memory_only());
        let mut cls = |_: &BgrImage, _: i32, _: i32| Ok(make_cls(ReticleClass::Miss));
        let out = flick_cast(
            &ctx,
            &vision,
            &stamina,
            &mut guard,
            &mut cls,
            &mut tracker,
            &FlickCastConfig {
                target: RefPoint::new(640, 320),
                max_steps: 12,
                timeout_ms: 4_000,
                initial_appear_wait_ms: 20,
                step_settle_ms: 20,
                cancel_pull_steps: 0,
                water_cancel_settle_ms: 40,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(
            matches!(
                out,
                FlickCastOutcome::Cancelled {
                    reason: FlickCancelReason::OutOfRangeRed,
                    steps,
                    ..
                } if steps == 3
            ),
            "is_clamped must abort early after 3 stalled large moves instead of 12 steps, got {out:?}"
        );
    }

    // Part B: 6-direction 16 px MicroProbing — reticle sits right on target (640, 320) as `Miss`,
    // while true `Solid` hitbox is shifted +16 px right at (656, 320). MicroProbing must nudge
    // to (656, 320) and release `CastReleased` instead of cancelling `OnTargetMiss`!
    {
        let clock = Arc::new(MockClock::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        let reticle_xy = Arc::new(Mutex::new((640.0_f64, 320.0_f64)));
        let r_obs = Arc::clone(&reticle_xy);
        input.set_observer(Box::new(move |rec, _| {
            if let RecordedInput::Action(InputAction::MoveRel3d { dx, dy }) = rec {
                let mut pos = r_obs.lock().unwrap();
                pos.0 += f64::from(*dx) / 3.2;
                pos.1 += f64::from(*dy) / 3.2;
            }
        }));
        let r_fr = Arc::clone(&reticle_xy);
        let frames = ResponsiveFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&input) as Arc<dyn InputController>,
            Box::new(move |seq, now, held| {
                let mut img = base_water_scene();
                if held.left_mouse {
                    let (rx, ry) = *r_fr.lock().unwrap();
                    let solid = (rx - 656.0).hypot(ry - 320.0) <= 6.0;
                    draw_cast_reticle(
                        &mut img,
                        RefPoint::new(rx.round() as u32, ry.round() as u32),
                        !solid,
                    );
                } else {
                    draw_tool_tab(&mut img);
                    draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                }
                frame_from_bgr(seq, now, &img)
            }),
        );
        let ctx = TaskContext::new(
            1,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );
        let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
        let mut tracker = AdaptiveFlickTracker::new(CalibrationStore::memory_only());
        let r_cls = Arc::clone(&reticle_xy);
        let mut cls = move |_: &BgrImage, _: i32, _: i32| {
            let (rx, ry) = *r_cls.lock().unwrap();
            if (rx - 656.0).hypot(ry - 320.0) <= 6.0 {
                Ok(make_cls(ReticleClass::Solid))
            } else {
                Ok(make_cls(ReticleClass::Miss))
            }
        };
        let out = flick_cast(
            &ctx,
            &vision,
            &stamina,
            &mut guard,
            &mut cls,
            &mut tracker,
            &FlickCastConfig {
                target: RefPoint::new(640, 320),
                tolerance_px: 28.0,
                max_steps: 8,
                initial_appear_wait_ms: 20,
                step_settle_ms: 20,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(
            matches!(out, FlickCastOutcome::CastReleased { steps, .. } if steps >= 1),
            "6-direction MicroProbing must locate offset Solid hitbox instead of OnTargetMiss, got {out:?}"
        );
    }

    // Part C (R4): Non-zero residual error (`dist = 5 px`, reticle hovering at 635, 320 when
    // targeting 640, 320 -> `dx != 0`) must still enter 6-direction MicroProbing after 2 near-target
    // Miss frames AND converge cleanly to `OnTargetMiss` (not `StepLimitReached`) if all 6 fail.
    {
        let clock = Arc::new(MockClock::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        let reticle_xy = Arc::new(Mutex::new((635.0_f64, 320.0_f64)));
        let r_obs = Arc::clone(&reticle_xy);
        input.set_observer(Box::new(move |rec, _| {
            if let RecordedInput::Action(InputAction::MoveRel3d { dx, dy }) = rec {
                let mut pos = r_obs.lock().unwrap();
                // Simulate slight quantization keeping the initial center step at (636, 320)
                // (4 px residual != 0), while allowing 16 px micro-probe hops to move freely.
                if dx.abs() <= 20 && dy.abs() <= 20 {
                    pos.0 = 636.0;
                    pos.1 = 320.0;
                } else {
                    pos.0 += f64::from(*dx) / 3.2;
                    pos.1 += f64::from(*dy) / 3.2;
                }
            }
        }));
        let r_fr = Arc::clone(&reticle_xy);
        let frames = ResponsiveFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&input) as Arc<dyn InputController>,
            Box::new(move |seq, now, held| {
                let mut img = base_water_scene();
                if held.left_mouse {
                    let (rx, ry) = *r_fr.lock().unwrap();
                    draw_cast_reticle(
                        &mut img,
                        RefPoint::new(rx.round() as u32, ry.round() as u32),
                        true,
                    );
                } else {
                    draw_tool_tab(&mut img);
                    draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                }
                frame_from_bgr(seq, now, &img)
            }),
        );
        let ctx = TaskContext::new(
            1,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );
        let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
        let mut tracker = AdaptiveFlickTracker::new(CalibrationStore::memory_only());
        let mut cls = |_: &BgrImage, _: i32, _: i32| Ok(make_cls(ReticleClass::Miss));
        let out = flick_cast(
            &ctx,
            &vision,
            &stamina,
            &mut guard,
            &mut cls,
            &mut tracker,
            &FlickCastConfig {
                target: RefPoint::new(640, 320),
                tolerance_px: 28.0,
                max_steps: 20,
                timeout_ms: 4_000,
                initial_appear_wait_ms: 20,
                step_settle_ms: 20,
                cancel_pull_steps: 0,
                water_cancel_settle_ms: 40,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(
            matches!(
                out,
                FlickCastOutcome::Cancelled {
                    reason: FlickCancelReason::OnTargetMiss,
                    steps,
                    ..
                } if steps >= 6 && steps < 20
            ),
            "residual near-target Miss must sweep all 6 micro-probes and cancel OnTargetMiss (not StepLimitReached), got {out:?}"
        );
    }
}

#[test]
fn p2_knock_sound_detector_and_audio_silence_early_retract_gate() {
    use crate::tasks::fishing::audio::{KnockAudioMonitor, KnockDetector, KnockGate};
    use crate::tasks::fishing::reel::{
        wait_for_bite_with_hint_and_audio, BiteOutcome, WaitBiteConfig,
    };

    // Part A: Pure-Rust `KnockDetector` detects a 48 kHz 3.8 kHz double-bounce knock (chunk-size
    // invariant), while rejecting low-frequency water splashes and ultra-short single clicks.
    let sr = 48_000u32;
    let total_samples = (sr as usize) * 2; // 2.0 s
    let make_bg = || -> Vec<f32> {
        let mut s = vec![0.0_f32; total_samples];
        for (i, v) in s.iter_mut().enumerate() {
            // Subtle deterministic low-level background ambience so MAD > 0.
            let t = (i as f32) / (sr as f32);
            *v = 0.0008 * (2.0 * std::f32::consts::PI * 320.0 * t).sin()
                + 0.0003 * (2.0 * std::f32::consts::PI * 3_100.0 * t).sin();
        }
        s
    };

    // 1. Valid double-bounce hook knock at t = 1.20 s (primary pulse + bounce +8 ms, total ~15 ms).
    let mut knock_pcm = make_bg();
    let knock_start = (sr as usize) * 12 / 10;
    for i in 0..((sr as usize) * 25 / 1000) {
        let ms = (i as f32) * 1000.0 / (sr as f32);
        let env1 = (-((ms - 2.0) / 3.2).powi(2)).exp();
        let env2 = 0.72 * (-((ms - 10.5) / 3.5).powi(2)).exp();
        let carrier = (2.0 * std::f32::consts::PI * 3_800.0 * (i as f32) / (sr as f32)).sin();
        knock_pcm[knock_start + i] += 0.25 * (env1 + env2) * carrier;
    }

    let mut det_whole = KnockDetector::new(sr).unwrap();
    let ev_whole = det_whole.feed(&knock_pcm);
    assert!(
        !ev_whole.is_empty(),
        "double-bounce 3.8 kHz hook knock must be detected"
    );

    // Chunk-size invariance: feeding in 240-sample (5 ms) chunks yields identical event indices.
    let mut det_stream = KnockDetector::new(sr).unwrap();
    let mut ev_stream = Vec::new();
    for chunk in knock_pcm.chunks(240) {
        ev_stream.extend(det_stream.feed(chunk));
    }
    assert_eq!(
        ev_whole, ev_stream,
        "KnockDetector must be chunk-size invariant across lookahead windows"
    );

    // 2. Low-frequency landing splash (450 Hz) MUST be rejected (< 30% high-band fraction).
    let mut splash_pcm = make_bg();
    for i in 0..((sr as usize) * 30 / 1000) {
        let carrier = (2.0 * std::f32::consts::PI * 450.0 * (i as f32) / (sr as f32)).sin();
        splash_pcm[knock_start + i] += 0.30 * carrier;
    }
    let mut det_splash = KnockDetector::new(sr).unwrap();
    assert!(
        det_splash.feed(&splash_pcm).is_empty(),
        "low-frequency splash must be rejected by band fraction gate"
    );

    // 3. Single ultra-short 2 ms click (no bounce, < 8 ms duration) MUST be rejected by shape check.
    let mut click_pcm = make_bg();
    for i in 0..((sr as usize) * 2 / 1000) {
        let carrier = (2.0 * std::f32::consts::PI * 3_800.0 * (i as f32) / (sr as f32)).sin();
        click_pcm[knock_start + i] += 0.30 * carrier;
    }
    let mut det_click = KnockDetector::new(sr).unwrap();
    assert!(
        det_click.feed(&click_pcm).is_empty(),
        "single 2 ms ambient click without bounce must be rejected by shape check"
    );

    // 3b. R2/F1: Non-finite / extreme PCM samples (`NaN`, `INFINITY`, `1e9`) must be sanitized
    // and never poison the rolling MAD baseline or suppress a subsequent real hook knock.
    let mut poisoned_pcm = vec![f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1e9, -1e9];
    poisoned_pcm.extend_from_slice(&knock_pcm);
    let mut det_poison = KnockDetector::new(sr).unwrap();
    let ev_poison = det_poison.feed(&poisoned_pcm);
    assert!(
        !ev_poison.is_empty(),
        "NaN/Inf/extreme samples must be sanitized without poisoning MAD baseline"
    );

    // 4. Verify cross-platform PCM stereo-to-mono downmix helper (`f32`, `i16`, `i24`, `i32`).
    let mut stereo_f32_bytes = Vec::new();
    for &(l, r) in &[(0.5_f32, -0.5_f32), (0.6_f32, 0.2_f32)] {
        stereo_f32_bytes.extend_from_slice(&l.to_le_bytes());
        stereo_f32_bytes.extend_from_slice(&r.to_le_bytes());
    }
    let mut mono_out = Vec::new();
    let rms_f32 = crate::tasks::fishing::audio::mix_pcm_to_mono_f32(
        &stereo_f32_bytes,
        2,
        32,
        true,
        &mut mono_out,
    );
    assert_eq!(mono_out.len(), 2);
    assert!(mono_out[0].abs() < 1e-6 && (mono_out[1] - 0.4).abs() < 1e-5);
    assert!(rms_f32 > 0.25);

    let mut stereo_i16_bytes = Vec::new();
    for &(l, r) in &[(16384_i16, 16384_i16), (-16384_i16, -16384_i16)] {
        stereo_i16_bytes.extend_from_slice(&l.to_le_bytes());
        stereo_i16_bytes.extend_from_slice(&r.to_le_bytes());
    }
    let rms_i16 = crate::tasks::fishing::audio::mix_pcm_to_mono_f32(
        &stereo_i16_bytes,
        2,
        16,
        false,
        &mut mono_out,
    );
    assert!((rms_i16 - 0.5).abs() < 0.01);

    // R3: 24-bit signed integer PCM (3 bytes/sample, little-endian) -> ±0.5 mono.
    let mut stereo_i24_bytes = Vec::new();
    for &(l, r) in &[(4_194_304_i32, 4_194_304_i32), (-4_194_304_i32, -4_194_304_i32)] {
        stereo_i24_bytes.extend_from_slice(&l.to_le_bytes()[..3]);
        stereo_i24_bytes.extend_from_slice(&r.to_le_bytes()[..3]);
    }
    let rms_i24 = crate::tasks::fishing::audio::mix_pcm_to_mono_f32(
        &stereo_i24_bytes,
        2,
        24,
        false,
        &mut mono_out,
    );
    assert_eq!(mono_out.len(), 2);
    assert!((mono_out[0] - 0.5).abs() < 1e-4 && (mono_out[1] + 0.5).abs() < 1e-4);
    assert!((rms_i24 - 0.5).abs() < 1e-3);

    // R3: 32-bit signed integer PCM -> ±0.5 mono.
    let mut stereo_i32_bytes = Vec::new();
    for &(l, r) in &[
        (1_073_741_824_i32, 1_073_741_824_i32),
        (-1_073_741_824_i32, -1_073_741_824_i32),
    ] {
        stereo_i32_bytes.extend_from_slice(&l.to_le_bytes());
        stereo_i32_bytes.extend_from_slice(&r.to_le_bytes());
    }
    let rms_i32 = crate::tasks::fishing::audio::mix_pcm_to_mono_f32(
        &stereo_i32_bytes,
        2,
        32,
        false,
        &mut mono_out,
    );
    assert_eq!(mono_out.len(), 2);
    assert!((mono_out[0] - 0.5).abs() < 1e-4 && (mono_out[1] + 0.5).abs() < 1e-4);
    assert!((rms_i32 - 0.5).abs() < 1e-3);

    // Part B: `wait_for_bite_with_hint_and_audio` early-retracts on silence when audible & 0 knocks,
    // holds when >= 1 knock occurred, and falls back transparently to pure vision when muted/unavailable.
    let vision = FishingVision::new().unwrap();
    let dialogue = DialogueDetector::new().unwrap();
    let stamina = StaminaVision::new().unwrap();

    // B1: Live audible background audio + 0 knocks -> early retract at ~8.9 s (< 20 s timeout).
    {
        let clock = Arc::new(MockClock::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        let retracted_flag = Arc::new(Mutex::new(false));
        let rf_obs = Arc::clone(&retracted_flag);
        input.set_observer(Box::new(move |rec, _| {
            if let RecordedInput::SetHeldDiff {
                left_change: Some(true),
                ..
            } = rec
            {
                *rf_obs.lock().unwrap() = true;
            }
        }));
        let gate = Arc::new(KnockAudioMonitor::for_testing(8.0, 0.9));
        let gate_fr = Arc::clone(&gate);
        let rf_fr = Arc::clone(&retracted_flag);
        let frames = ResponsiveFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&input) as Arc<dyn InputController>,
            Box::new(move |seq, now, _| {
                // Continuous live ambient audio keeps signal fresh throughout the cast.
                gate_fr.note_signal(now);
                let mut img = base_water_scene();
                if *rf_fr.lock().unwrap() {
                    draw_tool_tab(&mut img);
                    draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                } else {
                    draw_white_rod_icon(&mut img, ROD_ACTION_ACTIVE_ROI);
                }
                frame_from_bgr(seq, now, &img)
            }),
        );
        let ctx = TaskContext::new(
            1,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );
        let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
        let t0 = clock.now();
        gate.note_signal(t0);
        gate.begin_cast(t0);
        assert!(gate.available(t0));

        let out = wait_for_bite_with_hint_and_audio(
            &ctx,
            &vision,
            &dialogue,
            &stamina,
            &mut guard,
            &WaitBiteConfig {
                timeout_ms: 20_000,
                poll_interval_ms: 250,
                ..Default::default()
            },
            Some(RefPoint::new(640, 360)),
            Some(gate.as_ref()),
            None::<fn(&FrameView<'_>, Instant, Instant) -> bool>,
        )
        .unwrap();
        let elapsed_ms = clock.now().saturating_duration_since(t0).as_millis();
        assert!(
            matches!(out, BiteOutcome::Escaped { retracted: true }),
            "silence past 8.0 s must early-retract as Escaped, got {out:?}"
        );
        assert!(
            elapsed_ms >= 8_900 && elapsed_ms < 14_000,
            "audio silence gate should retract near 8.9 s instead of 20 s timeout (got {elapsed_ms} ms)"
        );
    }

    // B2: Muted before cast OR muted mid-cast (> 3.0 s without live signal) reports
    // `available(now) == false` and falls back to full pure-vision wait without false early-retract.
    {
        let t0 = Instant::now();
        let gate_muted = KnockAudioMonitor::for_testing(8.0, 0.9);
        gate_muted.begin_cast(t0);
        assert!(
            !gate_muted.available(t0),
            "muted gate without observed audio signal must report available(now) == false"
        );

        let gate_mid_mute = KnockAudioMonitor::for_testing(8.0, 0.9);
        gate_mid_mute.note_signal(t0);
        gate_mid_mute.begin_cast(t0);
        assert!(gate_mid_mute.available(t0 + Duration::from_secs(2)));
        assert!(
            !gate_mid_mute.available(t0 + Duration::from_secs(4)),
            "R2: muting audio mid-cast (> 3.0 s stale signal) must fall back to pure vision"
        );

        // With a recorded knock after splash window, `knocks() == 1` prevents silence early retract.
        let gate_knocked = KnockAudioMonitor::for_testing(8.0, 0.9);
        gate_knocked.note_signal(t0);
        gate_knocked.begin_cast(t0);
        gate_knocked.note_knock(t0 + Duration::from_millis(500)); // inside 0.9 s splash -> ignored
        assert_eq!(gate_knocked.knocks(), 0);
        gate_knocked.note_knock(t0 + Duration::from_millis(2_000)); // valid knock
        assert_eq!(gate_knocked.knocks(), 1);

        // Live wait_for_bite_with_hint_and_audio with mid-cast mute (signal stops at t0) must NOT
        // early-retract at 8.9 s; it must wait until the full 11.5 s vision timeout.
        let clock = Arc::new(MockClock::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        let frames = ResponsiveFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&input) as Arc<dyn InputController>,
            Box::new(move |seq, now, _| {
                let mut img = base_water_scene();
                draw_white_rod_icon(&mut img, ROD_ACTION_ACTIVE_ROI);
                frame_from_bgr(seq, now, &img)
            }),
        );
        let ctx = TaskContext::new(
            1,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );
        let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), clock.now());
        let gate_stale = KnockAudioMonitor::for_testing(8.0, 0.9);
        let start = clock.now();
        gate_stale.note_signal(start);
        gate_stale.begin_cast(start);

        let out = wait_for_bite_with_hint_and_audio(
            &ctx,
            &vision,
            &dialogue,
            &stamina,
            &mut guard,
            &WaitBiteConfig {
                timeout_ms: 11_500,
                poll_interval_ms: 250,
                ..Default::default()
            },
            Some(RefPoint::new(640, 360)),
            Some(&gate_stale),
            None::<fn(&FrameView<'_>, Instant, Instant) -> bool>,
        )
        .unwrap();
        let elapsed_ms = clock.now().saturating_duration_since(start).as_millis();
        assert!(
            matches!(out, BiteOutcome::TimedOut { .. }),
            "mid-cast mute must fall back to pure-vision TimedOut instead of early Escaped, got {out:?}"
        );
        assert!(
            elapsed_ms >= 11_500,
            "mid-cast mute must wait full pure-vision timeout (got {elapsed_ms} ms)"
        );
    }
}

#[test]
fn p2_r1_proactive_eat_skips_silently_pre_press_and_fails_closed_on_post_press_dialogue() {
    use crate::tasks::fishing::auto_eat::{try_proactive_eat_portable_food, ProactiveEatOutcome};

    let vision = FishingVision::new().unwrap();
    let dialogue = Arc::new(DialogueDetector::new().unwrap());
    let stamina = Arc::new(StaminaVision::new().unwrap());

    // Subcase A: Pre-press precondition miss (no `[Z]` keycap visible on idle HUD) -> silent
    // `Ok(ProactiveEatOutcome::Skipped)`, ZERO `[Z]` presses, ZERO `[F]` presses, ZERO diag PNGs.
    {
        let tmp = make_temp_dir("p2_r1_proactive_skip");
        let clock = Arc::new(MockClock::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        let frames = ResponsiveFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&input) as Arc<dyn InputController>,
            Box::new(move |seq, now, _| {
                let mut img = base_water_scene();
                draw_tool_tab(&mut img);
                draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                frame_from_bgr(seq, now, &img)
            }),
        );
        let diag = Arc::new(DiagnosticWriter::with_defaults(tmp.0.clone()));
        let ctx = TaskContext::new(
            1,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::clone(&diag),
            None,
        );
        let pre_emit = FishingPreEmitGuard::new(
            Arc::clone(&dialogue),
            Arc::clone(&stamina),
            StaminaGuardPolicy::default(),
        );
        pre_emit.register_on(&ctx);
        let mut stop_guard = FishingStopGuard::new(
            FishingStopPolicy {
                auto_eat: true,
                save_safety_diagnostics: true,
                ..Default::default()
            },
            clock.now(),
        )
        .with_pre_emit_guard(Arc::clone(&pre_emit));
        let f0 = ctx.latest_frame().unwrap();
        let out = try_proactive_eat_portable_food(
            &ctx,
            &vision,
            &dialogue,
            &stamina,
            &mut stop_guard,
            &pre_emit,
            &AutoEatConfig::default(),
            &f0,
            3,
        )
        .expect("pre-press precondition miss must return Ok(Skipped), never SafetyStop");
        assert!(matches!(
            out,
            ProactiveEatOutcome::Skipped {
                reason: "z_key_not_visible"
            }
        ));
        let recs = input.inner.recorded();
        assert!(!recs.iter().any(|r| matches!(
            r,
            RecordedInput::Action(InputAction::KeyDown(LogicalKey::QuickFood | LogicalKey::Interact))
        )));
        assert_eq!(stop_guard.stats().auto_eats, 0);
        drop(ctx);
        drop(diag);
        let pngs = std::fs::read_dir(&tmp.0)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.path().extension().is_some_and(|x| x == "png"))
            .count();
        assert_eq!(pngs, 0, "silent pre-press skip must write 0 diagnostic PNGs");
    }

    // Subcase B: Post-press unexpected dialogue after `[Z]` -> strictly fail-closed
    // `Err(SafetyStop("stamina_eat_blocked"))`, ZERO blind `[F]` presses!
    {
        let tmp = make_temp_dir("p2_r1_proactive_post_press_dialogue");
        let clock = Arc::new(MockClock::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        let z_pressed = Arc::new(AtomicBool::new(false));
        let z_obs = Arc::clone(&z_pressed);
        input.set_observer(Box::new(move |rec, _| {
            if matches!(
                rec,
                RecordedInput::Action(InputAction::KeyDown(LogicalKey::QuickFood))
            ) {
                z_obs.store(true, Ordering::SeqCst);
            }
        }));
        let z_fr = Arc::clone(&z_pressed);
        let frames = ResponsiveFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&input) as Arc<dyn InputController>,
            Box::new(move |seq, now, _| {
                let mut img = base_water_scene();
                draw_tool_tab(&mut img);
                draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                draw_food_equipped(&mut img);
                if z_fr.load(Ordering::SeqCst) {
                    draw_dialogue(&mut img, SynthDialogue::Teardrop);
                }
                frame_from_bgr(seq, now, &img)
            }),
        );
        let diag = Arc::new(DiagnosticWriter::with_defaults(tmp.0.clone()));
        let ctx = TaskContext::new(
            1,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::clone(&diag),
            None,
        );
        let pre_emit = FishingPreEmitGuard::new(
            Arc::clone(&dialogue),
            Arc::clone(&stamina),
            StaminaGuardPolicy::default(),
        );
        pre_emit.register_on(&ctx);
        let mut stop_guard = FishingStopGuard::new(
            FishingStopPolicy {
                auto_eat: true,
                save_safety_diagnostics: true,
                ..Default::default()
            },
            clock.now(),
        )
        .with_pre_emit_guard(Arc::clone(&pre_emit));
        let f0 = ctx.latest_frame().unwrap();
        let err = try_proactive_eat_portable_food(
            &ctx,
            &vision,
            &dialogue,
            &stamina,
            &mut stop_guard,
            &pre_emit,
            &AutoEatConfig {
                poll_interval_ms: 40,
                settle_timeout_ms: 800,
                ..Default::default()
            },
            &f0,
            2,
        )
        .expect_err("post-press unexpected dialogue must fail closed as SafetyStop");
        assert!(
            matches!(err, RuntimeError::SafetyStop { ref code, .. } if code == "stamina_eat_blocked"),
            "expected SafetyStop(stamina_eat_blocked), got {err:?}"
        );
        let recs = input.inner.recorded();
        assert_eq!(
            recs.iter()
                .filter(|r| matches!(
                    r,
                    RecordedInput::Action(InputAction::KeyDown(LogicalKey::QuickFood))
                ))
                .count(),
            1
        );
        assert!(
            !recs.iter().any(|r| matches!(
                r,
                RecordedInput::Action(InputAction::KeyDown(LogicalKey::Interact))
            )),
            "post-press dialogue must NEVER emit blind F"
        );
    }

    // Subcase C: Clean proactive eat (`[Z]` pressed, HUD settles cleanly) -> `Ok(Eaten)` and
    // increments `stop_guard.stats().auto_eats` without touching passive `AutoEatTracker`.
    {
        let clock = Arc::new(MockClock::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        let frames = ResponsiveFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&input) as Arc<dyn InputController>,
            Box::new(move |seq, now, _| {
                let mut img = base_water_scene();
                draw_tool_tab(&mut img);
                draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                draw_food_equipped(&mut img);
                frame_from_bgr(seq, now, &img)
            }),
        );
        let ctx = TaskContext::new(
            1,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );
        let pre_emit = FishingPreEmitGuard::new(
            Arc::clone(&dialogue),
            Arc::clone(&stamina),
            StaminaGuardPolicy::default(),
        );
        pre_emit.register_on(&ctx);
        let mut stop_guard = FishingStopGuard::new(
            FishingStopPolicy {
                auto_eat: true,
                save_safety_diagnostics: false,
                ..Default::default()
            },
            clock.now(),
        )
        .with_pre_emit_guard(Arc::clone(&pre_emit));
        let f0 = ctx.latest_frame().unwrap();
        let out = try_proactive_eat_portable_food(
            &ctx,
            &vision,
            &dialogue,
            &stamina,
            &mut stop_guard,
            &pre_emit,
            &AutoEatConfig {
                poll_interval_ms: 40,
                settle_timeout_ms: 800,
                ..Default::default()
            },
            &f0,
            4,
        )
        .expect("clean proactive eat must succeed");
        assert!(matches!(out, ProactiveEatOutcome::Eaten { .. }));
        assert_eq!(stop_guard.stats().auto_eats, 1);
    }
}

#[test]
fn p2_zero_ocr_proactive_low_stamina_digit_silhouette_matcher() {
    let stamina = StaminaVision::new().unwrap();

    // Helper: draw one or more canonical 12x16 orange digits inside `HUNGER_ZERO_ROI`.
    let draw_orange_digit = |img: &mut BgrImage, x0: u32, y0: u32, rows: &[&str; 16]| {
        for (dy, row) in rows.iter().enumerate() {
            for (dx, b) in row.bytes().enumerate() {
                if b == b'#' {
                    // Bright orange in BGR (`h ≈ 12, s ≈ 220, v ≈ 240`).
                    img.set_pixel(x0 + dx as u32, y0 + dy as u32, [30, 125, 242]);
                }
            }
        }
    };

    const DIGIT_3: [&str; 16] = [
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
    ];
    const DIGIT_8: [&str; 16] = [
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
    ];
    const DIGIT_1: [&str; 16] = [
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
    ];

    // 1. Standalone low-stamina digit '3' -> detected as Some(3).
    let mut img_3 = base_water_scene();
    draw_orange_digit(
        &mut img_3,
        HUNGER_ZERO_ROI.x + 12,
        HUNGER_ZERO_ROI.y + 8,
        &DIGIT_3,
    );
    let f3 = frame_from_bgr(1, Instant::now(), &img_3);
    assert_eq!(
        stamina.detect_low_stamina_digit(&FrameView::new(&f3).unwrap()),
        Some(3)
    );

    // 2. Standalone digit '8' (> 5) -> MUST return None.
    let mut img_8 = base_water_scene();
    draw_orange_digit(
        &mut img_8,
        HUNGER_ZERO_ROI.x + 12,
        HUNGER_ZERO_ROI.y + 8,
        &DIGIT_8,
    );
    let f8 = frame_from_bgr(2, Instant::now(), &img_8);
    assert_eq!(
        stamina.detect_low_stamina_digit(&FrameView::new(&f8).unwrap()),
        None
    );

    // 3. Multi-digit "13" (two adjacent orange digits within 7 px) -> MUST return None!
    let mut img_13 = base_water_scene();
    draw_orange_digit(
        &mut img_13,
        HUNGER_ZERO_ROI.x + 4,
        HUNGER_ZERO_ROI.y + 8,
        &DIGIT_1,
    );
    draw_orange_digit(
        &mut img_13,
        HUNGER_ZERO_ROI.x + 18,
        HUNGER_ZERO_ROI.y + 8,
        &DIGIT_3,
    );
    let f13 = frame_from_bgr(3, Instant::now(), &img_13);
    assert_eq!(
        stamina.detect_low_stamina_digit(&FrameView::new(&f13).unwrap()),
        None,
        "multi-digit stamina '13' must be rejected by horizontal neighbor guard"
    );
}

#[test]
fn reticle_multi_peak_probe_recovers_past_vetoed_distractor_and_fast_warm_tophat() {
    use crate::tasks::fishing::cast::probe_cast_reticle;
    use crate::vision::cv::{match_template_gray_ncc_top_k, GrayImage};

    // 1. `match_template_gray_ncc_top_k` discovers multiple spatially distinct peaks even when
    //    one distractor peak has a slightly higher ZNCC score than the true target.
    let mut hay = vec![10u8; 160 * 120];
    let mut tpl_data = vec![0u8; 12 * 12];
    for y in 2..10 {
        for x in 2..10 {
            if x == 2 || x == 9 || y == 2 || y == 9 {
                tpl_data[y * 12 + x] = 240;
            }
        }
    }
    let tpl = GrayImage::new(12, 12, tpl_data.clone()).unwrap();
    // Exact copy at (20, 20) (score ~1.0) and slightly noisy copy at (100, 60) (score ~0.85).
    for y in 0..12 {
        for x in 0..12 {
            hay[(20 + y) * 160 + (20 + x)] = tpl_data[y * 12 + x];
            let noisy = tpl_data[y * 12 + x].saturating_sub(if (x + y) % 3 == 0 { 40 } else { 0 });
            hay[(60 + y) * 160 + (100 + x)] = noisy;
        }
    }
    let hay_img = GrayImage::new(160, 120, hay).unwrap();
    let top_k = match_template_gray_ncc_top_k(
        &hay_img,
        RefRect::new(0, 0, 160, 120),
        &tpl,
        0.55,
        4,
        16,
    )
    .unwrap();
    assert_eq!(top_k.len(), 2, "top-k matcher must find both spatially separated peaks");
    assert_eq!((top_k[0].x, top_k[0].y), (20, 20));
    assert_eq!((top_k[1].x, top_k[1].y), (100, 60));

    // 2. `probe_cast_reticle` evaluates multiple white-bobber coarse peaks: when peak #1 at
    //    `(320, 260)` is a bright distractor vetoed as `ReticleClass::None` (conf 0.96), peak #2
    //    at `(720, 340)` (real solid reticle) is still discovered instead of returning `None`!
    let vision = FishingVision::new().unwrap();
    let mut img = base_water_scene();
    draw_cast_reticle(&mut img, RefPoint::new(320, 260), false); // bright distractor
    draw_cast_reticle(&mut img, RefPoint::new(720, 340), false); // real bobber reticle
    let frame = frame_from_bgr(1, Instant::now(), &img);
    let view = FrameView::new(&frame).unwrap();
    let mut cls = |_: &BgrImage, cx: i32, cy: i32| {
        if (cx - 320).abs() <= 40 && (cy - 260).abs() <= 40 {
            Ok(ReticleClassification {
                label: ReticleClass::None,
                confidence: 0.96,
                probs: [0.96, 0.02, 0.01, 0.01],
            })
        } else if (cx - 720).abs() <= 40 && (cy - 340).abs() <= 40 {
            Ok(make_cls(ReticleClass::Solid))
        } else {
            Ok(make_cls(ReticleClass::None))
        }
    };
    let probe = probe_cast_reticle(
        &vision,
        &view,
        None,
        RefPoint::new(640, 360),
        &mut cls,
    )
    .unwrap();
    assert!(
        probe.from_white_template,
        "multi-peak probe must recover the real white reticle past a vetoed distractor"
    );
    let center = probe.detected_center.expect("must return real reticle center");
    assert!(
        center.x.abs_diff(720) <= 24 && center.y.abs_diff(340) <= 24,
        "expected real reticle near (720, 340), got {center:?}"
    );
    assert!(probe.best_tpl_score >= 0.56);
    assert!(probe.best_tpl_xy.is_some());
}

#[test]
fn batch1_reticle_template_scan_avoids_duplicate_full_frame_and_stays_fast() {
    use crate::tasks::fishing::vision::ReticleTemplateMatch;

    let vision = FishingVision::new().unwrap();
    let mut img = base_water_scene();
    draw_cast_reticle(&mut img, RefPoint::new(720, 340), false);
    let frame = frame_from_bgr(1, Instant::now(), &img);
    let view = FrameView::new(&frame).unwrap();

    // 1. When hint is far from the real reticle, local ROI scan misses and internally runs
    //    the full-frame fallback, setting `searched_full_frame = true` so callers do NOT repeat
    //    a second full-frame `whiteness_highpass` + template scan.
    let scan_far_hint = vision.detect_cast_reticle_template_candidates(
        &view,
        Some(RefPoint::new(200, 200)),
        None,
    );
    assert!(scan_far_hint.searched_full_frame);
    assert!(
        scan_far_hint.matches.iter().any(|m| {
            let c = match m {
                ReticleTemplateMatch::Confirmed(h) => h.center,
                ReticleTemplateMatch::BrightWaterPeak(peak) => peak.center,
            };
            c.x.abs_diff(720) <= 24 && c.y.abs_diff(340) <= 24
        }),
        "far-hint fallback must locate real reticle near (720, 340), got {:?}",
        scan_far_hint.matches
    );

    // 2. When hint directly hits the reticle, local scan succeeds without full-frame fallback.
    let scan_near_hint = vision.detect_cast_reticle_template_candidates(
        &view,
        Some(RefPoint::new(720, 340)),
        None,
    );
    assert!(
        !scan_near_hint.searched_full_frame,
        "local hint hit must not trigger full-frame scan"
    );
    assert!(!scan_near_hint.matches.is_empty());

    // 3. Full-frame scan without hint sets `searched_full_frame = true` and stays well within
    //    the R5 release latency budget (only measure & assert under release optimizations so
    //    Debug `cargo test --workspace` emits zero unused-variable warnings).
    #[cfg(debug_assertions)]
    {
        let scan_full = vision.detect_cast_reticle_template_candidates(&view, None, None);
        assert!(scan_full.searched_full_frame);
        assert!(!scan_full.matches.is_empty());
    }
    #[cfg(not(debug_assertions))]
    {
        let mut best_ms = u128::MAX;
        for _ in 0..2 {
            let t0 = Instant::now();
            let scan_full = vision.detect_cast_reticle_template_candidates(&view, None, None);
            best_ms = best_ms.min(t0.elapsed().as_millis());
            assert!(scan_full.searched_full_frame);
            assert!(!scan_full.matches.is_empty());
        }
        assert!(
            best_ms <= 100,
            "full-frame reticle template scan best of 2 took {best_ms} ms in release (expected <= 100 ms)"
        );
    }
}

#[test]
fn batch2_r3_red_reticle_pure_geometry_handles_pink_peach_ood_and_rejects_clutter() {
    use crate::tasks::fishing::cast::{
        effective_reticle_label, is_reticle_solid_lock, is_trustworthy_red_probe,
        probe_cast_reticle,
    };

    let vision = FishingVision::new().unwrap();

    // 1. Reproduce real Windows `478_1.png`: pink-peach sunset water RGB(227,185,161)
    //    (BGR 161,185,227 -> H=11, S=74, V=227) and salmon-orange hollow dashed red reticle
    //    68x48 at (630, 218) with BGR(98,128,230) (H=7, S=146, V=230) + center 4-corner mark.
    let draw_salmon_red_reticle = |img: &mut BgrImage, cx: i32, cy: i32, skip_q3: bool, draw_center: bool| {
        let salmon = [98u8, 128u8, 230u8];
        // Outer dashed ellipse: rx = 31, ry = 21 (outer bbox ~68x48).
        for step in 0..72 {
            if skip_q3 && (54..72).contains(&step) {
                continue;
            }
            if (step % 6) >= 4 {
                continue; // 12 dashes around the perimeter
            }
            let th = (step as f64) * std::f64::consts::TAU / 72.0;
            let px = (f64::from(cx) + 31.0 * th.cos()).round() as i32;
            let py = (f64::from(cy) + 21.0 * th.sin()).round() as i32;
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let x = px + dx;
                    let y = py + dy;
                    if x >= 0 && x < REF_WIDTH as i32 && y >= 0 && y < REF_HEIGHT as i32 {
                        img.set_pixel(x as u32, y as u32, salmon);
                    }
                }
            }
        }
        if draw_center {
            // Solid center 4-corner diamond (~110 px inside r_norm <= 0.34, clean hollow moat).
            for dy in -6_i32..=6 {
                for dx in -7_i32..=7 {
                    if (dx.abs() * 6 + dy.abs() * 7) <= 42 {
                        let x = cx + dx;
                        let y = cy + dy;
                        if x >= 0 && x < REF_WIDTH as i32 && y >= 0 && y < REF_HEIGHT as i32 {
                            img.set_pixel(x as u32, y as u32, salmon);
                        }
                    }
                }
            }
        }
    };

    let mut img = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [161, 185, 227]).unwrap();
    draw_salmon_red_reticle(&mut img, 630, 218, false, true);
    let frame = frame_from_bgr(1, Instant::now(), &img);
    let view = FrameView::new(&frame).unwrap();

    let detailed = vision.detect_red_cast_reticle_candidates_detailed(&view, None);
    assert!(
        !detailed.is_empty(),
        "salmon-orange red reticle on pink-peach sunset water must be detected"
    );
    let top = detailed[0];
    assert!(
        top.center.x.abs_diff(630) <= 6 && top.center.y.abs_diff(218) <= 6,
        "expected red reticle near (630, 218), got {:?}",
        top.center
    );
    assert!(
        top.strong_geometry,
        "real hollow red reticle with 4 quadrants, hollow moat, and center mark must set strong_geometry=true"
    );

    // Exact `478_1.png` OOD classifier output: `[none=0.923, miss=0.008, solid=0.006, red=0.063]`.
    let mut ood_cls = |_: &BgrImage, _: i32, _: i32| {
        Ok(ReticleClassification {
            label: ReticleClass::None,
            confidence: 0.923,
            probs: [0.923, 0.008, 0.006, 0.063],
        })
    };
    let probe = probe_cast_reticle(&vision, &view, None, RefPoint::new(640, 360), &mut ood_cls)
        .unwrap();
    assert!(probe.ood_red_override);
    assert_eq!(effective_reticle_label(&probe, 0.72), ReticleClass::Red);
    assert!(is_trustworthy_red_probe(&probe, 0.70));
    assert!(!is_reticle_solid_lock(&probe, 0.72));
    assert!(probe.detected_center.is_some());

    // Condition 1 guard: if `reticle_cls` believes it is a white bobber (`P(Miss)+P(Solid) >= 0.45`),
    // pure-geometry Red override must NOT fire.
    let mut white_cls = |_: &BgrImage, _: i32, _: i32| {
        Ok(ReticleClassification {
            label: ReticleClass::Miss,
            confidence: 0.40,
            probs: [0.10, 0.40, 0.30, 0.20],
        })
    };
    let probe_white_veto =
        probe_cast_reticle(&vision, &view, None, RefPoint::new(640, 360), &mut white_cls).unwrap();
    assert!(!probe_white_veto.ood_red_override);
    assert_ne!(effective_reticle_label(&probe_white_veto, 0.72), ReticleClass::Red);

    // 2. Partial arc missing a quadrant -> MUST NOT set `strong_geometry = true` and MUST NOT
    //    bypass OOD `reticle_cls = None`.
    let mut img_arc = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [161, 185, 227]).unwrap();
    draw_salmon_red_reticle(&mut img_arc, 630, 218, true, true);
    let f_arc = frame_from_bgr(2, Instant::now(), &img_arc);
    let v_arc = FrameView::new(&f_arc).unwrap();
    let arc_cands = vision.detect_red_cast_reticle_candidates_detailed(&v_arc, None);
    assert!(
        arc_cands.iter().all(|c| !c.strong_geometry),
        "3-quadrant partial red arc must never pass 4-quadrant strong_geometry: {arc_cands:?}"
    );
    let probe_arc =
        probe_cast_reticle(&vision, &v_arc, None, RefPoint::new(640, 360), &mut ood_cls).unwrap();
    assert!(!probe_arc.ood_red_override);
    assert_eq!(effective_reticle_label(&probe_arc, 0.72), ReticleClass::None);

    // 3. Solid red buoy (`68x48` filled) -> completely rejected (no strong_geometry, no OOD Red).
    let mut img_buoy = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [161, 185, 227]).unwrap();
    for y in (218 - 24)..=(218 + 24) {
        for x in (630 - 34)..=(630 + 34) {
            let nx = (x as f64 - 630.0) / 34.0;
            let ny = (y as f64 - 218.0) / 24.0;
            if nx * nx + ny * ny <= 1.0 {
                img_buoy.set_pixel(x as u32, y as u32, [98, 128, 230]);
            }
        }
    }
    let f_buoy = frame_from_bgr(3, Instant::now(), &img_buoy);
    let v_buoy = FrameView::new(&f_buoy).unwrap();
    assert!(vision
        .detect_red_cast_reticle_candidates_detailed(&v_buoy, None)
        .is_empty());
}

#[test]
fn batch2_r1_r2_bright_water_bobber_modulation_and_two_frame_solid_confirm() {
    use crate::tasks::fishing::cast::{
        effective_reticle_label, flick_cast, is_reticle_solid_lock, probe_cast_reticle,
        requires_two_frame_solid_confirm, FlickCancelReason, FlickCastOutcome,
    };
    use crate::tasks::fishing::vision::{ReticleTemplateKind, ReticleTemplateMatch};

    let vision = FishingVision::new().unwrap();
    let bobber_hit = load_template_gray_bytes(include_bytes!(
        "../../../../assets/templates/fishing/cast_bobber_hit.png"
    ))
    .unwrap();
    let bobber_miss = load_template_gray_bytes(include_bytes!(
        "../../../../assets/templates/fishing/cast_bobber_miss.png"
    ))
    .unwrap();

    // Helper: stamp optional dark fish shadow under water, then white bobber + optional elliptical
    // ring onto bright pink-peach water RGB(227, 185, 161) -> BGR(161, 185, 227)
    // (`ring_map bg_med ~= 201`, so `c_thr ~= 24.25 < 28`).
    let make_bright_water_scene = |cx: u32, cy: u32, mode: u8, with_dark_fish: bool| -> BgrImage {
        // mode: 0 = solid white ring, 1 = dashed ring with soft bright halo bleed, 2 = bobber only (no ring)
        let bg = [161u8, 185u8, 227u8];
        let mut img = BgrImage::filled(REF_WIDTH, REF_HEIGHT, bg).unwrap();
        if with_dark_fish {
            // Realistic dark fish shadow submerged inside `0.72 R` (slightly offset toward the
            // lower-right half of the ring, crossing >= 18/72 inner `0.72 R` angles just like a
            // real target fish in quick_tol/tolerance_px).
            let fcx = cx as i32 + 12;
            let fcy = (cy + 14) as i32;
            for y in (fcy - 14)..=(fcy + 14) {
                for x in (fcx - 36)..=(fcx + 36) {
                    let nx = (x - fcx) as f64 / 36.0;
                    let ny = (y - fcy) as f64 / 14.0;
                    if nx * nx + ny * ny <= 1.0
                        && x >= 0
                        && x < REF_WIDTH as i32
                        && y >= 0
                        && y < REF_HEIGHT as i32
                    {
                        img.set_pixel(x as u32, y as u32, [105, 128, 138]);
                    }
                }
            }
        }
        let tpl = if mode == 0 { &bobber_hit } else { &bobber_miss };
        let bw = tpl.width();
        let bh = tpl.height();
        let x0 = cx.saturating_sub(bw / 2);
        let y0 = cy.saturating_sub(bh / 2);
        for dy in 0..bh {
            for dx in 0..bw {
                let g = tpl.pixel(dx, dy).unwrap_or(0);
                if g >= 90 {
                    // Pure white bobber stroke rendered ON TOP of water / fish shadow.
                    let blend = (f64::from(g) / 255.0).clamp(0.0, 1.0);
                    let cur = img.pixel(x0 + dx, y0 + dy).unwrap_or(bg);
                    let b = (f64::from(cur[0]) + blend * (255.0 - f64::from(cur[0]))).round() as u8;
                    let gr = (f64::from(cur[1]) + blend * (255.0 - f64::from(cur[1]))).round() as u8;
                    let r = (f64::from(cur[2]) + blend * (255.0 - f64::from(cur[2]))).round() as u8;
                    img.set_pixel(x0 + dx, y0 + dy, [b, gr, r]);
                }
            }
        }
        if mode != 2 {
            let rcy = cy + 8;
            let rx = 58.0_f64;
            let ry = rx * 0.64;
            for deg in 0..360 {
                let th = (deg as f64).to_radians();
                let in_dash = (deg % 36) < 18;
                let px_color = match mode {
                    0 => [248u8, 248u8, 250u8], // uniform solid white ring (`ring_map ~= 248`, c ~= 47)
                    _ => {
                        if in_dash {
                            [252u8, 252u8, 255u8] // bright dash (`ring_map ~= 252`, c ~= 51)
                        } else {
                            // Soft inter-dash halo (`ring_map ~= 227`, c ~= 26 >= c_thr=24.25!)
                            // that would fool cov/tr without the 72-angle modulation guard.
                            [200u8, 212u8, 234u8]
                        }
                    }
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

    let mut ood_none_cls = |_: &BgrImage, _: i32, _: i32| {
        Ok(ReticleClassification {
            label: ReticleClass::None,
            confidence: 0.95,
            probs: [0.95, 0.02, 0.02, 0.01],
        })
    };

    // Case A: Real solid white ring on bright pink-peach water -> `Confirmed(Hit)` with
    // `relaxed_bright_water = true`, OOD fallback accepted, and requires 2-frame confirm!
    let img_solid = make_bright_water_scene(640, 320, 0, false);
    let f_solid = frame_from_bgr(1, Instant::now(), &img_solid);
    let v_solid = FrameView::new(&f_solid).unwrap();
    let m_solid = vision
        .detect_cast_reticle_template_detailed(&v_solid, None, None)
        .expect("bright-water solid white bobber must match");
    match m_solid {
        ReticleTemplateMatch::Confirmed(hit) => {
            assert_eq!(hit.kind, ReticleTemplateKind::Hit);
            assert!(hit.relaxed_bright_water, "pink-peach water must set relaxed_bright_water=true");
        }
        other => panic!("expected Confirmed(Hit) on bright-water solid ring, got {other:?}"),
    }
    let probe_solid = probe_cast_reticle(
        &vision,
        &v_solid,
        None,
        RefPoint::new(640, 328),
        &mut ood_none_cls,
    )
    .unwrap();
    assert!(probe_solid.ood_white_override);
    assert_eq!(effective_reticle_label(&probe_solid, 0.72), ReticleClass::Solid);
    assert!(is_reticle_solid_lock(&probe_solid, 0.72));
    assert!(requires_two_frame_solid_confirm(&probe_solid, 0.72));

    // Case B: Dashed ring with soft inter-dash halo on bright water -> 72-angle modulation check
    // downgrades to `Miss` (`is_solid == false`) so it NEVER false-releases!
    let img_halo_dash = make_bright_water_scene(640, 320, 1, false);
    let f_halo = frame_from_bgr(2, Instant::now(), &img_halo_dash);
    let v_halo = FrameView::new(&f_halo).unwrap();
    let m_halo = vision
        .detect_cast_reticle_template_detailed(&v_halo, None, None)
        .expect("bright-water dashed bobber with halo must still be detected");
    match m_halo {
        ReticleTemplateMatch::Confirmed(hit) => {
            assert_eq!(
                hit.kind,
                ReticleTemplateKind::Miss,
                "dashed ring with bright-water halo must be downgraded to Miss by 72-angle modulation guard (hit={hit:?})"
            );
            assert!(hit.relaxed_bright_water);
        }
        other => panic!("expected Confirmed(Miss) for halo-dashed ring, got {other:?}"),
    }

    // Case C (R1 hard invariant): Bobber peak WITHOUT elliptical ring (`BrightWaterPeak`) MUST
    // NEVER bypass `reticle_cls == None`!
    let img_no_ring = make_bright_water_scene(640, 320, 2, false);
    let f_no_ring = frame_from_bgr(3, Instant::now(), &img_no_ring);
    let v_no_ring = FrameView::new(&f_no_ring).unwrap();
    assert!(matches!(
        vision.detect_cast_reticle_template_detailed(&v_no_ring, None, None),
        Some(ReticleTemplateMatch::BrightWaterPeak(_))
    ));
    let probe_no_ring = probe_cast_reticle(
        &vision,
        &v_no_ring,
        None,
        RefPoint::new(640, 328),
        &mut ood_none_cls,
    )
    .unwrap();
    assert!(!probe_no_ring.ood_white_override);
    assert!(probe_no_ring.detected_center.is_none());
    assert_eq!(effective_reticle_label(&probe_no_ring, 0.72), ReticleClass::None);

    // Case D (R2 2-frame non-AI `Solid` confirmation in `flick_cast`):
    // 1st sequence: 1 frame of bright-water Solid followed by Miss frames -> MUST NOT release on frame 1!
    // 2nd sequence: 2 consecutive frames of bright-water Solid -> MUST release on frame 2!
    let run_seq = |solid_frames: usize| -> FlickCastOutcome {
        let clock = Arc::new(MockClock::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        let solid_bgr = img_solid.clone();
        let miss_bgr = img_halo_dash.clone();
        let mut idle_bgr = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [161, 185, 227]).unwrap();
        draw_tool_tab(&mut idle_bgr);
        let aim_polls = Arc::new(Mutex::new(0usize));
        let ap_clone = Arc::clone(&aim_polls);
        let frames = ResponsiveFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&input) as Arc<dyn InputController>,
            Box::new(move |seq, now, held| {
                let img = if !held.left_mouse {
                    &idle_bgr
                } else {
                    let mut ap = ap_clone.lock().unwrap();
                    *ap += 1;
                    if *ap <= solid_frames {
                        &solid_bgr
                    } else {
                        &miss_bgr
                    }
                };
                frame_from_bgr(seq, now, img)
            }),
        );
        let ctx = TaskContext::new(
            1,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );
        let stamina = StaminaVision::new().unwrap();
        let mut guard = FishingStopGuard::new(
            FishingStopPolicy {
                save_safety_diagnostics: false,
                ..Default::default()
            },
            clock.now(),
        );
        let mut tracker = AdaptiveFlickTracker::new(CalibrationStore::memory_only());
        let cfg = FlickCastConfig {
            target: RefPoint::new(640, 328),
            tolerance_px: 36.0,
            max_steps: 2,
            timeout_ms: 2000,
            initial_appear_wait_ms: 10,
            step_settle_ms: 10,
            cancel_pull_steps: 0,
            cancel_settle_ms: 10,
            water_cancel_settle_ms: 10,
            retract_timeout_ms: 50,
            ..Default::default()
        };
        let mut ood_cls = |_: &BgrImage, _: i32, _: i32| {
            Ok(ReticleClassification {
                label: ReticleClass::None,
                confidence: 0.95,
                probs: [0.95, 0.02, 0.02, 0.01],
            })
        };
        flick_cast(
            &ctx,
            &vision,
            &stamina,
            &mut guard,
            &mut ood_cls,
            &mut tracker,
            &cfg,
        )
        .unwrap()
    };

    let one_frame_out = run_seq(1);
    assert!(
        matches!(
            one_frame_out,
            FlickCastOutcome::Cancelled {
                reason: FlickCancelReason::StepLimitReached | FlickCancelReason::OnTargetMiss,
                ..
            }
        ),
        "single frame of bright-water OOD Solid must NOT release cast, got {one_frame_out:?}"
    );
    let two_frame_out = run_seq(2);
    assert!(
        matches!(two_frame_out, FlickCastOutcome::CastReleased { .. }),
        "2 consecutive frames of bright-water OOD Solid must release cast, got {two_frame_out:?}"
    );

    // Case E (Required #1): Bright-water `Solid` ring OVER a dark fish shadow inside `0.72 R`
    // MUST stay `Hit` (crest_c uses unified `bg_med`, not local `0.72 R`), whereas a halo-dashed
    // ring over the same dark fish shadow STILL downgrades to `Miss`!
    let img_solid_fish = make_bright_water_scene(640, 320, 0, true);
    let f_sf = frame_from_bgr(4, Instant::now(), &img_solid_fish);
    let v_sf = FrameView::new(&f_sf).unwrap();
    match vision.detect_cast_reticle_template_detailed(&v_sf, None, None) {
        Some(ReticleTemplateMatch::Confirmed(hit)) => {
            assert_eq!(
                hit.kind,
                ReticleTemplateKind::Hit,
                "bright-water solid ring over dark fish shadow must NOT be downgraded to Miss (hit={hit:?})"
            );
            assert!(hit.relaxed_bright_water);
        }
        other => panic!("expected Confirmed(Hit) over dark fish shadow, got {other:?}"),
    }
    let img_halo_fish = make_bright_water_scene(640, 320, 1, true);
    let f_hf = frame_from_bgr(5, Instant::now(), &img_halo_fish);
    let v_hf = FrameView::new(&f_hf).unwrap();
    match vision.detect_cast_reticle_template_detailed(&v_hf, None, None) {
        Some(ReticleTemplateMatch::Confirmed(hit)) => {
            assert_eq!(
                hit.kind,
                ReticleTemplateKind::Miss,
                "halo-dashed ring over dark fish shadow must STILL downgrade to Miss (hit={hit:?})"
            );
        }
        other => panic!("expected Confirmed(Miss) for halo-dashed ring over fish, got {other:?}"),
    }

    // Case F (Follow-up #3): Dark/normal water `Confirmed(Hit)` is STILL strictly vetoed by
    // `reticle_cls == None (0.85)`, and on a bright frame with BOTH white + strong-geometry red
    // under OOD `None`, `ood_red_override` takes precedence over `ood_white_override`.
    let mut dark_img = base_water_scene();
    draw_cast_reticle(&mut dark_img, RefPoint::new(640, 320), false);
    let f_dark = frame_from_bgr(6, Instant::now(), &dark_img);
    let v_dark = FrameView::new(&f_dark).unwrap();
    let probe_dark = probe_cast_reticle(
        &vision,
        &v_dark,
        None,
        RefPoint::new(640, 320),
        &mut ood_none_cls,
    )
    .unwrap();
    assert!(!probe_dark.ood_white_override);
    assert_eq!(effective_reticle_label(&probe_dark, 0.72), ReticleClass::None);

    let mut both_img = img_solid.clone();
    // Stamp salmon-orange hollow red reticle at (260, 220) away from the white bobber at (640, 320).
    let salmon = [98u8, 128u8, 230u8];
    for step in 0..72 {
        if (step % 6) >= 4 {
            continue;
        }
        let th = (step as f64) * std::f64::consts::TAU / 72.0;
        let px = (260.0 + 31.0 * th.cos()).round() as i32;
        let py = (220.0 + 21.0 * th.sin()).round() as i32;
        for dy in -1..=1 {
            for dx in -1..=1 {
                both_img.set_pixel((px + dx) as u32, (py + dy) as u32, salmon);
            }
        }
    }
    for dy in -6_i32..=6 {
        for dx in -7_i32..=7 {
            if (dx.abs() * 6 + dy.abs() * 7) <= 42 {
                both_img.set_pixel((260 + dx) as u32, (220 + dy) as u32, salmon);
            }
        }
    }
    let f_both = frame_from_bgr(7, Instant::now(), &both_img);
    let v_both = FrameView::new(&f_both).unwrap();
    let probe_both = probe_cast_reticle(
        &vision,
        &v_both,
        None,
        RefPoint::new(640, 328),
        &mut ood_none_cls,
    )
    .unwrap();
    assert!(probe_both.ood_red_override);
    assert!(!probe_both.ood_white_override);
    assert_eq!(effective_reticle_label(&probe_both, 0.72), ReticleClass::Red);

    // R3 (off-target hint): When `hint` misses locally (`(1050, 550)`) and falls back to full-frame
    // white scan hitting `(640, 320)`, the red scan MUST NOT stay trapped inside the stale hint
    // ROI — it must still detect the real Red reticle at `(260, 220)` over OOD bright-water white!
    let probe_both_off_hint = probe_cast_reticle(
        &vision,
        &v_both,
        Some(RefPoint::new(1050, 550)),
        RefPoint::new(1050, 550),
        &mut ood_none_cls,
    )
    .unwrap();
    assert!(
        probe_both_off_hint.ood_red_override,
        "off-target hint falling back to full-frame white MUST still detect full-frame Red reticle"
    );
    assert!(!probe_both_off_hint.ood_white_override);
    assert_eq!(
        effective_reticle_label(&probe_both_off_hint, 0.72),
        ReticleClass::Red
    );

    // Case G (Required #2): Two bright-water OOD `Solid` frames jumping `32 px > 18 px` inside the
    // tolerance circle MUST NOT chain into a 2-frame release!
    {
        let clock = Arc::new(MockClock::new());
        let input = TimedMockInput::new(Arc::clone(&clock));
        let solid_left = make_bright_water_scene(624, 320, 0, false);
        let solid_right = make_bright_water_scene(656, 320, 0, false);
        let miss_bgr = img_halo_dash.clone();
        let mut idle_bgr = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [161, 185, 227]).unwrap();
        draw_tool_tab(&mut idle_bgr);
        let aim_polls = Arc::new(Mutex::new(0usize));
        let ap_clone = Arc::clone(&aim_polls);
        let frames = ResponsiveFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&input) as Arc<dyn InputController>,
            Box::new(move |seq, now, held| {
                let img = if !held.left_mouse {
                    &idle_bgr
                } else {
                    let mut ap = ap_clone.lock().unwrap();
                    *ap += 1;
                    match *ap {
                        1 => &solid_left,
                        2 => &solid_right, // 32 px jump > 18 px spatial gate!
                        _ => &miss_bgr,
                    }
                };
                frame_from_bgr(seq, now, img)
            }),
        );
        let ctx = TaskContext::new(
            1,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );
        let stamina = StaminaVision::new().unwrap();
        let mut guard = FishingStopGuard::new(
            FishingStopPolicy {
                save_safety_diagnostics: false,
                ..Default::default()
            },
            clock.now(),
        );
        let mut tracker = AdaptiveFlickTracker::new(CalibrationStore::memory_only());
        let cfg = FlickCastConfig {
            target: RefPoint::new(640, 328),
            tolerance_px: 40.0,
            max_steps: 2,
            timeout_ms: 2000,
            initial_appear_wait_ms: 10,
            step_settle_ms: 10,
            cancel_pull_steps: 0,
            cancel_settle_ms: 10,
            water_cancel_settle_ms: 10,
            retract_timeout_ms: 50,
            ..Default::default()
        };
        let mut ood_cls = |_: &BgrImage, _: i32, _: i32| {
            Ok(ReticleClassification {
                label: ReticleClass::None,
                confidence: 0.95,
                probs: [0.95, 0.02, 0.02, 0.01],
            })
        };
        let jump_out = flick_cast(
            &ctx,
            &vision,
            &stamina,
            &mut guard,
            &mut ood_cls,
            &mut tracker,
            &cfg,
        )
        .unwrap();
        assert!(
            matches!(jump_out, FlickCastOutcome::Cancelled { .. }),
            "bright-water Solid jumping 32 px (> 18 px) between frame 1 and 2 must NOT release, got {jump_out:?}"
        );
    }
}

#[test]
fn batch3_f2_cold_start_client_width_keeps_resolution_independent_prior() {
    use crate::tasks::fishing::calibration::{CalibrationConfidence, DEFAULT_PX_PER_MICKEY};

    // Live Windows 2560x1440 telemetry measured ~2.3 mickeys/720p_px (resolution-independent
    // Unity 3D Raw Input), so `set_cold_start_client_width` keeps `DEFAULT_PX_PER_MICKEY`
    // (3.2 mickeys/720p_px -> 2.5 damped) instead of 2x overshooting.
    for width in [1280u32, 2560, 3840] {
        let mut tracker = AdaptiveFlickTracker::new(CalibrationStore::memory_only());
        tracker.set_cold_start_client_width(width);
        assert!((tracker.working().x.px_per_mickey - DEFAULT_PX_PER_MICKEY).abs() < 1e-6);
        assert!((tracker.working().y.px_per_mickey - DEFAULT_PX_PER_MICKEY).abs() < 1e-6);
        assert_eq!(tracker.working().x.confidence, CalibrationConfidence::Cold);
    }

    // Confirmed axis is never modified.
    let mut cal = FlickCalibration::default();
    cal.x.px_per_mickey = 0.25;
    cal.x.ema_px_per_mickey = 0.25;
    cal.x.sample_count = 4;
    cal.x.confidence = CalibrationConfidence::Confirmed;
    let mut t_mixed = AdaptiveFlickTracker::with_calibration(cal, CalibrationStore::memory_only());
    t_mixed.set_cold_start_client_width(2560);
    assert!((t_mixed.working().x.px_per_mickey - 0.25).abs() < 1e-6);
}

#[test]
fn live_fix_bright_water_dashed_miss_ring_is_detected_without_false_solid() {
    use crate::tasks::fishing::cast::{
        effective_reticle_label, is_reticle_solid_lock, probe_cast_reticle,
    };
    use crate::tasks::fishing::vision::{ReticleTemplateKind, ReticleTemplateMatch};

    let vision = FishingVision::new().unwrap();
    let bobber_miss = load_template_gray_bytes(include_bytes!(
        "../../../../assets/templates/fishing/cast_bobber_miss.png"
    ))
    .unwrap();

    // Exact pink-peach sunset water measured in `476_1.png`: RGB(231, 181, 154) -> BGR(154, 181, 231)
    // (`bg_med ~= 201.5`, `c_thr ~= 24.1`, `mean_c_floor ~= 16.9`).
    // Draw a realistic dashed `Miss` ring where ONLY 35% of angles are crisp white dashes
    // (`BGR(236, 247, 250)`, contrast `~44`) and 65% are pure empty pink-peach water (`contrast = 0`),
    // so overall 72-angle `mean_c ~= 15.0 < 16.9`!
    let bg = [154u8, 181u8, 231u8];
    let mut img = BgrImage::filled(REF_WIDTH, REF_HEIGHT, bg).unwrap();
    let cx = 830u32;
    let cy = 357u32;
    let bw = bobber_miss.width();
    let bh = bobber_miss.height();
    let x0 = cx.saturating_sub(bw / 2);
    let y0 = cy.saturating_sub(bh / 2);
    for dy in 0..bh {
        for dx in 0..bw {
            let g = bobber_miss.pixel(dx, dy).unwrap_or(0);
            if g >= 90 {
                let blend = (f64::from(g) / 255.0).clamp(0.0, 1.0);
                let b = (f64::from(bg[0]) + blend * (255.0 - f64::from(bg[0]))).round() as u8;
                let gr = (f64::from(bg[1]) + blend * (255.0 - f64::from(bg[1]))).round() as u8;
                let r = (f64::from(bg[2]) + blend * (255.0 - f64::from(bg[2]))).round() as u8;
                img.set_pixel(x0 + dx, y0 + dy, [b, gr, r]);
            }
        }
    }
    let rcy = cy + 8;
    let rx = 59.0_f64;
    let ry = 42.0_f64;
    for deg in 0..360 {
        // 12 short dashes (12 deg white, 18 deg empty water -> ~35-40% coverage).
        if (deg % 30) >= 11 {
            continue;
        }
        let th = (deg as f64).to_radians();
        for dr in -1..=1 {
            let x = (f64::from(cx) + (rx + f64::from(dr)) * th.cos()).round() as i32;
            let y = (f64::from(rcy) + (ry + f64::from(dr) * 0.71) * th.sin()).round() as i32;
            if x >= 0 && x < REF_WIDTH as i32 && y >= 0 && y < REF_HEIGHT as i32 {
                img.set_pixel(x as u32, y as u32, [236, 247, 250]);
            }
        }
    }

    let frame = frame_from_bgr(1, Instant::now(), &img);
    let view = FrameView::new(&frame).unwrap();
    let matched = vision
        .detect_cast_reticle_template_detailed(&view, None, None)
        .expect("bright-water dashed Miss reticle must be detected");
    match matched {
        ReticleTemplateMatch::Confirmed(hit) => {
            assert_eq!(
                hit.kind,
                ReticleTemplateKind::Miss,
                "bright-water dashed ring must be classified strictly as Miss (never Solid), got {hit:?}"
            );
            assert!(hit.relaxed_bright_water);
            assert!(hit.center.x.abs_diff(830) <= 6 && hit.center.y.abs_diff(365) <= 6);
        }
        other => panic!("expected Confirmed(Miss) on bright-water dashed ring, got {other:?}"),
    }

    // Under OOD `reticle_cls = none (0.98)`, `probe_cast_reticle` must recover it as `Miss` so
    // the aiming servo tracks & steers it onto the target fish (instead of `reticle_none`!).
    let mut ood_none = |_: &BgrImage, _: i32, _: i32| {
        Ok(ReticleClassification {
            label: ReticleClass::None,
            confidence: 0.98,
            probs: [0.98, 0.01, 0.005, 0.005],
        })
    };
    let probe =
        probe_cast_reticle(&vision, &view, None, RefPoint::new(830, 365), &mut ood_none).unwrap();
    assert!(probe.ood_white_override);
    assert!(probe.from_white_template);
    assert_eq!(effective_reticle_label(&probe, 0.72), ReticleClass::Miss);
    assert!(!is_reticle_solid_lock(&probe, 0.72));

    // Local hint fast path under OOD bright-water tracking: when `hint` matches the confirmed
    // bright-water dashed bobber, `probe_cast_reticle` skips full-frame white/red cascade and
    // returns `Miss` quickly without re-scanning unrelated far-away corners.
    let mut cls_calls = 0usize;
    let mut ood_none_counted = |_: &BgrImage, _: i32, _: i32| {
        cls_calls += 1;
        Ok(ReticleClassification {
            label: ReticleClass::None,
            confidence: 0.98,
            probs: [0.98, 0.01, 0.005, 0.005],
        })
    };
    let probe_hint = probe_cast_reticle(
        &vision,
        &view,
        Some(RefPoint::new(830, 365)),
        RefPoint::new(830, 365),
        &mut ood_none_counted,
    )
    .unwrap();
    assert!(probe_hint.ood_white_override);
    assert_eq!(effective_reticle_label(&probe_hint, 0.72), ReticleClass::Miss);
    assert!(
        cls_calls <= 3,
        "hinted bright-water OOD tracking should not cascade into full-frame scans, cls_calls={cls_calls}"
    );
}

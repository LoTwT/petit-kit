//! Comprehensive offline responsive-mock state-machine tests for Stage 2 PR-6 shared fishing core.
//!
//! Strictly zero `.onnx` weights, zero real sleep (`MockClock`), zero external absolute paths,
//! and 100% deterministic across macOS and Windows.

use crate::game::{LogicalKey, RefPoint, RefRect, REF_HEIGHT, REF_WIDTH};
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
    ensure_fishing_rod_equipped, pitch_to_top_down, reset_active_rod, PitchConfig, RodEquipConfig,
    RodEquipOutcome,
};
use crate::tasks::fishing::vision::{
    DialogueDetector, FishingVision, StaminaVision, ARROW_ROI, BUBBLE_INTERIOR_ROI, DOTS_ROI,
    FOOD_SLOT_ROI, HUNGER_ZERO_ROI, LOW_STAMINA_TOAST_ROI, QUOTE_ROI, ROD_ACTION_ACTIVE_ROI,
    ROD_ACTION_ROI, TOOL_TAB_ROI,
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
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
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

fn draw_empty_food_slot(img: &mut BgrImage) {
    let assets = FishingTestAssets::shared();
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
        assert_eq!(
            out,
            FlickCastOutcome::Cancelled {
                reason: FlickCancelReason::OutOfRangeRed,
                on_red: true,
                steps: 0,
            }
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
    let reel_cfg = ReelConfig {
        initial_lift_ms: 0,
        poll_interval_ms: 22,
        red_trigger_frames: 2,
        red_cooldown_ms: 45,
        red_clear_confirm_frames: 2,
        ..Default::default()
    };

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
        let _permit = pre_emit.allow_dialogue_dismiss();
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
        let err = default_guard
            .check_stamina(&ctx, &stamina, &f_pill, &FrameView::new(&f_pill).unwrap())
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

    let gold_coastal_json = r#"{"target_quality": "gold_only", "max_duration_min": 30}"#;
    let coastal_cfg: CoastalFishingConfig = serde_json::from_str(gold_coastal_json).unwrap();
    assert_eq!(coastal_cfg.target_quality, TargetFishQuality::GoldOnly);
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
                    }
                }
                Phase::Caught => {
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
            initial_lift_ms: 0,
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

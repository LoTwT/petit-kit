use super::*;
use crate::game::{ClientPoint, LogicalKey, REF_HEIGHT, REF_WIDTH};
use crate::platform::{
    decode_png_to_bgr24, Clock, Frame, FrameSource, HdrStatus, HeldInputs, InputAction,
    InputController, MockClock, MockInputController, PlatformError, RecordedInput, WindowState,
};
use crate::runtime::engine::ensure_cooking_has_no_models;
use crate::runtime::{
    default_task_runner, AppConfig, AssetPaths, DiagnosticWriter, Engine, EngineBackend,
    EngineError, EnginePhase, LogRing, PreflightResult, PreparedRun, RuntimeError, StopReason,
    StopSignal, TaskContext, DEFAULT_LOG_RING_CAPACITY,
};
use crate::tasks::cooking::vision::{
    CookMaxQuality, BACKPACK_TOAST_ROI, COOK_START_BTN_ROI, HQ_CANCEL_FALLBACK,
    HQ_CONFIRM_FALLBACK, SAFE_CONTINUE_CLICK, SLOT_PATCH_RADIUS, SLOT_SWATCH_BLUE_BGR,
    SLOT_SWATCH_GOLD_BGR, SLOT_SWATCH_NORMAL_BGR, SLOT_SWATCH_PURPLE_BGR,
};
use crate::tasks::TaskConfig;
use crate::vision::cv::{
    bgr_pixel_to_gray, load_template_bgr_bytes, load_template_rgba_bytes, BgrImage, RgbaTemplate,
};
use crate::vision::onnx_pool::TaskModels;
use crate::vision::probe_metrics::verify_uid_mask_zeroed;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const TPL_START_BTN: &[u8] =
    include_bytes!("../../../../assets/templates/cooking/cook_start_btn.png");
const TPL_INSUFFICIENT_BTN: &[u8] =
    include_bytes!("../../../../assets/templates/cooking/cook_insufficient_btn.png");
const TPL_HQ_TITLE: &[u8] =
    include_bytes!("../../../../assets/templates/cooking/cook_hq_title.png");
const TPL_HQ_CANCEL: &[u8] =
    include_bytes!("../../../../assets/templates/cooking/cook_hq_cancel.png");
const TPL_SKIP_ESC: &[u8] =
    include_bytes!("../../../../assets/templates/cooking/cook_skip_esc.png");
const TPL_SKIP_ICON: &[u8] =
    include_bytes!("../../../../assets/templates/cooking/cook_skip_icon.png");
const TPL_REWARD_TITLE: &[u8] =
    include_bytes!("../../../../assets/templates/cooking/cook_reward_title.png");
const TPL_REWARD_CONTINUE: &[u8] =
    include_bytes!("../../../../assets/templates/cooking/cook_reward_continue.png");

const SWATCH_NORMAL: [u8; 3] = [
    SLOT_SWATCH_NORMAL_BGR[0] as u8,
    SLOT_SWATCH_NORMAL_BGR[1] as u8,
    SLOT_SWATCH_NORMAL_BGR[2] as u8,
];
const SWATCH_BLUE: [u8; 3] = [
    SLOT_SWATCH_BLUE_BGR[0] as u8,
    SLOT_SWATCH_BLUE_BGR[1] as u8,
    SLOT_SWATCH_BLUE_BGR[2] as u8,
];
const SWATCH_PURPLE: [u8; 3] = [
    SLOT_SWATCH_PURPLE_BGR[0] as u8,
    SLOT_SWATCH_PURPLE_BGR[1] as u8,
    SLOT_SWATCH_PURPLE_BGR[2] as u8,
];
const SWATCH_GOLD: [u8; 3] = [
    SLOT_SWATCH_GOLD_BGR[0] as u8,
    SLOT_SWATCH_GOLD_BGR[1] as u8,
    SLOT_SWATCH_GOLD_BGR[2] as u8,
];
const SWATCH_UNKNOWN: [u8; 3] = [40, 210, 40]; // bright green -> unrecognized rarity

struct TempDirGuard(PathBuf);
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn make_temp_dir(tag: &str) -> TempDirGuard {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir = std::env::temp_dir().join(format!(
        "petit_cooking_fsm_{tag}_{}_{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).expect("create temp test dir");
    TempDirGuard(dir)
}

/// Shared decoded template assets for fast deterministic synthetic frame synthesis.
struct SynthAssets {
    start_btn: BgrImage,
    insufficient_btn: BgrImage,
    hq_title: BgrImage,
    hq_cancel: BgrImage,
    skip_esc: RgbaTemplate,
    skip_icon: RgbaTemplate,
    reward_title: BgrImage,
    reward_continue: BgrImage,
    bag_full_gray: Vec<u8>,
    bag_full_w: u32,
    bag_full_h: u32,
}

impl SynthAssets {
    fn shared() -> Arc<Self> {
        static SHARED: OnceLock<Arc<SynthAssets>> = OnceLock::new();
        Arc::clone(SHARED.get_or_init(|| Arc::new(Self::load())))
    }

    fn load() -> Self {
        let bag_full_w = 120u32;
        let bag_full_h = 32u32;
        let mut bag_full_gray = vec![0u8; (bag_full_w * bag_full_h) as usize];
        for y in 0..bag_full_h {
            for x in 0..bag_full_w {
                // High-contrast checkerboard/bar pattern guaranteed to pass std >= 15 & range >= 40.
                let v = if ((x / 6) + (y / 4)) % 2 == 0 {
                    230u8
                } else {
                    35u8
                };
                bag_full_gray[(y * bag_full_w + x) as usize] = v;
            }
        }
        Self {
            start_btn: load_template_bgr_bytes(TPL_START_BTN).unwrap(),
            insufficient_btn: load_template_bgr_bytes(TPL_INSUFFICIENT_BTN).unwrap(),
            hq_title: load_template_bgr_bytes(TPL_HQ_TITLE).unwrap(),
            hq_cancel: load_template_bgr_bytes(TPL_HQ_CANCEL).unwrap(),
            skip_esc: load_template_rgba_bytes(TPL_SKIP_ESC).unwrap(),
            skip_icon: load_template_rgba_bytes(TPL_SKIP_ICON).unwrap(),
            reward_title: load_template_bgr_bytes(TPL_REWARD_TITLE).unwrap(),
            reward_continue: load_template_bgr_bytes(TPL_REWARD_CONTINUE).unwrap(),
            bag_full_gray,
            bag_full_w,
            bag_full_h,
        }
    }

    fn write_bag_full_template_to(&self, templates_dir: &Path) {
        let dir = templates_dir.join("cooking");
        fs::create_dir_all(&dir).unwrap();
        let file = fs::File::create(dir.join("cook_bag_full.png")).unwrap();
        let mut enc = png::Encoder::new(std::io::BufWriter::new(file), self.bag_full_w, self.bag_full_h);
        enc.set_color(png::ColorType::Grayscale);
        enc.set_depth(png::BitDepth::Eight);
        let mut writer = enc.write_header().unwrap();
        writer.write_image_data(&self.bag_full_gray).unwrap();
        writer.finish().unwrap();
    }
}

fn paste_bgr(dst: &mut BgrImage, src: &BgrImage, px: u32, py: u32) {
    for y in 0..src.height() {
        for x in 0..src.width() {
            if let Some(c) = src.pixel(x, y) {
                dst.set_pixel(px + x, py + y, c);
            }
        }
    }
}

fn paste_rgba(dst: &mut BgrImage, tpl: &RgbaTemplate, px: u32, py: u32) {
    let w = tpl.width();
    for y in 0..tpl.height() {
        for x in 0..w {
            if tpl.mask[(y * w + x) as usize] != 0 {
                dst.set_pixel(px + x, py + y, tpl.bgr.pixel(x, y).unwrap());
            }
        }
    }
}

fn draw_slot(img: &mut BgrImage, cx: i32, cy: i32, bg_bgr: [u8; 3]) {
    for dy in -SLOT_PATCH_RADIUS..=SLOT_PATCH_RADIUS {
        for dx in -SLOT_PATCH_RADIUS..=SLOT_PATCH_RADIUS {
            let dist = f64::from(dx).hypot(f64::from(dy));
            let px = (cx + dx) as u32;
            let py = (cy + dy) as u32;
            if (31.5..=35.5).contains(&dist) {
                img.set_pixel(px, py, [225, 240, 245]);
            } else if dist < 31.5 {
                img.set_pixel(px, py, bg_bgr);
            }
        }
    }
}

fn paint_rect(img: &mut BgrImage, x0: u32, y0: u32, x1: u32, y1: u32, bgr: [u8; 3]) {
    for y in y0..y1 {
        for x in x0..x1 {
            img.set_pixel(x, y, bgr);
        }
    }
}

fn draw_hq_bands(img: &mut BgrImage) {
    paint_rect(img, 230, 130, 1050, 180, [61, 65, 67]);
    paint_rect(img, 240, 180, 1040, 545, [212, 234, 236]);
    paint_rect(img, 425, 560, 630, 615, [42, 46, 53]);
    paint_rect(img, 650, 560, 855, 615, [42, 46, 53]);
}

fn render_menu_base(
    img: &mut BgrImage,
    assets: &SynthAssets,
    button: MenuButtonState,
    slots: &[(u32, [u8; 3])],
) {
    match button {
        MenuButtonState::Active => {
            paste_bgr(img, &assets.start_btn, 1052, 647);
        }
        MenuButtonState::Dimmed => {
            // Darkened yellow (~55% brightness) -> enabled=false, dimmed()=true.
            let mut dim = assets.start_btn.clone();
            for y in 0..dim.height() {
                for x in 0..dim.width() {
                    let p = dim.pixel(x, y).unwrap();
                    dim.set_pixel(
                        x,
                        y,
                        [
                            ((u16::from(p[0]) * 55) / 100) as u8,
                            ((u16::from(p[1]) * 55) / 100) as u8,
                            ((u16::from(p[2]) * 55) / 100) as u8,
                        ],
                    );
                }
            }
            paste_bgr(img, &dim, 1052, 647);
        }
        MenuButtonState::DisabledGray => {
            let mut gray = assets.start_btn.clone();
            for y in 0..gray.height() {
                for x in 0..gray.width() {
                    let p = gray.pixel(x, y).unwrap();
                    let g = bgr_pixel_to_gray(p[0], p[1], p[2]);
                    gray.set_pixel(x, y, [g, g, g]);
                }
            }
            paste_bgr(img, &gray, 1052, 647);
        }
        MenuButtonState::Insufficient => {
            paste_bgr(img, &assets.insufficient_btn, 1052, 647);
        }
    }
    for &(cy, swatch) in slots {
        draw_slot(img, 1206, cy as i32, swatch);
    }
}

fn draw_quantity_ui(
    img: &mut BgrImage,
    plus_active: bool,
    knob_cx: Option<u32>,
    track_fill_to_x: Option<u32>,
) {
    let plus_cx = 986i32;
    let plus_cy = 669i32;
    // Dark slider capsule background behind slider + `+` button.
    paint_rect(img, 756, 650, 1012, 688, [42, 46, 52]);

    let orange_bgr = [38u8, 162, 245];
    if let Some(fill_x1) = track_fill_to_x {
        let fx0 = 776u32;
        let fx1 = fill_x1.max(fx0);
        paint_rect(img, fx0, 659, fx1, 679, orange_bgr);
    }
    if let Some(kcx) = knob_cx {
        let kcx_i = kcx as i32;
        for dy in -14i32..=14 {
            for dx in -14i32..=14 {
                if f64::from(dx).hypot(f64::from(dy)) <= 14.0 {
                    img.set_pixel((kcx_i + dx) as u32, (plus_cy + dy) as u32, orange_bgr);
                }
            }
        }
    }

    let circle_bgr = if plus_active {
        [236u8, 242, 246]
    } else {
        [56u8, 59, 62]
    };
    let cross_bgr = if plus_active {
        [52u8, 56, 62]
    } else {
        [32u8, 34, 38]
    };
    for dy in -17i32..=17 {
        for dx in -17i32..=17 {
            if f64::from(dx).hypot(f64::from(dy)) <= 17.0 {
                let is_cross =
                    (dx.abs() <= 2 && dy.abs() <= 7) || (dy.abs() <= 2 && dx.abs() <= 7);
                img.set_pixel(
                    (plus_cx + dx) as u32,
                    (plus_cy + dy) as u32,
                    if is_cross { cross_bgr } else { circle_bgr },
                );
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MenuButtonState {
    Active,
    Dimmed,
    DisabledGray,
    Insufficient,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Scene {
    Menu {
        button: MenuButtonState,
        slots: Vec<(u32, [u8; 3])>, // (cy, bgr_swatch)
    },
    MenuBatch {
        button: MenuButtonState,
        slots: Vec<(u32, [u8; 3])>,
        plus_active: bool,
        knob_cx: Option<u32>,
        track_fill_to_x: Option<u32>,
    },
    HqModal {
        template_confirmed: bool,
    },
    Skip {
        with_bag_full_toast: bool,
    },
    Stage2,
    Reward,
}

impl Scene {
    fn menu_active(swatches: &[[u8; 3]]) -> Self {
        let slots = swatches
            .iter()
            .enumerate()
            .map(|(i, &c)| (322 + (i as u32) * 93, c))
            .collect();
        Self::Menu {
            button: MenuButtonState::Active,
            slots,
        }
    }

    fn menu_batch(
        button: MenuButtonState,
        swatches: &[[u8; 3]],
        plus_active: bool,
        knob_cx: Option<u32>,
        track_fill_to_x: Option<u32>,
    ) -> Self {
        let slots = swatches
            .iter()
            .enumerate()
            .map(|(i, &c)| (322 + (i as u32) * 93, c))
            .collect();
        Self::MenuBatch {
            button,
            slots,
            plus_active,
            knob_cx,
            track_fill_to_x,
        }
    }

    fn render_720(&self, assets: &SynthAssets) -> BgrImage {
        let mut img = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [95, 110, 125]).unwrap();
        // Paint bright non-zero pixels in bottom-right UID area so UID masking tests prove redaction.
        paint_rect(&mut img, 1120, 692, 1280, 720, [210, 220, 230]);

        match self {
            Scene::Menu { button, slots } => {
                render_menu_base(&mut img, assets, *button, slots);
            }
            Scene::MenuBatch {
                button,
                slots,
                plus_active,
                knob_cx,
                track_fill_to_x,
            } => {
                render_menu_base(&mut img, assets, *button, slots);
                draw_quantity_ui(&mut img, *plus_active, *knob_cx, *track_fill_to_x);
            }
            Scene::HqModal { template_confirmed } => {
                draw_hq_bands(&mut img);
                if *template_confirmed {
                    paste_bgr(&mut img, &assets.hq_title, 458, 133);
                    paste_bgr(&mut img, &assets.hq_cancel, 430, 568);
                }
            }
            Scene::Skip {
                with_bag_full_toast,
            } => {
                paste_rgba(&mut img, &assets.skip_esc, 1127, 31);
                paste_rgba(&mut img, &assets.skip_icon, 1229, 30);
                if *with_bag_full_toast {
                    let tx = BACKPACK_TOAST_ROI.x + 80;
                    let ty = BACKPACK_TOAST_ROI.y + 30;
                    for y in 0..assets.bag_full_h {
                        for x in 0..assets.bag_full_w {
                            let v = assets.bag_full_gray[(y * assets.bag_full_w + x) as usize];
                            img.set_pixel(tx + x, ty + y, [v, v, v]);
                        }
                    }
                }
            }
            Scene::Stage2 => {
                // Dark neutral cutscene frame without skip prompt, menu button, or reward.
                img = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [45, 55, 65]).unwrap();
                paint_rect(&mut img, 1120, 692, 1280, 720, [210, 220, 230]);
            }
            Scene::Reward => {
                img = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [55, 78, 84]).unwrap();
                paste_bgr(&mut img, &assets.reward_title, 615, 158);
                paste_bgr(&mut img, &assets.reward_continue, 590, 649);
                paint_rect(&mut img, 1120, 692, 1280, 720, [210, 220, 230]);
            }
        }
        img
    }

    fn render_at_resolution(&self, assets: &SynthAssets, width: u32, height: u32) -> Vec<u8> {
        let base = self.render_720(assets);
        if width == REF_WIDTH && height == REF_HEIGHT {
            return base.into_data();
        }
        // Nearest-neighbor upscale from 720p to target 16:9 resolution (e.g., 1920x1080)
        // so downscaling back to 720p in FrameView preserves sharp template scores.
        let mut out = vec![0u8; (width * height * 3) as usize];
        let src = base.data();
        for y in 0..height {
            let sy = ((u64::from(y) * u64::from(REF_HEIGHT)) / u64::from(height)) as usize;
            for x in 0..width {
                let sx = ((u64::from(x) * u64::from(REF_WIDTH)) / u64::from(width)) as usize;
                let s_off = (sy * REF_WIDTH as usize + sx) * 3;
                let d_off = ((y * width + x) * 3) as usize;
                out[d_off..d_off + 3].copy_from_slice(&src[s_off..s_off + 3]);
            }
        }
        out
    }
}

fn is_click_near_ref(cp: ClientPoint, target: RefPoint, w: u32, h: u32, tol_ref: i32) -> bool {
    let tc = target.to_client(w, h);
    let sx = ((tol_ref as f64) * (w as f64) / 1280.0).ceil() as i32;
    let sy = ((tol_ref as f64) * (h as f64) / 720.0).ceil() as i32;
    (cp.x - tc.x).abs() <= sx && (cp.y - tc.y).abs() <= sy
}

fn is_click_in_start_btn(cp: ClientPoint, w: u32, h: u32) -> bool {
    let rect = COOK_START_BTN_ROI.to_client(w, h);
    cp.x >= rect.x as i32
        && cp.x < (rect.x + rect.w) as i32
        && cp.y >= rect.y as i32
        && cp.y < (rect.y + rect.h) as i32
}

type SimTransitionFn = Box<dyn FnMut(&mut SimInner, &InputAction) + Send>;
type SimBeforeEmitFrameFn = Box<dyn FnMut(&mut SimInner, bool) + Send>;

struct SimInner {
    width: u32,
    height: u32,
    scene: Scene,
    cached_render: Option<(Scene, Vec<u8>)>,
    extra_frame_advance: Duration,
    seq: u64,
    last_captured_at: Instant,
    processed_inputs: usize,
    start_clicks: u32,
    cancel_clicks: u32,
    confirm_clicks: u32,
    esc_presses: u32,
    continue_clicks: u32,
    cursor_parks: u32,
    fresh_after_deltas: Vec<Duration>,
    latest_frame: Option<Arc<Frame>>,
    on_input: SimTransitionFn,
    on_frame: Option<SimBeforeEmitFrameFn>,
    custom_counter: u32,
}

/// Deterministic responsive `FrameSource` driven by `MockInputController` actions and `MockClock`.
struct ResponsiveFrameSource {
    assets: Arc<SynthAssets>,
    clock: Arc<MockClock>,
    input: Arc<MockInputController>,
    inner: Mutex<SimInner>,
}

impl ResponsiveFrameSource {
    fn new(
        assets: Arc<SynthAssets>,
        clock: Arc<MockClock>,
        input: Arc<MockInputController>,
        width: u32,
        height: u32,
        initial_scene: Scene,
        on_input: SimTransitionFn,
        on_frame: Option<SimBeforeEmitFrameFn>,
    ) -> Arc<Self> {
        let now = clock.now();
        Arc::new(Self {
            assets,
            clock,
            input,
            inner: Mutex::new(SimInner {
                width,
                height,
                scene: initial_scene,
                cached_render: None,
                extra_frame_advance: Duration::ZERO,
                seq: 0,
                last_captured_at: now,
                processed_inputs: 0,
                start_clicks: 0,
                cancel_clicks: 0,
                confirm_clicks: 0,
                esc_presses: 0,
                continue_clicks: 0,
                cursor_parks: 0,
                fresh_after_deltas: Vec::new(),
                latest_frame: None,
                on_input,
                on_frame,
                custom_counter: 0,
            }),
        })
    }

    fn process_pending_inputs(&self, inner: &mut SimInner) {
        let recorded = self.input.recorded();
        let w = inner.width;
        let h = inner.height;
        while inner.processed_inputs < recorded.len() {
            let entry = &recorded[inner.processed_inputs];
            inner.processed_inputs += 1;
            if let RecordedInput::Action(act) = entry {
                match *act {
                    InputAction::MouseLeftDown(cp) => {
                        if is_click_in_start_btn(cp, w, h) {
                            inner.start_clicks += 1;
                        } else if is_click_near_ref(cp, HQ_CANCEL_FALLBACK, w, h, 60) {
                            inner.cancel_clicks += 1;
                        } else if is_click_near_ref(cp, HQ_CONFIRM_FALLBACK, w, h, 60) {
                            inner.confirm_clicks += 1;
                        } else if is_click_near_ref(cp, SAFE_CONTINUE_CLICK, w, h, 25) {
                            inner.continue_clicks += 1;
                        }
                    }
                    InputAction::KeyDown(LogicalKey::Cancel) => {
                        inner.esc_presses += 1;
                    }
                    InputAction::MoveAbs(cp) => {
                        if is_click_near_ref(cp, SAFE_CONTINUE_CLICK, w, h, 10) {
                            inner.cursor_parks += 1;
                        }
                    }
                    _ => {}
                }
                let mut f = std::mem::replace(&mut inner.on_input, Box::new(|_, _| {}));
                f(inner, act);
                inner.on_input = f;
            }
        }
    }

    fn emit_frame(&self, inner: &mut SimInner, is_fresh_after: bool, min_time: Option<Instant>) -> Arc<Frame> {
        self.process_pending_inputs(inner);
        if let Some(mut hook) = inner.on_frame.take() {
            hook(inner, is_fresh_after);
            inner.on_frame = Some(hook);
        }

        if let Some(after) = min_time {
            if self.clock.now() <= after {
                let delta = after.saturating_duration_since(self.clock.now())
                    + Duration::from_millis(5);
                self.clock.advance(delta);
            }
        } else {
            if !inner.extra_frame_advance.is_zero() {
                self.clock.advance(inner.extra_frame_advance);
            }
            if self.clock.now() <= inner.last_captured_at {
                self.clock.advance(Duration::from_millis(31));
            }
        }

        let captured_at = self.clock.now();
        if is_fresh_after {
            let delta = captured_at.saturating_duration_since(inner.last_captured_at);
            inner.fresh_after_deltas.push(delta);
        }
        inner.seq += 1;
        inner.last_captured_at = captured_at;
        let bgr = match inner.cached_render {
            Some((ref cached_scene, ref cached_bytes)) if *cached_scene == inner.scene => {
                cached_bytes.clone()
            }
            _ => {
                let rendered =
                    inner
                        .scene
                        .render_at_resolution(&self.assets, inner.width, inner.height);
                inner.cached_render = Some((inner.scene.clone(), rendered.clone()));
                rendered
            }
        };
        let frame = Arc::new(Frame {
            seq: inner.seq,
            captured_at,
            captured_at_reliable: true,
            system_relative_time_100ns: None,
            geometry_epoch: 1,
            width: inner.width,
            height: inner.height,
            bgr,
        });
        inner.latest_frame = Some(Arc::clone(&frame));
        frame
    }

    fn snapshot_counters(&self) -> (u32, u32, u32, u32, u32, u32, Vec<Duration>) {
        let mut inner = self.inner.lock().unwrap();
        self.process_pending_inputs(&mut inner);
        (
            inner.start_clicks,
            inner.cancel_clicks,
            inner.confirm_clicks,
            inner.esc_presses,
            inner.continue_clicks,
            inner.cursor_parks,
            inner.fresh_after_deltas.clone(),
        )
    }
}

impl FrameSource for ResponsiveFrameSource {
    fn latest_frame(&self) -> Option<Arc<Frame>> {
        let mut inner = self.inner.lock().unwrap();
        self.process_pending_inputs(&mut inner);
        inner.latest_frame.clone()
    }

    fn wait_frame_after_seq(
        &self,
        _prev_seq: u64,
        _timeout: Duration,
    ) -> Result<Arc<Frame>, PlatformError> {
        let mut inner = self.inner.lock().unwrap();
        Ok(self.emit_frame(&mut inner, false, None))
    }

    fn capture_fresh_after(
        &self,
        after: Instant,
        _timeout: Duration,
    ) -> Result<Arc<Frame>, PlatformError> {
        let mut inner = self.inner.lock().unwrap();
        Ok(self.emit_frame(&mut inner, true, Some(after)))
    }
}

#[derive(Debug, Default)]
struct BackendCallCounts {
    residual_release: AtomicUsize,
    preflight: AtomicUsize,
    ensure_foreground: AtomicUsize,
    start_capture_and_safety: AtomicUsize,
    load_models: AtomicUsize,
}

impl BackendCallCounts {
    fn total_side_effects(&self) -> usize {
        self.residual_release.load(Ordering::SeqCst)
            + self.preflight.load(Ordering::SeqCst)
            + self.ensure_foreground.load(Ordering::SeqCst)
            + self.start_capture_and_safety.load(Ordering::SeqCst)
            + self.load_models.load(Ordering::SeqCst)
    }
}

struct MockCookingBackend {
    clock: Arc<MockClock>,
    frames: Arc<dyn FrameSource>,
    input: Arc<MockInputController>,
    client_size: [u32; 2],
    onnx_load_attempted: Arc<AtomicBool>,
    calls: Arc<BackendCallCounts>,
}

impl EngineBackend for MockCookingBackend {
    fn clock(&self) -> Arc<dyn Clock> {
        Arc::clone(&self.clock) as Arc<dyn Clock>
    }

    fn release_residual_inputs(&self) -> Result<(), PlatformError> {
        self.calls.residual_release.fetch_add(1, Ordering::SeqCst);
        self.input.emergency_release_all();
        Ok(())
    }

    fn preflight(&self) -> Result<PreflightResult, RuntimeError> {
        self.calls.preflight.fetch_add(1, Ordering::SeqCst);
        Ok(PreflightResult {
            hwnd: 1,
            client_size: self.client_size,
            hdr: HdrStatus {
                is_hdr: false,
                is_acm_only: false,
                white_nits: 203.0,
            },
        })
    }

    fn ensure_foreground(
        &self,
        _hwnd: isize,
        _stop: &StopSignal,
        _timeout: Duration,
    ) -> Result<(), RuntimeError> {
        self.calls.ensure_foreground.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    fn start_capture_and_safety(
        &self,
        _preflight: &PreflightResult,
        run_id: u64,
        _config: &AppConfig,
        _stop: Arc<StopSignal>,
    ) -> Result<PreparedRun, RuntimeError> {
        self.calls
            .start_capture_and_safety
            .fetch_add(1, Ordering::SeqCst);
        self.input.arm(run_id).map_err(RuntimeError::Platform)?;
        Ok(PreparedRun {
            frames: Arc::clone(&self.frames),
            input: Arc::clone(&self.input) as Arc<dyn InputController>,
            guards: None,
        })
    }

    fn load_models_for_task(
        &self,
        task: &TaskConfig,
        _asset_paths: &AssetPaths,
    ) -> Result<TaskModels, RuntimeError> {
        self.calls.load_models.fetch_add(1, Ordering::SeqCst);
        if matches!(
            task,
            TaskConfig::PondFishing(_) | TaskConfig::CoastalFishing(_)
        ) {
            self.onnx_load_attempted.store(true, Ordering::SeqCst);
        }
        Ok(TaskModels::None)
    }
}

fn run_cooking_engine_full(
    cfg: CookingConfig,
    app_cfg: AppConfig,
    assets: AssetPaths,
    clock: Arc<MockClock>,
    frames: Arc<dyn FrameSource>,
    input: Arc<MockInputController>,
    client_size: [u32; 2],
) -> (Result<u64, EngineError>, StopReason, bool, Arc<BackendCallCounts>) {
    // Serialize against other tests in the same binary that intentionally trigger process-global
    // panic emergency hooks (which would otherwise disarm active MockInputControllers).
    let _hook_lock = crate::platform::emergency::lock_global_hook_tests();
    let onnx_attempted = Arc::new(AtomicBool::new(false));
    let calls = Arc::new(BackendCallCounts::default());
    let backend = Arc::new(MockCookingBackend {
        clock,
        frames,
        input,
        client_size,
        onnx_load_attempted: Arc::clone(&onnx_attempted),
        calls: Arc::clone(&calls),
    });
    let ring = LogRing::new(DEFAULT_LOG_RING_CAPACITY);
    let engine = Engine::with_backend(app_cfg, assets, backend, ring, default_task_runner());
    let start_res = engine.start(TaskConfig::Cooking(cfg));
    let status = if start_res.is_ok() {
        engine
            .wait_until_stopped(Duration::from_secs(30))
            .expect("cooking task should finish promptly")
    } else {
        engine.status_snapshot()
    };
    let reason = match status.phase {
        EnginePhase::Stopped { reason, .. } => reason,
        other => panic!("expected Stopped phase, got {other:?}"),
    };
    (
        start_res,
        reason,
        onnx_attempted.load(Ordering::SeqCst),
        calls,
    )
}

fn run_cooking_engine(
    cfg: CookingConfig,
    app_cfg: AppConfig,
    assets: AssetPaths,
    clock: Arc<MockClock>,
    frames: Arc<dyn FrameSource>,
    input: Arc<MockInputController>,
    client_size: [u32; 2],
) -> (StopReason, bool) {
    let (start_res, reason, onnx_attempted, _calls) =
        run_cooking_engine_full(cfg, app_cfg, assets, clock, frames, input, client_size);
    start_res.expect("engine start should succeed");
    (reason, onnx_attempted)
}

fn make_input(w: u32, h: u32) -> Arc<MockInputController> {
    Arc::new(MockInputController::with_window(WindowState {
        hwnd: 1,
        client_origin: [0, 0],
        client_size: [w, h],
        is_foreground: true,
        is_minimized: false,
        geometry_epoch: 1,
    }))
}

#[test]
fn multi_round_normal_flow_parks_cursor_and_loads_zero_onnx() {
    let assets = SynthAssets::shared();
    let clock = Arc::new(MockClock::new());
    let input = make_input(1280, 720);

    let frames = ResponsiveFrameSource::new(
        assets,
        Arc::clone(&clock),
        Arc::clone(&input),
        1280,
        720,
        Scene::menu_active(&[SWATCH_NORMAL, SWATCH_BLUE]),
        Box::new(|sim, act| match act {
            InputAction::MouseLeftDown(cp) if is_click_in_start_btn(*cp, sim.width, sim.height) => {
                sim.scene = Scene::Skip {
                    with_bag_full_toast: false,
                };
            }
            InputAction::KeyDown(LogicalKey::Cancel)
                if matches!(sim.scene, Scene::Skip { .. }) =>
            {
                sim.scene = Scene::Stage2;
            }
            InputAction::MouseLeftDown(cp)
                if is_click_near_ref(*cp, SAFE_CONTINUE_CLICK, sim.width, sim.height, 25) =>
            {
                match sim.scene {
                    Scene::Stage2 => sim.scene = Scene::Reward,
                    Scene::Reward => {
                        sim.scene = Scene::menu_active(&[SWATCH_NORMAL, SWATCH_BLUE]);
                    }
                    _ => {}
                }
            }
            _ => {}
        }),
        None,
    );

    let cfg = CookingConfig {
        max_rounds: 2,
        max_quality: CookMaxQuality::Blue,
        auto_max_batch: false,
    };
    let (reason, onnx_loaded) = run_cooking_engine(
        cfg,
        AppConfig::default(),
        AssetPaths::default(),
        clock,
        Arc::clone(&frames) as Arc<dyn FrameSource>,
        Arc::clone(&input),
        [1280, 720],
    );

    assert_eq!(reason, StopReason::Completed);
    assert!(!onnx_loaded, "cooking must load zero ONNX models");
    let (starts, cancels, confirms, escs, continues, parks, deltas) = frames.snapshot_counters();
    assert_eq!(starts, 2, "must click start once per round");
    assert_eq!(parks, 2, "must park cursor after each start click");
    assert_eq!(escs, 2, "must press Cancel/Esc to skip cutscene each round");
    assert!(continues >= 4, "must click continue for Stage2 + Reward each round (got {continues})");
    assert_eq!(cancels, 0);
    assert_eq!(confirms, 0);
    assert!(deltas.len() >= 2);
    assert!(deltas.iter().all(|d| *d >= DOUBLE_CHECK_INTERVAL));
}

#[test]
fn dual_frame_140ms_blocks_frame2_purple_and_gold_and_saves_1080p_uid_masked_diagnostic() {
    for (rarity_swatch, expected_code) in [(SWATCH_PURPLE, "purple_slot"), (SWATCH_GOLD, "gold_slot")]
    {
        let tmp = make_temp_dir(expected_code);
        let assets = SynthAssets::shared();
        let clock = Arc::new(MockClock::new());
        let input = make_input(1920, 1080);

        let frames = ResponsiveFrameSource::new(
            assets,
            Arc::clone(&clock),
            Arc::clone(&input),
            1920,
            1080,
            Scene::menu_active(&[SWATCH_NORMAL, SWATCH_BLUE]),
            Box::new(|_, _| {}),
            Some(Box::new(move |sim, is_fresh_after| {
                // On the 140ms causal second frame, slot #2 mutates to Purple / Gold!
                if is_fresh_after {
                    sim.scene = Scene::menu_active(&[SWATCH_NORMAL, rarity_swatch]);
                }
            })),
        );

        let mut app_cfg = AppConfig::default();
        app_cfg.diagnostics_dir = tmp.0.clone();
        let cfg = CookingConfig {
            max_rounds: 3,
            max_quality: CookMaxQuality::Blue,
            auto_max_batch: false,
        };
        let (reason, _) = run_cooking_engine(
            cfg,
            app_cfg,
            AssetPaths::default(),
            clock,
            Arc::clone(&frames) as Arc<dyn FrameSource>,
            Arc::clone(&input),
            [1920, 1080],
        );

        match reason {
            StopReason::SafetyStop { code, .. } => assert_eq!(code, expected_code),
            other => panic!("expected SafetyStop({expected_code}), got {other:?}"),
        }
        let (starts, _, _, _, _, _, deltas) = frames.snapshot_counters();
        assert_eq!(starts, 0, "must NEVER click start when frame 2 turns rare");
        assert!(
            deltas.iter().any(|d| *d >= DOUBLE_CHECK_INTERVAL),
            "second frame must be separated by >= 140ms (got {deltas:?})"
        );

        // Engine teardown already dropped TaskContext -> flushed & joined DiagnosticWriter.
        let pngs: Vec<PathBuf> = fs::read_dir(&tmp.0)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|ext| ext == "png"))
            .collect();
        assert_eq!(
            pngs.len(),
            1,
            "expected exactly 1 saved diagnostic PNG in {}, found {pngs:?}",
            tmp.0.display()
        );
        let (w, h, bgr) = decode_png_to_bgr24(&pngs[0]).expect("decode diagnostic PNG");
        assert_eq!((w, h), (1920, 1080));
        let (_, residual) = verify_uid_mask_zeroed(&bgr, w, h);
        assert_eq!(residual, 0, "diagnostic PNG must have 0 non-zero UID bytes");

        // Verify 1080p scaled DiagBox for slot #1: 720p (1170, 286, 72x72) -> 1080p (1755, 429, 108x108).
        // Slot #1 is Normal ([220, 220, 220]); verify top border pixel at (1760, 429) matches box color.
        let off_slot1 = (429usize * 1920 + 1760) * 3;
        assert_eq!(
            &bgr[off_slot1..off_slot1 + 3],
            &[220, 220, 220],
            "expected 1080p-scaled Normal slot DiagBox border at (1760, 429)"
        );
        // Verify 1080p scaled cook button DiagBox: 720p (1052, 647) -> 1080p (1578, 971), color [0, 220, 255].
        let off_btn = (971usize * 1920 + 1585) * 3;
        assert_eq!(
            &bgr[off_btn..off_btn + 3],
            &[0, 220, 255],
            "expected 1080p-scaled cook button DiagBox border at (1585, 971)"
        );
    }
}

#[test]
fn dual_frame_expected_rows_blocks_disappearing_unknown_slot_across_retries() {
    let tmp = make_temp_dir("expected_rows");
    let assets = SynthAssets::shared();
    let clock = Arc::new(MockClock::new());
    let input = make_input(1280, 720);

    let frames = ResponsiveFrameSource::new(
        assets,
        Arc::clone(&clock),
        Arc::clone(&input),
        1280,
        720,
        Scene::menu_active(&[SWATCH_NORMAL, SWATCH_UNKNOWN]),
        Box::new(|_, _| {}),
        Some(Box::new(|sim, is_fresh_after| {
            // After the first frame records row y=415 as Unknown, drop the 2nd slot on retries.
            if is_fresh_after {
                sim.scene = Scene::menu_active(&[SWATCH_NORMAL]);
            }
        })),
    );

    let mut app_cfg = AppConfig::default();
    app_cfg.diagnostics_dir = tmp.0.clone();
    let cfg = CookingConfig {
        max_rounds: 2,
        max_quality: CookMaxQuality::Blue,
        auto_max_batch: false,
    };
    let (reason, _) = run_cooking_engine(
        cfg,
        app_cfg,
        AssetPaths::default(),
        clock,
        Arc::clone(&frames) as Arc<dyn FrameSource>,
        Arc::clone(&input),
        [1280, 720],
    );
    assert!(
        matches!(reason, StopReason::SafetyStop { ref code, .. } if code == "unknown_slot"),
        "disappearing unknown slot must fail closed as unknown_slot, got {reason:?}"
    );
    assert_eq!(frames.snapshot_counters().0, 0);
}

#[test]
fn hq_modal_startup_pre_emit_race_and_white_blue_post_click_cancel() {
    // (a) Startup HQ modal -> cancels and stops with hq_warning_modal.
    {
        let assets = SynthAssets::shared();
        let clock = Arc::new(MockClock::new());
        let input = make_input(1280, 720);
        let frames = ResponsiveFrameSource::new(
            assets,
            Arc::clone(&clock),
            Arc::clone(&input),
            1280,
            720,
            Scene::HqModal {
                template_confirmed: true,
            },
            Box::new(|sim, act| {
                if let InputAction::MouseLeftDown(cp) = act {
                    if is_click_near_ref(*cp, HQ_CANCEL_FALLBACK, sim.width, sim.height, 60) {
                        sim.scene = Scene::menu_active(&[SWATCH_NORMAL]);
                    }
                }
            }),
            None,
        );
        let cfg = CookingConfig {
            max_rounds: 2,
            max_quality: CookMaxQuality::Blue,
            auto_max_batch: false,
        };
        let (reason, _) = run_cooking_engine(
            cfg,
            AppConfig::default(),
            AssetPaths::default(),
            clock,
            Arc::clone(&frames) as Arc<dyn FrameSource>,
            input,
            [1280, 720],
        );
        assert!(matches!(
            reason,
            StopReason::SafetyStop { ref code, .. } if code == "hq_warning_modal"
        ));
        let (starts, cancels, confirms, _, _, _, _) = frames.snapshot_counters();
        assert_eq!(starts, 0);
        assert_eq!(cancels, 1);
        assert_eq!(confirms, 0);
    }

    // (b) Pre-emit race: HQ modal arrives in latest_frame right after dual-frame check completes
    //     and BEFORE click_left(start) emits MouseLeftDown -> hook blocks start click, delegates
    //     to Priority 1 Cancel without crashing!
    {
        struct RaceFrameSource {
            inner: Arc<ResponsiveFrameSource>,
            injected: AtomicBool,
        }
        impl FrameSource for RaceFrameSource {
            fn latest_frame(&self) -> Option<Arc<Frame>> {
                // Inject HQ modal frame on the very first latest_frame() call after 2nd causal frame!
                let ready = {
                    let g = self.inner.inner.lock().unwrap();
                    !g.fresh_after_deltas.is_empty()
                };
                if ready && !self.injected.swap(true, Ordering::SeqCst) {
                    let mut g = self.inner.inner.lock().unwrap();
                    g.scene = Scene::HqModal {
                        template_confirmed: true,
                    };
                    return Some(self.inner.emit_frame(&mut g, false, None));
                }
                self.inner.latest_frame()
            }
            fn wait_frame_after_seq(
                &self,
                prev_seq: u64,
                timeout: Duration,
            ) -> Result<Arc<Frame>, PlatformError> {
                self.inner.wait_frame_after_seq(prev_seq, timeout)
            }
            fn capture_fresh_after(
                &self,
                after: Instant,
                timeout: Duration,
            ) -> Result<Arc<Frame>, PlatformError> {
                self.inner.capture_fresh_after(after, timeout)
            }
        }

        let assets = SynthAssets::shared();
        let clock = Arc::new(MockClock::new());
        let input = make_input(1280, 720);
        let base_frames = ResponsiveFrameSource::new(
            assets,
            Arc::clone(&clock),
            Arc::clone(&input),
            1280,
            720,
            Scene::menu_active(&[SWATCH_NORMAL]),
            Box::new(|sim, act| {
                if let InputAction::MouseLeftDown(cp) = act {
                    if is_click_near_ref(*cp, HQ_CANCEL_FALLBACK, sim.width, sim.height, 60) {
                        sim.scene = Scene::menu_active(&[SWATCH_NORMAL]);
                    }
                }
            }),
            None,
        );
        let race_src = Arc::new(RaceFrameSource {
            inner: Arc::clone(&base_frames),
            injected: AtomicBool::new(false),
        });
        let cfg = CookingConfig {
            max_rounds: 2,
            max_quality: CookMaxQuality::White,
            auto_max_batch: false,
        };
        let (reason, _) = run_cooking_engine(
            cfg,
            AppConfig::default(),
            AssetPaths::default(),
            clock,
            race_src as Arc<dyn FrameSource>,
            input,
            [1280, 720],
        );
        assert!(
            matches!(reason, StopReason::SafetyStop { ref code, .. } if code == "hq_warning_modal"),
            "race interception must end cleanly in SafetyStop(hq_warning_modal), got {reason:?}"
        );
        let (starts, cancels, confirms, _, _, _, _) = base_frames.snapshot_counters();
        assert_eq!(
            starts, 0,
            "blocked start click must NEVER reach InputController"
        );
        assert_eq!(cancels, 1, "Priority 1 must click Cancel");
        assert_eq!(confirms, 0);
    }

    // (c) Post-click HQ modal under White & Blue -> cancels (including retry cancel if modal lingers).
    for tier in [CookMaxQuality::White, CookMaxQuality::Blue] {
        let assets = SynthAssets::shared();
        let clock = Arc::new(MockClock::new());
        let input = make_input(1280, 720);
        let frames = ResponsiveFrameSource::new(
            assets,
            Arc::clone(&clock),
            Arc::clone(&input),
            1280,
            720,
            Scene::menu_active(&[SWATCH_NORMAL]),
            Box::new(|sim, act| {
                if let InputAction::MouseLeftDown(cp) = act {
                    if is_click_in_start_btn(*cp, sim.width, sim.height) {
                        sim.scene = Scene::HqModal {
                            template_confirmed: true,
                        };
                    } else if is_click_near_ref(*cp, HQ_CANCEL_FALLBACK, sim.width, sim.height, 60)
                    {
                        sim.custom_counter += 1;
                        // Dismiss on the 2nd cancel click to verify dismiss_hq_warning re-check!
                        if sim.custom_counter >= 2 {
                            sim.scene = Scene::menu_active(&[SWATCH_NORMAL]);
                        }
                    }
                }
            }),
            None,
        );
        let cfg = CookingConfig {
            max_rounds: 2,
            max_quality: tier,
            auto_max_batch: false,
        };
        let (reason, _) = run_cooking_engine(
            cfg,
            AppConfig::default(),
            AssetPaths::default(),
            clock,
            Arc::clone(&frames) as Arc<dyn FrameSource>,
            input,
            [1280, 720],
        );
        assert!(matches!(
            reason,
            StopReason::SafetyStop { ref code, .. } if code == "hq_warning_modal"
        ));
        let (starts, cancels, confirms, _, _, _, _) = frames.snapshot_counters();
        assert_eq!(starts, 1);
        assert_eq!(cancels, 2, "must retry Cancel once when modal lingers");
        assert_eq!(confirms, 0);
    }
}

#[test]
fn hq_modal_purple_gold_auto_confirm_cap_and_structural_only_block() {
    // (a) Purple + template_confirmed == true -> grants one-time permit, confirms, completes round.
    {
        let assets = SynthAssets::shared();
        let clock = Arc::new(MockClock::new());
        let input = make_input(1280, 720);
        let frames = ResponsiveFrameSource::new(
            assets,
            Arc::clone(&clock),
            Arc::clone(&input),
            1280,
            720,
            Scene::menu_active(&[SWATCH_NORMAL, SWATCH_PURPLE]),
            Box::new(|sim, act| match act {
                InputAction::MouseLeftDown(cp)
                    if is_click_in_start_btn(*cp, sim.width, sim.height) =>
                {
                    sim.scene = Scene::HqModal {
                        template_confirmed: true,
                    };
                }
                InputAction::MouseLeftDown(cp)
                    if is_click_near_ref(*cp, HQ_CONFIRM_FALLBACK, sim.width, sim.height, 60) =>
                {
                    sim.scene = Scene::Skip {
                        with_bag_full_toast: false,
                    };
                }
                InputAction::KeyDown(LogicalKey::Cancel)
                    if matches!(sim.scene, Scene::Skip { .. }) =>
                {
                    sim.scene = Scene::Stage2;
                }
                InputAction::MouseLeftDown(cp)
                    if is_click_near_ref(*cp, SAFE_CONTINUE_CLICK, sim.width, sim.height, 25) =>
                {
                    match sim.scene {
                        Scene::Stage2 => sim.scene = Scene::Reward,
                        Scene::Reward => {
                            sim.scene = Scene::menu_active(&[SWATCH_NORMAL, SWATCH_PURPLE]);
                        }
                        _ => {}
                    }
                }
                _ => {}
            }),
            None,
        );
        let cfg = CookingConfig {
            max_rounds: 1,
            max_quality: CookMaxQuality::Purple,
            auto_max_batch: false,
        };
        let (reason, _) = run_cooking_engine(
            cfg,
            AppConfig::default(),
            AssetPaths::default(),
            clock,
            Arc::clone(&frames) as Arc<dyn FrameSource>,
            input,
            [1280, 720],
        );
        assert_eq!(reason, StopReason::Completed);
        let (starts, cancels, confirms, escs, _, _, _) = frames.snapshot_counters();
        assert_eq!(starts, 1);
        assert_eq!(confirms, 1);
        assert_eq!(cancels, 0);
        assert_eq!(escs, 1);
    }

    // (b) Gold + template_confirmed == true ignoring confirms -> max 2 confirms, then cancels
    //     and returns SafetyStop("hq_confirm_no_response").
    {
        let assets = SynthAssets::shared();
        let clock = Arc::new(MockClock::new());
        let input = make_input(1280, 720);
        let frames = ResponsiveFrameSource::new(
            assets,
            Arc::clone(&clock),
            Arc::clone(&input),
            1280,
            720,
            Scene::menu_active(&[SWATCH_GOLD]),
            Box::new(|sim, act| {
                if let InputAction::MouseLeftDown(cp) = act {
                    if is_click_in_start_btn(*cp, sim.width, sim.height) {
                        sim.scene = Scene::HqModal {
                            template_confirmed: true,
                        };
                    } else if is_click_near_ref(*cp, HQ_CANCEL_FALLBACK, sim.width, sim.height, 60)
                    {
                        sim.scene = Scene::menu_active(&[SWATCH_GOLD]);
                    }
                    // Intentionally ignore confirm clicks!
                }
            }),
            None,
        );
        let cfg = CookingConfig {
            max_rounds: 1,
            max_quality: CookMaxQuality::Gold,
            auto_max_batch: false,
        };
        let (reason, _) = run_cooking_engine(
            cfg,
            AppConfig::default(),
            AssetPaths::default(),
            clock,
            Arc::clone(&frames) as Arc<dyn FrameSource>,
            input,
            [1280, 720],
        );
        assert!(
            matches!(reason, StopReason::SafetyStop { ref code, .. } if code == "hq_confirm_no_response"),
            "expected SafetyStop(hq_confirm_no_response), got {reason:?}"
        );
        let (_, cancels, confirms, _, _, _, _) = frames.snapshot_counters();
        assert_eq!(confirms, 2, "must cap automatic HQ confirms at 2");
        assert_eq!(cancels, 1, "must click Cancel after 2 unresponsive confirms");
    }

    // (c) Purple/Gold + structural-only fallback (!template_confirmed()) -> NEVER click confirm,
    //     immediately cancel and return SafetyStop("hq_structural_only_block").
    for tier in [CookMaxQuality::Purple, CookMaxQuality::Gold] {
        let assets = SynthAssets::shared();
        let clock = Arc::new(MockClock::new());
        let input = make_input(1280, 720);
        let frames = ResponsiveFrameSource::new(
            assets,
            Arc::clone(&clock),
            Arc::clone(&input),
            1280,
            720,
            Scene::menu_active(&[SWATCH_PURPLE]),
            Box::new(|sim, act| {
                if let InputAction::MouseLeftDown(cp) = act {
                    if is_click_in_start_btn(*cp, sim.width, sim.height) {
                        sim.scene = Scene::HqModal {
                            template_confirmed: false,
                        };
                    } else if is_click_near_ref(*cp, HQ_CANCEL_FALLBACK, sim.width, sim.height, 60)
                    {
                        sim.scene = Scene::menu_active(&[SWATCH_PURPLE]);
                    }
                }
            }),
            None,
        );
        let cfg = CookingConfig {
            max_rounds: 1,
            max_quality: tier,
            auto_max_batch: false,
        };
        let (reason, _) = run_cooking_engine(
            cfg,
            AppConfig::default(),
            AssetPaths::default(),
            clock,
            Arc::clone(&frames) as Arc<dyn FrameSource>,
            input,
            [1280, 720],
        );
        assert!(
            matches!(reason, StopReason::SafetyStop { ref code, .. } if code == "hq_structural_only_block"),
            "structural-only HQ modal must NEVER be confirmed under {tier:?}, got {reason:?}"
        );
        let (_, cancels, confirms, _, _, _, _) = frames.snapshot_counters();
        assert_eq!(confirms, 0, "must emit 0 confirm clicks on structural-only HQ modal");
        assert_eq!(cancels, 1, "must click Cancel on structural-only HQ modal");
    }
}

#[test]
fn pre_emit_hook_blocks_presses_allows_cancel_and_never_blocks_releases_or_moves() {
    let assets = SynthAssets::shared();
    let vision = Arc::new(CookingVision::new().unwrap());
    let clock = Arc::new(MockClock::new());
    let base = clock.now();
    let hq_bgr = Scene::HqModal {
        template_confirmed: true,
    }
    .render_at_resolution(&assets, 1920, 1080);
    let hq_frame = Frame {
        seq: 7,
        captured_at: base,
        captured_at_reliable: true,
        system_relative_time_100ns: None,
        geometry_epoch: 1,
        width: 1920,
        height: 1080,
        bgr: hq_bgr,
    };
    let frames = Arc::new(crate::platform::ReplayFrameSource::from_frames(vec![
        hq_frame.clone(),
    ]));
    let input = make_input(1920, 1080);
    input.arm(9).unwrap();
    let stop = Arc::new(StopSignal::new());
    let diag = Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir()));
    let ctx = TaskContext::new(
        9,
        frames,
        Arc::clone(&input) as Arc<dyn InputController>,
        stop,
        Arc::clone(&clock) as Arc<dyn Clock>,
        diag,
        None,
    );

    let guard = HqPreEmitGuard::new(vision, Arc::clone(&clock) as Arc<dyn Clock>, true);
    let hook_guard = Arc::clone(&guard);
    ctx.register_pre_emit_hook(Arc::new(move |f, a| hook_guard.evaluate(f, a)));

    // Press actions on non-Cancel targets are blocked with EmitBlockReason::HighQualityModal.
    let start_cp = RefPoint::new(1140, 668).to_client(1920, 1080);
    assert!(matches!(
        ctx.emit(InputAction::MouseLeftDown(start_cp), &hq_frame, DEFAULT_INTENT_TTL),
        Err(RuntimeError::EmitBlocked(EmitBlockReason::HighQualityModal { .. }))
    ));
    let confirm_cp = HQ_CONFIRM_FALLBACK.to_client(1920, 1080);
    assert!(matches!(
        ctx.emit(InputAction::MouseLeftDown(confirm_cp), &hq_frame, DEFAULT_INTENT_TTL),
        Err(RuntimeError::EmitBlocked(EmitBlockReason::HighQualityModal { .. }))
    ));
    assert!(matches!(
        ctx.emit(InputAction::MouseRightDown(start_cp), &hq_frame, DEFAULT_INTENT_TTL),
        Err(RuntimeError::EmitBlocked(EmitBlockReason::HighQualityModal { .. }))
    ));
    assert!(matches!(
        ctx.emit(InputAction::KeyDown(LogicalKey::Cancel), &hq_frame, DEFAULT_INTENT_TTL),
        Err(RuntimeError::EmitBlocked(EmitBlockReason::HighQualityModal { .. }))
    ));

    // Clicking Cancel on the 1080p modal IS allowed!
    ctx.click_left(HQ_CANCEL_FALLBACK, &hq_frame)
        .expect("Cancel click must be allowed by HQ pre-emit hook");

    // Non-press actions (releases, moves, empty set_held_inputs) are ALWAYS allowed!
    ctx.move_ref(SAFE_CONTINUE_CLICK, &hq_frame)
        .expect("MoveAbs must bypass pre-emit hook");
    ctx.emit(InputAction::MoveRel3d { dx: 5, dy: -5 }, &hq_frame, DEFAULT_INTENT_TTL)
        .expect("MoveRel3d must bypass pre-emit hook");
    ctx.emit(InputAction::MouseLeftUp, &hq_frame, DEFAULT_INTENT_TTL)
        .expect("MouseLeftUp must bypass pre-emit hook");
    ctx.emit(InputAction::MouseRightUp, &hq_frame, DEFAULT_INTENT_TTL)
        .expect("MouseRightUp must bypass pre-emit hook");
    ctx.emit(InputAction::KeyUp(LogicalKey::Cancel), &hq_frame, DEFAULT_INTENT_TTL)
        .expect("KeyUp must bypass pre-emit hook");
    ctx.set_held_inputs(&HeldInputs::empty(), &hq_frame)
        .expect("empty set_held_inputs must bypass pre-emit hook");
    ctx.emit(InputAction::ReleaseAll, &hq_frame, DEFAULT_INTENT_TTL)
        .expect("ReleaseAll must bypass pre-emit hook");
}

#[test]
fn bag_full_decision_1c_all_three_branches() {
    // Branch A: No cook_bag_full.png + max_rounds == 0 -> allowed to start and cooks until
    // ingredients become `Insufficient`, ending cleanly with `StopReason::Completed`.
    {
        let assets = SynthAssets::shared();
        let clock = Arc::new(MockClock::new());
        let input = make_input(1280, 720);
        let frames = ResponsiveFrameSource::new(
            assets,
            Arc::clone(&clock),
            Arc::clone(&input),
            1280,
            720,
            Scene::menu_active(&[SWATCH_NORMAL]),
            Box::new(|sim, act| match act {
                InputAction::MouseLeftDown(cp)
                    if is_click_in_start_btn(*cp, sim.width, sim.height) =>
                {
                    sim.scene = Scene::Skip {
                        with_bag_full_toast: false,
                    };
                }
                InputAction::KeyDown(LogicalKey::Cancel)
                    if matches!(sim.scene, Scene::Skip { .. }) =>
                {
                    sim.scene = Scene::Stage2;
                }
                InputAction::MouseLeftDown(cp)
                    if is_click_near_ref(*cp, SAFE_CONTINUE_CLICK, sim.width, sim.height, 25) =>
                {
                    match sim.scene {
                        Scene::Stage2 => sim.scene = Scene::Reward,
                        Scene::Reward => {
                            sim.scene = Scene::Menu {
                                button: MenuButtonState::Insufficient,
                                slots: vec![(322, SWATCH_NORMAL)],
                            };
                        }
                        _ => {}
                    }
                }
                _ => {}
            }),
            None,
        );
        let missing_dir = make_temp_dir("no_bag_tpl");
        let asset_paths = AssetPaths {
            templates_dir: missing_dir.0.clone(),
            ..AssetPaths::default()
        };
        let cfg = CookingConfig {
            max_rounds: 0,
            max_quality: CookMaxQuality::Blue,
            auto_max_batch: false,
        };
        let (start_res, reason, _, _) = run_cooking_engine_full(
            cfg,
            AppConfig::default(),
            asset_paths,
            clock,
            Arc::clone(&frames) as Arc<dyn FrameSource>,
            Arc::clone(&input),
            [1280, 720],
        );
        assert!(
            start_res.is_ok(),
            "missing bag_full + max_rounds=0 must be allowed to start, got {start_res:?}"
        );
        assert_eq!(
            reason,
            StopReason::Completed,
            "max_rounds=0 without bag_full should cook until Insufficient and complete cleanly"
        );
        assert_eq!(frames.snapshot_counters().0, 1);
    }

    // Branch B: No cook_bag_full.png + max_rounds = 5 + 2 consecutive abnormal rounds that leave
    //           the menu briefly and return WITHOUT any cutscene Skip/Stage2 OR Stage 3 reward
    //           -> SafetyStop("consecutive_no_reward").
    {
        let assets = SynthAssets::shared();
        let clock = Arc::new(MockClock::new());
        let input = make_input(1280, 720);
        let blank_frames_left = Arc::new(AtomicUsize::new(0));
        let blank_on_act = Arc::clone(&blank_frames_left);
        let blank_on_frame = Arc::clone(&blank_frames_left);
        let frames = ResponsiveFrameSource::new(
            assets,
            Arc::clone(&clock),
            Arc::clone(&input),
            1280,
            720,
            Scene::menu_active(&[SWATCH_NORMAL]),
            Box::new(move |sim, act| match act {
                InputAction::MouseLeftDown(cp)
                    if is_click_in_start_btn(*cp, sim.width, sim.height) =>
                {
                    // Simulate abnormal transient menu disappearance (2+ neutral frames with ZERO
                    // Skip prompt, ZERO Stage2 activity, and ZERO Reward) followed by menu return.
                    // `on_frame` decrements before rendering, so `3` renders 2 blank frames and
                    // returns to the menu on the 3rd frame.
                    sim.scene = Scene::Stage2;
                    blank_on_act.store(3, Ordering::SeqCst);
                }
                _ => {}
            }),
            Some(Box::new(move |sim, _seq| {
                let rem = blank_on_frame.load(Ordering::SeqCst);
                if rem > 0 {
                    let next = rem - 1;
                    blank_on_frame.store(next, Ordering::SeqCst);
                    if next == 0 {
                        sim.scene = Scene::menu_active(&[SWATCH_NORMAL]);
                    }
                }
            })),
        );
        let missing_dir = make_temp_dir("no_bag_tpl_no_reward");
        let asset_paths = AssetPaths {
            templates_dir: missing_dir.0.clone(),
            ..AssetPaths::default()
        };
        let cfg = CookingConfig {
            max_rounds: 5,
            max_quality: CookMaxQuality::Blue,
            auto_max_batch: false,
        };
        let (reason, _) = run_cooking_engine(
            cfg,
            AppConfig::default(),
            asset_paths,
            clock,
            Arc::clone(&frames) as Arc<dyn FrameSource>,
            input,
            [1280, 720],
        );
        assert!(
            matches!(reason, StopReason::SafetyStop { ref code, .. } if code == "consecutive_no_reward"),
            "expected SafetyStop(consecutive_no_reward), got {reason:?}"
        );
        assert_eq!(
            frames.snapshot_counters().0,
            2,
            "should stop right after 2 consecutive abnormal no-cutscene/no-reward rounds"
        );
    }

    // Branch C: Synthetic cook_bag_full.png loaded + max_rounds == 0 -> unlimited rounds allowed;
    //           round 1 completes normally; round 2 shows backpack toast on Skip frame -> stops
    //           BEFORE sending [Esc] with SafetyStop("backpack_full") without counting round 2!
    {
        let tpl_dir = make_temp_dir("with_bag_tpl");
        let assets = SynthAssets::shared();
        assets.write_bag_full_template_to(&tpl_dir.0);

        let clock = Arc::new(MockClock::new());
        let input = make_input(1280, 720);
        let frames = ResponsiveFrameSource::new(
            assets,
            Arc::clone(&clock),
            Arc::clone(&input),
            1280,
            720,
            Scene::menu_active(&[SWATCH_NORMAL]),
            Box::new(|sim, act| match act {
                InputAction::MouseLeftDown(cp)
                    if is_click_in_start_btn(*cp, sim.width, sim.height) =>
                {
                    // Round 1 -> normal skip; Round 2 -> skip screen with backpack-full toast!
                    let toast = sim.start_clicks >= 2;
                    sim.scene = Scene::Skip {
                        with_bag_full_toast: toast,
                    };
                }
                InputAction::KeyDown(LogicalKey::Cancel)
                    if matches!(sim.scene, Scene::Skip { .. }) =>
                {
                    sim.scene = Scene::Stage2;
                }
                InputAction::MouseLeftDown(cp)
                    if is_click_near_ref(*cp, SAFE_CONTINUE_CLICK, sim.width, sim.height, 25) =>
                {
                    match sim.scene {
                        Scene::Stage2 => sim.scene = Scene::Reward,
                        Scene::Reward => {
                            sim.scene = Scene::menu_active(&[SWATCH_NORMAL]);
                        }
                        _ => {}
                    }
                }
                _ => {}
            }),
            None,
        );
        let asset_paths = AssetPaths {
            templates_dir: tpl_dir.0.clone(),
            ..AssetPaths::default()
        };
        let cfg = CookingConfig {
            max_rounds: 0,
            max_quality: CookMaxQuality::Blue,
            auto_max_batch: false,
        };
        let (reason, _) = run_cooking_engine(
            cfg,
            AppConfig::default(),
            asset_paths,
            clock,
            Arc::clone(&frames) as Arc<dyn FrameSource>,
            input,
            [1280, 720],
        );
        match reason {
            StopReason::SafetyStop { code, message } => {
                assert_eq!(code, "backpack_full");
                assert!(
                    message.contains("已完成 1 轮"),
                    "round 2 must NOT be counted on backpack_full; message={message}"
                );
            }
            other => panic!("expected SafetyStop(backpack_full), got {other:?}"),
        }
        let (starts, _, _, escs, _, _, _) = frames.snapshot_counters();
        assert_eq!(starts, 2, "must have started round 1 and round 2");
        assert_eq!(
            escs, 1,
            "Priority 2 backpack_full MUST intercept round 2 BEFORE sending [Esc]!"
        );
    }
}

#[test]
fn dimmed_never_false_exhausts_and_insufficient_or_disabled_completes() {
    // (a) 5 dimmed frames after clicking Start -> does NOT abort as ingredients_exhausted,
    //     enters cutscene and completes round cleanly.
    {
        let assets = SynthAssets::shared();
        let clock = Arc::new(MockClock::new());
        let input = make_input(1280, 720);
        let frames = ResponsiveFrameSource::new(
            assets,
            Arc::clone(&clock),
            Arc::clone(&input),
            1280,
            720,
            Scene::menu_active(&[SWATCH_NORMAL]),
            Box::new(|sim, act| match act {
                InputAction::MouseLeftDown(cp)
                    if is_click_in_start_btn(*cp, sim.width, sim.height) =>
                {
                    sim.custom_counter = 1; // enter dimmed countdown
                    sim.scene = Scene::Menu {
                        button: MenuButtonState::Dimmed,
                        slots: vec![(322, SWATCH_NORMAL)],
                    };
                }
                InputAction::KeyDown(LogicalKey::Cancel)
                    if matches!(sim.scene, Scene::Skip { .. }) =>
                {
                    sim.scene = Scene::Stage2;
                }
                InputAction::MouseLeftDown(cp)
                    if is_click_near_ref(*cp, SAFE_CONTINUE_CLICK, sim.width, sim.height, 25) =>
                {
                    match sim.scene {
                        Scene::Stage2 => sim.scene = Scene::Reward,
                        Scene::Reward => sim.scene = Scene::menu_active(&[SWATCH_NORMAL]),
                        _ => {}
                    }
                }
                _ => {}
            }),
            Some(Box::new(|sim, _| {
                if sim.custom_counter > 0 && sim.custom_counter < 6 {
                    sim.custom_counter += 1;
                    if sim.custom_counter == 6 {
                        sim.scene = Scene::Skip {
                            with_bag_full_toast: false,
                        };
                    }
                }
            })),
        );
        let cfg = CookingConfig {
            max_rounds: 1,
            max_quality: CookMaxQuality::Blue,
            auto_max_batch: false,
        };
        let (reason, _) = run_cooking_engine(
            cfg,
            AppConfig::default(),
            AssetPaths::default(),
            clock,
            Arc::clone(&frames) as Arc<dyn FrameSource>,
            input,
            [1280, 720],
        );
        assert_eq!(reason, StopReason::Completed);
        assert_eq!(frames.snapshot_counters().3, 1);
    }

    // (b) Post-click `insufficient` button (2 frames) and desaturated grey button (3 frames + >=0.80s) -> Completed.
    for btn_state in [MenuButtonState::Insufficient, MenuButtonState::DisabledGray] {
        let assets = SynthAssets::shared();
        let clock = Arc::new(MockClock::new());
        let input = make_input(1280, 720);
        let frames = ResponsiveFrameSource::new(
            assets,
            Arc::clone(&clock),
            Arc::clone(&input),
            1280,
            720,
            Scene::menu_active(&[SWATCH_NORMAL]),
            Box::new(move |sim, act| {
                if let InputAction::MouseLeftDown(cp) = act {
                    if is_click_in_start_btn(*cp, sim.width, sim.height) {
                        sim.scene = Scene::Menu {
                            button: btn_state,
                            slots: vec![(322, SWATCH_NORMAL)],
                        };
                    }
                }
            }),
            None,
        );
        let cfg = CookingConfig {
            max_rounds: 3,
            max_quality: CookMaxQuality::Blue,
            auto_max_batch: false,
        };
        let (reason, _) = run_cooking_engine(
            cfg,
            AppConfig::default(),
            AssetPaths::default(),
            clock,
            Arc::clone(&frames) as Arc<dyn FrameSource>,
            input,
            [1280, 720],
        );
        assert_eq!(
            reason,
            StopReason::Completed,
            "{btn_state:?} exhaustion must finish with StopReason::Completed"
        );
    }
}

#[test]
fn cook_start_no_response_retry_dual_check_and_timeouts() {
    // (a) Button stays enabled after 1st click, slots stay valid -> retries once after 1.8s
    //     (running dual-frame 140ms check), still no response -> SafetyStop("cook_start_no_response").
    {
        let assets = SynthAssets::shared();
        let clock = Arc::new(MockClock::new());
        let input = make_input(1280, 720);
        let frames = ResponsiveFrameSource::new(
            assets,
            Arc::clone(&clock),
            Arc::clone(&input),
            1280,
            720,
            Scene::menu_active(&[SWATCH_NORMAL]),
            Box::new(|_, _| {}), // Ignore all start clicks!
            None,
        );
        let cfg = CookingConfig {
            max_rounds: 2,
            max_quality: CookMaxQuality::Blue,
            auto_max_batch: false,
        };
        let (reason, _) = run_cooking_engine(
            cfg,
            AppConfig::default(),
            AssetPaths::default(),
            clock,
            Arc::clone(&frames) as Arc<dyn FrameSource>,
            input,
            [1280, 720],
        );
        assert!(matches!(
            reason,
            StopReason::SafetyStop { ref code, .. } if code == "cook_start_no_response"
        ));
        let (starts, _, _, _, _, _, deltas) = frames.snapshot_counters();
        assert_eq!(starts, 2, "must perform initial click + 1 re-verified retry");
        assert!(
            deltas.len() >= 2 && deltas.iter().all(|d| *d >= DOUBLE_CHECK_INTERVAL),
            "both initial fire and 1.8s retry must perform 140ms dual-frame check (deltas={deltas:?})"
        );
    }

    // (b) Slot turns Gold right before the 1.8s retry -> retry dual-frame check blocks with
    //     SafetyStop("gold_slot") and NEVER emits a 2nd click!
    {
        let tmp = make_temp_dir("retry_gold_block");
        let assets = SynthAssets::shared();
        let clock = Arc::new(MockClock::new());
        let input = make_input(1280, 720);
        let frames = ResponsiveFrameSource::new(
            assets,
            Arc::clone(&clock),
            Arc::clone(&input),
            1280,
            720,
            Scene::menu_active(&[SWATCH_NORMAL]),
            Box::new(|sim, act| {
                if let InputAction::MouseLeftDown(cp) = act {
                    if is_click_in_start_btn(*cp, sim.width, sim.height) {
                        // Start click ignored, and slot mutates to Gold before retry!
                        sim.scene = Scene::menu_active(&[SWATCH_GOLD]);
                    }
                }
            }),
            None,
        );
        let mut app_cfg = AppConfig::default();
        app_cfg.diagnostics_dir = tmp.0.clone();
        let cfg = CookingConfig {
            max_rounds: 2,
            max_quality: CookMaxQuality::Blue,
            auto_max_batch: false,
        };
        let (reason, _) = run_cooking_engine(
            cfg,
            app_cfg,
            AssetPaths::default(),
            clock,
            Arc::clone(&frames) as Arc<dyn FrameSource>,
            input,
            [1280, 720],
        );
        assert!(
            matches!(reason, StopReason::SafetyStop { ref code, .. } if code == "gold_slot"),
            "retry recheck must block gold slot before clicking again, got {reason:?}"
        );
        assert_eq!(
            frames.snapshot_counters().0,
            1,
            "must NOT send 2nd click when slot turned gold before retry"
        );
    }

    // (c) Continuously dimmed for 4.5s without leaving main screen -> cook_start_no_response.
    {
        let assets = SynthAssets::shared();
        let clock = Arc::new(MockClock::new());
        let input = make_input(1280, 720);
        let frames = ResponsiveFrameSource::new(
            assets,
            Arc::clone(&clock),
            Arc::clone(&input),
            1280,
            720,
            Scene::menu_active(&[SWATCH_NORMAL]),
            Box::new(|sim, act| {
                if let InputAction::MouseLeftDown(cp) = act {
                    if is_click_in_start_btn(*cp, sim.width, sim.height) {
                        sim.scene = Scene::Menu {
                            button: MenuButtonState::Dimmed,
                            slots: vec![(322, SWATCH_NORMAL)],
                        };
                        sim.extra_frame_advance = Duration::from_millis(250);
                    }
                }
            }),
            None,
        );
        let cfg = CookingConfig {
            max_rounds: 1,
            max_quality: CookMaxQuality::Blue,
            auto_max_batch: false,
        };
        let (reason, _) = run_cooking_engine(
            cfg,
            AppConfig::default(),
            AssetPaths::default(),
            clock,
            Arc::clone(&frames) as Arc<dyn FrameSource>,
            input,
            [1280, 720],
        );
        assert!(matches!(
            reason,
            StopReason::SafetyStop { ref code, .. } if code == "cook_start_no_response"
        ));
    }

    // (d) Stuck in cutscene past 22s -> SafetyStop("round_timeout").
    {
        let assets = SynthAssets::shared();
        let clock = Arc::new(MockClock::new());
        let input = make_input(1280, 720);
        let frames = ResponsiveFrameSource::new(
            assets,
            Arc::clone(&clock),
            Arc::clone(&input),
            1280,
            720,
            Scene::menu_active(&[SWATCH_NORMAL]),
            Box::new(|sim, act| {
                if let InputAction::MouseLeftDown(cp) = act {
                    if is_click_in_start_btn(*cp, sim.width, sim.height) {
                        // Enter Stage2 blank cutscene and never show Skip/Reward/Menu.
                        sim.scene = Scene::Stage2;
                        // Advance virtual clock smoothly per frame so 22s timeout completes quickly in debug builds.
                        sim.extra_frame_advance = Duration::from_millis(500);
                    }
                }
            }),
            None,
        );
        let cfg = CookingConfig {
            max_rounds: 1,
            max_quality: CookMaxQuality::Blue,
            auto_max_batch: false,
        };
        let (reason, _) = run_cooking_engine(
            cfg,
            AppConfig::default(),
            AssetPaths::default(),
            clock,
            Arc::clone(&frames) as Arc<dyn FrameSource>,
            input,
            [1280, 720],
        );
        assert!(
            matches!(reason, StopReason::SafetyStop { ref code, .. } if code == "round_timeout"),
            "stuck cutscene must hit 22s round_timeout, got {reason:?}"
        );
    }
}

#[test]
fn config_compat_defaults_prestart_zero_side_effects_and_release_zero_onnx_check() {
    // 1. CookingConfig serde defaults for missing fields (`max_rounds = 20`, `auto_max_batch = true`) +
    //    fail-closed rejection of deprecated fields (R4).
    let empty: CookingConfig = serde_json::from_str("{}").expect("empty JSON uses defaults");
    assert_eq!(empty, CookingConfig::default());
    assert_eq!(empty.max_rounds, DEFAULT_COOK_MAX_ROUNDS);
    assert_eq!(empty.max_rounds, 20);
    assert_eq!(empty.max_quality, CookMaxQuality::Blue);
    assert!(empty.auto_max_batch);

    let partial: CookingConfig =
        serde_json::from_str(r#"{"max_rounds": 4, "max_quality": "purple"}"#)
            .expect("partial new-schema JSON loads cleanly");
    assert_eq!(partial.max_rounds, 4);
    assert_eq!(partial.max_quality, CookMaxQuality::Purple);
    assert!(partial.auto_max_batch);

    let explicit_false: CookingConfig =
        serde_json::from_str(r#"{"max_rounds": 2, "auto_max_batch": false}"#)
            .expect("explicit auto_max_batch=false loads cleanly");
    assert_eq!(explicit_false.max_rounds, 2);
    assert!(!explicit_false.auto_max_batch);

    for (raw, expected_field) in [
        (r#"{"max_batches": 5}"#, "max_batches"),
        (r#"{"max_batches": null}"#, "max_batches"),
        (r#"{"max_batches": 5, "max_rounds": 5}"#, "max_batches"),
        (
            r#"{"block_high_quality_ingredients": true}"#,
            "block_high_quality_ingredients",
        ),
        (
            r#"{"block_high_quality_ingredients": null, "max_quality": "blue"}"#,
            "block_high_quality_ingredients",
        ),
        (r#"{"max_round": 5}"#, "unknown field"),
    ] {
        let err = serde_json::from_str::<CookingConfig>(raw)
            .expect_err(&format!("must reject legacy/unknown JSON: {raw}"))
            .to_string();
        assert!(
            err.contains(expected_field),
            "expected '{expected_field}' in error for {raw}, got: {err}"
        );
    }

    // 2. Corrupt optional cook_bag_full.png fails fast at Engine::start BEFORE ANY backend/OS side effects.
    let corrupt_dir = make_temp_dir("prestart_corrupt_bag");
    let corrupt_bag_dir = corrupt_dir.0.join("cooking");
    fs::create_dir_all(&corrupt_bag_dir).unwrap();
    fs::write(corrupt_bag_dir.join("cook_bag_full.png"), b"not-a-valid-png").unwrap();

    let assets = SynthAssets::shared();
    let clock = Arc::new(MockClock::new());
    let input = make_input(1280, 720);
    let frames = ResponsiveFrameSource::new(
        assets,
        Arc::clone(&clock),
        Arc::clone(&input),
        1280,
        720,
        Scene::menu_active(&[SWATCH_NORMAL]),
        Box::new(|_, _| {}),
        None,
    );
    let cfg = CookingConfig {
        max_rounds: 0,
        max_quality: CookMaxQuality::Blue,
        auto_max_batch: true,
    };
    let (start_res, reason, _, calls) = run_cooking_engine_full(
        cfg,
        AppConfig::default(),
        AssetPaths {
            templates_dir: corrupt_dir.0.clone(),
            ..AssetPaths::default()
        },
        clock,
        Arc::clone(&frames) as Arc<dyn FrameSource>,
        Arc::clone(&input),
        [1280, 720],
    );
    assert!(
        matches!(start_res, Err(EngineError::Internal(ref msg)) if msg.contains("load cooking vision templates")),
        "corrupt bag_full template must fail prestart cleanly, got {start_res:?}"
    );
    assert!(
        matches!(reason, StopReason::TaskError(ref msg) if msg.contains("load cooking vision templates")),
        "expected TaskError on corrupt bag_full template, got {reason:?}"
    );
    assert_eq!(
        calls.total_side_effects(),
        0,
        "prestart failure must happen BEFORE any backend/OS side effects (calls={calls:?})"
    );
    assert!(!input.is_armed());
    assert!(input.recorded().is_empty());

    // 3. Release-active zero-ONNX runtime hard check.
    assert!(ensure_cooking_has_no_models(false).is_ok());
    let onnx_err = ensure_cooking_has_no_models(true).unwrap_err();
    assert!(matches!(
        onnx_err,
        RuntimeError::Other(ref msg) if msg.contains("forbids loaded ONNX models")
    ));
}

#[test]
fn hq_confirm_permit_blocks_when_next_frame_loses_hq_hit_r1() {
    let assets = SynthAssets::shared();
    let vision = Arc::new(CookingVision::new().unwrap());
    let clock = Arc::new(MockClock::new());
    let base = clock.now();

    let hq_frame = Frame {
        seq: 10,
        captured_at: base,
        captured_at_reliable: true,
        system_relative_time_100ns: None,
        geometry_epoch: 1,
        width: 1280,
        height: 720,
        bgr: Scene::HqModal {
            template_confirmed: true,
        }
        .render_at_resolution(&assets, 1280, 720),
    };
    // Next frame `seq = 11` has NO HQ modal (e.g. menu / transition / occlusion).
    let no_hq_frame = Frame {
        seq: 11,
        captured_at: base + Duration::from_millis(31),
        captured_at_reliable: true,
        system_relative_time_100ns: None,
        geometry_epoch: 1,
        width: 1280,
        height: 720,
        bgr: Scene::menu_active(&[SWATCH_NORMAL]).render_at_resolution(&assets, 1280, 720),
    };

    // Guard receives `no_hq_frame` as `latest_frame` right when `click_left(confirm)` fires!
    let frames = Arc::new(crate::platform::ReplayFrameSource::from_frames(vec![
        no_hq_frame.clone(),
    ]));
    let input = make_input(1280, 720);
    input.arm(12).unwrap();
    let ctx = TaskContext::new(
        12,
        frames,
        Arc::clone(&input) as Arc<dyn InputController>,
        Arc::new(StopSignal::new()),
        Arc::clone(&clock) as Arc<dyn Clock>,
        Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
        None,
    );

    let guard = HqPreEmitGuard::new(vision, Arc::clone(&clock) as Arc<dyn Clock>, true);
    let hook_guard = Arc::clone(&guard);
    ctx.register_pre_emit_hook(Arc::new(move |f, a| hook_guard.evaluate(f, a)));

    // Grant permit for `seq = 10` (the verified dual-template HQ frame).
    guard.grant_confirm_permit(hq_frame.seq, clock.now() + Duration::from_millis(250));
    let res = ctx.click_left(HQ_CONFIRM_FALLBACK, &hq_frame);
    guard.revoke_confirm_permit();

    assert!(
        matches!(
            res,
            Err(RuntimeError::EmitBlocked(EmitBlockReason::HighQualityModal { .. }))
        ),
        "confirm click MUST be blocked when newest frame switches to a non-HQ frame, got {res:?}"
    );
    assert!(
        input.recorded().is_empty(),
        "blocked confirm click must NEVER reach InputController"
    );
    // Verify `round_confirm_count` was NOT incremented on blocked confirm.
    assert_eq!(guard.state.lock().unwrap().round_confirm_count, 0);
}

#[test]
fn bag_full_toast_checked_before_esc_within_throttle_window_and_startup_r3() {
    let tpl_dir = make_temp_dir("r3_bag_before_esc");
    let assets = SynthAssets::shared();
    assets.write_bag_full_template_to(&tpl_dir.0);
    let asset_paths = AssetPaths {
        templates_dir: tpl_dir.0.clone(),
        ..AssetPaths::default()
    };

    // (a) Post-click: frame 1 after click (t=0) is clean Stage2 (consumes throttled check -> next due at t+250ms).
    //     Frame 2 (t=100ms, `check_due == false`!) shows BOTH Skip prompt AND backpack-full toast.
    //     Mandatory pre-`[Esc]` check MUST catch `backpack_full` with 0 Esc presses!
    {
        let clock = Arc::new(MockClock::new());
        let input = make_input(1280, 720);
        let frames = ResponsiveFrameSource::new(
            Arc::clone(&assets),
            Arc::clone(&clock),
            Arc::clone(&input),
            1280,
            720,
            Scene::menu_active(&[SWATCH_NORMAL]),
            Box::new(|sim, act| {
                if let InputAction::MouseLeftDown(cp) = act {
                    if is_click_in_start_btn(*cp, sim.width, sim.height) {
                        sim.custom_counter = 1;
                        sim.scene = Scene::Stage2; // first post-click frame: no toast, no skip
                    }
                }
            }),
            Some(Box::new(|sim, _| {
                if sim.custom_counter == 1 {
                    sim.custom_counter = 2;
                } else if sim.custom_counter == 2 {
                    sim.custom_counter = 3;
                    // Arrives 100ms later while 250ms throttle has NOT elapsed yet!
                    sim.scene = Scene::Skip {
                        with_bag_full_toast: true,
                    };
                }
            })),
        );
        let cfg = CookingConfig {
            max_rounds: 0,
            max_quality: CookMaxQuality::Blue,
            auto_max_batch: false,
        };
        let (reason, _) = run_cooking_engine(
            cfg,
            AppConfig::default(),
            asset_paths.clone(),
            clock,
            Arc::clone(&frames) as Arc<dyn FrameSource>,
            input,
            [1280, 720],
        );
        assert!(
            matches!(reason, StopReason::SafetyStop { ref code, .. } if code == "backpack_full"),
            "expected SafetyStop(backpack_full) before [Esc] inside throttle window, got {reason:?}"
        );
        assert_eq!(
            frames.snapshot_counters().3,
            0,
            "must NOT send [Esc] before checking backpack_full on the Skip frame"
        );
    }

    // (b) Startup cleanup path: begins on Skip frame WITH backpack-full toast -> must stop before `[Esc]`.
    {
        let clock = Arc::new(MockClock::new());
        let input = make_input(1280, 720);
        let frames = ResponsiveFrameSource::new(
            assets,
            Arc::clone(&clock),
            Arc::clone(&input),
            1280,
            720,
            Scene::Skip {
                with_bag_full_toast: true,
            },
            Box::new(|_, _| {}),
            None,
        );
        let cfg = CookingConfig {
            max_rounds: 0,
            max_quality: CookMaxQuality::Blue,
            auto_max_batch: false,
        };
        let (reason, _) = run_cooking_engine(
            cfg,
            AppConfig::default(),
            asset_paths,
            clock,
            Arc::clone(&frames) as Arc<dyn FrameSource>,
            input,
            [1280, 720],
        );
        assert!(
            matches!(reason, StopReason::SafetyStop { ref code, .. } if code == "backpack_full"),
            "startup cleanup must catch backpack_full before sending [Esc], got {reason:?}"
        );
        assert_eq!(frames.snapshot_counters().3, 0);
    }
}

#[test]
fn retry_reuses_initial_expected_rows_and_blocks_missing_slot_r5() {
    let tmp = make_temp_dir("r5_retry_expected_rows");
    let assets = SynthAssets::shared();
    let clock = Arc::new(MockClock::new());
    let input = make_input(1280, 720);

    let frames = ResponsiveFrameSource::new(
        assets,
        Arc::clone(&clock),
        Arc::clone(&input),
        1280,
        720,
        // Initial pre-fire confirms 2 slots (y=322 Normal, y=415 Blue).
        Scene::menu_active(&[SWATCH_NORMAL, SWATCH_BLUE]),
        Box::new(|sim, act| {
            if let InputAction::MouseLeftDown(cp) = act {
                if is_click_in_start_btn(*cp, sim.width, sim.height) {
                    // Click gets no response, AND slot #2 disappears on ALL subsequent frames!
                    sim.scene = Scene::menu_active(&[SWATCH_NORMAL]);
                }
            }
        }),
        None,
    );
    let mut app_cfg = AppConfig::default();
    app_cfg.diagnostics_dir = tmp.0.clone();
    let cfg = CookingConfig {
        max_rounds: 2,
        max_quality: CookMaxQuality::Blue,
        auto_max_batch: false,
    };
    let (reason, _) = run_cooking_engine(
        cfg,
        app_cfg,
        AssetPaths::default(),
        clock,
        Arc::clone(&frames) as Arc<dyn FrameSource>,
        input,
        [1280, 720],
    );
    assert!(
        matches!(reason, StopReason::SafetyStop { ref code, .. } if code == "unknown_slot"),
        "1.8s retry losing slot #2 confirmed on initial fire MUST fail closed as unknown_slot, got {reason:?}"
    );
    assert_eq!(
        frames.snapshot_counters().0,
        1,
        "must NOT send 2nd click when 1.8s retry dropped a previously confirmed slot"
    );
}

#[test]
fn continuous_frame_change_during_hq_confirm_still_hits_timeout_r7() {
    struct AlwaysAdvancingHqSource {
        inner: Arc<ResponsiveFrameSource>,
        in_modal: AtomicBool,
    }
    impl FrameSource for AlwaysAdvancingHqSource {
        fn latest_frame(&self) -> Option<Arc<Frame>> {
            if self.in_modal.load(Ordering::SeqCst) {
                // Every time PreEmitHook inspects latest_frame during HQ confirm, emit a brand-new
                // seq so `permit.frame_seq != frame.seq` triggers continuously!
                let mut g = self.inner.inner.lock().unwrap();
                g.extra_frame_advance = Duration::from_millis(200);
                return Some(self.inner.emit_frame(&mut g, false, None));
            }
            self.inner.latest_frame()
        }
        fn wait_frame_after_seq(
            &self,
            prev_seq: u64,
            timeout: Duration,
        ) -> Result<Arc<Frame>, PlatformError> {
            let f = self.inner.wait_frame_after_seq(prev_seq, timeout)?;
            if matches!(
                self.inner.inner.lock().unwrap().scene,
                Scene::HqModal { .. }
            ) {
                self.in_modal.store(true, Ordering::SeqCst);
            }
            Ok(f)
        }
        fn capture_fresh_after(
            &self,
            after: Instant,
            timeout: Duration,
        ) -> Result<Arc<Frame>, PlatformError> {
            self.inner.capture_fresh_after(after, timeout)
        }
    }

    let assets = SynthAssets::shared();
    let clock = Arc::new(MockClock::new());
    let input = make_input(1280, 720);
    let base = ResponsiveFrameSource::new(
        assets,
        Arc::clone(&clock),
        Arc::clone(&input),
        1280,
        720,
        Scene::menu_active(&[SWATCH_PURPLE]),
        Box::new(|sim, act| {
            if let InputAction::MouseLeftDown(cp) = act {
                if is_click_in_start_btn(*cp, sim.width, sim.height) {
                    sim.scene = Scene::HqModal {
                        template_confirmed: true,
                    };
                }
            }
        }),
        None,
    );
    let src = Arc::new(AlwaysAdvancingHqSource {
        inner: Arc::clone(&base),
        in_modal: AtomicBool::new(false),
    });
    let cfg = CookingConfig {
        max_rounds: 1,
        max_quality: CookMaxQuality::Purple,
        auto_max_batch: false,
    };
    let (reason, _) = run_cooking_engine(
        cfg,
        AppConfig::default(),
        AssetPaths::default(),
        clock,
        src as Arc<dyn FrameSource>,
        input,
        [1280, 720],
    );
    assert!(
        matches!(reason, StopReason::SafetyStop { ref code, .. } if code == "cook_start_no_response" || code == "round_timeout"),
        "continuous frame-change HQ confirm race MUST still terminate on timeout, got {reason:?}"
    );
    assert_eq!(base.snapshot_counters().2, 0, "no mismatched confirm click may reach HAL");
}

#[test]
fn single_frame_button_flicker_does_not_count_round_r8() {
    let assets = SynthAssets::shared();
    let clock = Arc::new(MockClock::new());
    let input = make_input(1280, 720);

    let frames = ResponsiveFrameSource::new(
        assets,
        Arc::clone(&clock),
        Arc::clone(&input),
        1280,
        720,
        Scene::menu_active(&[SWATCH_NORMAL]),
        Box::new(|sim, act| {
            if let InputAction::MouseLeftDown(cp) = act {
                if is_click_in_start_btn(*cp, sim.width, sim.height) && sim.start_clicks == 1 {
                    // After 1st start click: 1 single UI redraw flicker frame (no button, no skip/reward),
                    // then immediately back to active Menu (still ignoring clicks).
                    sim.custom_counter = 1;
                    sim.scene = Scene::Stage2;
                }
            }
        }),
        Some(Box::new(|sim, _| {
            if sim.custom_counter == 1 {
                sim.custom_counter = 2;
            } else if sim.custom_counter == 2 {
                sim.custom_counter = 3;
                sim.scene = Scene::menu_active(&[SWATCH_NORMAL]);
            }
        })),
    );
    let cfg = CookingConfig {
        max_rounds: 1,
        max_quality: CookMaxQuality::Blue,
        auto_max_batch: false,
    };
    let (reason, _) = run_cooking_engine(
        cfg,
        AppConfig::default(),
        AssetPaths::default(),
        clock,
        Arc::clone(&frames) as Arc<dyn FrameSource>,
        input,
        [1280, 720],
    );
    assert!(
        matches!(reason, StopReason::SafetyStop { ref code, .. } if code == "cook_start_no_response"),
        "1-frame button flicker must NOT falsely complete max_rounds=1, got {reason:?}"
    );
}

#[test]
fn alternating_disabled_gray_and_insufficient_never_false_exhausts_r9() {
    let assets = SynthAssets::shared();
    let clock = Arc::new(MockClock::new());
    let input = make_input(1280, 720);

    let frames = ResponsiveFrameSource::new(
        assets,
        Arc::clone(&clock),
        Arc::clone(&input),
        1280,
        720,
        Scene::menu_active(&[SWATCH_NORMAL]),
        Box::new(|sim, act| match act {
            InputAction::MouseLeftDown(cp) if is_click_in_start_btn(*cp, sim.width, sim.height) => {
                // Start 4-frame alternating DisabledGray / Insufficient sequence before real Skip!
                sim.custom_counter = 1;
                sim.scene = Scene::Menu {
                    button: MenuButtonState::DisabledGray,
                    slots: vec![(322, SWATCH_NORMAL)],
                };
            }
            InputAction::KeyDown(LogicalKey::Cancel)
                if matches!(sim.scene, Scene::Skip { .. }) =>
            {
                sim.scene = Scene::Stage2;
            }
            InputAction::MouseLeftDown(cp)
                if is_click_near_ref(*cp, SAFE_CONTINUE_CLICK, sim.width, sim.height, 25) =>
            {
                match sim.scene {
                    Scene::Stage2 => sim.scene = Scene::Reward,
                    Scene::Reward => sim.scene = Scene::menu_active(&[SWATCH_NORMAL]),
                    _ => {}
                }
            }
            _ => {}
        }),
        Some(Box::new(|sim, _| {
            if sim.custom_counter > 0 && sim.custom_counter < 6 {
                sim.custom_counter += 1;
                sim.scene = match sim.custom_counter {
                    2 => Scene::Menu {
                        button: MenuButtonState::DisabledGray,
                        slots: vec![(322, SWATCH_NORMAL)],
                    },
                    3 => Scene::Menu {
                        button: MenuButtonState::Insufficient,
                        slots: vec![(322, SWATCH_NORMAL)],
                    },
                    4 => Scene::Menu {
                        button: MenuButtonState::DisabledGray,
                        slots: vec![(322, SWATCH_NORMAL)],
                    },
                    5 => Scene::Menu {
                        button: MenuButtonState::Insufficient,
                        slots: vec![(322, SWATCH_NORMAL)],
                    },
                    _ => Scene::Skip {
                        with_bag_full_toast: false,
                    },
                };
            }
        })),
    );
    let cfg = CookingConfig {
        max_rounds: 1,
        max_quality: CookMaxQuality::Blue,
        auto_max_batch: false,
    };
    let (reason, _) = run_cooking_engine(
        cfg,
        AppConfig::default(),
        AssetPaths::default(),
        clock,
        Arc::clone(&frames) as Arc<dyn FrameSource>,
        input,
        [1280, 720],
    );
    assert_eq!(
        reason,
        StopReason::Completed,
        "alternating DisabledGray/Insufficient must not abort early before cutscene"
    );
    assert_eq!(
        frames.snapshot_counters().3,
        1,
        "must have actually entered cutscene and sent [Esc] (not aborted early as exhausted)"
    );
}

#[test]
fn structural_only_hq_modal_blocked_uniformly_across_all_phases_r10() {
    let assets = SynthAssets::shared();

    // 1. Startup preflight: structural-only HQ modal (no cook button visible) -> cancels & returns hq_structural_only_block!
    {
        let clock = Arc::new(MockClock::new());
        let input = make_input(1280, 720);
        let frames = ResponsiveFrameSource::new(
            Arc::clone(&assets),
            Arc::clone(&clock),
            Arc::clone(&input),
            1280,
            720,
            Scene::HqModal {
                template_confirmed: false,
            },
            Box::new(|sim, act| {
                if let InputAction::MouseLeftDown(cp) = act {
                    if is_click_near_ref(*cp, HQ_CANCEL_FALLBACK, sim.width, sim.height, 60) {
                        sim.scene = Scene::menu_active(&[SWATCH_NORMAL]);
                    }
                }
            }),
            None,
        );
        let cfg = CookingConfig {
            max_rounds: 1,
            max_quality: CookMaxQuality::Purple,
            auto_max_batch: false,
        };
        let (reason, _) = run_cooking_engine(
            cfg,
            AppConfig::default(),
            AssetPaths::default(),
            clock,
            Arc::clone(&frames) as Arc<dyn FrameSource>,
            input,
            [1280, 720],
        );
        assert!(
            matches!(reason, StopReason::SafetyStop { ref code, .. } if code == "hq_structural_only_block"),
            "startup structural-only HQ modal must cancel & stop with hq_structural_only_block, got {reason:?}"
        );
        let (starts, cancels, confirms, _, _, _, _) = frames.snapshot_counters();
        assert_eq!(starts, 0);
        assert_eq!(cancels, 1);
        assert_eq!(confirms, 0);
    }

    // 2. Settled menu phase: frame 1 is menu (passes startup wait), frame 2 (menu read) is structural-only HQ modal!
    {
        let clock = Arc::new(MockClock::new());
        let input = make_input(1280, 720);
        let frames = ResponsiveFrameSource::new(
            Arc::clone(&assets),
            Arc::clone(&clock),
            Arc::clone(&input),
            1280,
            720,
            Scene::menu_active(&[SWATCH_NORMAL]),
            Box::new(|sim, act| {
                if let InputAction::MouseLeftDown(cp) = act {
                    if is_click_near_ref(*cp, HQ_CANCEL_FALLBACK, sim.width, sim.height, 60) {
                        sim.scene = Scene::menu_active(&[SWATCH_NORMAL]);
                    }
                }
            }),
            Some(Box::new(|sim, _| {
                sim.custom_counter += 1;
                if sim.custom_counter == 2 {
                    sim.scene = Scene::HqModal {
                        template_confirmed: false,
                    };
                }
            })),
        );
        let cfg = CookingConfig {
            max_rounds: 1,
            max_quality: CookMaxQuality::Gold,
            auto_max_batch: false,
        };
        let (reason, _) = run_cooking_engine(
            cfg,
            AppConfig::default(),
            AssetPaths::default(),
            clock,
            Arc::clone(&frames) as Arc<dyn FrameSource>,
            input,
            [1280, 720],
        );
        assert!(
            matches!(reason, StopReason::SafetyStop { ref code, .. } if code == "hq_structural_only_block"),
            "menu-phase structural-only HQ modal must stop with hq_structural_only_block, got {reason:?}"
        );
        let (starts, cancels, confirms, _, _, _, _) = frames.snapshot_counters();
        assert_eq!(starts, 0);
        assert_eq!(cancels, 1);
        assert_eq!(confirms, 0);
    }

    // 3. Dual-frame pre-fire verification: frame 2 (capture_fresh_after) switches to structural-only HQ modal!
    {
        let clock = Arc::new(MockClock::new());
        let input = make_input(1280, 720);
        let frames = ResponsiveFrameSource::new(
            Arc::clone(&assets),
            Arc::clone(&clock),
            Arc::clone(&input),
            1280,
            720,
            Scene::menu_active(&[SWATCH_NORMAL]),
            Box::new(|sim, act| {
                if let InputAction::MouseLeftDown(cp) = act {
                    if is_click_near_ref(*cp, HQ_CANCEL_FALLBACK, sim.width, sim.height, 60) {
                        sim.scene = Scene::menu_active(&[SWATCH_NORMAL]);
                    }
                }
            }),
            Some(Box::new(|sim, is_fresh_after| {
                if is_fresh_after {
                    sim.scene = Scene::HqModal {
                        template_confirmed: false,
                    };
                }
            })),
        );
        let cfg = CookingConfig {
            max_rounds: 1,
            max_quality: CookMaxQuality::Blue,
            auto_max_batch: false,
        };
        let (reason, _) = run_cooking_engine(
            cfg,
            AppConfig::default(),
            AssetPaths::default(),
            clock,
            Arc::clone(&frames) as Arc<dyn FrameSource>,
            input,
            [1280, 720],
        );
        assert!(
            matches!(reason, StopReason::SafetyStop { ref code, .. } if code == "hq_structural_only_block"),
            "dual-frame structural-only HQ modal must stop with hq_structural_only_block, got {reason:?}"
        );
        let (starts, cancels, confirms, _, _, _, _) = frames.snapshot_counters();
        assert_eq!(starts, 0);
        assert_eq!(cancels, 1);
        assert_eq!(confirms, 0);
    }

    // 4. Post-click Priority 1 under Blue tier: structural-only HQ modal -> hq_structural_only_block.
    {
        let clock = Arc::new(MockClock::new());
        let input = make_input(1280, 720);
        let frames = ResponsiveFrameSource::new(
            assets,
            Arc::clone(&clock),
            Arc::clone(&input),
            1280,
            720,
            Scene::menu_active(&[SWATCH_NORMAL]),
            Box::new(|sim, act| {
                if let InputAction::MouseLeftDown(cp) = act {
                    if is_click_in_start_btn(*cp, sim.width, sim.height) {
                        sim.scene = Scene::HqModal {
                            template_confirmed: false,
                        };
                    } else if is_click_near_ref(*cp, HQ_CANCEL_FALLBACK, sim.width, sim.height, 60)
                    {
                        sim.scene = Scene::menu_active(&[SWATCH_NORMAL]);
                    }
                }
            }),
            None,
        );
        let cfg = CookingConfig {
            max_rounds: 1,
            max_quality: CookMaxQuality::Blue,
            auto_max_batch: false,
        };
        let (reason, _) = run_cooking_engine(
            cfg,
            AppConfig::default(),
            AssetPaths::default(),
            clock,
            Arc::clone(&frames) as Arc<dyn FrameSource>,
            input,
            [1280, 720],
        );
        assert!(
            matches!(reason, StopReason::SafetyStop { ref code, .. } if code == "hq_structural_only_block"),
            "post-click structural-only HQ modal under Blue must stop with hq_structural_only_block, got {reason:?}"
        );
        let (starts, cancels, confirms, _, _, _, _) = frames.snapshot_counters();
        assert_eq!(starts, 1);
        assert_eq!(cancels, 1);
        assert_eq!(confirms, 0);
    }
}

#[test]
fn bag_full_template_removed_or_oversized_after_prestart_is_caught_r2_1() {
    let assets = SynthAssets::shared();
    let cfg = CookingConfig {
        max_rounds: 0,
        max_quality: CookMaxQuality::Blue,
        auto_max_batch: false,
    };

    // Part A: `validate_prestart` passes while valid `cook_bag_full.png` exists, then file is
    // removed before a direct `cooking::run` call -> `run` still allows `max_rounds = 0` and exits
    // cleanly with `Ok(())` once ingredients are `Insufficient`.
    {
        let tpl_dir = make_temp_dir("r2_1_removed");
        assets.write_bag_full_template_to(&tpl_dir.0);
        let asset_paths = AssetPaths {
            templates_dir: tpl_dir.0.clone(),
            ..AssetPaths::default()
        };
        let pre = validate_prestart(&cfg, &asset_paths).expect("prestart passes with template");
        assert!(pre.has_bag_full_template());

        fs::remove_file(tpl_dir.0.join("cooking").join("cook_bag_full.png")).unwrap();

        let clock = Arc::new(MockClock::new());
        let input = make_input(1280, 720);
        input.arm(21).unwrap();
        let frames = ResponsiveFrameSource::new(
            Arc::clone(&assets),
            Arc::clone(&clock),
            Arc::clone(&input),
            1280,
            720,
            Scene::Menu {
                button: MenuButtonState::Insufficient,
                slots: vec![(322, SWATCH_NORMAL)],
            },
            Box::new(|_, _| {}),
            None,
        );
        let ctx = TaskContext::new(
            21,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            clock,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );
        run(&cfg, &ctx, &asset_paths)
            .expect("max_rounds=0 without bag_full must allow start and complete on Insufficient");
        assert!(input.recorded().is_empty());
    }

    // Part B: valid `cook_bag_full.png` replaced with oversized (> BACKPACK_TOAST_ROI 550x135) PNG
    // before direct `cooking::run` -> `run` fails closed with TemplateTooLarge error (not silently
    // treated as absent) and emits zero inputs.
    {
        let tpl_dir = make_temp_dir("r2_1_oversized");
        assets.write_bag_full_template_to(&tpl_dir.0);
        let asset_paths = AssetPaths {
            templates_dir: tpl_dir.0.clone(),
            ..AssetPaths::default()
        };
        validate_prestart(&cfg, &asset_paths).expect("prestart passes with valid template");

        let bag_path = tpl_dir.0.join("cooking").join("cook_bag_full.png");
        let file = fs::File::create(&bag_path).unwrap();
        let mut enc = png::Encoder::new(std::io::BufWriter::new(file), 600, 160);
        enc.set_color(png::ColorType::Grayscale);
        enc.set_depth(png::BitDepth::Eight);
        let mut writer = enc.write_header().unwrap();
        writer.write_image_data(&vec![128u8; 600 * 160]).unwrap();
        writer.finish().unwrap();

        let clock = Arc::new(MockClock::new());
        let input = make_input(1280, 720);
        input.arm(22).unwrap();
        let frames = ResponsiveFrameSource::new(
            Arc::clone(&assets),
            Arc::clone(&clock),
            Arc::clone(&input),
            1280,
            720,
            Scene::menu_active(&[SWATCH_NORMAL]),
            Box::new(|_, _| {}),
            None,
        );
        let ctx = TaskContext::new(
            22,
            frames,
            Arc::clone(&input) as Arc<dyn InputController>,
            Arc::new(StopSignal::new()),
            clock,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        );
        let err = run(&cfg, &ctx, &asset_paths).unwrap_err();
        assert!(
            matches!(
                err,
                RuntimeError::Internal(ref msg)
                    if msg.contains("600x160") && msg.contains("550x135")
            ),
            "expected TemplateTooLarge error mentioning 600x160 and 550x135, got {err:?}"
        );
        assert!(input.recorded().is_empty());
    }

    // Part C: Engine::start reuses the single already-validated `Arc<CookingVision>` via TaskContext,
    // so even if the file disappears during `preflight()`, the running task keeps its validated
    // bag-full template and still intercepts the backpack-full toast cleanly.
    {
        struct DeleteInPreflightBackend {
            clock: Arc<MockClock>,
            frames: Arc<dyn FrameSource>,
            input: Arc<MockInputController>,
            bag_path: PathBuf,
        }
        impl EngineBackend for DeleteInPreflightBackend {
            fn clock(&self) -> Arc<dyn Clock> {
                Arc::clone(&self.clock) as Arc<dyn Clock>
            }
            fn release_residual_inputs(&self) -> Result<(), PlatformError> {
                Ok(())
            }
            fn preflight(&self) -> Result<PreflightResult, RuntimeError> {
                let _ = fs::remove_file(&self.bag_path);
                Ok(PreflightResult {
                    hwnd: 1,
                    client_size: [1280, 720],
                    hdr: HdrStatus {
                        is_hdr: false,
                        is_acm_only: false,
                        white_nits: 203.0,
                    },
                })
            }
            fn ensure_foreground(
                &self,
                _hwnd: isize,
                _stop: &StopSignal,
                _timeout: Duration,
            ) -> Result<(), RuntimeError> {
                Ok(())
            }
            fn start_capture_and_safety(
                &self,
                _preflight: &PreflightResult,
                run_id: u64,
                _config: &AppConfig,
                _stop: Arc<StopSignal>,
            ) -> Result<PreparedRun, RuntimeError> {
                self.input.arm(run_id).map_err(RuntimeError::Platform)?;
                Ok(PreparedRun {
                    frames: Arc::clone(&self.frames),
                    input: Arc::clone(&self.input) as Arc<dyn InputController>,
                    guards: None,
                })
            }
        }

        let _hook_lock = crate::platform::emergency::lock_global_hook_tests();
        let tpl_dir = make_temp_dir("r2_1_engine_reuse");
        assets.write_bag_full_template_to(&tpl_dir.0);
        let bag_path = tpl_dir.0.join("cooking").join("cook_bag_full.png");
        let asset_paths = AssetPaths {
            templates_dir: tpl_dir.0.clone(),
            ..AssetPaths::default()
        };
        let clock = Arc::new(MockClock::new());
        let input = make_input(1280, 720);
        let frames = ResponsiveFrameSource::new(
            assets,
            Arc::clone(&clock),
            Arc::clone(&input),
            1280,
            720,
            Scene::Skip {
                with_bag_full_toast: true,
            },
            Box::new(|_, _| {}),
            None,
        );
        let backend = Arc::new(DeleteInPreflightBackend {
            clock,
            frames: Arc::clone(&frames) as Arc<dyn FrameSource>,
            input,
            bag_path: bag_path.clone(),
        });
        let engine = Engine::with_backend(
            AppConfig::default(),
            asset_paths,
            backend,
            LogRing::new(DEFAULT_LOG_RING_CAPACITY),
            default_task_runner(),
        );
        engine.start(TaskConfig::Cooking(cfg)).expect("start succeeds");
        let status = engine
            .wait_until_stopped(Duration::from_secs(15))
            .expect("finishes promptly");
        assert!(!bag_path.exists(), "preflight deleted template on disk");
        assert!(
            matches!(
                status.phase,
                EnginePhase::Stopped {
                    reason: StopReason::SafetyStop { ref code, .. },
                    ..
                } if code == "backpack_full"
            ),
            "reused validated CookingVision must still detect backpack_full toast, got {:?}",
            status.phase
        );
        assert_eq!(frames.snapshot_counters().3, 0);
    }
}

// ===========================================================================
// PR-4: Automatic per-round batch maximization (`auto_max_batch`) tests
// ===========================================================================

const PLUS_REF_PT: RefPoint = RefPoint::new(986, 669);
const PLUS_PARK_REF_PT: RefPoint = RefPoint::new(986 - QUANTITY_PLUS_CURSOR_PARK_DX, 669);
const SLIDER_KNOB_START_REF_PT: RefPoint = RefPoint::new(795, 669);

#[test]
fn auto_max_batch_slider_drag_parks_cursor_rechecks_dual_frame_and_completes_round() {
    let assets = SynthAssets::shared();
    let clock = Arc::new(MockClock::new());
    let input = make_input(1280, 720);

    // Start at qty=1 (knob at x=795, active `+`). Dragging knob -> MAX (dimmed `+`),
    // then complete a full cooking round via Skip -> Stage2 -> Reward -> Menu.
    let frames = ResponsiveFrameSource::new(
        assets,
        Arc::clone(&clock),
        Arc::clone(&input),
        1280,
        720,
        Scene::menu_batch(
            MenuButtonState::Active,
            &[SWATCH_NORMAL, SWATCH_BLUE],
            true,
            Some(795),
            None,
        ),
        Box::new(|sim, act| match act {
            InputAction::MouseLeftDown(cp)
                if is_click_near_ref(*cp, SLIDER_KNOB_START_REF_PT, sim.width, sim.height, 16) =>
            {
                sim.custom_counter += 1; // slider drag started
                sim.scene = Scene::menu_batch(
                    MenuButtonState::Active,
                    &[SWATCH_NORMAL, SWATCH_BLUE],
                    false, // reached MAX -> `+` dimmed
                    Some(954),
                    Some(954),
                );
            }
            InputAction::MouseLeftDown(cp) if is_click_in_start_btn(*cp, sim.width, sim.height) => {
                sim.scene = Scene::Skip {
                    with_bag_full_toast: false,
                };
            }
            InputAction::KeyDown(LogicalKey::Cancel)
                if matches!(sim.scene, Scene::Skip { .. }) =>
            {
                sim.scene = Scene::Stage2;
            }
            InputAction::MouseLeftDown(cp)
                if is_click_near_ref(*cp, SAFE_CONTINUE_CLICK, sim.width, sim.height, 25) =>
            {
                match sim.scene {
                    Scene::Stage2 => sim.scene = Scene::Reward,
                    Scene::Reward => {
                        sim.scene = Scene::menu_batch(
                            MenuButtonState::Active,
                            &[SWATCH_NORMAL, SWATCH_BLUE],
                            true,
                            Some(795),
                            None,
                        );
                    }
                    _ => {}
                }
            }
            _ => {}
        }),
        None,
    );

    let cfg = CookingConfig {
        max_rounds: 1,
        max_quality: CookMaxQuality::Blue,
        auto_max_batch: true,
    };
    let (reason, onnx_loaded) = run_cooking_engine(
        cfg,
        AppConfig::default(),
        AssetPaths::default(),
        clock,
        Arc::clone(&frames) as Arc<dyn FrameSource>,
        Arc::clone(&input),
        [1280, 720],
    );

    assert_eq!(reason, StopReason::Completed);
    assert!(!onnx_loaded);
    let (starts, cancels, _, escs, _, _, deltas) = frames.snapshot_counters();
    assert_eq!(starts, 1, "must click start exactly once after post-drag dual check");
    assert_eq!(cancels, 0);
    assert_eq!(escs, 1);
    assert!(
        deltas.len() >= 2 && deltas.iter().all(|d| *d >= DOUBLE_CHECK_INTERVAL),
        "must perform post-drag dual-frame >= 140ms causal verification (deltas={deltas:?})"
    );

    // Inspect recorded actions to prove exact order:
    // 1. Slider drag MouseLeftDown near (795, 669) -> MoveAbs to drag_end (954, 669) -> MouseLeftUp
    // 2. Cursor park MoveAbs to (902, 669) (`plus_cx - 84`)
    // 3. Start button MouseLeftDown only AFTER cursor park and dual-frame recheck.
    let recorded = input.recorded();
    let drag_down_idx = recorded
        .iter()
        .position(|r| {
            matches!(
                r,
                RecordedInput::Action(InputAction::MouseLeftDown(cp))
                    if is_click_near_ref(*cp, SLIDER_KNOB_START_REF_PT, 1280, 720, 16)
            )
        })
        .expect("must drag slider knob from (795, 669)");
    let drag_end_move_idx = recorded[drag_down_idx..]
        .iter()
        .position(|r| {
            matches!(
                r,
                RecordedInput::Action(InputAction::MoveAbs(cp))
                    if is_click_near_ref(*cp, RefPoint::new(954, 669), 1280, 720, 3)
            )
        })
        .map(|i| drag_down_idx + i)
        .expect("slider drag must reach drag_end (954, 669)");
    let park_idx = recorded[drag_end_move_idx..]
        .iter()
        .position(|r| {
            matches!(
                r,
                RecordedInput::Action(InputAction::MoveAbs(cp))
                    if is_click_near_ref(*cp, PLUS_PARK_REF_PT, 1280, 720, 3)
            )
        })
        .map(|i| drag_end_move_idx + i)
        .expect("must park cursor at plus_cx - 84 (902, 669) after slider drag");
    let start_idx = recorded
        .iter()
        .position(|r| {
            matches!(
                r,
                RecordedInput::Action(InputAction::MouseLeftDown(cp))
                    if is_click_in_start_btn(*cp, 1280, 720)
            )
        })
        .expect("must click start button after dual-frame recheck");
    assert!(drag_down_idx < drag_end_move_idx && drag_end_move_idx < park_idx && park_idx < start_idx);
}

#[test]
fn auto_max_batch_fallback_plus_clicks_and_6_action_budget_cap() {
    // Part A: Slider drag stops short of MAX -> fallback `+` clicks (with cursor park at `plus_cx - 84`)
    //         until `+` dims, then proceeds to start & complete round.
    {
        let assets = SynthAssets::shared();
        let clock = Arc::new(MockClock::new());
        let input = make_input(1280, 720);

        let frames = ResponsiveFrameSource::new(
            assets,
            Arc::clone(&clock),
            Arc::clone(&input),
            1280,
            720,
            Scene::menu_batch(
                MenuButtonState::Active,
                &[SWATCH_NORMAL],
                true,
                Some(795),
                None,
            ),
            Box::new(|sim, act| match act {
                InputAction::MouseLeftDown(cp)
                    if is_click_near_ref(*cp, SLIDER_KNOB_START_REF_PT, sim.width, sim.height, 16) =>
                {
                    // Slider drag stopped short at qty=3 (`+` still active, knob near right).
                    sim.scene = Scene::menu_batch(
                        MenuButtonState::Active,
                        &[SWATCH_NORMAL],
                        true,
                        Some(940),
                        Some(940),
                    );
                }
                InputAction::MouseLeftDown(cp)
                    if is_click_near_ref(*cp, PLUS_REF_PT, sim.width, sim.height, 18) =>
                {
                    sim.custom_counter += 1;
                    // Needs 2 `+` clicks to reach MAX.
                    let still_active = sim.custom_counter < 2;
                    sim.scene = Scene::menu_batch(
                        MenuButtonState::Active,
                        &[SWATCH_NORMAL],
                        still_active,
                        Some(950),
                        Some(950),
                    );
                }
                InputAction::MouseLeftDown(cp)
                    if is_click_in_start_btn(*cp, sim.width, sim.height) =>
                {
                    sim.scene = Scene::Skip {
                        with_bag_full_toast: false,
                    };
                }
                InputAction::KeyDown(LogicalKey::Cancel)
                    if matches!(sim.scene, Scene::Skip { .. }) =>
                {
                    sim.scene = Scene::Stage2;
                }
                InputAction::MouseLeftDown(cp)
                    if is_click_near_ref(*cp, SAFE_CONTINUE_CLICK, sim.width, sim.height, 25) =>
                {
                    match sim.scene {
                        Scene::Stage2 => sim.scene = Scene::Reward,
                        Scene::Reward => {
                            sim.scene = Scene::menu_batch(
                                MenuButtonState::Active,
                                &[SWATCH_NORMAL],
                                false,
                                None,
                                None,
                            );
                        }
                        _ => {}
                    }
                }
                _ => {}
            }),
            None,
        );

        let cfg = CookingConfig {
            max_rounds: 1,
            max_quality: CookMaxQuality::Blue,
            auto_max_batch: true,
        };
        let (reason, _) = run_cooking_engine(
            cfg,
            AppConfig::default(),
            AssetPaths::default(),
            clock,
            Arc::clone(&frames) as Arc<dyn FrameSource>,
            Arc::clone(&input),
            [1280, 720],
        );
        assert_eq!(reason, StopReason::Completed);

        let recorded = input.recorded();
        let plus_clicks = recorded
            .iter()
            .filter(|r| {
                matches!(
                    r,
                    RecordedInput::Action(InputAction::MouseLeftDown(cp))
                        if is_click_near_ref(*cp, PLUS_REF_PT, 1280, 720, 18)
                )
            })
            .count();
        let plus_parks = recorded
            .iter()
            .filter(|r| {
                matches!(
                    r,
                    RecordedInput::Action(InputAction::MoveAbs(cp))
                        if is_click_near_ref(*cp, PLUS_PARK_REF_PT, 1280, 720, 3)
                )
            })
            .count();
        assert_eq!(plus_clicks, 2, "must click `+` twice after short slider drag");
        assert_eq!(plus_parks, 3, "must park cursor after 1 drag + 2 `+` clicks");
    }

    // Part B: Slider absent and `+` NEVER dims -> strictly stops after 6 clicks (budget cap, no infinite loop).
    {
        let assets = SynthAssets::shared();
        let clock = Arc::new(MockClock::new());
        let input = make_input(1280, 720);

        let frames = ResponsiveFrameSource::new(
            assets,
            Arc::clone(&clock),
            Arc::clone(&input),
            1280,
            720,
            Scene::menu_batch(
                MenuButtonState::Active,
                &[SWATCH_NORMAL],
                true,
                None, // no slider knob -> pure `+` fallback
                None,
            ),
            Box::new(|sim, act| match act {
                InputAction::MouseLeftDown(cp)
                    if is_click_in_start_btn(*cp, sim.width, sim.height) =>
                {
                    sim.scene = Scene::Skip {
                        with_bag_full_toast: false,
                    };
                }
                InputAction::KeyDown(LogicalKey::Cancel)
                    if matches!(sim.scene, Scene::Skip { .. }) =>
                {
                    sim.scene = Scene::Stage2;
                }
                InputAction::MouseLeftDown(cp)
                    if is_click_near_ref(*cp, SAFE_CONTINUE_CLICK, sim.width, sim.height, 25) =>
                {
                    match sim.scene {
                        Scene::Stage2 => sim.scene = Scene::Reward,
                        Scene::Reward => {
                            sim.scene = Scene::menu_batch(
                                MenuButtonState::Active,
                                &[SWATCH_NORMAL],
                                false,
                                None,
                                None,
                            );
                        }
                        _ => {}
                    }
                }
                _ => {}
            }),
            None,
        );

        let cfg = CookingConfig {
            max_rounds: 1,
            max_quality: CookMaxQuality::Blue,
            auto_max_batch: true,
        };
        let (reason, _) = run_cooking_engine(
            cfg,
            AppConfig::default(),
            AssetPaths::default(),
            clock,
            Arc::clone(&frames) as Arc<dyn FrameSource>,
            Arc::clone(&input),
            [1280, 720],
        );
        assert_eq!(reason, StopReason::Completed);

        let recorded = input.recorded();
        let plus_clicks = recorded
            .iter()
            .filter(|r| {
                matches!(
                    r,
                    RecordedInput::Action(InputAction::MouseLeftDown(cp))
                        if is_click_near_ref(*cp, PLUS_REF_PT, 1280, 720, 18)
                )
            })
            .count();
        assert_eq!(
            plus_clicks,
            QUANTITY_MAX_ACTIONS as usize,
            "persistent active `+` must strictly stop at QUANTITY_MAX_ACTIONS=6"
        );
        assert_eq!(frames.snapshot_counters().0, 1);
    }
}

#[test]
fn auto_max_batch_blocks_post_maximize_purple_and_gold_slots_with_zero_start_clicks() {
    for (rarity_swatch, expected_code) in [(SWATCH_PURPLE, "purple_slot"), (SWATCH_GOLD, "gold_slot")]
    {
        let tmp = make_temp_dir(&format!("post_max_{expected_code}"));
        let assets = SynthAssets::shared();
        let clock = Arc::new(MockClock::new());
        let input = make_input(1920, 1080);

        // At 1x: Normal + Blue (safe under max_quality=Blue).
        // Dragging slider to 5x pulls a Purple / Gold ingredient into slot #2!
        let frames = ResponsiveFrameSource::new(
            assets,
            Arc::clone(&clock),
            Arc::clone(&input),
            1920,
            1080,
            Scene::menu_batch(
                MenuButtonState::Active,
                &[SWATCH_NORMAL, SWATCH_BLUE],
                true,
                Some(795),
                None,
            ),
            Box::new(move |sim, act| {
                if let InputAction::MouseLeftDown(cp) = act {
                    if is_click_near_ref(
                        *cp,
                        SLIDER_KNOB_START_REF_PT,
                        sim.width,
                        sim.height,
                        16,
                    ) {
                        sim.scene = Scene::menu_batch(
                            MenuButtonState::Active,
                            &[SWATCH_NORMAL, rarity_swatch],
                            false,
                            Some(954),
                            Some(954),
                        );
                    }
                }
            }),
            None,
        );

        let mut app_cfg = AppConfig::default();
        app_cfg.diagnostics_dir = tmp.0.clone();
        let cfg = CookingConfig {
            max_rounds: 3,
            max_quality: CookMaxQuality::Blue,
            auto_max_batch: true,
        };
        let (reason, _) = run_cooking_engine(
            cfg,
            app_cfg,
            AssetPaths::default(),
            clock,
            Arc::clone(&frames) as Arc<dyn FrameSource>,
            Arc::clone(&input),
            [1920, 1080],
        );

        match reason {
            StopReason::SafetyStop { code, .. } => assert_eq!(
                code, expected_code,
                "post-maximize {expected_code} must be intercepted before start click"
            ),
            other => panic!("expected SafetyStop({expected_code}), got {other:?}"),
        }

        let (starts, _, _, _, _, _, _) = frames.snapshot_counters();
        assert_eq!(
            starts, 0,
            "CRITICAL: must NEVER click start when maximizing quantity pulls in {expected_code}"
        );

        // Verify UID-masked diagnostic PNG was saved to disk with 0 non-zero UID bytes.
        let diag_files: Vec<PathBuf> = fs::read_dir(&tmp.0)
            .unwrap()
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|ext| ext == "png"))
            .collect();
        assert!(
            !diag_files.is_empty(),
            "post-maximize {expected_code} block must save UID-masked diagnostic PNG"
        );
        let (dw, dh, dbgr) = decode_png_to_bgr24(&diag_files[0]).unwrap();
        assert_eq!((dw, dh), (1920, 1080));
        assert_eq!(
            verify_uid_mask_zeroed(&dbgr, dw, dh).1,
            0,
            "diagnostic PNG must have 100% zeroed UID region"
        );
    }
}

#[test]
fn auto_max_batch_cancels_hq_modal_after_action_and_on_pre_emit_hook_race() {
    // Case 1: HQ warning modal appears right after slider drag -> unified cancel + SafetyStop("hq_warning_modal").
    {
        let assets = SynthAssets::shared();
        let clock = Arc::new(MockClock::new());
        let input = make_input(1280, 720);

        let frames = ResponsiveFrameSource::new(
            assets,
            Arc::clone(&clock),
            Arc::clone(&input),
            1280,
            720,
            Scene::menu_batch(
                MenuButtonState::Active,
                &[SWATCH_NORMAL],
                true,
                Some(795),
                None,
            ),
            Box::new(|sim, act| match act {
                InputAction::MouseLeftDown(cp)
                    if is_click_near_ref(*cp, SLIDER_KNOB_START_REF_PT, sim.width, sim.height, 16) =>
                {
                    sim.scene = Scene::HqModal {
                        template_confirmed: true,
                    };
                }
                InputAction::MouseLeftDown(cp)
                    if is_click_near_ref(*cp, HQ_CANCEL_FALLBACK, sim.width, sim.height, 60) =>
                {
                    sim.scene = Scene::menu_batch(
                        MenuButtonState::Active,
                        &[SWATCH_NORMAL],
                        false,
                        None,
                        None,
                    );
                }
                _ => {}
            }),
            None,
        );

        let cfg = CookingConfig {
            max_rounds: 2,
            max_quality: CookMaxQuality::Blue,
            auto_max_batch: true,
        };
        let (reason, _) = run_cooking_engine(
            cfg,
            AppConfig::default(),
            AssetPaths::default(),
            clock,
            Arc::clone(&frames) as Arc<dyn FrameSource>,
            Arc::clone(&input),
            [1280, 720],
        );
        assert!(
            matches!(reason, StopReason::SafetyStop { ref code, .. } if code == "hq_warning_modal"),
            "HQ modal after drag must cancel and SafetyStop(hq_warning_modal), got {reason:?}"
        );
        let (starts, cancels, confirms, _, _, _, _) = frames.snapshot_counters();
        assert_eq!(starts, 0);
        assert!(cancels >= 1);
        assert_eq!(confirms, 0);
    }

    // Case 2: PreEmitHook race right before `drag_left` AND right before `+` `click_left`
    //         (newest frame flips to HQ modal BEFORE press reaches HAL) -> MUST NOT fail as
    //         TaskError; MUST catch latest frame, cancel HQ modal, and return SafetyStop!
    for (with_slider, label) in [(true, "drag_left_race"), (false, "plus_click_race")] {
        let assets = SynthAssets::shared();
        let clock = Arc::new(MockClock::new());
        let input = make_input(1280, 720);

        struct LatestHqRaceSource {
            clock: Arc<MockClock>,
            input: Arc<MockInputController>,
            menu_frame: Frame,
            hq_frame: Frame,
            post_cancel_frame: Frame,
            state: Mutex<(u64, u32, bool)>, // (seq, menu_reads, cancelled)
        }

        impl FrameSource for LatestHqRaceSource {
            fn latest_frame(&self) -> Option<Arc<Frame>> {
                let mut st = self.state.lock().unwrap();
                let cancelled = self.input.recorded().iter().any(|r| {
                    matches!(
                        r,
                        RecordedInput::Action(InputAction::MouseLeftDown(cp))
                            if is_click_near_ref(*cp, HQ_CANCEL_FALLBACK, 1280, 720, 60)
                    )
                });
                if cancelled {
                    st.2 = true;
                }
                let mut f = if st.2 {
                    self.post_cancel_frame.clone()
                } else if st.1 >= 2 {
                    // Right when `maximize_batch_quantity` attempts drag/click, latest_frame is HQ!
                    self.hq_frame.clone()
                } else {
                    self.menu_frame.clone()
                };
                f.seq = st.0.max(1) + u64::from(st.1 >= 2 && !st.2);
                f.captured_at = self.clock.now();
                Some(Arc::new(f))
            }

            fn wait_frame_after_seq(
                &self,
                _prev_seq: u64,
                _timeout: Duration,
            ) -> Result<Arc<Frame>, PlatformError> {
                let mut st = self.state.lock().unwrap();
                let cancelled = self.input.recorded().iter().any(|r| {
                    matches!(
                        r,
                        RecordedInput::Action(InputAction::MouseLeftDown(cp))
                            if is_click_near_ref(*cp, HQ_CANCEL_FALLBACK, 1280, 720, 60)
                    )
                });
                if cancelled {
                    st.2 = true;
                }
                self.clock.advance(Duration::from_millis(31));
                st.0 += 1;
                st.1 += 1;
                let mut f = if st.2 {
                    self.post_cancel_frame.clone()
                } else {
                    self.menu_frame.clone()
                };
                f.seq = st.0;
                f.captured_at = self.clock.now();
                Ok(Arc::new(f))
            }

            fn capture_fresh_after(
                &self,
                after: Instant,
                timeout: Duration,
            ) -> Result<Arc<Frame>, PlatformError> {
                if self.clock.now() <= after {
                    self.clock
                        .advance(after.saturating_duration_since(self.clock.now()) + Duration::from_millis(5));
                }
                self.wait_frame_after_seq(0, timeout)
            }
        }

        let base = clock.now();
        let mk = |scene: Scene| Frame {
            seq: 1,
            captured_at: base,
            captured_at_reliable: true,
            system_relative_time_100ns: None,
            geometry_epoch: 1,
            width: 1280,
            height: 720,
            bgr: scene.render_at_resolution(&assets, 1280, 720),
        };
        let src = Arc::new(LatestHqRaceSource {
            clock: Arc::clone(&clock),
            input: Arc::clone(&input),
            menu_frame: mk(Scene::menu_batch(
                MenuButtonState::Active,
                &[SWATCH_NORMAL],
                true,
                if with_slider { Some(795) } else { None },
                None,
            )),
            hq_frame: mk(Scene::HqModal {
                template_confirmed: true,
            }),
            post_cancel_frame: mk(Scene::menu_batch(
                MenuButtonState::Active,
                &[SWATCH_NORMAL],
                false,
                None,
                None,
            )),
            state: Mutex::new((0, 0, false)),
        });

        let cfg = CookingConfig {
            max_rounds: 2,
            max_quality: CookMaxQuality::Blue,
            auto_max_batch: true,
        };
        let (reason, _) = run_cooking_engine(
            cfg,
            AppConfig::default(),
            AssetPaths::default(),
            clock,
            src,
            Arc::clone(&input),
            [1280, 720],
        );
        assert!(
            matches!(reason, StopReason::SafetyStop { ref code, .. } if code == "hq_warning_modal"),
            "{label}: PreEmitHook HQ race during quantity adjust must return SafetyStop(hq_warning_modal) (never TaskError), got {reason:?}"
        );
        let recorded = input.recorded();
        let cancel_clicks = recorded
            .iter()
            .filter(|r| {
                matches!(
                    r,
                    RecordedInput::Action(InputAction::MouseLeftDown(cp))
                        if is_click_near_ref(*cp, HQ_CANCEL_FALLBACK, 1280, 720, 60)
                )
            })
            .count();
        let start_clicks = recorded
            .iter()
            .filter(|r| {
                matches!(
                    r,
                    RecordedInput::Action(InputAction::MouseLeftDown(cp))
                        if is_click_in_start_btn(*cp, 1280, 720)
                )
            })
            .count();
        assert!(cancel_clicks >= 1, "{label}: must click HQ cancel");
        assert_eq!(start_clicks, 0, "{label}: must never click start");
    }
}

#[test]
fn auto_max_batch_handles_ui_closed_and_button_disabled_after_adjust() {
    // Case 1: Cooking UI closes right after slider drag -> SafetyStop("cooking_ui_closed").
    {
        let assets = SynthAssets::shared();
        let clock = Arc::new(MockClock::new());
        let input = make_input(1280, 720);

        let frames = ResponsiveFrameSource::new(
            assets,
            Arc::clone(&clock),
            Arc::clone(&input),
            1280,
            720,
            Scene::menu_batch(
                MenuButtonState::Active,
                &[SWATCH_NORMAL],
                true,
                Some(795),
                None,
            ),
            Box::new(|sim, act| {
                if let InputAction::MouseLeftDown(cp) = act {
                    if is_click_near_ref(*cp, SLIDER_KNOB_START_REF_PT, sim.width, sim.height, 16) {
                        sim.scene = Scene::Stage2; // cooking UI closed (no cook button)
                    }
                }
            }),
            None,
        );

        let cfg = CookingConfig {
            max_rounds: 2,
            max_quality: CookMaxQuality::Blue,
            auto_max_batch: true,
        };
        let (reason, _) = run_cooking_engine(
            cfg,
            AppConfig::default(),
            AssetPaths::default(),
            clock,
            Arc::clone(&frames) as Arc<dyn FrameSource>,
            Arc::clone(&input),
            [1280, 720],
        );
        assert!(
            matches!(reason, StopReason::SafetyStop { ref code, .. } if code == "cooking_ui_closed"),
            "UI closed after quantity adjust must SafetyStop(cooking_ui_closed), got {reason:?}"
        );
        assert_eq!(frames.snapshot_counters().0, 0);
    }

    // Case 2: Cook button becomes disabled (`Insufficient`) after `+` click -> Completed.
    {
        let assets = SynthAssets::shared();
        let clock = Arc::new(MockClock::new());
        let input = make_input(1280, 720);

        let frames = ResponsiveFrameSource::new(
            assets,
            Arc::clone(&clock),
            Arc::clone(&input),
            1280,
            720,
            Scene::menu_batch(
                MenuButtonState::Active,
                &[SWATCH_NORMAL],
                true,
                None,
                None,
            ),
            Box::new(|sim, act| {
                if let InputAction::MouseLeftDown(cp) = act {
                    if is_click_near_ref(*cp, PLUS_REF_PT, sim.width, sim.height, 18) {
                        sim.scene = Scene::menu_batch(
                            MenuButtonState::Insufficient,
                            &[SWATCH_NORMAL],
                            false,
                            None,
                            None,
                        );
                    }
                }
            }),
            None,
        );

        let cfg = CookingConfig {
            max_rounds: 2,
            max_quality: CookMaxQuality::Blue,
            auto_max_batch: true,
        };
        let (reason, _) = run_cooking_engine(
            cfg,
            AppConfig::default(),
            AssetPaths::default(),
            clock,
            Arc::clone(&frames) as Arc<dyn FrameSource>,
            Arc::clone(&input),
            [1280, 720],
        );
        assert_eq!(
            reason,
            StopReason::Completed,
            "disabled cook button after quantity adjust must finish cleanly as Completed"
        );
        assert_eq!(frames.snapshot_counters().0, 0);
    }
}

#[test]
fn auto_max_batch_false_skips_slider_and_plus_actions() {
    let assets = SynthAssets::shared();
    let clock = Arc::new(MockClock::new());
    let input = make_input(1280, 720);

    // Active `+` AND orange slider knob are visibly present, but `auto_max_batch: false` MUST skip them!
    let frames = ResponsiveFrameSource::new(
        assets,
        Arc::clone(&clock),
        Arc::clone(&input),
        1280,
        720,
        Scene::menu_batch(
            MenuButtonState::Active,
            &[SWATCH_NORMAL, SWATCH_BLUE],
            true,
            Some(795),
            None,
        ),
        Box::new(|sim, act| match act {
            InputAction::MouseLeftDown(cp) if is_click_in_start_btn(*cp, sim.width, sim.height) => {
                sim.scene = Scene::Skip {
                    with_bag_full_toast: false,
                };
            }
            InputAction::KeyDown(LogicalKey::Cancel)
                if matches!(sim.scene, Scene::Skip { .. }) =>
            {
                sim.scene = Scene::Stage2;
            }
            InputAction::MouseLeftDown(cp)
                if is_click_near_ref(*cp, SAFE_CONTINUE_CLICK, sim.width, sim.height, 25) =>
            {
                match sim.scene {
                    Scene::Stage2 => sim.scene = Scene::Reward,
                    Scene::Reward => {
                        sim.scene = Scene::menu_batch(
                            MenuButtonState::Active,
                            &[SWATCH_NORMAL, SWATCH_BLUE],
                            true,
                            Some(795),
                            None,
                        );
                    }
                    _ => {}
                }
            }
            _ => {}
        }),
        None,
    );

    let cfg = CookingConfig {
        max_rounds: 1,
        max_quality: CookMaxQuality::Blue,
        auto_max_batch: false,
    };
    let (reason, _) = run_cooking_engine(
        cfg,
        AppConfig::default(),
        AssetPaths::default(),
        clock,
        Arc::clone(&frames) as Arc<dyn FrameSource>,
        Arc::clone(&input),
        [1280, 720],
    );
    assert_eq!(reason, StopReason::Completed);

    let recorded = input.recorded();
    let any_qty_action = recorded.iter().any(|r| {
        matches!(
            r,
            RecordedInput::Action(InputAction::MouseLeftDown(cp))
                if is_click_near_ref(*cp, SLIDER_KNOB_START_REF_PT, 1280, 720, 20)
                    || is_click_near_ref(*cp, PLUS_REF_PT, 1280, 720, 20)
        )
    });
    assert!(
        !any_qty_action,
        "auto_max_batch=false must NEVER touch slider knob or `+` button"
    );
    assert_eq!(frames.snapshot_counters().0, 1);
}

#[test]
fn start_click_and_retry_click_wait_pre_park_before_moving_cursor_and_post_park_before_polling() {
    struct TimestampedInput {
        inner: Arc<MockInputController>,
        clock: Arc<MockClock>,
        log: Mutex<Vec<(Instant, InputAction)>>,
    }

    impl InputController for TimestampedInput {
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
        fn execute_intent(&self, intent: &crate::platform::InputIntent) -> Result<(), PlatformError> {
            let res = self.inner.execute_intent(intent);
            if res.is_ok() {
                self.log.lock().unwrap().push((self.clock.now(), intent.action));
            }
            res
        }
        fn set_held_inputs(
            &self,
            run_id: u64,
            geometry_epoch: u64,
            desired: &crate::platform::HeldInputs,
        ) -> Result<(), PlatformError> {
            self.inner.set_held_inputs(run_id, geometry_epoch, desired)
        }
        fn release_held_inputs_not_in(
            &self,
            run_id: u64,
            geometry_epoch: u64,
            keep: &crate::platform::HeldInputs,
        ) -> Result<(), PlatformError> {
            self.inner
                .release_held_inputs_not_in(run_id, geometry_epoch, keep)
        }
        fn held_inputs(&self) -> crate::platform::HeldInputs {
            self.inner.held_inputs()
        }
        fn emergency_release_all(&self) {
            self.inner.emergency_release_all();
        }
    }

    assert_eq!(POST_CLICK_PRE_PARK, Duration::from_millis(65));
    assert_eq!(POST_CLICK_POST_PARK, Duration::from_millis(55));
    assert_eq!(QUANTITY_PRE_PARK_DELAY, Duration::from_millis(50));
    assert_eq!(QUANTITY_REMAINING_DELAY, Duration::from_millis(70));

    let assets = SynthAssets::shared();
    let clock = Arc::new(MockClock::new());
    let inner_input = make_input(1280, 720);
    let timed_input = Arc::new(TimestampedInput {
        inner: Arc::clone(&inner_input),
        clock: Arc::clone(&clock),
        log: Mutex::new(Vec::new()),
    });
    let frame_times: Arc<Mutex<Vec<Instant>>> = Arc::new(Mutex::new(Vec::new()));
    let ft_clone = Arc::clone(&frame_times);
    let clk_clone = Arc::clone(&clock);

    // 1st click on `开始烹饪` stays on menu -> triggers 1.8 s retry click -> 2nd click enters Skip -> Stage2 -> Reward -> Menu.
    let frames = ResponsiveFrameSource::new(
        assets,
        Arc::clone(&clock),
        Arc::clone(&inner_input),
        1280,
        720,
        Scene::menu_active(&[SWATCH_NORMAL, SWATCH_BLUE]),
        Box::new(|sim, act| match act {
            InputAction::MouseLeftDown(cp) if is_click_in_start_btn(*cp, sim.width, sim.height) => {
                sim.custom_counter += 1;
                if sim.custom_counter >= 2 {
                    sim.scene = Scene::Skip {
                        with_bag_full_toast: false,
                    };
                }
            }
            InputAction::KeyDown(LogicalKey::Cancel)
                if matches!(sim.scene, Scene::Skip { .. }) =>
            {
                sim.scene = Scene::Stage2;
            }
            InputAction::MouseLeftDown(cp)
                if is_click_near_ref(*cp, SAFE_CONTINUE_CLICK, sim.width, sim.height, 25) =>
            {
                match sim.scene {
                    Scene::Stage2 => sim.scene = Scene::Reward,
                    Scene::Reward => {
                        sim.scene = Scene::menu_active(&[SWATCH_NORMAL, SWATCH_BLUE]);
                    }
                    _ => {}
                }
            }
            _ => {}
        }),
        Some(Box::new(move |_sim, _fresh| {
            ft_clone.lock().unwrap().push(clk_clone.now());
        })),
    );

    timed_input.arm(77).unwrap();
    let ctx = TaskContext::new(
        77,
        Arc::clone(&frames) as Arc<dyn FrameSource>,
        Arc::clone(&timed_input) as Arc<dyn InputController>,
        Arc::new(StopSignal::new()),
        Arc::clone(&clock) as Arc<dyn Clock>,
        Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
        None,
    );
    let vision = CookingVision::from_embedded_only().unwrap();
    let cfg = CookingConfig {
        max_rounds: 1,
        max_quality: CookMaxQuality::Blue,
        auto_max_batch: false,
    };
    run_with_vision(&cfg, &ctx, Arc::new(vision)).expect("1 round completes after 1.8s retry");

    let log = timed_input.log.lock().unwrap().clone();
    let ftimes = frame_times.lock().unwrap().clone();

    let mut verified_clicks = 0usize;
    for i in 0..log.len() {
        let InputAction::MouseLeftDown(cp) = log[i].1 else {
            continue;
        };
        if !is_click_in_start_btn(cp, 1280, 720) {
            continue;
        }
        // Immediately followed by MouseLeftUp then MoveAbs(SAFE_CONTINUE_CLICK).
        let (up_time, up_act) = log
            .get(i + 1)
            .copied()
            .expect("start click MouseLeftDown must be followed by MouseLeftUp");
        assert_eq!(up_act, InputAction::MouseLeftUp);
        let (park_time, park_act) = log
            .get(i + 2)
            .copied()
            .expect("start click MouseLeftUp must be followed by cursor park MoveAbs");
        assert!(
            matches!(
                park_act,
                InputAction::MoveAbs(p) if is_click_near_ref(p, SAFE_CONTINUE_CLICK, 1280, 720, 2)
            ),
            "expected MoveAbs(SAFE_CONTINUE_CLICK) after MouseLeftUp, got {park_act:?}"
        );
        let pre_park_gap = park_time.saturating_duration_since(up_time);
        assert!(
            pre_park_gap >= POST_CLICK_PRE_PARK,
            "click #{verified_clicks}: MoveAbs(SAFE_CONTINUE_CLICK) must wait >= {POST_CLICK_PRE_PARK:?} after MouseLeftUp, got {pre_park_gap:?}"
        );
        let next_frame_after_park = ftimes
            .iter()
            .copied()
            .find(|&t| t >= park_time)
            .expect("must capture a post-park frame");
        let post_park_gap = next_frame_after_park.saturating_duration_since(park_time);
        assert!(
            post_park_gap >= POST_CLICK_POST_PARK,
            "click #{verified_clicks}: next frame poll must wait >= {POST_CLICK_POST_PARK:?} after cursor park, got {post_park_gap:?}"
        );
        verified_clicks += 1;
    }

    assert_eq!(
        verified_clicks, 2,
        "must verify BOTH initial click and 1.8 s retry click"
    );
}

#[test]
fn stage2_dismissing_reward_in_flash_runs_multiple_rounds_without_false_no_reward_stop() {
    // Regression for PR-14 #3: without cook_bag_full.png loaded, when a healthy cooking round
    // enters Skip -> Stage2 and rapid Stage2 continue clicks dismiss the Stage 3 reward banner
    // before a readable frame arrives (`saw_reward=false`, `saw_cutscene=true`), consecutive
    // rounds MUST NOT falsely halt with `consecutive_no_reward`.
    let assets = SynthAssets::shared();
    let clock = Arc::new(MockClock::new());
    let input = make_input(1280, 720);
    let stage2_clicks = Arc::new(AtomicUsize::new(0));
    let stage2_clicks_act = Arc::clone(&stage2_clicks);
    let frames = ResponsiveFrameSource::new(
        assets,
        Arc::clone(&clock),
        Arc::clone(&input),
        1280,
        720,
        Scene::menu_active(&[SWATCH_NORMAL]),
        Box::new(move |sim, act| match act {
            InputAction::MouseLeftDown(cp)
                if is_click_in_start_btn(*cp, sim.width, sim.height) =>
            {
                sim.scene = Scene::Skip {
                    with_bag_full_toast: false,
                };
            }
            InputAction::KeyDown(LogicalKey::Cancel)
                if matches!(sim.scene, Scene::Skip { .. }) =>
            {
                sim.scene = Scene::Stage2;
            }
            InputAction::MouseLeftDown(cp)
                if matches!(sim.scene, Scene::Stage2)
                    && is_click_near_ref(*cp, SAFE_CONTINUE_CLICK, sim.width, sim.height, 8) =>
            {
                stage2_clicks_act.fetch_add(1, Ordering::SeqCst);
                // Stage 2 click immediately dismisses reward banner straight back to menu
                // (`saw_reward=false`, `saw_cutscene=true`).
                sim.scene = Scene::menu_active(&[SWATCH_NORMAL]);
            }
            _ => {}
        }),
        None,
    );
    let missing_dir = make_temp_dir("stage2_flash_reward_no_false_stop");
    let asset_paths = AssetPaths {
        templates_dir: missing_dir.0.clone(),
        ..AssetPaths::default()
    };
    let cfg = CookingConfig {
        max_rounds: 4,
        max_quality: CookMaxQuality::Blue,
        auto_max_batch: false,
    };
    let (reason, _) = run_cooking_engine(
        cfg,
        AppConfig::default(),
        asset_paths,
        clock,
        Arc::clone(&frames) as Arc<dyn FrameSource>,
        input,
        [1280, 720],
    );
    assert_eq!(
        reason,
        StopReason::Completed,
        "healthy Skip->Stage2 rounds with flashed reward must complete all 4 rounds, got {reason:?}"
    );
    assert_eq!(frames.snapshot_counters().0, 4, "must fire all 4 cooking rounds");
    assert!(
        stage2_clicks.load(Ordering::SeqCst) >= 4,
        "must observe Stage 2 continue clicks on each round"
    );
}

#[test]
fn stage2_respects_human_pacing_press_cap_and_still_dismisses_late_reward() {
    let assets = SynthAssets::shared();
    let clock = Arc::new(MockClock::new());
    let input = make_input(1280, 720);
    let stage2_click_times = Arc::new(Mutex::new(Vec::<(Instant, ClientPoint)>::new()));
    let stage2_click_times_act = Arc::clone(&stage2_click_times);
    let stage2_entered_at = Arc::new(Mutex::new(None::<Instant>));
    let stage2_entered_act = Arc::clone(&stage2_entered_at);
    let stage2_entered_frame = Arc::clone(&stage2_entered_at);
    let clock_act = Arc::clone(&clock);
    let clock_frame = Arc::clone(&clock);
    let reward_dismissed = Arc::new(AtomicBool::new(false));
    let reward_dismissed_act = Arc::clone(&reward_dismissed);

    let frames = ResponsiveFrameSource::new(
        assets,
        Arc::clone(&clock),
        Arc::clone(&input),
        1280,
        720,
        Scene::menu_active(&[SWATCH_NORMAL]),
        Box::new(move |sim, act| match act {
            InputAction::MouseLeftDown(cp)
                if is_click_in_start_btn(*cp, sim.width, sim.height) =>
            {
                sim.scene = Scene::Skip {
                    with_bag_full_toast: false,
                };
            }
            InputAction::KeyDown(LogicalKey::Cancel)
                if matches!(sim.scene, Scene::Skip { .. }) =>
            {
                sim.scene = Scene::Stage2;
                *stage2_entered_act.lock().unwrap() = Some(clock_act.now());
            }
            InputAction::MouseLeftDown(cp)
                if matches!(sim.scene, Scene::Stage2)
                    && is_click_near_ref(*cp, SAFE_CONTINUE_CLICK, sim.width, sim.height, 25) =>
            {
                stage2_click_times_act
                    .lock()
                    .unwrap()
                    .push((clock_act.now(), *cp));
            }
            InputAction::MouseLeftDown(cp)
                if matches!(sim.scene, Scene::Reward)
                    && is_click_near_ref(*cp, SAFE_CONTINUE_CLICK, sim.width, sim.height, 25) =>
            {
                reward_dismissed_act.store(true, Ordering::SeqCst);
                sim.scene = Scene::menu_active(&[SWATCH_NORMAL]);
            }
            _ => {}
        }),
        Some(Box::new(move |sim, _| {
            // Keep Stage 2 open for 7.5 s (well past `STAGE2_MAX_PRESSES` clicks) before showing
            // Reward, proving blind clicking stops at the cap and late Reward is still handled.
            if matches!(sim.scene, Scene::Stage2) {
                if let Some(t0) = *stage2_entered_frame.lock().unwrap() {
                    if clock_frame.now().saturating_duration_since(t0) >= Duration::from_millis(7500)
                    {
                        sim.scene = Scene::Reward;
                    }
                }
            }
        })),
    );

    let cfg = CookingConfig {
        max_rounds: 1,
        max_quality: CookMaxQuality::Blue,
        auto_max_batch: false,
    };
    let (reason, _) = run_cooking_engine(
        cfg,
        AppConfig::default(),
        AssetPaths::default(),
        clock,
        Arc::clone(&frames) as Arc<dyn FrameSource>,
        input,
        [1280, 720],
    );
    assert_eq!(
        reason,
        StopReason::Completed,
        "round with long Stage2 + late Reward must complete cleanly, got {reason:?}"
    );
    assert!(
        reward_dismissed.load(Ordering::SeqCst),
        "late Reward screen after Stage2 press cap must still be dismissed"
    );

    let clicks = stage2_click_times.lock().unwrap();
    assert_eq!(
        clicks.len(),
        STAGE2_MAX_PRESSES as usize,
        "long Stage2 must stop blind clicking exactly at STAGE2_MAX_PRESSES={STAGE2_MAX_PRESSES}, got {}",
        clicks.len()
    );

    let min_gap = Duration::from_secs_f64(STAGE2_COOLDOWN_SEC)
        + Duration::from_millis(STAGE2_COOLDOWN_JITTER_MS.0 + MIN_KEY_PULSE_MS);
    for pair in clicks.windows(2) {
        let gap = pair[1].0.saturating_duration_since(pair[0].0);
        assert!(
            gap >= min_gap,
            "consecutive Stage2 clicks must obey human cooldown floor >= {min_gap:?}, got {gap:?}"
        );
    }

    for &(_, cp) in clicks.iter() {
        assert!(
            is_click_near_ref(cp, SAFE_CONTINUE_CLICK, 1280, 720, SAFE_CONTINUE_JITTER_DX),
            "Stage2 click {cp:?} must stay within safe jitter radius of SAFE_CONTINUE_CLICK"
        );
    }
}

#[test]
fn human_pacer_bounds_and_variation() {
    let mut pacer = HumanPacer::with_seed(0xC00C_1234_5678_9ABC);
    let mut continue_pts = std::collections::HashSet::new();
    let mut start_pts = std::collections::HashSet::new();
    let mut stage2_cds = std::collections::HashSet::new();
    let mut esc_holds = std::collections::HashSet::new();

    let btn = CookStartButton {
        click_point: RefPoint::new(1145, 667),
        box_rect: RefRect::new(1055, 646, 180, 42),
        score: 0.99,
        yellow_ratio: 0.85,
        enabled: true,
        kind: CookButtonKind::Start,
        dimmed_yellow_ratio: 0.0,
    };
    let s2_decision = vision::CookingStepDecision {
        action: SkipAction::Esc,
        kind: SkipDecisionKind::Stage2,
        cooldown: STAGE2_COOLDOWN_SEC,
        primary_score: 1.0,
        secondary_score: 1.0,
    };

    for _ in 0..64 {
        let cp = pacer.continue_click_point();
        assert!((cp.x as i32 - SAFE_CONTINUE_CLICK.x as i32).abs() <= SAFE_CONTINUE_JITTER_DX);
        assert!((cp.y as i32 - SAFE_CONTINUE_CLICK.y as i32).abs() <= SAFE_CONTINUE_JITTER_DY);
        continue_pts.insert((cp.x, cp.y));

        let sp = pacer.start_click_point(&btn);
        assert!(sp.x >= btn.box_rect.x + 4 && sp.x <= btn.box_rect.x + btn.box_rect.w - 5);
        assert!(sp.y >= btn.box_rect.y + 4 && sp.y <= btn.box_rect.y + btn.box_rect.h - 5);
        assert!((sp.x as i32 - btn.click_point.x as i32).abs() <= START_BTN_JITTER_DX);
        assert!((sp.y as i32 - btn.click_point.y as i32).abs() <= START_BTN_JITTER_DY);
        start_pts.insert((sp.x, sp.y));

        let cd = pacer.cooldown_for_decision(&s2_decision);
        let min_cd = Duration::from_secs_f64(STAGE2_COOLDOWN_SEC)
            + Duration::from_millis(STAGE2_COOLDOWN_JITTER_MS.0);
        let max_cd = Duration::from_secs_f64(STAGE2_COOLDOWN_SEC)
            + Duration::from_millis(STAGE2_COOLDOWN_JITTER_MS.1);
        assert!(cd >= min_cd && cd <= max_cd, "Stage2 cooldown out of bounds: {cd:?}");
        stage2_cds.insert(cd.as_millis());

        let hold = pacer.esc_hold_ms();
        assert!(hold >= MIN_KEY_PULSE_MS && hold <= MIN_KEY_PULSE_MS + ESC_HOLD_JITTER_MS);
        esc_holds.insert(hold);
    }

    assert!(continue_pts.len() >= 10, "continue clicks must vary naturally");
    assert!(start_pts.len() >= 10, "start button clicks must vary naturally");
    assert!(stage2_cds.len() >= 10, "Stage2 cooldowns must vary naturally");
    assert!(esc_holds.len() >= 5, "Esc hold durations must vary naturally");
}

#[test]
fn preflight_long_stage2_respects_cap_and_reaches_menu_without_false_timeout() {
    let assets = SynthAssets::shared();
    let clock = Arc::new(MockClock::new());
    let input = make_input(1280, 720);
    let preflight_stage2_clicks = Arc::new(AtomicUsize::new(0));
    let preflight_stage2_clicks_act = Arc::clone(&preflight_stage2_clicks);
    let preflight_done = Arc::new(AtomicBool::new(false));
    let preflight_done_act = Arc::clone(&preflight_done);
    let stage2_entered_at = Arc::new(Mutex::new(None::<Instant>));
    let stage2_entered_act = Arc::clone(&stage2_entered_at);
    let stage2_entered_frame = Arc::clone(&stage2_entered_at);
    let clock_act = Arc::clone(&clock);
    let clock_frame = Arc::clone(&clock);

    // Start directly on a leftover `[Esc] 跳过` cutscene frame during `cooking_preflight`.
    let frames = ResponsiveFrameSource::new(
        assets,
        Arc::clone(&clock),
        Arc::clone(&input),
        1280,
        720,
        Scene::Skip {
            with_bag_full_toast: false,
        },
        Box::new(move |sim, act| match act {
            InputAction::KeyDown(LogicalKey::Cancel)
                if matches!(sim.scene, Scene::Skip { .. }) =>
            {
                sim.scene = Scene::Stage2;
                if !preflight_done_act.load(Ordering::SeqCst) {
                    *stage2_entered_act.lock().unwrap() = Some(clock_act.now());
                }
            }
            InputAction::MouseLeftDown(cp)
                if matches!(sim.scene, Scene::Stage2)
                    && is_click_near_ref(*cp, SAFE_CONTINUE_CLICK, sim.width, sim.height, 25) =>
            {
                if !preflight_done_act.load(Ordering::SeqCst) {
                    preflight_stage2_clicks_act.fetch_add(1, Ordering::SeqCst);
                } else {
                    sim.scene = Scene::Reward;
                }
            }
            InputAction::MouseLeftDown(cp)
                if matches!(sim.scene, Scene::Reward)
                    && is_click_near_ref(*cp, SAFE_CONTINUE_CLICK, sim.width, sim.height, 25) =>
            {
                preflight_done_act.store(true, Ordering::SeqCst);
                sim.scene = Scene::menu_active(&[SWATCH_NORMAL]);
            }
            InputAction::MouseLeftDown(cp)
                if is_click_in_start_btn(*cp, sim.width, sim.height) =>
            {
                sim.scene = Scene::Skip {
                    with_bag_full_toast: false,
                };
            }
            _ => {}
        }),
        Some(Box::new(move |sim, _| {
            // Keep preflight Stage 2 open for 6.5 s (> old 4 s extension and past 6-click cap)
            // before showing Reward; startup cleanup must not falsely time out with
            // `cooking_ui_not_found`.
            if matches!(sim.scene, Scene::Stage2) {
                let mut entered = stage2_entered_frame.lock().unwrap();
                if let Some(t0) = *entered {
                    if clock_frame.now().saturating_duration_since(t0) >= Duration::from_millis(6500)
                    {
                        *entered = None;
                        sim.scene = Scene::Reward;
                    }
                }
            }
        })),
    );

    let cfg = CookingConfig {
        max_rounds: 1,
        max_quality: CookMaxQuality::Blue,
        auto_max_batch: false,
    };
    let (reason, _) = run_cooking_engine(
        cfg,
        AppConfig::default(),
        AssetPaths::default(),
        clock,
        Arc::clone(&frames) as Arc<dyn FrameSource>,
        input,
        [1280, 720],
    );
    assert_eq!(
        reason,
        StopReason::Completed,
        "preflight clearing a 6.5 s Stage 2 cutscene must reach menu and complete 1 round, got {reason:?}"
    );
    assert_eq!(
        preflight_stage2_clicks.load(Ordering::SeqCst),
        STAGE2_MAX_PRESSES as usize,
        "preflight Stage 2 must stop blind clicking at STAGE2_MAX_PRESSES={STAGE2_MAX_PRESSES}"
    );
    assert_eq!(frames.snapshot_counters().0, 1, "must complete 1 cooking round after preflight");
}

use super::*;
use crate::game::{ClientPoint, LogicalKey, REF_HEIGHT, REF_WIDTH};
use crate::platform::{
    decode_png_to_bgr24, Clock, Frame, FrameSource, HdrStatus, HeldInputs, InputAction,
    InputController, MockClock, MockInputController, PlatformError, RecordedInput, WindowState,
};
use crate::runtime::engine::ensure_cooking_has_no_models;
use crate::runtime::{
    default_task_runner, AppConfig, AssetPaths, DiagnosticWriter, Engine, EngineBackend,
    EnginePhase, LogRing, PreflightResult, PreparedRun, RuntimeError, StopReason, StopSignal,
    TaskContext, DEFAULT_LOG_RING_CAPACITY,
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
use crate::vision::onnx_pool::PondModelPool;
use crate::vision::probe_metrics::verify_uid_mask_zeroed;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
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

    fn render_720(&self, assets: &SynthAssets) -> BgrImage {
        let mut img = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [95, 110, 125]).unwrap();
        // Paint bright non-zero pixels in bottom-right UID area so UID masking tests prove redaction.
        paint_rect(&mut img, 1120, 692, 1280, 720, [210, 220, 230]);

        match self {
            Scene::Menu { button, slots } => {
                match button {
                    MenuButtonState::Active => {
                        paste_bgr(&mut img, &assets.start_btn, 1052, 647);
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
                        paste_bgr(&mut img, &dim, 1052, 647);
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
                        paste_bgr(&mut img, &gray, 1052, 647);
                    }
                    MenuButtonState::Insufficient => {
                        paste_bgr(&mut img, &assets.insufficient_btn, 1052, 647);
                    }
                }
                for &(cy, swatch) in slots {
                    draw_slot(&mut img, 1206, cy as i32, swatch);
                }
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

struct MockCookingBackend {
    clock: Arc<MockClock>,
    frames: Arc<dyn FrameSource>,
    input: Arc<MockInputController>,
    client_size: [u32; 2],
    onnx_load_attempted: Arc<AtomicBool>,
}

impl EngineBackend for MockCookingBackend {
    fn clock(&self) -> Arc<dyn Clock> {
        Arc::clone(&self.clock) as Arc<dyn Clock>
    }

    fn release_residual_inputs(&self) -> Result<(), PlatformError> {
        self.input.emergency_release_all();
        Ok(())
    }

    fn preflight(&self) -> Result<PreflightResult, RuntimeError> {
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

    fn load_models_for_task(
        &self,
        task: &TaskConfig,
        _asset_paths: &AssetPaths,
    ) -> Result<Option<PondModelPool>, RuntimeError> {
        if matches!(task, TaskConfig::PondFishing(_)) {
            self.onnx_load_attempted.store(true, Ordering::SeqCst);
        }
        Ok(None)
    }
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
    // Serialize against other tests in the same binary that intentionally trigger process-global
    // panic emergency hooks (which would otherwise disarm active MockInputControllers).
    let _hook_lock = crate::platform::emergency::lock_global_hook_tests();
    let onnx_attempted = Arc::new(AtomicBool::new(false));
    let backend = Arc::new(MockCookingBackend {
        clock,
        frames,
        input,
        client_size,
        onnx_load_attempted: Arc::clone(&onnx_attempted),
    });
    let ring = LogRing::new(DEFAULT_LOG_RING_CAPACITY);
    let engine = Engine::with_backend(app_cfg, assets, backend, ring, default_task_runner());
    engine
        .start(TaskConfig::Cooking(cfg))
        .expect("engine start should succeed");
    let status = engine
        .wait_until_stopped(Duration::from_secs(30))
        .expect("cooking task should finish promptly");
    match status.phase {
        EnginePhase::Stopped { reason, .. } => (reason, onnx_attempted.load(Ordering::SeqCst)),
        other => panic!("expected Stopped phase, got {other:?}"),
    }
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
    // Branch A: No cook_bag_full.png + max_rounds == 0 -> refuses BEFORE any input.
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
            Box::new(|_, _| {}),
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
        let (reason, _) = run_cooking_engine(
            cfg,
            AppConfig::default(),
            asset_paths,
            clock,
            Arc::clone(&frames) as Arc<dyn FrameSource>,
            Arc::clone(&input),
            [1280, 720],
        );
        assert!(matches!(
            reason,
            StopReason::SafetyStop { ref code, .. }
                if code == "bag_full_template_missing_unlimited_rounds"
        ));
        assert!(
            input
                .recorded()
                .iter()
                .all(|r| !matches!(r, RecordedInput::Action(_))),
            "must emit ZERO actions before rejecting unlimited rounds without bag_full template"
        );
    }

    // Branch B: No cook_bag_full.png + max_rounds = 5 + 2 consecutive rounds with no Stage 3 reward
    //           -> SafetyStop("consecutive_no_reward").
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
                    // Return straight to menu WITHOUT Stage 3 Reward (simulating full backpack).
                    sim.scene = Scene::menu_active(&[SWATCH_NORMAL]);
                }
                _ => {}
            }),
            None,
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
            "should stop right after 2 consecutive no-reward rounds"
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
fn config_compat_auto_max_batch_fail_fast_and_release_zero_onnx_check() {
    // 1. CookingConfig serde compatibility with missing fields & legacy keys.
    let empty: CookingConfig = serde_json::from_str("{}").expect("empty JSON uses defaults");
    assert_eq!(empty, CookingConfig::default());
    assert_eq!(empty.max_rounds, 0);
    assert_eq!(empty.max_quality, CookMaxQuality::Blue);
    assert!(!empty.auto_max_batch);

    let legacy: CookingConfig = serde_json::from_str(
        r#"{"max_batches": 5, "block_high_quality_ingredients": true, "max_quality": "purple"}"#,
    )
    .expect("legacy JSON loads cleanly");
    assert_eq!(legacy.max_rounds, 0);
    assert_eq!(legacy.max_quality, CookMaxQuality::Purple);
    assert!(!legacy.auto_max_batch);

    // 2. auto_max_batch: true fails fast BEFORE emitting any input.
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
    match reason {
        StopReason::TaskError(msg) => {
            assert!(
                msg.contains("auto_max_batch") && msg.contains("PR-4"),
                "unexpected fail-fast error message: {msg}"
            );
        }
        other => panic!("expected TaskError for auto_max_batch=true, got {other:?}"),
    }
    assert!(
        input
            .recorded()
            .iter()
            .all(|r| !matches!(r, RecordedInput::Action(_))),
        "auto_max_batch=true must fail fast before emitting any input"
    );

    // 3. Release-active zero-ONNX runtime hard check.
    assert!(ensure_cooking_has_no_models(false).is_ok());
    let onnx_err = ensure_cooking_has_no_models(true).unwrap_err();
    assert!(matches!(
        onnx_err,
        RuntimeError::Other(ref msg) if msg.contains("forbids loaded ONNX models")
    ));
}

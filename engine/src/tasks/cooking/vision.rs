//! Pure-Rust automatic cooking vision layer (`16:9` / `1280×720` Chinese templates).
//!
//! Strictly zero input side effects, zero OpenCV dependency, zero OCR, and zero ONNX usage.
//! The 10 Chinese core templates are embedded at compile time via `include_bytes!`; only the
//! optional `cook_bag_full.png` toast template is loaded from the filesystem when present.

use crate::game::{RefPoint, RefRect, REF_HEIGHT, REF_WIDTH, UID_MASK_REF_RECT};
use crate::vision::cv::{
    bgr_to_hsv, eval_bgr_masked_sqdiff_normed_at, eval_gray_sqdiff_normed_at, hsv_mask_ratio,
    load_template_gray, load_template_gray_bytes, load_template_rgba_bytes,
    match_template_bgr_masked_ncc, match_template_gray_masked_ncc, match_template_gray_ncc,
    BgrImage, FrameView, GrayImage, HsvRange, RgbaTemplate,
};
use crate::vision::VisionError;
use serde::{Deserialize, Serialize};
use std::path::Path;

// Embedded Chinese 16:9 (1280x720) cooking templates sourced from MaaPetit.
const TPL_START_BTN_PNG: &[u8] =
    include_bytes!("../../../../assets/templates/cooking/cook_start_btn.png");
const TPL_START_BTN_HQ_PNG: &[u8] =
    include_bytes!("../../../../assets/templates/cooking/cook_start_btn_hq.png");
const TPL_INSUFFICIENT_BTN_PNG: &[u8] =
    include_bytes!("../../../../assets/templates/cooking/cook_insufficient_btn.png");
const TPL_EXPLORE_BTN_PNG: &[u8] =
    include_bytes!("../../../../assets/templates/cooking/cook_explore_btn.png");
const TPL_HQ_TITLE_PNG: &[u8] =
    include_bytes!("../../../../assets/templates/cooking/cook_hq_title.png");
const TPL_HQ_CANCEL_PNG: &[u8] =
    include_bytes!("../../../../assets/templates/cooking/cook_hq_cancel.png");
const TPL_SKIP_ESC_PNG: &[u8] =
    include_bytes!("../../../../assets/templates/cooking/cook_skip_esc.png");
const TPL_SKIP_ICON_PNG: &[u8] =
    include_bytes!("../../../../assets/templates/cooking/cook_skip_icon.png");
const TPL_REWARD_TITLE_PNG: &[u8] =
    include_bytes!("../../../../assets/templates/cooking/cook_reward_title.png");
const TPL_REWARD_CONTINUE_PNG: &[u8] =
    include_bytes!("../../../../assets/templates/cooking/cook_reward_continue.png");

/// Normalized 1280×720 ROIs calibrated for 16:9 《星布谷地》.
pub const SKIP_ROI: RefRect = RefRect::new(1080, 10, 195, 75);
pub const REWARD_TITLE_ROI: RefRect = RefRect::new(520, 130, 240, 85);
pub const REWARD_CONTINUE_ROI: RefRect = RefRect::new(530, 620, 220, 80);
pub const COOK_START_BTN_ROI: RefRect = RefRect::new(1030, 632, 230, 72);
pub const HQ_TITLE_ROI: RefRect = RefRect::new(410, 118, 460, 62);
pub const HQ_CANCEL_ROI: RefRect = RefRect::new(400, 548, 260, 78);
pub const BACKPACK_TOAST_ROI: RefRect = RefRect::new(365, 115, 550, 135);

pub const HQ_CANCEL_FALLBACK: RefPoint = RefPoint::new(531, 588);
pub const HQ_CONFIRM_FALLBACK: RefPoint = RefPoint::new(753, 588);
pub const HQ_CONFIRM_BUTTON_DX: u32 = 224;

/// Neutral empty-floor point on the 1280×720 cooking screen (between recipe grid `x<=421` and
/// quantity slider `x>=650`, below dish card `y<=468` and HQ modal buttons `y<=613`).
pub const SAFE_CONTINUE_CLICK: RefPoint = RefPoint::new(590, 660);

// Right-column ingredient slot scan bounds & solid UI rarity swatches (BGR).
pub const SLOT_CENTER_X_CANDIDATES: [u32; 3] = [1206, 1204, 1208];
pub const SLOT_SCAN_Y_MIN: u32 = 170;
pub const SLOT_SCAN_Y_MAX: u32 = 560;
pub const SLOT_PATCH_RADIUS: i32 = 36;
pub const SLOT_RADIAL_INNER_R: f64 = 26.5;
pub const SLOT_RADIAL_RIM_R: f64 = 33.5;
pub const SLOT_RADIAL_OUTER_R: f64 = 39.0;
pub const SLOT_RADIAL_SAMPLE_COUNT: usize = 28;
pub const SLOT_NMS_MIN_DY: u32 = 70;
pub const SLOT_MAX_CONSECUTIVE_DY: u32 = 135;
pub const SLOT_RIM_MIN_RATIO: f64 = 0.62;
pub const SLOT_RIM_MIN_CONTRAST: f64 = 24.0;
pub const SLOT_WEAK_MIN_RIDGE_HITS: u32 = 9;
pub const SLOT_WEAK_MIN_CONTIGUOUS_RUN: u32 = 7;
/// Minimum 2D `(dx, dy)` span required across a contiguous weak-rim run so straight horizontal
/// or narrow vertical UI bars cannot masquerade as a curved circular slot arc.
pub const SLOT_WEAK_MIN_ARC_SPAN: i32 = 8;
pub const SLOT_WASHED_MIN_BRIGHT_HITS: u32 = 21;
pub const SLOT_WASHED_MIN_CONTIGUOUS_RUN: u32 = 16;

pub const SLOT_SWATCH_NORMAL_BGR: [f64; 3] = [198.0, 203.0, 203.0];
pub const SLOT_SWATCH_BLUE_BGR: [f64; 3] = [187.0, 181.0, 132.0];
pub const SLOT_SWATCH_PURPLE_BGR: [f64; 3] = [165.0, 133.0, 159.0];
pub const SLOT_SWATCH_GOLD_BGR: [f64; 3] = [60.0, 166.0, 207.0];

pub const SLOT_NORMAL_MIN_RATIO: f64 = 0.45;
pub const SLOT_RARE_BLOCK_RATIO: f64 = 0.20;
pub const SLOT_RARE_CONTAMINATION_MAX: f64 = 0.08;

// Button / modal / skip / reward / backpack thresholds.
pub const COOK_START_CC_THRESHOLD: f64 = 0.72;
pub const DISABLED_FORK_WIDTH: u32 = 30;
pub const DISABLED_FORK_CC_THRESHOLD: f64 = 0.88;
pub const DISABLED_FORK_MAX_ERROR: f64 = 0.045;
pub const COOK_START_YELLOW_MIN_RATIO: f64 = 0.45;
pub const COOK_START_YELLOW_MIN_SAT: u8 = 75;
pub const COOK_START_DIMMED_MIN_SAT: u8 = 65;
pub const COOK_START_DIMMED_MIN_VAL: u8 = 45;
pub const COOK_START_BRIGHT_MIN_VAL: u8 = 190;
pub const COOK_EXPLORE_CC_THRESHOLD: f64 = 0.72;

pub const HQ_TITLE_CC_THRESHOLD: f64 = 0.72;
pub const HQ_CANCEL_CC_THRESHOLD: f64 = 0.72;
pub const HQ_STRUCTURAL_TITLE_CC: f64 = 0.58;
pub const HQ_STRUCTURAL_CANCEL_CC: f64 = 0.65;

pub const SKIP_ESC_CC_THRESHOLD: f64 = 0.78;
pub const SKIP_ESC_SQ_THRESHOLD: f64 = 0.80;
pub const SKIP_ICON_CC_THRESHOLD: f64 = 0.76;
pub const SKIP_ICON_CONTRAST_MIN: f64 = 40.0;
pub const SKIP_DX_MIN: i32 = 70;
pub const SKIP_DX_MAX: i32 = 122;
pub const SKIP_DY_MAX: i32 = 5;

pub const REWARD_CONTINUE_CC_THRESHOLD: f64 = 0.72;
pub const REWARD_TITLE_CC_THRESHOLD: f64 = 0.72;
pub const REWARD_TITLE_STRIP_CC_THRESHOLD: f64 = 0.80;
pub const REWARD_TITLE_GOLD_MIN_RATIO: f64 = 0.08;

pub const BACKPACK_FULL_CC_THRESHOLD: f64 = 0.85;
pub const BACKPACK_FULL_MAX_SQDIFF_ERROR: f64 = 0.06;
pub const BACKPACK_FULL_MIN_STD: f64 = 15.0;
pub const BACKPACK_FULL_MIN_RANGE: u8 = 40;

// Quantity `+` circular button anchored immediately left of `开始烹饪` (1280×720 16:9).
pub const QUANTITY_PLUS_HUD_X: u32 = 986;
pub const QUANTITY_PLUS_ROI_HALF_W: u32 = 30;
pub const QUANTITY_PLUS_ROI_HALF_H: u32 = 26;
pub const QUANTITY_PLUS_EXPECTED_DY: i32 = 1;
pub const QUANTITY_PLUS_WHITE_MAX_SAT: u8 = 70;
pub const QUANTITY_PLUS_WHITE_MIN_VAL: u8 = 180;
pub const QUANTITY_PLUS_MIN_W: u32 = 22;
pub const QUANTITY_PLUS_MAX_W: u32 = 46;
pub const QUANTITY_PLUS_MIN_H: u32 = 20;
pub const QUANTITY_PLUS_MAX_H: u32 = 46;
pub const QUANTITY_PLUS_MIN_AREA: u32 = 240;
pub const QUANTITY_PLUS_MIN_ASPECT: f64 = 0.65;
pub const QUANTITY_PLUS_MAX_ASPECT: f64 = 1.45;
pub const QUANTITY_PLUS_MIN_FILL: f64 = 0.40;
pub const QUANTITY_PLUS_MAX_FILL: f64 = 0.85;
pub const QUANTITY_PLUS_PATCH_RADIUS: i32 = 12;
pub const QUANTITY_PLUS_DIAG_MIN_VAL: f64 = 180.0;
pub const QUANTITY_PLUS_CROSS_MAX_VAL: f64 = 175.0;
pub const QUANTITY_PLUS_CONTRAST_MIN: f64 = 45.0;

// Quantity slider orange circular knob anchored left of the active `+` button (1280×720 16:9).
// Vertical ROI half-height (±19 px) strictly stays inside the dark slider capsule below the
// floating quantity number bubble, while a 23 px vertical morphological opening strips orange
// track fill bars (~19–21 px tall) when quantity > 1 so only the circular knob core remains.
pub const QUANTITY_SLIDER_ROI_LEFT_OFFSET: u32 = 225;
pub const QUANTITY_SLIDER_ROI_RIGHT_OFFSET: u32 = 24;
pub const QUANTITY_SLIDER_ROI_HALF_H: u32 = 19;
pub const QUANTITY_SLIDER_END_OFFSET: u32 = 32;
pub const QUANTITY_SLIDER_ORANGE_H_MIN: u8 = 12;
pub const QUANTITY_SLIDER_ORANGE_H_MAX: u8 = 34;
pub const QUANTITY_SLIDER_ORANGE_S_MIN: u8 = 100;
pub const QUANTITY_SLIDER_ORANGE_V_MIN: u8 = 170;
pub const QUANTITY_SLIDER_OPEN_H: usize = 23;
pub const QUANTITY_SLIDER_MIN_W: u32 = 12;
pub const QUANTITY_SLIDER_MAX_W: u32 = 44;
pub const QUANTITY_SLIDER_MIN_H: u32 = 23;
pub const QUANTITY_SLIDER_MAX_H: u32 = 38;
pub const QUANTITY_SLIDER_MIN_AREA: u32 = 220;
pub const QUANTITY_SLIDER_MIN_FILL: f64 = 0.55;
pub const QUANTITY_SLIDER_MAX_DY: u32 = 6;

const REWARD_GOLD_HSV: HsvRange = HsvRange::new(14, 38, 60, 255, 150, 255);
const EXPLORE_TEAL_HSV: HsvRange = HsvRange::new(80, 105, 80, 255, 120, 255);

/// Maximum ingredient quality tier permitted by auto-cooking (fail-closed default: `Blue`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CookMaxQuality {
    White,
    #[default]
    Blue,
    Purple,
    Gold,
}

impl CookMaxQuality {
    pub fn allows(self, rarity: SlotRarity) -> bool {
        match self {
            Self::White => matches!(rarity, SlotRarity::Normal),
            Self::Blue => matches!(rarity, SlotRarity::Normal | SlotRarity::Blue),
            Self::Purple => matches!(
                rarity,
                SlotRarity::Normal | SlotRarity::Blue | SlotRarity::Purple
            ),
            Self::Gold => matches!(
                rarity,
                SlotRarity::Normal | SlotRarity::Blue | SlotRarity::Purple | SlotRarity::Gold
            ),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CookingHitKind {
    Skip,
    Reward,
    ExploreMenu,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CookingHit {
    pub kind: CookingHitKind,
    pub click_point: RefPoint,
    pub primary_score: f64,
    pub secondary_score: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CookButtonKind {
    Start,
    StartHq,
    Insufficient,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CookStartButton {
    pub click_point: RefPoint,
    pub box_rect: RefRect,
    pub score: f64,
    pub yellow_ratio: f64,
    pub enabled: bool,
    pub kind: CookButtonKind,
    pub dimmed_yellow_ratio: f64,
}

impl CookStartButton {
    /// True when an active yellow `开始烹饪` button is temporarily darkened by a modal scrim or fade.
    pub fn dimmed(&self) -> bool {
        self.kind != CookButtonKind::Insufficient
            && !self.enabled
            && (self.yellow_ratio + self.dimmed_yellow_ratio) >= COOK_START_YELLOW_MIN_RATIO
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SlotRarity {
    Normal,
    Blue,
    Purple,
    Gold,
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IngredientSlotInspection {
    pub center: RefPoint,
    pub rarity: SlotRarity,
    /// `true` for slots confirmed by the primary bright-rim detector; `false` for weak,
    /// dimmed, partially occluded, washed-out, or missing-gap placeholders (always fail-closed).
    pub confirmed: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SlotBlockReason {
    NoSlots,
    UnknownSlot,
    BlueSlot,
    PurpleSlot,
    GoldSlot,
}

impl SlotBlockReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::NoSlots => "no_slots",
            Self::UnknownSlot => "unknown_slot",
            Self::BlueSlot => "blue_slot",
            Self::PurpleSlot => "purple_slot",
            Self::GoldSlot => "gold_slot",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlotSafetyReport {
    pub slots: Vec<IngredientSlotInspection>,
    pub allowed: bool,
    pub blocked_reason: Option<SlotBlockReason>,
    pub max_quality: CookMaxQuality,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HighQualityWarningHit {
    pub cancel_point: RefPoint,
    pub confirm_point: RefPoint,
    pub title_score: f64,
    pub cancel_score: f64,
    pub structural_match: bool,
}

impl HighQualityWarningHit {
    /// Strictly true only when both title and cancel templates cleared `0.72` without relying on
    /// structural fallback (used by PR-3b to gate `purple`/`gold` auto-confirmation).
    pub fn template_confirmed(&self) -> bool {
        !self.structural_match
            && self.title_score >= HQ_TITLE_CC_THRESHOLD
            && self.cancel_score >= HQ_CANCEL_CC_THRESHOLD
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuantityPlusButton {
    pub click_point: RefPoint,
    pub box_rect: RefRect,
    pub contrast: f64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuantitySliderKnob {
    pub center: RefPoint,
    pub box_rect: RefRect,
    pub drag_end: RefPoint,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BackpackFullHit {
    pub box_rect: RefRect,
    pub score: f64,
    pub contrast_std: f64,
}

/// Consolidated single-frame vision annotation report produced by `CookingVision::inspect_frame`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CookingFrameReport {
    pub cook_button: Option<CookStartButton>,
    pub quantity_plus: Option<QuantityPlusButton>,
    pub quantity_slider_knob: Option<QuantitySliderKnob>,
    pub explore_menu: Option<CookingHit>,
    pub slots: SlotSafetyReport,
    pub hq_warning: Option<HighQualityWarningHit>,
    pub skip: Option<CookingHit>,
    pub reward: Option<CookingHit>,
    pub backpack_full: Option<BackpackFullHit>,
    pub bag_full_template_loaded: bool,
}

struct SkipTemplates {
    esc: RgbaTemplate,
    icon: RgbaTemplate,
    icon_fill_indices: Option<Vec<usize>>,
    icon_outline_indices: Option<Vec<usize>>,
}

struct RewardTemplates {
    continue_gray: GrayImage,
    title_gray: GrayImage,
    strips: Vec<(u32, GrayImage)>,
}

#[derive(Clone, Copy)]
struct SlotRadialProbe {
    inner: (i32, i32),
    rim: (i32, i32),
    outer: (i32, i32),
}

/// Pure-Rust Chinese 16:9 cooking vision detector suite.
pub struct CookingVision {
    start_btn: GrayImage,
    start_btn_hq: GrayImage,
    insufficient_btn: GrayImage,
    insufficient_fork: GrayImage,
    explore_btn: GrayImage,
    hq_title: GrayImage,
    hq_cancel: GrayImage,
    skip: SkipTemplates,
    reward: RewardTemplates,
    bag_full: Option<GrayImage>,
    slot_rim_offsets: Vec<(i32, i32)>,
    slot_bg_offsets: Vec<(i32, i32)>,
    slot_radial_probes: Vec<SlotRadialProbe>,
}

impl CookingVision {
    /// Construct a `CookingVision` using the 10 compile-time embedded Chinese core templates
    /// (with optional `cook_bag_full.png` unset).
    pub fn new() -> Result<Self, VisionError> {
        let start_btn = load_template_gray_bytes(TPL_START_BTN_PNG)?;
        let start_btn_hq = load_template_gray_bytes(TPL_START_BTN_HQ_PNG)?;
        let insufficient_btn = load_template_gray_bytes(TPL_INSUFFICIENT_BTN_PNG)?;
        let fork_w = DISABLED_FORK_WIDTH.min(insufficient_btn.width());
        let insufficient_fork =
            insufficient_btn.crop_roi(RefRect::new(0, 0, fork_w, insufficient_btn.height()))?;
        let explore_btn = load_template_gray_bytes(TPL_EXPLORE_BTN_PNG)?;
        let hq_title = load_template_gray_bytes(TPL_HQ_TITLE_PNG)?;
        let hq_cancel = load_template_gray_bytes(TPL_HQ_CANCEL_PNG)?;

        let esc = load_template_rgba_bytes(TPL_SKIP_ESC_PNG)?;
        let icon = load_template_rgba_bytes(TPL_SKIP_ICON_PNG)?;
        let (icon_fill_indices, icon_outline_indices) = build_skip_icon_contrast_masks(&icon);

        let title_gray = load_template_gray_bytes(TPL_REWARD_TITLE_PNG)?;
        let continue_gray = load_template_gray_bytes(TPL_REWARD_CONTINUE_PNG)?;
        let strips = build_reward_title_strips(&title_gray)?;

        let (slot_rim_offsets, slot_bg_offsets) = build_slot_annulus_offsets();
        let slot_radial_probes = build_slot_radial_probes();

        Ok(Self {
            start_btn,
            start_btn_hq,
            insufficient_btn,
            insufficient_fork,
            explore_btn,
            hq_title,
            hq_cancel,
            skip: SkipTemplates {
                esc,
                icon,
                icon_fill_indices,
                icon_outline_indices,
            },
            reward: RewardTemplates {
                continue_gray,
                title_gray,
                strips,
            },
            bag_full: None,
            slot_rim_offsets,
            slot_bg_offsets,
            slot_radial_probes,
        })
    }

    /// Construct a `CookingVision` using ONLY the 10 compile-time embedded Chinese core templates,
    /// without touching the filesystem for optional `cook_bag_full.png`.
    pub fn from_embedded_only() -> Result<Self, VisionError> {
        Self::new()
    }

    /// Independently probe and decode optional `<templates_dir>/cooking/cook_bag_full.png`.
    ///
    /// Returns:
    /// - `Ok(None)` ONLY when the file does not exist (`ErrorKind::NotFound`),
    /// - `Ok(Some(img))` when decoded cleanly within `BACKPACK_TOAST_ROI` (`550x135`),
    /// - `Err(VisionError)` when the path is a non-file entry (e.g. directory), unreadable
    ///   (permission/I/O error), corrupt PNG, or oversized (`> 550x135`, returning
    ///   `VisionError::TemplateTooLarge`).
    pub fn load_optional_bag_full_template(
        templates_dir: &Path,
    ) -> Result<Option<GrayImage>, VisionError> {
        let bag_path = templates_dir.join("cooking").join("cook_bag_full.png");
        let meta = match std::fs::metadata(&bag_path) {
            Ok(meta) => meta,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(err) => {
                return Err(VisionError::Io {
                    path: bag_path,
                    source: err,
                });
            }
        };
        if !meta.is_file() {
            return Err(VisionError::Io {
                path: bag_path,
                source: std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "expected a regular PNG file, found a non-file entry (e.g. directory)",
                ),
            });
        }
        let tpl = load_template_gray(&bag_path)?;
        if tpl.width() > BACKPACK_TOAST_ROI.w || tpl.height() > BACKPACK_TOAST_ROI.h {
            return Err(VisionError::TemplateTooLarge {
                template_w: tpl.width(),
                template_h: tpl.height(),
                roi_w: BACKPACK_TOAST_ROI.w,
                roi_h: BACKPACK_TOAST_ROI.h,
            });
        }
        Ok(Some(tpl))
    }

    /// Construct a `CookingVision` with the 10 embedded core templates plus the optional
    /// `<templates_dir>/cooking/cook_bag_full.png` template when present on disk.
    ///
    /// Missing directory or missing `cook_bag_full.png` does NOT fail initialization.
    pub fn from_templates_dir(templates_dir: &Path) -> Result<Self, VisionError> {
        let mut vision = Self::from_embedded_only()?;
        vision.bag_full = Self::load_optional_bag_full_template(templates_dir)?;
        Ok(vision)
    }

    /// Attach an optional backpack-full toast template (useful for tests or custom assets).
    pub fn with_bag_full_template(mut self, template: GrayImage) -> Self {
        if template.width() <= BACKPACK_TOAST_ROI.w && template.height() <= BACKPACK_TOAST_ROI.h {
            self.bag_full = Some(template);
        }
        self
    }

    pub fn has_bag_full_template(&self) -> bool {
        self.bag_full.is_some()
    }

    /// Number of compile-time embedded core templates decoded cleanly (always `10`).
    pub fn embedded_template_count(&self) -> usize {
        10
    }

    /// Detect bottom-right `开始烹饪` (normal or HQ-tinted) or disabled `食材不足` button.
    pub fn detect_cook_button(&self, view: &FrameView) -> Option<CookStartButton> {
        let gray = view.as_720_gray().ok()?;
        let bgr = view.as_720_bytes();

        let m_start = match_template_gray_ncc(gray, COOK_START_BTN_ROI, &self.start_btn).ok()?;
        let m_hq = match_template_gray_ncc(gray, COOK_START_BTN_ROI, &self.start_btn_hq).ok()?;
        let (best_kind, best_m, best_tpl) = if m_hq.score > m_start.score {
            (CookButtonKind::StartHq, m_hq, &self.start_btn_hq)
        } else {
            (CookButtonKind::Start, m_start, &self.start_btn)
        };

        if best_m.score >= COOK_START_CC_THRESHOLD {
            let box_rect = RefRect::new(best_m.x, best_m.y, best_tpl.width(), best_tpl.height());
            let (yellow_ratio, dimmed_yellow_ratio) =
                compute_cook_button_yellow_ratios_bytes(bgr, box_rect, false);
            return Some(CookStartButton {
                click_point: best_m.center(),
                box_rect,
                score: best_m.score,
                yellow_ratio,
                enabled: yellow_ratio >= COOK_START_YELLOW_MIN_RATIO,
                kind: best_kind,
                dimmed_yellow_ratio,
            });
        }

        // Fallback specifically for UID-redacted recorded/diagnostic frames where the bottom-right
        // `UID_MASK_REF_RECT` (`x=1120..1280, y=692..720`) was zeroed out and clipped a slightly
        // lower-positioned button (`y=651..662`, `end_y=693..704`). Never activates on live frames
        // unless the entire UID rectangle is literally 0x00.
        if is_uid_rect_zeroed_bytes(bgr) {
            if let Some(hit) = self.detect_cook_button_uid_masked_fallback(bgr, gray) {
                return Some(hit);
            }
        }

        // Disabled `食材不足` button (or localized fork-badge fallback with SQDIFF verification).
        let mut ins_m =
            match_template_gray_ncc(gray, COOK_START_BTN_ROI, &self.insufficient_btn).ok()?;
        let tw = self.insufficient_btn.width();
        let th = self.insufficient_btn.height();
        if ins_m.score < COOK_START_CC_THRESHOLD {
            let fork_w = self.insufficient_fork.width();
            let search_w = COOK_START_BTN_ROI.w.saturating_sub(tw) + fork_w;
            let fork_roi = RefRect::new(
                COOK_START_BTN_ROI.x,
                COOK_START_BTN_ROI.y,
                search_w,
                COOK_START_BTN_ROI.h,
            );
            let fm = match_template_gray_ncc(gray, fork_roi, &self.insufficient_fork).ok()?;
            if fm.score < DISABLED_FORK_CC_THRESHOLD {
                return None;
            }
            let err = eval_gray_sqdiff_normed_at(gray, fm.x, fm.y, &self.insufficient_fork).ok()?;
            if err > DISABLED_FORK_MAX_ERROR {
                return None;
            }
            ins_m = fm;
            ins_m.width = tw;
            ins_m.height = th;
        }

        let box_rect = RefRect::new(ins_m.x, ins_m.y, tw, th);
        if gray_patch_std(gray, box_rect) < 10.0 {
            return None;
        }

        Some(CookStartButton {
            click_point: RefPoint::new(ins_m.x + tw / 2, ins_m.y + th / 2),
            box_rect,
            score: ins_m.score,
            yellow_ratio: 0.0,
            enabled: false,
            kind: CookButtonKind::Insufficient,
            dimmed_yellow_ratio: 0.0,
        })
    }

    fn detect_cook_button_uid_masked_fallback(
        &self,
        bgr: &[u8],
        gray: &GrayImage,
    ) -> Option<CookStartButton> {
        // Search strictly above `UID_MASK_REF_RECT.y` (692) using the exact top-strip height that
        // keeps the bottom-most legal template placement in `COOK_START_BTN_ROI` (`y = 662` for
        // 42px templates -> `top_h = 30`) completely inside `y = 632..692`, then confirm via exact
        // masked ZNCC across all non-UID pixels of the full 180x42 template.
        let safe_h = UID_MASK_REF_RECT.y.saturating_sub(COOK_START_BTN_ROI.y);
        let safe_roi = RefRect::new(
            COOK_START_BTN_ROI.x,
            COOK_START_BTN_ROI.y,
            COOK_START_BTN_ROI.w,
            safe_h,
        );

        let mut best: Option<(CookButtonKind, u32, u32, u32, u32, f64)> = None;
        for (kind, tpl) in [
            (CookButtonKind::Start, &self.start_btn),
            (CookButtonKind::StartHq, &self.start_btn_hq),
        ] {
            let max_valid_y =
                COOK_START_BTN_ROI.y + COOK_START_BTN_ROI.h.saturating_sub(tpl.height());
            let top_h = UID_MASK_REF_RECT
                .y
                .saturating_sub(max_valid_y)
                .min(tpl.height());
            if top_h == 0 || top_h > safe_h {
                continue;
            }
            let Ok(top_tpl) = tpl.crop_roi(RefRect::new(0, 0, tpl.width(), top_h)) else {
                continue;
            };
            let Ok(cand) = match_template_gray_ncc(gray, safe_roi, &top_tpl) else {
                continue;
            };
            if cand.score < COOK_START_CC_THRESHOLD {
                continue;
            }
            if cand.y > max_valid_y
                || cand.x + tpl.width() > REF_WIDTH
                || cand.y + tpl.height() > REF_HEIGHT
            {
                continue;
            }
            // Only apply when the candidate actually intersects UID_MASK_REF_RECT.
            if cand.y + tpl.height() <= UID_MASK_REF_RECT.y
                || cand.x + tpl.width() <= UID_MASK_REF_RECT.x
            {
                continue;
            }
            let mask = build_uid_exclusion_mask(cand.x, cand.y, tpl.width(), tpl.height());
            let exact_roi = RefRect::new(cand.x, cand.y, tpl.width(), tpl.height());
            let Ok(verified) = match_template_gray_masked_ncc(gray, exact_roi, tpl, &mask) else {
                continue;
            };
            if verified.score >= COOK_START_CC_THRESHOLD
                && best.as_ref().is_none_or(|b| verified.score > b.5)
            {
                best = Some((
                    kind,
                    cand.x,
                    cand.y,
                    tpl.width(),
                    tpl.height(),
                    verified.score,
                ));
            }
        }

        let (kind, x, y, tw, th, score) = best?;
        let box_rect = RefRect::new(x, y, tw, th);
        let (yellow_ratio, dimmed_yellow_ratio) =
            compute_cook_button_yellow_ratios_bytes(bgr, box_rect, true);
        Some(CookStartButton {
            click_point: RefPoint::new(x + tw / 2, y + th / 2),
            box_rect,
            score,
            yellow_ratio,
            enabled: yellow_ratio >= COOK_START_YELLOW_MIN_RATIO,
            kind,
            dimmed_yellow_ratio,
        })
    }

    /// Dynamically scan the right-column circular ingredient slots and evaluate fail-closed
    /// safety against `max_quality`.
    ///
    /// Completeness & single-frame decidability boundary:
    /// - Confirmed slots pass the primary bright-rim & interior-contrast detector (`confirmed: true`).
    /// - Suspected dimmed, partially occluded, or washed-out circular slots are detected via
    ///   same-angle radial triple sampling (`inner` r=26.5 / `rim` r=33.5 / `outer` r=39.0 across
    ///   28 rays on the left arc, requiring a contiguous curved-arc ridge so straight rectangular
    ///   edges or bright horizontal bars never false-trigger) and recorded with `confirmed: false`.
    /// - Vertical column gaps (`dy > SLOT_MAX_CONSECUTIVE_DY`) inject an unconfirmed `Unknown`
    ///   placeholder for an obscured middle slot.
    /// - Every unconfirmed slot (`confirmed == false`) ALWAYS blocks fail-closed across ALL four
    ///   `CookMaxQuality` tiers (`White`/`Blue`/`Purple`/`Gold`), while preserving inferred rarity
    ///   for diagnostics.
    /// - Note: a completely invisible (zero-contrast) terminal (top-most or bottom-most) slot is
    ///   inherently undecidable from a single frame; cross-frame slot-count consistency belongs to
    ///   the PR-3b state machine.
    pub fn inspect_slots(
        &self,
        view: &FrameView,
        max_quality: CookMaxQuality,
    ) -> SlotSafetyReport {
        let bgr = view.as_720_bytes();
        let w = REF_WIDTH as usize;
        let h = REF_HEIGHT as usize;
        let stride = w * 3;
        let rim_len = self.slot_rim_offsets.len() as f64;
        let bg_len = self.slot_bg_offsets.len() as f64;
        let outer_radius = (SLOT_RADIAL_OUTER_R.ceil() as i32) + 1;

        let mut strong_candidates: Vec<(f64, u32, u32)> = Vec::new();
        let mut weak_candidates: Vec<(u32, u32, u32)> = Vec::new();

        let mut cy = SLOT_SCAN_Y_MIN;
        while cy <= SLOT_SCAN_Y_MAX {
            let cy_i = cy as i32;
            if cy_i - SLOT_PATCH_RADIUS >= 0 && cy_i + SLOT_PATCH_RADIUS < h as i32 {
                let mut best_strong_score = 0.0f64;
                let mut best_strong_cx = SLOT_CENTER_X_CANDIDATES[0];

                // 1. Fast primary bright-rim detection (single-pixel bright anchor pre-filter).
                for &cx in &SLOT_CENTER_X_CANDIDATES {
                    let cx_i = cx as i32;
                    let sample_x = cx_i - 34;
                    if sample_x < 0 || cx_i + SLOT_PATCH_RADIUS >= w as i32 {
                        continue;
                    }
                    let s_off = (cy as usize) * stride + (sample_x as usize) * 3;
                    if !(bgr[s_off] > 195 && bgr[s_off + 1] > 215 && bgr[s_off + 2] > 220) {
                        continue;
                    }

                    let mut bright_rim_cnt = 0u32;
                    let mut rim_sum = [0u64; 3];
                    for &(dx, dy) in &self.slot_rim_offsets {
                        let px = (cx_i + dx) as usize;
                        let py = (cy_i + dy) as usize;
                        let off = py * stride + px * 3;
                        let b = bgr[off];
                        let g = bgr[off + 1];
                        let r = bgr[off + 2];
                        if b > 200 && g > 220 && r > 225 {
                            bright_rim_cnt += 1;
                        }
                        rim_sum[0] += u64::from(b);
                        rim_sum[1] += u64::from(g);
                        rim_sum[2] += u64::from(r);
                    }
                    let bright_ratio = f64::from(bright_rim_cnt) / rim_len;
                    if bright_ratio < SLOT_RIM_MIN_RATIO {
                        continue;
                    }

                    let mut bg_sum = [0u64; 3];
                    for &(dx, dy) in &self.slot_bg_offsets {
                        let px = (cx_i + dx) as usize;
                        let py = (cy_i + dy) as usize;
                        let off = py * stride + px * 3;
                        bg_sum[0] += u64::from(bgr[off]);
                        bg_sum[1] += u64::from(bgr[off + 1]);
                        bg_sum[2] += u64::from(bgr[off + 2]);
                    }
                    let rim_mean_b = rim_sum[0] as f64 / rim_len;
                    let rim_mean_g = rim_sum[1] as f64 / rim_len;
                    let rim_mean_r = rim_sum[2] as f64 / rim_len;
                    let bg_mean_b = bg_sum[0] as f64 / bg_len;
                    let bg_mean_g = bg_sum[1] as f64 / bg_len;
                    let bg_mean_r = bg_sum[2] as f64 / bg_len;
                    let db = rim_mean_b - bg_mean_b;
                    let dg = rim_mean_g - bg_mean_g;
                    let dr = rim_mean_r - bg_mean_r;
                    let contrast = (db * db + dg * dg + dr * dr).sqrt();
                    let rim_luma = (rim_mean_b + rim_mean_g + rim_mean_r) / 3.0;
                    let bg_luma = (bg_mean_b + bg_mean_g + bg_mean_r) / 3.0;
                    // On every real slot the bright cream rim is brighter than the interior disc;
                    // rejecting `rim_luma <= bg_luma` prevents a bright rectangular block's bottom
                    // edge from masquerading as a confirmed slot when its rim overhangs dark bg.
                    if contrast < SLOT_RIM_MIN_CONTRAST || rim_luma <= bg_luma + 5.0 {
                        continue;
                    }
                    if bright_ratio > best_strong_score {
                        best_strong_score = bright_ratio;
                        best_strong_cx = cx;
                    }
                }

                if best_strong_score >= SLOT_RIM_MIN_RATIO {
                    strong_candidates.push((best_strong_score, best_strong_cx, cy));
                } else if cy_i - outer_radius >= 0 && cy_i + outer_radius < h as i32 {
                    // 2. Same-angle radial triple-sample circular ridge detector (brightness-invariant).
                    // Pigeonhole pre-filter: any contiguous run >= 7 across 28 rays MUST hit at
                    // least one of indices {3, 10, 17, 24} (max gap = 6).
                    let mut best_weak_hits = 0u32;
                    let mut best_weak_cx = SLOT_CENTER_X_CANDIDATES[0];

                    for &cx in &SLOT_CENTER_X_CANDIDATES {
                        let cx_i = cx as i32;
                        if cx_i - outer_radius < 0 || cx_i + outer_radius >= w as i32 {
                            continue;
                        }
                        let coarse_hit = [3usize, 10, 17, 24].iter().any(|&idx| {
                            let p = self.slot_radial_probes[idx];
                            let (ridge, bright_step, _) =
                                eval_radial_probe(bgr, stride, cx_i, cy_i, p);
                            ridge || bright_step
                        });
                        if !coarse_hit {
                            continue;
                        }

                        let mut ridge_hits = 0u32;
                        let mut ridge_run = 0u32;
                        let mut run_min_dx = i32::MAX;
                        let mut run_max_dx = i32::MIN;
                        let mut run_min_dy = i32::MAX;
                        let mut run_max_dy = i32::MIN;
                        let mut has_curved_ridge_run = false;
                        let mut ridge_luma_sum = 0u64;
                        let mut ridge_luma_sq = 0u64;

                        let mut bright_step_hits = 0u32;
                        let mut bright_step_run = 0u32;
                        let mut max_bright_step_run = 0u32;

                        for &p in &self.slot_radial_probes {
                            let (is_ridge, is_bright_step, rim_luma) =
                                eval_radial_probe(bgr, stride, cx_i, cy_i, p);
                            if is_ridge {
                                ridge_hits += 1;
                                ridge_run += 1;
                                run_min_dx = run_min_dx.min(p.rim.0);
                                run_max_dx = run_max_dx.max(p.rim.0);
                                run_min_dy = run_min_dy.min(p.rim.1);
                                run_max_dy = run_max_dy.max(p.rim.1);
                                if ridge_run >= SLOT_WEAK_MIN_CONTIGUOUS_RUN
                                    && run_max_dx - run_min_dx >= SLOT_WEAK_MIN_ARC_SPAN
                                    && run_max_dy - run_min_dy >= SLOT_WEAK_MIN_ARC_SPAN
                                {
                                    has_curved_ridge_run = true;
                                }
                                let lu = u64::from(rim_luma);
                                ridge_luma_sum += lu;
                                ridge_luma_sq += lu * lu;
                            } else {
                                ridge_run = 0;
                                run_min_dx = i32::MAX;
                                run_max_dx = i32::MIN;
                                run_min_dy = i32::MAX;
                                run_max_dy = i32::MIN;
                            }

                            if is_bright_step {
                                bright_step_hits += 1;
                                bright_step_run += 1;
                                if bright_step_run > max_bright_step_run {
                                    max_bright_step_run = bright_step_run;
                                }
                            } else {
                                bright_step_run = 0;
                            }
                        }

                        let ridge_coherent = if ridge_hits >= SLOT_WEAK_MIN_RIDGE_HITS
                            && has_curved_ridge_run
                        {
                            let n = f64::from(ridge_hits);
                            let mean = (ridge_luma_sum as f64) / n;
                            let var = ((ridge_luma_sq as f64) / n - mean * mean).max(0.0);
                            var.sqrt() <= 26.0
                        } else {
                            false
                        };

                        let washed_out_full_rim = bright_step_hits >= SLOT_WASHED_MIN_BRIGHT_HITS
                            && max_bright_step_run >= SLOT_WASHED_MIN_CONTIGUOUS_RUN;

                        if ridge_coherent || washed_out_full_rim {
                            let score_hits = ridge_hits.max(bright_step_hits);
                            if score_hits > best_weak_hits {
                                best_weak_hits = score_hits;
                                best_weak_cx = cx;
                            }
                        }
                    }

                    if best_weak_hits > 0 {
                        weak_candidates.push((best_weak_hits, best_weak_cx, cy));
                    }
                }
            }
            cy += 2;
        }

        // Vertical NMS: prioritize strong detections, then merge non-overlapping weak/suspected slots.
        strong_candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut picked: Vec<(u32, u32, bool)> = Vec::new(); // (cx, cy, confirmed)
        for &(_, cx, cy) in &strong_candidates {
            if picked.iter().all(|&(_, py, _)| cy.abs_diff(py) >= SLOT_NMS_MIN_DY) {
                picked.push((cx, cy, true));
            }
        }
        weak_candidates.sort_by(|a, b| b.0.cmp(&a.0));
        for &(_, cx, cy) in &weak_candidates {
            if picked.iter().all(|&(_, py, _)| cy.abs_diff(py) >= SLOT_NMS_MIN_DY) {
                picked.push((cx, cy, false));
            }
        }
        picked.sort_by_key(|&(_, cy, _)| cy);

        let mut inspected = Vec::with_capacity(picked.len());
        for (cx, cy, confirmed) in picked {
            let rarity =
                classify_slot_bg_pixels(bgr, stride, cx as i32, cy as i32, &self.slot_bg_offsets);
            inspected.push(IngredientSlotInspection {
                center: RefPoint::new(cx, cy),
                rarity,
                confirmed,
            });
        }

        // Layout gap integrity: slots in the vertical column are ~93px apart; a vertical hole
        // exceeding `SLOT_MAX_CONSECUTIVE_DY` (135px) indicates a completely obscured middle slot.
        if inspected.len() >= 2 {
            let mut gap_placeholders = Vec::new();
            for win in inspected.windows(2) {
                let dy = win[1].center.y.saturating_sub(win[0].center.y);
                if dy > SLOT_MAX_CONSECUTIVE_DY {
                    gap_placeholders.push(IngredientSlotInspection {
                        center: RefPoint::new(
                            (win[0].center.x + win[1].center.x) / 2,
                            (win[0].center.y + win[1].center.y) / 2,
                        ),
                        rarity: SlotRarity::Unknown,
                        confirmed: false,
                    });
                }
            }
            if !gap_placeholders.is_empty() {
                inspected.extend(gap_placeholders);
                inspected.sort_by_key(|s| s.center.y);
            }
        }

        if inspected.is_empty() {
            return SlotSafetyReport {
                slots: Vec::new(),
                allowed: false,
                blocked_reason: Some(SlotBlockReason::NoSlots),
                max_quality,
            };
        }
        if !max_quality.allows(SlotRarity::Gold)
            && inspected.iter().any(|s| s.rarity == SlotRarity::Gold)
        {
            return SlotSafetyReport {
                slots: inspected,
                allowed: false,
                blocked_reason: Some(SlotBlockReason::GoldSlot),
                max_quality,
            };
        }
        if !max_quality.allows(SlotRarity::Purple)
            && inspected.iter().any(|s| s.rarity == SlotRarity::Purple)
        {
            return SlotSafetyReport {
                slots: inspected,
                allowed: false,
                blocked_reason: Some(SlotBlockReason::PurpleSlot),
                max_quality,
            };
        }
        if !max_quality.allows(SlotRarity::Blue)
            && inspected.iter().any(|s| s.rarity == SlotRarity::Blue)
        {
            return SlotSafetyReport {
                slots: inspected,
                allowed: false,
                blocked_reason: Some(SlotBlockReason::BlueSlot),
                max_quality,
            };
        }
        // Fail-closed: ANY unconfirmed (dimmed/occluded/washed-out/gap) slot or disallowed rarity
        // ALWAYS blocks regardless of `max_quality` (including `Purple` and `Gold` tiers).
        if inspected
            .iter()
            .any(|s| !s.confirmed || !max_quality.allows(s.rarity))
        {
            return SlotSafetyReport {
                slots: inspected,
                allowed: false,
                blocked_reason: Some(SlotBlockReason::UnknownSlot),
                max_quality,
            };
        }

        SlotSafetyReport {
            slots: inspected,
            allowed: true,
            blocked_reason: None,
            max_quality,
        }
    }

    /// Detect the centered high-quality ingredient warning modal (`本次烹饪会使用高品质的食材，是否确认？`).
    ///
    /// Hot-path lossless optimization:
    /// 1. Evaluates the cheap structural color-band check (`<0.05 ms`) and the smaller `cook_hq_cancel`
    ///    template first.
    /// 2. When `!bands_ok && cancel_cc < 0.72`, returns `None` immediately without running the larger
    ///    `cook_hq_title` scan (mathematically 100% lossless: non-structural matches strictly require
    ///    both `title_cc >= 0.72` and `cancel_cc >= 0.72`).
    pub fn detect_high_quality_warning(
        &self,
        view: &FrameView,
        allow_structural_fallback: bool,
    ) -> Option<HighQualityWarningHit> {
        let gray = view.as_720_gray().ok()?;
        let bgr_bytes = view.as_720_bytes();

        let bands_ok = check_hq_modal_bands(bgr_bytes);
        let cancel_m = match_template_gray_ncc(gray, HQ_CANCEL_ROI, &self.hq_cancel).ok()?;
        let cancel_cc = cancel_m.score;

        // Mathematically lossless early exit: if structural bands are absent, the only path to a
        // hit is pure template confirmation (`title_cc >= 0.72 && cancel_cc >= 0.72`).
        if !bands_ok && cancel_cc < HQ_CANCEL_CC_THRESHOLD {
            return None;
        }

        let title_m = match_template_gray_ncc(gray, HQ_TITLE_ROI, &self.hq_title).ok()?;
        let title_cc = title_m.score;

        let pure_template =
            title_cc >= HQ_TITLE_CC_THRESHOLD && cancel_cc >= HQ_CANCEL_CC_THRESHOLD;
        let structural_plus_partial = bands_ok
            && (title_cc >= HQ_STRUCTURAL_TITLE_CC || cancel_cc >= HQ_STRUCTURAL_CANCEL_CC);
        let structural_only = allow_structural_fallback && bands_ok;

        if !(pure_template || structural_plus_partial || structural_only) {
            return None;
        }

        let (cancel_point, confirm_point) = if cancel_cc >= HQ_STRUCTURAL_CANCEL_CC {
            let cp = cancel_m.center();
            let confirm_x = (cp.x + HQ_CONFIRM_BUTTON_DX).clamp(665, 840);
            (cp, RefPoint::new(confirm_x, cp.y))
        } else {
            (HQ_CANCEL_FALLBACK, HQ_CONFIRM_FALLBACK)
        };

        Some(HighQualityWarningHit {
            cancel_point,
            confirm_point,
            title_score: title_cc,
            cancel_score: cancel_cc,
            structural_match: !pure_template,
        })
    }

    /// Detect top-right `[Esc] 跳过 ⏭` cutscene skip prompt using 3-channel BGR masked CCOEFF+SQDIFF
    /// for `[Esc]` and grayscale masked CCOEFF + fill/outline contrast for `⏭`.
    pub fn detect_skip_prompt(&self, view: &FrameView) -> Option<CookingHit> {
        // Crop only SKIP_ROI (195x75 = 43 KB) directly from zero-copy 720p bytes instead of
        // cloning the entire 2.76 MB frame on native 720p inputs.
        let skip_crop = crop_720_bgr_roi(view.as_720_bytes(), SKIP_ROI)?;
        let local_roi = RefRect::new(0, 0, SKIP_ROI.w, SKIP_ROI.h);
        let esc_m = match_template_bgr_masked_ncc(
            &skip_crop,
            local_roi,
            &self.skip.esc.bgr,
            &self.skip.esc.mask,
        )
        .ok()?;
        if esc_m.score < SKIP_ESC_CC_THRESHOLD {
            return None;
        }

        let esc_sq = eval_bgr_masked_sqdiff_normed_at(
            &skip_crop,
            esc_m.x,
            esc_m.y,
            &self.skip.esc.bgr,
            &self.skip.esc.mask,
        )
        .ok()?;
        if esc_sq < SKIP_ESC_SQ_THRESHOLD {
            return None;
        }
        let abs_esc_x = SKIP_ROI.x + esc_m.x;
        let abs_esc_y = SKIP_ROI.y + esc_m.y;

        let gray = view.as_720_gray().ok()?;
        let ico_m = match_template_gray_masked_ncc(
            gray,
            SKIP_ROI,
            &self.skip.icon.gray,
            &self.skip.icon.mask,
        )
        .ok()?;
        if ico_m.score < SKIP_ICON_CC_THRESHOLD {
            return None;
        }

        let dx = (ico_m.x as i32) - (abs_esc_x as i32);
        let dy = ((ico_m.y as i32) - (abs_esc_y as i32)).abs();
        if !(SKIP_DX_MIN..=SKIP_DX_MAX).contains(&dx) || dy > SKIP_DY_MAX {
            return None;
        }

        if let (Some(fill_idx), Some(outline_idx)) = (
            &self.skip.icon_fill_indices,
            &self.skip.icon_outline_indices,
        ) {
            let iw = self.skip.icon.width() as usize;
            let stride = gray.width() as usize;
            let data = gray.data();
            let ix = ico_m.x as usize;
            let iy = ico_m.y as usize;

            let fill_mean = mean_indexed_gray(data, stride, ix, iy, iw, fill_idx);
            let outline_mean = mean_indexed_gray(data, stride, ix, iy, iw, outline_idx);
            if (fill_mean - outline_mean) < SKIP_ICON_CONTRAST_MIN {
                return None;
            }
        }

        let click_x = (abs_esc_x + self.skip.esc.width() + ico_m.x) / 2;
        let click_y =
            (abs_esc_y + self.skip.esc.height() / 2 + ico_m.y + self.skip.icon.height() / 2) / 2;

        Some(CookingHit {
            kind: CookingHitKind::Skip,
            click_point: RefPoint::new(click_x, click_y),
            primary_score: esc_m.score.min(esc_sq),
            secondary_score: ico_m.score,
        })
    }

    /// Detect the golden `获得物品` banner alone (e.g. while `点击屏幕继续` is fading in).
    pub fn detect_reward_title(&self, view: &FrameView) -> Option<f64> {
        let gray = view.as_720_gray().ok()?;
        let bgr = view.frame_720().as_image();
        self.match_reward_title(bgr, gray)
    }

    /// Detect the full `获得物品` + `点击屏幕继续` reward screen.
    pub fn detect_reward_screen(&self, view: &FrameView) -> Option<CookingHit> {
        let gray = view.as_720_gray().ok()?;
        let cont_m =
            match_template_gray_ncc(gray, REWARD_CONTINUE_ROI, &self.reward.continue_gray).ok()?;
        if cont_m.score < REWARD_CONTINUE_CC_THRESHOLD {
            return None;
        }

        let bgr = view.frame_720().as_image();
        let title_score = self.match_reward_title(bgr, gray)?;
        Some(CookingHit {
            kind: CookingHitKind::Reward,
            click_point: cont_m.center(),
            primary_score: title_score,
            secondary_score: cont_m.score,
        })
    }

    fn match_reward_title(&self, bgr: &BgrImage, gray: &GrayImage) -> Option<f64> {
        let tw = self.reward.title_gray.width();
        let th = self.reward.title_gray.height();
        let full_m =
            match_template_gray_ncc(gray, REWARD_TITLE_ROI, &self.reward.title_gray).ok()?;
        if full_m.score >= REWARD_TITLE_CC_THRESHOLD
            && has_gold_title_ink(bgr, RefRect::new(full_m.x, full_m.y, tw, th))
        {
            return Some(full_m.score);
        }

        // Three overlapping strips tolerate a sparkle particle obscuring one third of the title.
        let mut hits: Vec<(f64, i32, i32)> = Vec::with_capacity(self.reward.strips.len());
        for (offset, strip) in &self.reward.strips {
            if let Ok(sm) = match_template_gray_ncc(gray, REWARD_TITLE_ROI, strip) {
                if sm.score >= REWARD_TITLE_STRIP_CC_THRESHOLD {
                    hits.push((sm.score, (sm.x as i32) - (*offset as i32), sm.y as i32));
                }
            }
        }

        let min_x = REWARD_TITLE_ROI.x as i32;
        let max_x = (REWARD_TITLE_ROI.x + REWARD_TITLE_ROI.w).saturating_sub(tw) as i32;
        let min_y = REWARD_TITLE_ROI.y as i32;
        let max_y = (REWARD_TITLE_ROI.y + REWARD_TITLE_ROI.h).saturating_sub(th) as i32;

        for i in 0..hits.len() {
            for j in (i + 1)..hits.len() {
                let (sa, ax, ay) = hits[i];
                let (sb, bx, by) = hits[j];
                if (ax - bx).abs() > 3 || (ay - by).abs() > 3 {
                    continue;
                }
                let rx = ax.clamp(min_x, max_x) as u32;
                let ry = ((ay + by) / 2).clamp(min_y, max_y) as u32;
                if has_gold_title_ink(bgr, RefRect::new(rx, ry, tw, th)) {
                    return Some(sa.min(sb));
                }
            }
        }
        None
    }

    /// Detect bottom-right `? 探索菜肴` button on unmastered recipe exploration screens.
    pub fn detect_explore_menu(&self, view: &FrameView) -> Option<CookingHit> {
        let gray = view.as_720_gray().ok()?;
        let m = match_template_gray_ncc(gray, COOK_START_BTN_ROI, &self.explore_btn).ok()?;
        if m.score < COOK_EXPLORE_CC_THRESHOLD {
            return None;
        }
        let bgr = view.frame_720().as_image();
        let teal_ratio = hsv_mask_ratio(
            bgr,
            RefRect::new(m.x, m.y, m.width, m.height),
            EXPLORE_TEAL_HSV,
        );
        Some(CookingHit {
            kind: CookingHitKind::ExploreMenu,
            click_point: m.center(),
            primary_score: m.score,
            secondary_score: teal_ratio,
        })
    }

    /// Detect the optional backpack-full toast inside `BACKPACK_TOAST_ROI`.
    ///
    /// Returns `None` immediately when no `cook_bag_full.png` template is loaded.
    /// Guards against flat, low-contrast, or brightness-mismatched false positives (e.g.
    /// HQ modal title banners overlapping `y=118..180`).
    pub fn detect_backpack_full(&self, view: &FrameView) -> Option<BackpackFullHit> {
        let tpl = self.bag_full.as_ref()?;
        let gray = view.as_720_gray().ok()?;
        let m = match_template_gray_ncc(gray, BACKPACK_TOAST_ROI, tpl).ok()?;
        if m.score < BACKPACK_FULL_CC_THRESHOLD {
            return None;
        }

        let sq_err = eval_gray_sqdiff_normed_at(gray, m.x, m.y, tpl).ok()?;
        if sq_err > BACKPACK_FULL_MAX_SQDIFF_ERROR {
            return None;
        }

        let box_rect = RefRect::new(m.x, m.y, m.width, m.height);
        let (contrast_std, range) = gray_patch_std_and_range(gray, box_rect);
        if contrast_std < BACKPACK_FULL_MIN_STD || range < BACKPACK_FULL_MIN_RANGE {
            return None;
        }

        Some(BackpackFullHit {
            box_rect,
            score: m.score,
            contrast_std,
        })
    }

    /// Detect the active (clickable) bright cream-white circular `+` button left of `开始烹饪`.
    ///
    /// Returns `None` when the cook button is absent/disabled, when `+` is dimmed/disabled
    /// (already at MAX or max craftable), or when no matching white circle + dark cross is found.
    pub fn detect_quantity_plus_button(
        &self,
        view: &FrameView,
        cook_btn: Option<&CookStartButton>,
    ) -> Option<QuantityPlusButton> {
        let owned_btn;
        let btn = match cook_btn {
            Some(b) => b,
            None => {
                owned_btn = self.detect_cook_button(view)?;
                &owned_btn
            }
        };
        if !btn.enabled {
            return None;
        }

        let bgr = view.as_720_bytes();
        let stride = (REF_WIDTH as usize) * 3;
        let expected_cx = QUANTITY_PLUS_HUD_X;
        let bcy = btn.click_point.y;
        let x0 = expected_cx.saturating_sub(QUANTITY_PLUS_ROI_HALF_W);
        let x1 = (expected_cx + QUANTITY_PLUS_ROI_HALF_W).min(REF_WIDTH);
        let y0 = bcy.saturating_sub(QUANTITY_PLUS_ROI_HALF_H);
        let y1 = (bcy + QUANTITY_PLUS_ROI_HALF_H).min(REF_HEIGHT);
        if x1 <= x0 || y1 <= y0 {
            return None;
        }
        let rw = x1 - x0;
        let rh = y1 - y0;
        if rw < QUANTITY_PLUS_MIN_W || rh < QUANTITY_PLUS_MIN_H {
            return None;
        }

        let rw_u = rw as usize;
        let rh_u = rh as usize;
        let mut white_mask = vec![0u8; rw_u * rh_u];
        for ly in 0..rh_u {
            let row_off = ((y0 as usize) + ly) * stride + (x0 as usize) * 3;
            let dst_row = ly * rw_u;
            for lx in 0..rw_u {
                let off = row_off + lx * 3;
                let (_, s, v) = bgr_to_hsv(bgr[off], bgr[off + 1], bgr[off + 2]);
                if s <= QUANTITY_PLUS_WHITE_MAX_SAT && v >= QUANTITY_PLUS_WHITE_MIN_VAL {
                    white_mask[dst_row + lx] = 1;
                }
            }
        }

        let components = connected_components_8(&mut white_mask, rw_u, rh_u);
        if components.is_empty() {
            return None;
        }

        let rad = QUANTITY_PLUS_PATCH_RADIUS;
        let expected_cy = f64::from(bcy) + f64::from(QUANTITY_PLUS_EXPECTED_DY);
        let mut best: Option<(f64, f64, QuantityPlusButton)> = None;

        for comp in components {
            if comp.area < QUANTITY_PLUS_MIN_AREA
                || !(QUANTITY_PLUS_MIN_W..=QUANTITY_PLUS_MAX_W).contains(&comp.width)
                || !(QUANTITY_PLUS_MIN_H..=QUANTITY_PLUS_MAX_H).contains(&comp.height)
            {
                continue;
            }
            let aspect = f64::from(comp.width) / f64::from(comp.height);
            let fill = f64::from(comp.area) / f64::from(comp.width * comp.height);
            if !(QUANTITY_PLUS_MIN_ASPECT..=QUANTITY_PLUS_MAX_ASPECT).contains(&aspect)
                || !(QUANTITY_PLUS_MIN_FILL..=QUANTITY_PLUS_MAX_FILL).contains(&fill)
            {
                continue;
            }

            let abs_cx = (f64::from(x0) + comp.cx).round_ties_even() as i32;
            let abs_cy = (f64::from(y0) + comp.cy).round_ties_even() as i32;
            if abs_cx - rad < 0
                || abs_cx + rad >= REF_WIDTH as i32
                || abs_cy - rad < 0
                || abs_cy + rad >= REF_HEIGHT as i32
            {
                continue;
            }

            let mut diag_sum = 0u64;
            let mut diag_cnt = 0u64;
            let mut cross_sum = 0u64;
            let mut cross_cnt = 0u64;
            for dy in -rad..=rad {
                let row_off = ((abs_cy + dy) as usize) * stride;
                let ady = dy.abs();
                for dx in -rad..=rad {
                    let adx = dx.abs();
                    let is_cross = (adx <= 2 && ady <= 6) || (ady <= 2 && adx <= 6);
                    let is_diag = if adx >= 4 && ady >= 4 {
                        let d = f64::from(dx).hypot(f64::from(dy));
                        (6.0..=11.0).contains(&d)
                    } else {
                        false
                    };
                    if !(is_cross || is_diag) {
                        continue;
                    }
                    let off = row_off + ((abs_cx + dx) as usize) * 3;
                    // OpenCV HSV V channel equals max(B, G, R).
                    let v = u64::from(bgr[off].max(bgr[off + 1]).max(bgr[off + 2]));
                    if is_cross {
                        cross_sum += v;
                        cross_cnt += 1;
                    }
                    if is_diag {
                        diag_sum += v;
                        diag_cnt += 1;
                    }
                }
            }
            if diag_cnt == 0 || cross_cnt == 0 {
                continue;
            }
            let diag_v = (diag_sum as f64) / (diag_cnt as f64);
            let cross_v = (cross_sum as f64) / (cross_cnt as f64);
            let contrast = diag_v - cross_v;
            if diag_v < QUANTITY_PLUS_DIAG_MIN_VAL
                || cross_v > QUANTITY_PLUS_CROSS_MAX_VAL
                || contrast < QUANTITY_PLUS_CONTRAST_MIN
            {
                continue;
            }

            let dist = (f64::from(abs_cx) - f64::from(expected_cx))
                .hypot(f64::from(abs_cy) - expected_cy);
            let candidate = QuantityPlusButton {
                click_point: RefPoint::new(abs_cx as u32, abs_cy as u32),
                box_rect: RefRect::new(x0 + comp.left, y0 + comp.top, comp.width, comp.height),
                contrast,
            };
            let is_better = match &best {
                None => true,
                Some((best_dist, best_contrast, _)) => {
                    dist < *best_dist
                        || ((dist - *best_dist).abs() < 1.0 && contrast > *best_contrast)
                }
            };
            if is_better {
                best = Some((dist, contrast, candidate));
            }
        }

        best.map(|(_, _, candidate)| candidate)
    }

    /// Detect the orange circular quantity slider knob left of the active `+` button.
    ///
    /// Uses a 23 px vertical morphological opening (retaining per-column runs of length `>= 23`)
    /// to cleanly strip orange progress fill bars (~19–21 px tall) when quantity > 1.
    pub fn detect_quantity_slider_knob(
        &self,
        view: &FrameView,
        cook_btn: Option<&CookStartButton>,
        plus_btn: Option<&QuantityPlusButton>,
    ) -> Option<QuantitySliderKnob> {
        let owned_plus;
        let plus = match plus_btn {
            Some(p) => p,
            None => {
                owned_plus = self.detect_quantity_plus_button(view, cook_btn)?;
                &owned_plus
            }
        };

        let bgr = view.as_720_bytes();
        let stride = (REF_WIDTH as usize) * 3;
        let plus_cx = plus.click_point.x;
        let plus_cy = plus.click_point.y;

        let x0 = plus_cx.saturating_sub(QUANTITY_SLIDER_ROI_LEFT_OFFSET);
        let x1 = plus_cx
            .saturating_sub(QUANTITY_SLIDER_ROI_RIGHT_OFFSET)
            .min(REF_WIDTH);
        let y0 = plus_cy.saturating_sub(QUANTITY_SLIDER_ROI_HALF_H);
        let y1 = (plus_cy + QUANTITY_SLIDER_ROI_HALF_H).min(REF_HEIGHT);
        if x1 <= x0 || y1 <= y0 {
            return None;
        }
        let rw = x1 - x0;
        let rh = y1 - y0;
        if rw < QUANTITY_SLIDER_MIN_W || rh < QUANTITY_SLIDER_MIN_H {
            return None;
        }

        let rw_u = rw as usize;
        let rh_u = rh as usize;
        let mut orange_mask = vec![0u8; rw_u * rh_u];
        for ly in 0..rh_u {
            let row_off = ((y0 as usize) + ly) * stride + (x0 as usize) * 3;
            let dst_row = ly * rw_u;
            for lx in 0..rw_u {
                let off = row_off + lx * 3;
                let (h, s, v) = bgr_to_hsv(bgr[off], bgr[off + 1], bgr[off + 2]);
                if (QUANTITY_SLIDER_ORANGE_H_MIN..=QUANTITY_SLIDER_ORANGE_H_MAX).contains(&h)
                    && s >= QUANTITY_SLIDER_ORANGE_S_MIN
                    && v >= QUANTITY_SLIDER_ORANGE_V_MIN
                {
                    orange_mask[dst_row + lx] = 1;
                }
            }
        }

        let mut opened = morph_open_vertical(&orange_mask, rw_u, rh_u, QUANTITY_SLIDER_OPEN_H);
        let components = connected_components_8(&mut opened, rw_u, rh_u);
        if components.is_empty() {
            return None;
        }

        let drag_end_x = plus_cx
            .saturating_sub(QUANTITY_SLIDER_END_OFFSET)
            .min(REF_WIDTH - 1);
        let mut best: Option<(u32, u32, QuantitySliderKnob)> = None;

        for comp in components {
            if comp.area < QUANTITY_SLIDER_MIN_AREA
                || !(QUANTITY_SLIDER_MIN_W..=QUANTITY_SLIDER_MAX_W).contains(&comp.width)
                || !(QUANTITY_SLIDER_MIN_H..=QUANTITY_SLIDER_MAX_H).contains(&comp.height)
            {
                continue;
            }
            let fill = f64::from(comp.area) / f64::from(comp.width * comp.height);
            if fill < QUANTITY_SLIDER_MIN_FILL {
                continue;
            }

            let abs_cx = (f64::from(x0) + comp.cx).round_ties_even() as u32;
            let abs_cy = (f64::from(y0) + comp.cy).round_ties_even() as u32;
            let dy = abs_cy.abs_diff(plus_cy);
            if dy > QUANTITY_SLIDER_MAX_DY {
                continue;
            }

            let candidate = QuantitySliderKnob {
                center: RefPoint::new(abs_cx, abs_cy),
                box_rect: RefRect::new(x0 + comp.left, y0 + comp.top, comp.width, comp.height),
                drag_end: RefPoint::new(abs_cx.max(drag_end_x), plus_cy),
            };
            let is_better = match &best {
                None => true,
                Some((best_area, best_dy, _)) => {
                    comp.area > *best_area || (comp.area == *best_area && dy < *best_dy)
                }
            };
            if is_better {
                best = Some((comp.area, dy, candidate));
            }
        }

        best.map(|(_, _, candidate)| candidate)
    }

    /// Run all cooking vision detectors once on a shared `FrameView` and return a structured report.
    pub fn inspect_frame(
        &self,
        view: &FrameView,
        max_quality: CookMaxQuality,
    ) -> CookingFrameReport {
        let cook_button = self.detect_cook_button(view);
        let quantity_plus = cook_button
            .as_ref()
            .filter(|b| b.enabled)
            .and_then(|b| self.detect_quantity_plus_button(view, Some(b)));
        let quantity_slider_knob = quantity_plus.as_ref().and_then(|p| {
            self.detect_quantity_slider_knob(view, cook_button.as_ref(), Some(p))
        });
        CookingFrameReport {
            cook_button,
            quantity_plus,
            quantity_slider_knob,
            explore_menu: self.detect_explore_menu(view),
            slots: self.inspect_slots(view, max_quality),
            hq_warning: self.detect_high_quality_warning(view, false),
            skip: self.detect_skip_prompt(view),
            reward: self.detect_reward_screen(view),
            backpack_full: self.detect_backpack_full(view),
            bag_full_template_loaded: self.has_bag_full_template(),
        }
    }
}

// ---------------------------------------------------------------------------
// Pure-logic CookingSkipController (zero input emission)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SkipPhase {
    Idle,
    Stage2,
    RewardClosing,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SkipAction {
    None,
    Esc,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SkipDecisionKind {
    Idle,
    CookMenu,
    Skip,
    Stage2,
    Reward,
    RewardFade,
    RewardClosing,
    Done,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CookingStepDecision {
    pub action: SkipAction,
    pub kind: SkipDecisionKind,
    pub cooldown: f64,
    pub primary_score: f64,
    pub secondary_score: f64,
}

impl CookingStepDecision {
    fn none(kind: SkipDecisionKind) -> Self {
        Self {
            action: SkipAction::None,
            kind,
            cooldown: 0.0,
            primary_score: 0.0,
            secondary_score: 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CookingSkipOptions {
    pub tab_visible: bool,
    pub foreground: bool,
    pub dialogue_active: bool,
    pub allow_standalone_reward: bool,
    pub check_menu_guards: bool,
}

impl Default for CookingSkipOptions {
    fn default() -> Self {
        Self {
            tab_visible: false,
            foreground: true,
            dialogue_active: false,
            allow_standalone_reward: false,
            check_menu_guards: true,
        }
    }
}

/// Pure-logic 3-stage cooking cutscene & reward accelerator state machine.
///
/// Mirrors MaaPetit's `CookingSkipController` (`skip` -> `stage2` -> `reward` / `reward_fade` /
/// `reward_closing` -> `done`) using purely functional `(view, now_sec)` inputs and never
/// emitting OS input directly. Stage 2 advancement is human-paced with progressive backoff
/// and a hard per-sequence click cap (`max_stage2_presses`) so it never spams clicks.
#[derive(Debug, Clone)]
pub struct CookingSkipController {
    pub require_menu_gate: bool,
    pub cook_menu_arm_window: f64,
    pub post_skip_window: f64,
    pub reward_close_window: f64,
    pub reward_fade_hold: f64,
    pub skip_cooldown: f64,
    pub stage2_cooldown: f64,
    pub stage2_bg_cooldown: f64,
    pub stage2_backoff_step: f64,
    pub stage2_max_cooldown: f64,
    pub reward_cooldown: f64,
    pub max_stage2_presses: u32,
    pub max_reward_presses: u32,
    phase: SkipPhase,
    cook_menu_armed_until: Option<f64>,
    armed_until: Option<f64>,
    stage2_presses: u32,
    reward_miss: u32,
    reward_presses: u32,
    reward_fade_since: Option<f64>,
}

impl Default for CookingSkipController {
    fn default() -> Self {
        Self::new()
    }
}

impl CookingSkipController {
    pub fn new() -> Self {
        Self {
            require_menu_gate: true,
            cook_menu_arm_window: 8.0,
            post_skip_window: 10.0,
            reward_close_window: 4.0,
            reward_fade_hold: 0.70,
            skip_cooldown: 0.35,
            stage2_cooldown: 0.35,
            stage2_bg_cooldown: 0.55,
            stage2_backoff_step: 0.10,
            stage2_max_cooldown: 0.85,
            reward_cooldown: 0.48,
            max_stage2_presses: 6,
            max_reward_presses: 5,
            phase: SkipPhase::Idle,
            cook_menu_armed_until: None,
            armed_until: None,
            stage2_presses: 0,
            reward_miss: 0,
            reward_presses: 0,
            reward_fade_since: None,
        }
    }

    pub fn phase(&self) -> SkipPhase {
        self.phase
    }

    pub fn active(&self) -> bool {
        self.phase != SkipPhase::Idle
    }

    pub fn arm_from_cook_menu(&mut self, now_sec: f64) {
        self.cook_menu_armed_until = Some(now_sec + self.cook_menu_arm_window);
    }

    pub fn is_menu_armed(&self, now_sec: f64) -> bool {
        (!self.require_menu_gate)
            || self
                .cook_menu_armed_until
                .is_some_and(|until| now_sec <= until)
    }

    fn disarm_sequence(&mut self) {
        self.phase = SkipPhase::Idle;
        self.armed_until = None;
        self.stage2_presses = 0;
        self.reward_miss = 0;
        self.reward_presses = 0;
        self.reward_fade_since = None;
    }

    pub fn reset(&mut self) {
        self.disarm_sequence();
        self.cook_menu_armed_until = None;
    }

    fn current_phase_kind(&self) -> SkipDecisionKind {
        match self.phase {
            SkipPhase::Idle => SkipDecisionKind::Idle,
            SkipPhase::Stage2 => SkipDecisionKind::Stage2,
            SkipPhase::RewardClosing => SkipDecisionKind::RewardClosing,
        }
    }

    /// Evaluate the next skip decision with default `CookingSkipOptions`.
    pub fn step(
        &mut self,
        vision: &CookingVision,
        view: &FrameView,
        now_sec: f64,
    ) -> CookingStepDecision {
        self.step_with_options(vision, view, now_sec, CookingSkipOptions::default())
    }

    /// Evaluate the next skip decision with explicit runtime flags.
    pub fn step_with_options(
        &mut self,
        vision: &CookingVision,
        view: &FrameView,
        now_sec: f64,
        opts: CookingSkipOptions,
    ) -> CookingStepDecision {
        // Enforce active-sequence expiration uniformly BEFORE any early-return branch (including
        // `dialogue_active` and Stage 1 skip detection). If an active sequence (`Stage2` or
        // `RewardClosing`) has timed out without returning to the cooking menu, strictly reset
        // ALL residual authorization (including any menu arm window carried over from that
        // expired sequence).
        let expired_active_sequence = self.phase != SkipPhase::Idle
            && self.armed_until.is_none_or(|until| now_sec > until);
        if expired_active_sequence {
            self.reset();
        }

        if opts.dialogue_active {
            return CookingStepDecision::none(if expired_active_sequence {
                SkipDecisionKind::Done
            } else {
                self.current_phase_kind()
            });
        }

        if opts.tab_visible {
            let was_active = self.phase != SkipPhase::Idle || expired_active_sequence;
            self.reset();
            return CookingStepDecision::none(if was_active {
                SkipDecisionKind::Done
            } else {
                SkipDecisionKind::Idle
            });
        }

        if self
            .cook_menu_armed_until
            .is_some_and(|until| now_sec > until)
        {
            self.cook_menu_armed_until = None;
        }

        if opts.check_menu_guards {
            if vision.detect_cook_button(view).is_some()
                || vision.detect_explore_menu(view).is_some()
            {
                let was_active = self.phase != SkipPhase::Idle || expired_active_sequence;
                self.disarm_sequence();
                self.arm_from_cook_menu(now_sec);
                return CookingStepDecision::none(if was_active {
                    SkipDecisionKind::Done
                } else {
                    SkipDecisionKind::CookMenu
                });
            }
            if (self.phase != SkipPhase::Idle || self.cook_menu_armed_until.is_some())
                && vision.detect_high_quality_warning(view, false).is_some()
            {
                let was_active = self.phase != SkipPhase::Idle || expired_active_sequence;
                self.disarm_sequence();
                self.arm_from_cook_menu(now_sec);
                return CookingStepDecision::none(if was_active {
                    SkipDecisionKind::Done
                } else {
                    SkipDecisionKind::CookMenu
                });
            }
        }

        if expired_active_sequence {
            return CookingStepDecision::none(SkipDecisionKind::Done);
        }

        // Stage 1: `[Esc] 跳过 ⏭` strictly gated on prior cooking-menu detection or non-expired active sequence.
        if self.phase != SkipPhase::Idle || self.is_menu_armed(now_sec) {
            if let Some(skip_hit) = vision.detect_skip_prompt(view) {
                return CookingStepDecision {
                    action: SkipAction::Esc,
                    kind: SkipDecisionKind::Skip,
                    cooldown: self.skip_cooldown,
                    primary_score: skip_hit.primary_score,
                    secondary_score: skip_hit.secondary_score,
                };
            }
        }

        if self.phase == SkipPhase::Idle {
            if opts.allow_standalone_reward && self.is_menu_armed(now_sec) {
                if let Some(rew_hit) = vision.detect_reward_screen(view) {
                    self.reward_fade_since = None;
                    return CookingStepDecision {
                        action: SkipAction::Esc,
                        kind: SkipDecisionKind::Reward,
                        cooldown: self.reward_cooldown,
                        primary_score: rew_hit.primary_score,
                        secondary_score: rew_hit.secondary_score,
                    };
                }
                if let Some(title_score) = vision.detect_reward_title(view) {
                    let since = *self.reward_fade_since.get_or_insert(now_sec);
                    if (now_sec - since) < self.reward_fade_hold {
                        return CookingStepDecision {
                            action: SkipAction::None,
                            kind: SkipDecisionKind::RewardFade,
                            cooldown: 0.0,
                            primary_score: title_score,
                            secondary_score: 0.0,
                        };
                    }
                    return CookingStepDecision {
                        action: SkipAction::Esc,
                        kind: SkipDecisionKind::Reward,
                        cooldown: self.reward_cooldown,
                        primary_score: title_score,
                        secondary_score: 0.0,
                    };
                }
                self.reward_fade_since = None;
            } else {
                self.reward_fade_since = None;
            }
            return CookingStepDecision::none(SkipDecisionKind::Idle);
        }

        // Stage 3: full `获得物品` + `点击屏幕继续` screen.
        if let Some(rew_hit) = vision.detect_reward_screen(view) {
            if self.phase == SkipPhase::RewardClosing
                && self.reward_presses >= self.max_reward_presses
            {
                self.disarm_sequence();
                return CookingStepDecision::none(SkipDecisionKind::Done);
            }
            return CookingStepDecision {
                action: SkipAction::Esc,
                kind: SkipDecisionKind::Reward,
                cooldown: self.reward_cooldown,
                primary_score: rew_hit.primary_score,
                secondary_score: rew_hit.secondary_score,
            };
        }

        // Once Stage 3 has been dismissed, never revert to blind Stage 2 Esc spam.
        if self.phase == SkipPhase::RewardClosing {
            self.reward_miss += 1;
            if self.reward_miss >= 2 {
                self.disarm_sequence();
                return CookingStepDecision::none(SkipDecisionKind::Done);
            }
            return CookingStepDecision::none(SkipDecisionKind::RewardClosing);
        }

        // Stage 2: pause briefly if golden `获得物品` banner is already fading in.
        if let Some(title_score) = vision.detect_reward_title(view) {
            let since = *self.reward_fade_since.get_or_insert(now_sec);
            if (now_sec - since) < self.reward_fade_hold {
                return CookingStepDecision {
                    action: SkipAction::None,
                    kind: SkipDecisionKind::RewardFade,
                    cooldown: 0.0,
                    primary_score: title_score,
                    secondary_score: 0.0,
                };
            }
            return CookingStepDecision {
                action: SkipAction::Esc,
                kind: SkipDecisionKind::Reward,
                cooldown: self.reward_cooldown,
                primary_score: title_score,
                secondary_score: 0.0,
            };
        }
        self.reward_fade_since = None;

        // Bounded, progressively-paced Stage 2 cutscene advancement:
        // once `max_stage2_presses` blind clicks have been emitted, stop clicking and wait
        // passively for `Reward` / `RewardFade` / menu return / `post_skip_window` expiry.
        if self.stage2_presses >= self.max_stage2_presses {
            return CookingStepDecision::none(SkipDecisionKind::Stage2);
        }

        let base_cd = if opts.foreground {
            self.stage2_cooldown
        } else {
            self.stage2_bg_cooldown
        };
        // First two Stage 2 clicks share `base_cd`; subsequent clicks back off by
        // `stage2_backoff_step` per click (capped at `stage2_max_cooldown` for larger caps).
        let extra_clicks = self.stage2_presses.saturating_sub(1);
        let cd = (base_cd + f64::from(extra_clicks) * self.stage2_backoff_step)
            .min(self.stage2_max_cooldown.max(base_cd));
        CookingStepDecision {
            action: SkipAction::Esc,
            kind: SkipDecisionKind::Stage2,
            cooldown: cd,
            primary_score: 1.0,
            secondary_score: 1.0,
        }
    }

    /// Record that the caller executed `decision` at timestamp `now_sec`.
    pub fn on_acted(&mut self, decision: &CookingStepDecision, now_sec: f64) {
        if decision.action != SkipAction::Esc {
            return;
        }
        match decision.kind {
            SkipDecisionKind::Skip => {
                self.phase = SkipPhase::Stage2;
                self.armed_until = Some(now_sec + self.post_skip_window);
                self.stage2_presses = 0;
                self.reward_miss = 0;
                self.reward_presses = 0;
                self.reward_fade_since = None;
            }
            SkipDecisionKind::Reward => {
                if self.phase != SkipPhase::RewardClosing {
                    self.phase = SkipPhase::RewardClosing;
                    self.armed_until = Some(now_sec + self.reward_close_window);
                    self.reward_presses = 1;
                } else {
                    self.reward_presses += 1;
                }
                self.reward_miss = 0;
                self.reward_fade_since = None;
                let next_until = now_sec + self.cook_menu_arm_window;
                self.cook_menu_armed_until = Some(
                    self.cook_menu_armed_until
                        .map_or(next_until, |prev| prev.max(next_until)),
                );
            }
            SkipDecisionKind::Stage2 => {
                self.phase = SkipPhase::Stage2;
                self.stage2_presses = self.stage2_presses.saturating_add(1);
                self.reward_fade_since = None;
            }
            _ => {}
        }
    }
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

fn build_skip_icon_contrast_masks(icon: &RgbaTemplate) -> (Option<Vec<usize>>, Option<Vec<usize>>) {
    let mut fill = Vec::new();
    let mut outline = Vec::new();
    let data = icon.bgr.data();
    for (idx, &m) in icon.mask.iter().enumerate() {
        if m == 0 {
            continue;
        }
        let off = idx * 3;
        let b = data[off];
        let g = data[off + 1];
        let r = data[off + 2];
        if r > 180 && g > 190 && b > 160 {
            fill.push(idx);
        } else {
            outline.push(idx);
        }
    }
    if fill.len() >= 30 && outline.len() >= 20 {
        (Some(fill), Some(outline))
    } else {
        (None, None)
    }
}

fn build_reward_title_strips(title: &GrayImage) -> Result<Vec<(u32, GrayImage)>, VisionError> {
    let w = title.width();
    let h = title.height();
    let a = w / 3;
    let b = (2 * w) / 3;
    let spans = [
        (0u32, (a + 1).min(w)),
        (a.saturating_sub(1), (b + 1).min(w)),
        (b.saturating_sub(1), w),
    ];
    let mut strips = Vec::with_capacity(3);
    for (x0, x1) in spans {
        if x1 > x0 {
            let strip = title.crop_roi(RefRect::new(x0, 0, x1 - x0, h))?;
            strips.push((x0, strip));
        }
    }
    Ok(strips)
}

/// Check whether a pixel has neutral/warm low-chroma slot-rim tint (independent of absolute
/// brightness and overflow-free up to `255`).
#[inline]
fn is_neutral_warm_rim_pixel(b: u8, g: u8, r: u8) -> bool {
    let max_c = b.max(g).max(r);
    let min_c = b.min(g).min(r);
    (max_c - min_c) <= 40
        && u16::from(r) + 10 >= u16::from(g)
        && u16::from(g) + 10 >= u16::from(b)
}

#[inline]
fn pixel_luma(b: u8, g: u8, r: u8) -> i32 {
    (i32::from(b) + i32::from(g) + i32::from(r)) / 3
}

/// Evaluate one same-angle radial triple (`inner` r=26.5, `rim` r=33.5, `outer` r=39.0).
/// Returns `(is_radial_ridge, is_bright_outer_step, rim_luma)`.
#[inline]
fn eval_radial_probe(
    bgr: &[u8],
    stride: usize,
    cx: i32,
    cy: i32,
    p: SlotRadialProbe,
) -> (bool, bool, u16) {
    let r_off = ((cy + p.rim.1) as usize) * stride + ((cx + p.rim.0) as usize) * 3;
    let rb = bgr[r_off];
    let rg = bgr[r_off + 1];
    let rr = bgr[r_off + 2];
    if !is_neutral_warm_rim_pixel(rb, rg, rr) {
        return (false, false, 0);
    }

    let o_off = ((cy + p.outer.1) as usize) * stride + ((cx + p.outer.0) as usize) * 3;
    let i_off = ((cy + p.inner.1) as usize) * stride + ((cx + p.inner.0) as usize) * 3;

    let r_luma = pixel_luma(rb, rg, rr);
    let o_luma = pixel_luma(bgr[o_off], bgr[o_off + 1], bgr[o_off + 2]);
    let i_luma = pixel_luma(bgr[i_off], bgr[i_off + 1], bgr[i_off + 2]);

    let db_i = i32::from(rb) - i32::from(bgr[i_off]);
    let dg_i = i32::from(rg) - i32::from(bgr[i_off + 1]);
    let dr_i = i32::from(rr) - i32::from(bgr[i_off + 2]);
    let inner_dist_sq = db_i * db_i + dg_i * dg_i + dr_i * dr_i;

    let db_o = i32::from(rb) - i32::from(bgr[o_off]);
    let dg_o = i32::from(rg) - i32::from(bgr[o_off + 1]);
    let dr_o = i32::from(rr) - i32::from(bgr[o_off + 2]);
    let outer_dist_sq = db_o * db_o + dg_o * dg_o + dr_o * dr_o;

    // Brightness-invariant local circular rim structure:
    // 1. Standard / dimmed-on-dark ridge: rim is brighter than outer AND distinct from inner.
    // 2. Darkened slot on brighter background: rim is brighter than its darkened interior AND
    //    clearly distinct in luminance or BGR color distance from the exterior background.
    let inner_distinct = r_luma >= i_luma + 8 || inner_dist_sq >= 14 * 14;
    let outer_distinct = r_luma.abs_diff(o_luma) >= 8 || outer_dist_sq >= 14 * 14;
    let is_ridge = (r_luma >= o_luma + 10 && inner_distinct)
        || (r_luma >= i_luma + 10 && outer_distinct);
    // Washed-out bright circular rim stepping sharply up from darker exterior.
    let is_bright_step = rb > 200 && rg > 220 && rr > 225 && r_luma >= o_luma + 25;

    (is_ridge, is_bright_step, r_luma as u16)
}

fn build_slot_radial_probes() -> Vec<SlotRadialProbe> {
    let mut probes = Vec::with_capacity(SLOT_RADIAL_SAMPLE_COUNT);
    let step = 170.0 / ((SLOT_RADIAL_SAMPLE_COUNT - 1) as f64);
    for i in 0..SLOT_RADIAL_SAMPLE_COUNT {
        let rad = (100.0 + (i as f64) * step).to_radians();
        let (sin_a, cos_a) = rad.sin_cos();
        probes.push(SlotRadialProbe {
            inner: (
                (SLOT_RADIAL_INNER_R * cos_a).round() as i32,
                (SLOT_RADIAL_INNER_R * sin_a).round() as i32,
            ),
            rim: (
                (SLOT_RADIAL_RIM_R * cos_a).round() as i32,
                (SLOT_RADIAL_RIM_R * sin_a).round() as i32,
            ),
            outer: (
                (SLOT_RADIAL_OUTER_R * cos_a).round() as i32,
                (SLOT_RADIAL_OUTER_R * sin_a).round() as i32,
            ),
        });
    }
    probes
}

fn build_slot_annulus_offsets() -> (Vec<(i32, i32)>, Vec<(i32, i32)>) {
    let mut rim = Vec::new();
    let mut bg = Vec::new();
    for dy in -SLOT_PATCH_RADIUS..=SLOT_PATCH_RADIUS {
        for dx in -SLOT_PATCH_RADIUS..=SLOT_PATCH_RADIUS {
            let fx = f64::from(dx);
            let fy = f64::from(dy);
            let dist = fx.hypot(fy);
            let ang = fy.atan2(fx).to_degrees();
            let left_arc = ang >= 100.0 || ang <= -90.0;
            if !left_arc {
                continue;
            }
            if (32.0..=35.0).contains(&dist) {
                rim.push((dx, dy));
            } else if (24.0..=29.0).contains(&dist) {
                bg.push((dx, dy));
            }
        }
    }
    (rim, bg)
}

fn classify_slot_bg_pixels(
    bgr: &[u8],
    stride: usize,
    cx: i32,
    cy: i32,
    bg_offsets: &[(i32, i32)],
) -> SlotRarity {
    if bg_offsets.is_empty() {
        return SlotRarity::Unknown;
    }

    let mut purple_cnt = 0u32;
    let mut gold_cnt = 0u32;
    let mut blue_cnt = 0u32;
    let mut normal_cnt = 0u32;

    for &(dx, dy) in bg_offsets {
        let px = (cx + dx) as usize;
        let py = (cy + dy) as usize;
        let off = py * stride + px * 3;
        let b = f64::from(bgr[off]);
        let g = f64::from(bgr[off + 1]);
        let r = f64::from(bgr[off + 2]);
        let max_c = b.max(g).max(r);
        let min_c = b.min(g).min(r);

        let d_purple = bgr_dist(b, g, r, SLOT_SWATCH_PURPLE_BGR);
        let d_gold = bgr_dist(b, g, r, SLOT_SWATCH_GOLD_BGR);
        let d_blue = bgr_dist(b, g, r, SLOT_SWATCH_BLUE_BGR);
        let d_normal = bgr_dist(b, g, r, SLOT_SWATCH_NORMAL_BGR);

        let is_purple = d_purple <= 24.0
            || (b - g >= 16.0 && r - g >= 14.0 && (100.0..=215.0).contains(&max_c));
        let is_gold = d_gold <= 28.0
            || (r - b >= 90.0 && g - b >= 65.0 && r >= 155.0 && g >= 120.0 && b <= 115.0);
        let is_blue = !is_purple
            && !is_gold
            && (d_blue <= 24.0
                || (b - r >= 35.0
                    && g - r >= 30.0
                    && (b - g).abs() <= 22.0
                    && (145.0..=220.0).contains(&b)));
        let is_normal = !is_purple
            && !is_gold
            && !is_blue
            && (d_normal <= 22.0 || (max_c - min_c <= 18.0 && (172.0..=228.0).contains(&max_c)));

        if is_purple {
            purple_cnt += 1;
        }
        if is_gold {
            gold_cnt += 1;
        }
        if is_blue {
            blue_cnt += 1;
        }
        if is_normal {
            normal_cnt += 1;
        }
    }

    let n = bg_offsets.len() as f64;
    let purple_ratio = f64::from(purple_cnt) / n;
    let gold_ratio = f64::from(gold_cnt) / n;
    let blue_ratio = f64::from(blue_cnt) / n;
    let normal_ratio = f64::from(normal_cnt) / n;

    if gold_ratio >= SLOT_RARE_BLOCK_RATIO {
        SlotRarity::Gold
    } else if purple_ratio >= SLOT_RARE_BLOCK_RATIO {
        SlotRarity::Purple
    } else if blue_ratio >= SLOT_NORMAL_MIN_RATIO
        && purple_ratio < SLOT_RARE_CONTAMINATION_MAX
        && gold_ratio < SLOT_RARE_CONTAMINATION_MAX
    {
        SlotRarity::Blue
    } else if normal_ratio >= SLOT_NORMAL_MIN_RATIO
        && purple_ratio < SLOT_RARE_CONTAMINATION_MAX
        && gold_ratio < SLOT_RARE_CONTAMINATION_MAX
    {
        SlotRarity::Normal
    } else {
        SlotRarity::Unknown
    }
}

#[inline]
fn bgr_dist(b: f64, g: f64, r: f64, swatch: [f64; 3]) -> f64 {
    let db = b - swatch[0];
    let dg = g - swatch[1];
    let dr = r - swatch[2];
    (db * db + dg * dg + dr * dr).sqrt()
}

fn check_hq_modal_bands(bgr: &[u8]) -> bool {
    let stride = (REF_WIDTH as usize) * 3;
    // 1. Dark brown-grey header bar on left/right sides away from centered title text.
    if band_color_match_ratio(bgr, stride, 245, 138, 370, 172, [61, 65, 67], 28) < 0.70 {
        return false;
    }
    if band_color_match_ratio(bgr, stride, 910, 138, 1035, 172, [61, 65, 67], 28) < 0.70 {
        return false;
    }
    // 2. Opaque cream modal body below the ingredient rows.
    if band_color_match_ratio(bgr, stride, 260, 430, 1020, 535, [212, 234, 236], 28) < 0.70 {
        return false;
    }
    // 3. Dual dark pill buttons at the bottom of the modal (`取消` left, `开始烹饪` right).
    if band_color_match_ratio(bgr, stride, 435, 570, 620, 605, [42, 46, 53], 30) < 0.55 {
        return false;
    }
    band_color_match_ratio(bgr, stride, 660, 570, 845, 605, [42, 46, 53], 30) >= 0.55
}

#[allow(clippy::too_many_arguments)]
fn band_color_match_ratio(
    bgr: &[u8],
    stride: usize,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
    ref_bgr: [i32; 3],
    max_dist: i32,
) -> f64 {
    let max_dist_sq = max_dist * max_dist;
    let mut matched = 0u64;
    let total = ((x1 - x0) * (y1 - y0)) as u64;
    if total == 0 {
        return 0.0;
    }
    for y in y0..y1 {
        let row = y * stride;
        for x in x0..x1 {
            let off = row + x * 3;
            let db = i32::from(bgr[off]) - ref_bgr[0];
            let dg = i32::from(bgr[off + 1]) - ref_bgr[1];
            let dr = i32::from(bgr[off + 2]) - ref_bgr[2];
            if db * db + dg * dg + dr * dr <= max_dist_sq {
                matched += 1;
            }
        }
    }
    (matched as f64) / (total as f64)
}

fn has_gold_title_ink(bgr: &BgrImage, rect: RefRect) -> bool {
    hsv_mask_ratio(bgr, rect, REWARD_GOLD_HSV) >= REWARD_TITLE_GOLD_MIN_RATIO
}

fn crop_720_bgr_roi(bgr: &[u8], rect: RefRect) -> Option<BgrImage> {
    if rect.w == 0 || rect.h == 0 || rect.x + rect.w > REF_WIDTH || rect.y + rect.h > REF_HEIGHT {
        return None;
    }
    let src_stride = (REF_WIDTH as usize) * 3;
    let row_bytes = (rect.w as usize) * 3;
    let mut out = Vec::with_capacity((rect.h as usize) * row_bytes);
    for y in rect.y..(rect.y + rect.h) {
        let start = (y as usize) * src_stride + (rect.x as usize) * 3;
        out.extend_from_slice(&bgr[start..start + row_bytes]);
    }
    BgrImage::new(rect.w, rect.h, out).ok()
}

fn compute_cook_button_yellow_ratios_bytes(
    data: &[u8],
    rect: RefRect,
    exclude_uid_rect: bool,
) -> (f64, f64) {
    let x0 = rect.x.min(REF_WIDTH);
    let y0 = rect.y.min(REF_HEIGHT);
    let x1 = rect.x.saturating_add(rect.w).min(REF_WIDTH);
    let y1 = rect.y.saturating_add(rect.h).min(REF_HEIGHT);
    let uid_x0 = UID_MASK_REF_RECT.x;
    let uid_x1 = UID_MASK_REF_RECT.x + UID_MASK_REF_RECT.w;
    let uid_y0 = UID_MASK_REF_RECT.y;
    let uid_y1 = UID_MASK_REF_RECT.y + UID_MASK_REF_RECT.h;

    let stride = (REF_WIDTH as usize) * 3;
    let mut total = 0u64;
    let mut yellow = 0u64;
    let mut dimmed = 0u64;

    for y in y0..y1 {
        let row = (y as usize) * stride;
        for x in x0..x1 {
            if exclude_uid_rect && x >= uid_x0 && x < uid_x1 && y >= uid_y0 && y < uid_y1 {
                continue;
            }
            total += 1;
            let off = row + (x as usize) * 3;
            let (h, s, v) = bgr_to_hsv(data[off], data[off + 1], data[off + 2]);
            if (15..=32).contains(&h) {
                if s >= COOK_START_YELLOW_MIN_SAT && v >= COOK_START_BRIGHT_MIN_VAL {
                    yellow += 1;
                } else if s >= COOK_START_DIMMED_MIN_SAT
                    && v >= COOK_START_DIMMED_MIN_VAL
                    && v < COOK_START_BRIGHT_MIN_VAL
                {
                    dimmed += 1;
                }
            }
        }
    }

    if total == 0 {
        return (0.0, 0.0);
    }
    let denom = total as f64;
    (yellow as f64 / denom, dimmed as f64 / denom)
}

fn is_uid_rect_zeroed_bytes(data: &[u8]) -> bool {
    let stride = (REF_WIDTH as usize) * 3;
    let x0 = (UID_MASK_REF_RECT.x as usize) * 3;
    let x1 = ((UID_MASK_REF_RECT.x + UID_MASK_REF_RECT.w).min(REF_WIDTH) as usize) * 3;
    let y0 = UID_MASK_REF_RECT.y as usize;
    let y1 = (UID_MASK_REF_RECT.y + UID_MASK_REF_RECT.h).min(REF_HEIGHT) as usize;
    for y in y0..y1 {
        let row = &data[y * stride + x0..y * stride + x1];
        if row.iter().any(|&b| b != 0) {
            return false;
        }
    }
    true
}

fn build_uid_exclusion_mask(bx: u32, by: u32, tw: u32, th: u32) -> Vec<u8> {
    let uid_x0 = UID_MASK_REF_RECT.x;
    let uid_x1 = UID_MASK_REF_RECT.x + UID_MASK_REF_RECT.w;
    let uid_y0 = UID_MASK_REF_RECT.y;
    let uid_y1 = UID_MASK_REF_RECT.y + UID_MASK_REF_RECT.h;

    let mut mask = vec![1u8; (tw * th) as usize];
    for ty in 0..th {
        let ay = by + ty;
        if ay >= uid_y0 && ay < uid_y1 {
            for tx in 0..tw {
                let ax = bx + tx;
                if ax >= uid_x0 && ax < uid_x1 {
                    mask[(ty * tw + tx) as usize] = 0;
                }
            }
        }
    }
    mask
}

fn mean_indexed_gray(
    data: &[u8],
    stride: usize,
    ix: usize,
    iy: usize,
    template_w: usize,
    indices: &[usize],
) -> f64 {
    if indices.is_empty() {
        return 0.0;
    }
    let mut sum = 0u64;
    for &idx in indices {
        let ty = idx / template_w;
        let tx = idx % template_w;
        sum += u64::from(data[(iy + ty) * stride + (ix + tx)]);
    }
    (sum as f64) / (indices.len() as f64)
}

fn gray_patch_std(gray: &GrayImage, rect: RefRect) -> f64 {
    gray_patch_std_and_range(gray, rect).0
}

fn gray_patch_std_and_range(gray: &GrayImage, rect: RefRect) -> (f64, u8) {
    let x0 = rect.x.min(gray.width()) as usize;
    let y0 = rect.y.min(gray.height()) as usize;
    let x1 = rect.x.saturating_add(rect.w).min(gray.width()) as usize;
    let y1 = rect.y.saturating_add(rect.h).min(gray.height()) as usize;
    if x1 <= x0 || y1 <= y0 {
        return (0.0, 0);
    }
    let stride = gray.width() as usize;
    let data = gray.data();
    let mut sum = 0u64;
    let mut sum_sq = 0u64;
    let mut min_v = u8::MAX;
    let mut max_v = 0u8;
    let mut count = 0u64;
    for y in y0..y1 {
        let row = &data[y * stride + x0..y * stride + x1];
        for &v in row {
            let u = u64::from(v);
            sum += u;
            sum_sq += u * u;
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
            count += 1;
        }
    }
    let n = count as f64;
    let mean = (sum as f64) / n;
    let var = ((sum_sq as f64) / n - mean * mean).max(0.0);
    (var.sqrt(), max_v.saturating_sub(min_v))
}

#[derive(Debug, Clone, Copy)]
struct ConnectedComponent {
    left: u32,
    top: u32,
    width: u32,
    height: u32,
    area: u32,
    cx: f64,
    cy: f64,
}

/// Pure-Rust 8-connected components with bounding box, pixel area, and centroid (matches
/// `cv2.connectedComponentsWithStats(..., connectivity=8)`). Consumes `mask` in place.
fn connected_components_8(mask: &mut [u8], width: usize, height: usize) -> Vec<ConnectedComponent> {
    let mut out = Vec::new();
    let mut stack = Vec::new();
    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            let start_idx = row + x;
            if mask[start_idx] == 0 {
                continue;
            }
            mask[start_idx] = 0;
            stack.push(start_idx);

            let mut min_x = x;
            let mut max_x = x;
            let mut min_y = y;
            let mut max_y = y;
            let mut area = 0u32;
            let mut sum_x = 0u64;
            let mut sum_y = 0u64;

            while let Some(idx) = stack.pop() {
                let py = idx / width;
                let px = idx % width;
                area += 1;
                sum_x += px as u64;
                sum_y += py as u64;
                if px < min_x {
                    min_x = px;
                }
                if px > max_x {
                    max_x = px;
                }
                if py < min_y {
                    min_y = py;
                }
                if py > max_y {
                    max_y = py;
                }

                let ny0 = py.saturating_sub(1);
                let ny1 = (py + 1).min(height - 1);
                let nx0 = px.saturating_sub(1);
                let nx1 = (px + 1).min(width - 1);
                for ny in ny0..=ny1 {
                    let nrow = ny * width;
                    for nx in nx0..=nx1 {
                        let nidx = nrow + nx;
                        if mask[nidx] != 0 {
                            mask[nidx] = 0;
                            stack.push(nidx);
                        }
                    }
                }
            }

            out.push(ConnectedComponent {
                left: min_x as u32,
                top: min_y as u32,
                width: (max_x - min_x + 1) as u32,
                height: (max_y - min_y + 1) as u32,
                area,
                cx: (sum_x as f64) / f64::from(area),
                cy: (sum_y as f64) / f64::from(area),
            });
        }
    }
    out
}

/// Pure-Rust vertical binary morphological opening with structuring element `ones((kernel_h, 1))`,
/// matching OpenCV `cv2.morphologyEx(mask, cv2.MORPH_OPEN, ones((kernel_h, 1)))` default border
/// semantics (`BORDER_CONSTANT` with foreground during erosion and background during dilation):
/// - Interior runs survive iff length `>= kernel_h`.
/// - Runs touching only the top border survive iff length `>= kernel_h - (kernel_h / 2)` (`12` for `23`).
/// - Runs touching only the bottom border survive iff length `>= (kernel_h / 2) + 1` (`12` for `23`).
/// - Runs spanning the entire column (`start == 0 && end == height`) always survive.
fn morph_open_vertical(mask: &[u8], width: usize, height: usize, kernel_h: usize) -> Vec<u8> {
    let mut out = vec![0u8; width * height];
    if kernel_h == 0 || height == 0 {
        return out;
    }
    let anchor = kernel_h / 2;
    let top_min_run = kernel_h - anchor;
    let bottom_min_run = anchor + 1;
    for x in 0..width {
        let mut y = 0;
        while y < height {
            if mask[y * width + x] == 0 {
                y += 1;
                continue;
            }
            let start = y;
            while y < height && mask[y * width + x] != 0 {
                y += 1;
            }
            let end = y;
            let len = end - start;
            let survives = match (start == 0, end == height) {
                (true, true) => true,
                (true, false) => len >= top_min_run,
                (false, true) => len >= bottom_min_run,
                (false, false) => len >= kernel_h,
            };
            if survives {
                for ky in start..end {
                    out[ky * width + x] = 1;
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::mask_uid_bgr24;
    use crate::platform::Frame;
    use crate::vision::cv::{bgr_pixel_to_gray, load_template_bgr_bytes};
    use std::time::{Instant, SystemTime, UNIX_EPOCH};

    fn make_frame_from_bgr(img: &BgrImage) -> Frame {
        Frame {
            seq: 1,
            captured_at: Instant::now(),
            captured_at_reliable: true,
            system_relative_time_100ns: None,
            geometry_epoch: 1,
            width: img.width(),
            height: img.height(),
            bgr: img.data().to_vec(),
        }
    }

    fn make_deterministic_bg() -> BgrImage {
        let mut data = vec![0u8; (REF_WIDTH * REF_HEIGHT * 3) as usize];
        for y in 0..REF_HEIGHT {
            for x in 0..REF_WIDTH {
                let i = ((y * REF_WIDTH + x) * 3) as usize;
                data[i] = ((x * 7 + y * 3 + 41) % 180) as u8;
                data[i + 1] = ((x * 5 + y * 11 + 59) % 180) as u8;
                data[i + 2] = ((x * 13 + y * 2 + 73) % 180) as u8;
            }
        }
        BgrImage::new(REF_WIDTH, REF_HEIGHT, data).unwrap()
    }

    fn perturb_bgr(src: &BgrImage) -> BgrImage {
        let mut out = src.clone();
        for y in 0..src.height() {
            for x in 0..src.width() {
                let px = src.pixel(x, y).unwrap();
                let ripple = (((x as i32) * 11 + (y as i32) * 17) % 37) - 18;
                let adj = |v: u8| -> u8 { ((i32::from(v) * 88) / 100 + 16 + ripple).clamp(0, 255) as u8 };
                out.set_pixel(x, y, [adj(px[0]), adj(px[1]), adj(px[2])]);
            }
        }
        out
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

    fn paste_rgba(dst: &mut BgrImage, tpl: &RgbaTemplate, px: u32, py: u32, perturbed: bool) {
        let bgr = if perturbed {
            perturb_bgr(&tpl.bgr)
        } else {
            tpl.bgr.clone()
        };
        let w = tpl.width();
        for y in 0..tpl.height() {
            for x in 0..w {
                if tpl.mask[(y * w + x) as usize] != 0 {
                    dst.set_pixel(px + x, py + y, bgr.pixel(x, y).unwrap());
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
                    img.set_pixel(px, py, [225, 240, 245]); // bright cream outer rim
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

    fn draw_hq_modal_bands(img: &mut BgrImage) {
        paint_rect(img, 230, 130, 1050, 180, [61, 65, 67]); // dark header bar
        paint_rect(img, 240, 180, 1040, 545, [212, 234, 236]); // cream modal body
        paint_rect(img, 425, 560, 630, 615, [42, 46, 53]); // left cancel pill
        paint_rect(img, 650, 560, 855, 615, [42, 46, 53]); // right confirm pill
    }

    #[test]
    fn embedded_core_templates_decode_and_optional_bag_full_is_non_blocking() {
        let vision = CookingVision::new().expect("all 10 embedded templates must decode");
        assert_eq!(vision.embedded_template_count(), 10);
        assert!(!vision.has_bag_full_template());
        assert_eq!((vision.start_btn.width(), vision.start_btn.height()), (180, 42));
        assert_eq!(
            (vision.start_btn_hq.width(), vision.start_btn_hq.height()),
            (180, 42)
        );
        assert_eq!(
            (vision.insufficient_btn.width(), vision.insufficient_btn.height()),
            (180, 42)
        );
        assert_eq!((vision.explore_btn.width(), vision.explore_btn.height()), (180, 42));
        assert_eq!((vision.hq_title.width(), vision.hq_title.height()), (364, 32));
        assert_eq!((vision.hq_cancel.width(), vision.hq_cancel.height()), (198, 40));
        assert_eq!((vision.skip.esc.width(), vision.skip.esc.height()), (38, 20));
        assert_eq!((vision.skip.icon.width(), vision.skip.icon.height()), (22, 21));
        assert_eq!(
            (vision.reward.title_gray.width(), vision.reward.title_gray.height()),
            (80, 29)
        );
        assert_eq!(
            (
                vision.reward.continue_gray.width(),
                vision.reward.continue_gray.height()
            ),
            (102, 21)
        );

        // Missing directory must not error.
        let missing = std::env::temp_dir().join("petit_nonexistent_templates_dir_xyz");
        let v2 = CookingVision::from_templates_dir(&missing).expect("missing dir allowed");
        assert!(!v2.has_bag_full_template());

        // Present optional cook_bag_full.png must load cleanly.
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "petit_bag_full_tpl_{}_{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(dir.join("cooking")).unwrap();
        let png_path = dir.join("cooking").join("cook_bag_full.png");
        {
            let file = std::fs::File::create(&png_path).unwrap();
            let mut enc = png::Encoder::new(std::io::BufWriter::new(file), 64, 24);
            enc.set_color(png::ColorType::Grayscale);
            enc.set_depth(png::BitDepth::Eight);
            let mut w = enc.write_header().unwrap();
            let data: Vec<u8> = (0..(64 * 24)).map(|i| ((i * 19) % 256) as u8).collect();
            w.write_image_data(&data).unwrap();
        }
        let v3 = CookingVision::from_templates_dir(&dir).expect("load optional bag_full");
        let _ = std::fs::remove_dir_all(&dir);
        assert!(v3.has_bag_full_template());
    }

    #[test]
    fn opencv_4_10_golden_score_parity_within_1e_3() {
        let vision = CookingVision::new().unwrap();

        // 1. Skip prompt (3-ch BGR masked CCOEFF & 1-SQDIFF for esc, gray masked CCOEFF for icon)
        let mut f_skip = make_deterministic_bg();
        paste_rgba(&mut f_skip, &vision.skip.esc, 1127, 31, true);
        paste_rgba(&mut f_skip, &vision.skip.icon, 1229, 30, true);
        let f_skip_gray = GrayImage::from_bgr(&f_skip);

        let esc_m = match_template_bgr_masked_ncc(
            &f_skip,
            SKIP_ROI,
            &vision.skip.esc.bgr,
            &vision.skip.esc.mask,
        )
        .unwrap();
        let esc_sq = eval_bgr_masked_sqdiff_normed_at(
            &f_skip,
            esc_m.x,
            esc_m.y,
            &vision.skip.esc.bgr,
            &vision.skip.esc.mask,
        )
        .unwrap();
        let ico_m = match_template_gray_masked_ncc(
            &f_skip_gray,
            SKIP_ROI,
            &vision.skip.icon.gray,
            &vision.skip.icon.mask,
        )
        .unwrap();

        assert_eq!((esc_m.x, esc_m.y), (1127, 31));
        assert_eq!((ico_m.x, ico_m.y), (1229, 30));

        // 2. Grayscale templates
        let gray_cases: [(&str, &[u8], &GrayImage, (u32, u32), RefRect, f64); 5] = [
            (
                "cook_start_btn.png",
                TPL_START_BTN_PNG,
                &vision.start_btn,
                (1052, 647),
                COOK_START_BTN_ROI,
                0.947392225,
            ),
            (
                "cook_hq_title.png",
                TPL_HQ_TITLE_PNG,
                &vision.hq_title,
                (458, 133),
                HQ_TITLE_ROI,
                0.984356403,
            ),
            (
                "cook_hq_cancel.png",
                TPL_HQ_CANCEL_PNG,
                &vision.hq_cancel,
                (432, 568),
                HQ_CANCEL_ROI,
                0.977614701,
            ),
            (
                "cook_reward_title.png",
                TPL_REWARD_TITLE_PNG,
                &vision.reward.title_gray,
                (600, 158),
                REWARD_TITLE_ROI,
                0.978047311,
            ),
            (
                "cook_reward_continue.png",
                TPL_REWARD_CONTINUE_PNG,
                &vision.reward.continue_gray,
                (589, 649),
                REWARD_CONTINUE_ROI,
                0.966743529,
            ),
        ];

        let mut rows: Vec<(&str, f64, f64)> = vec![
            ("cook_skip_esc (BGR masked CCOEFF)", 0.972154379, esc_m.score),
            ("cook_skip_esc (BGR masked 1-SQDIFF)", 0.987865178, esc_sq),
            ("cook_skip_icon (Gray masked CCOEFF)", 0.967461765, ico_m.score),
        ];

        for (name, raw_png, tpl_gray, (px, py), roi, cv_score) in gray_cases {
            let mut img = make_deterministic_bg();
            let tpl_bgr = load_template_bgr_bytes(raw_png).unwrap();
            let perturbed = perturb_bgr(&tpl_bgr);
            paste_bgr(&mut img, &perturbed, px, py);
            let gray = GrayImage::from_bgr(&img);
            let m = match_template_gray_ncc(&gray, roi, tpl_gray).unwrap();
            assert_eq!((m.x, m.y), (px, py), "location mismatch for {name}");
            rows.push((name, cv_score, m.score));
        }

        for (label, cv_score, rust_score) in &rows {
            let diff = (rust_score - cv_score).abs();
            println!(
                "[CV4.10 PARITY] {label:<38} cv={cv_score:.9} rust={rust_score:.9} diff={diff:.3e}"
            );
            assert!(
                diff < 1e-3,
                "OpenCV 4.10 parity exceeded 1e-3 for {label}: cv={cv_score}, rust={rust_score}, diff={diff}"
            );
        }
    }

    #[test]
    fn cook_button_states_explore_and_uid_masked_frames() {
        let vision = CookingVision::new().unwrap();
        let start_bgr = load_template_bgr_bytes(TPL_START_BTN_PNG).unwrap();
        let start_hq_bgr = load_template_bgr_bytes(TPL_START_BTN_HQ_PNG).unwrap();
        let ins_bgr = load_template_bgr_bytes(TPL_INSUFFICIENT_BTN_PNG).unwrap();
        let explore_bgr = load_template_bgr_bytes(TPL_EXPLORE_BTN_PNG).unwrap();

        // 1. Active normal start button
        let mut img = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [120, 130, 140]).unwrap();
        paste_bgr(&mut img, &start_bgr, 1052, 647);
        let f = make_frame_from_bgr(&img);
        let v = FrameView::new(&f).unwrap();
        let hit = vision.detect_cook_button(&v).expect("active start");
        assert_eq!(hit.kind, CookButtonKind::Start);
        assert!(hit.enabled);
        assert!(!hit.dimmed());
        assert!(hit.score > 0.99);

        // 2. Active HQ start button
        let mut img_hq = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [120, 130, 140]).unwrap();
        paste_bgr(&mut img_hq, &start_hq_bgr, 1052, 647);
        let f_hq = make_frame_from_bgr(&img_hq);
        let v_hq = FrameView::new(&f_hq).unwrap();
        let hit_hq = vision.detect_cook_button(&v_hq).expect("active start_hq");
        assert_eq!(hit_hq.kind, CookButtonKind::StartHq);
        assert!(hit_hq.enabled);
        assert!(!hit_hq.dimmed());

        // 3. Dimmed start button (darkened by modal scrim to 50% brightness)
        let mut dimmed_btn = start_bgr.clone();
        for b in dimmed_btn.data_mut() {
            *b /= 2;
        }
        let mut img_dim = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [60, 65, 70]).unwrap();
        paste_bgr(&mut img_dim, &dimmed_btn, 1052, 647);
        let f_dim = make_frame_from_bgr(&img_dim);
        let v_dim = FrameView::new(&f_dim).unwrap();
        let hit_dim = vision.detect_cook_button(&v_dim).expect("dimmed start");
        assert_eq!(hit_dim.kind, CookButtonKind::Start);
        assert!(!hit_dim.enabled);
        assert!(hit_dim.dimmed());

        // 4. Desaturated greyed-out disabled start button (not dimmed)
        let mut grey_btn = start_bgr.clone();
        for px in grey_btn.data_mut().chunks_exact_mut(3) {
            let g = bgr_pixel_to_gray(px[0], px[1], px[2]);
            px[0] = g;
            px[1] = g;
            px[2] = g;
        }
        let mut img_grey = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [120, 130, 140]).unwrap();
        paste_bgr(&mut img_grey, &grey_btn, 1052, 647);
        let f_grey = make_frame_from_bgr(&img_grey);
        let v_grey = FrameView::new(&f_grey).unwrap();
        let hit_grey = vision.detect_cook_button(&v_grey).expect("grey start");
        assert!(!hit_grey.enabled);
        assert!(!hit_grey.dimmed());

        // 5. Insufficient ingredients button + DISABLED_FORK fallback (right text masked)
        let mut img_ins = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [120, 130, 140]).unwrap();
        paste_bgr(&mut img_ins, &ins_bgr, 1052, 647);
        let f_ins = make_frame_from_bgr(&img_ins);
        let v_ins = FrameView::new(&f_ins).unwrap();
        let hit_ins = vision.detect_cook_button(&v_ins).expect("insufficient");
        assert_eq!(hit_ins.kind, CookButtonKind::Insufficient);
        assert!(!hit_ins.enabled);
        assert!(!hit_ins.dimmed());

        // Overwrite text portion (x >= 1082) while keeping left 30px fork intact -> fork fallback hits!
        let mut img_fork = img_ins.clone();
        paint_rect(&mut img_fork, 1082, 647, 1232, 689, [60, 75, 92]);
        let f_fork = make_frame_from_bgr(&img_fork);
        let v_fork = FrameView::new(&f_fork).unwrap();
        let hit_fork = vision.detect_cook_button(&v_fork).expect("disabled fork fallback");
        assert_eq!(hit_fork.kind, CookButtonKind::Insufficient);
        assert!(!hit_fork.enabled);

        // 6. Explore menu button
        let mut img_exp = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [120, 130, 140]).unwrap();
        paste_bgr(&mut img_exp, &explore_bgr, 1052, 647);
        let f_exp = make_frame_from_bgr(&img_exp);
        let v_exp = FrameView::new(&f_exp).unwrap();
        assert!(vision.detect_cook_button(&v_exp).is_none());
        let exp_hit = vision.detect_explore_menu(&v_exp).expect("explore menu");
        assert_eq!(exp_hit.kind, CookingHitKind::ExploreMenu);
        assert!(exp_hit.primary_score > 0.99);

        // 7. UID-masked recorded frames:
        //    (a) Calibrated 16:9 position (1052, 647..689) has 3px clearance above y=692 -> direct hit (score=1.0).
        let mut img_uid_cal = img.clone();
        mask_uid_bgr24(img_uid_cal.data_mut(), REF_WIDTH, REF_HEIGHT);
        let f_uid_cal = make_frame_from_bgr(&img_uid_cal);
        let v_uid_cal = FrameView::new(&f_uid_cal).unwrap();
        let hit_uid_cal = vision
            .detect_cook_button(&v_uid_cal)
            .expect("UID-masked calibrated (1052, 647) must hit");
        assert_eq!(hit_uid_cal.kind, CookButtonKind::Start);
        assert!(hit_uid_cal.enabled);
        assert!(hit_uid_cal.score > 0.999);

        //    (b) Shifted positions (1058, 658/660/661/662) overlap UID_MASK_REF_RECT up to the
        //        bottom-most legal row of COOK_START_BTN_ROI (632 + 72 - 42 = 662) -> UID fallback recovers!
        for by in [658u32, 660, 661, 662] {
            for (tpl, expected_kind) in [
                (&start_bgr, CookButtonKind::Start),
                (&start_hq_bgr, CookButtonKind::StartHq),
            ] {
                let mut img_uid_shift =
                    BgrImage::filled(REF_WIDTH, REF_HEIGHT, [120, 130, 140]).unwrap();
                paste_bgr(&mut img_uid_shift, tpl, 1058, by);
                mask_uid_bgr24(img_uid_shift.data_mut(), REF_WIDTH, REF_HEIGHT);
                let f_shift = make_frame_from_bgr(&img_uid_shift);
                let v_shift = FrameView::new(&f_shift).unwrap();
                let hit_shift = vision.detect_cook_button(&v_shift).unwrap_or_else(|| {
                    panic!(
                        "UID-masked shifted (1058, {by}) for {expected_kind:?} must hit via UID exclusion fallback"
                    )
                });
                assert_eq!(hit_shift.kind, expected_kind);
                assert!(hit_shift.enabled);
                assert_eq!((hit_shift.box_rect.x, hit_shift.box_rect.y), (1058, by));
                assert!(hit_shift.score > 0.99);
            }
        }
    }

    #[test]
    fn inspect_slots_all_rarities_and_quality_tiers_fail_closed() {
        let vision = CookingVision::new().unwrap();
        let swatches: [(SlotRarity, [u8; 3]); 5] = [
            (SlotRarity::Normal, [198, 203, 203]),
            (SlotRarity::Blue, [187, 181, 132]),
            (SlotRarity::Purple, [165, 133, 159]),
            (SlotRarity::Gold, [60, 166, 207]),
            (SlotRarity::Unknown, [30, 150, 30]), // bright green: not any valid rarity swatch
        ];

        // 0 slots -> fail-closed `NoSlots` for every quality tier.
        let empty = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [80, 90, 100]).unwrap();
        let f_empty = make_frame_from_bgr(&empty);
        let v_empty = FrameView::new(&f_empty).unwrap();
        for tier in [
            CookMaxQuality::White,
            CookMaxQuality::Blue,
            CookMaxQuality::Purple,
            CookMaxQuality::Gold,
        ] {
            let rep = vision.inspect_slots(&v_empty, tier);
            assert!(!rep.allowed);
            assert!(rep.slots.is_empty());
            assert_eq!(rep.blocked_reason, Some(SlotBlockReason::NoSlots));
            assert_eq!(rep.max_quality, tier);
        }

        // Single normal + target rarity slot across all 4 tiers.
        for (target_rarity, swatch) in swatches {
            let mut img = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [80, 90, 100]).unwrap();
            draw_slot(&mut img, 1206, 322, [198, 203, 203]);
            draw_slot(&mut img, 1206, 415, swatch);
            let f = make_frame_from_bgr(&img);
            let v = FrameView::new(&f).unwrap();

            for tier in [
                CookMaxQuality::White,
                CookMaxQuality::Blue,
                CookMaxQuality::Purple,
                CookMaxQuality::Gold,
            ] {
                let rep = vision.inspect_slots(&v, tier);
                assert_eq!(rep.slots.len(), 2, "expected 2 slots for {target_rarity:?}");
                assert_eq!(rep.slots[0].rarity, SlotRarity::Normal);
                assert_eq!(rep.slots[1].rarity, target_rarity);

                let expected_allowed = tier.allows(target_rarity);
                assert_eq!(
                    rep.allowed, expected_allowed,
                    "tier={tier:?} rarity={target_rarity:?}"
                );
                let expected_reason = if expected_allowed {
                    None
                } else {
                    Some(match target_rarity {
                        SlotRarity::Gold => SlotBlockReason::GoldSlot,
                        SlotRarity::Purple => SlotBlockReason::PurpleSlot,
                        SlotRarity::Blue => SlotBlockReason::BlueSlot,
                        SlotRarity::Unknown => SlotBlockReason::UnknownSlot,
                        SlotRarity::Normal => unreachable!(),
                    })
                };
                assert_eq!(rep.blocked_reason, expected_reason);
            }
        }
    }

    #[test]
    fn high_quality_warning_template_confirmed_vs_structural_fallback_and_negatives() {
        let vision = CookingVision::new().unwrap();
        let title_bgr = load_template_bgr_bytes(TPL_HQ_TITLE_PNG).unwrap();
        let cancel_bgr = load_template_bgr_bytes(TPL_HQ_CANCEL_PNG).unwrap();

        // 1. Real modal with BOTH bands + full templates -> template_confirmed() MUST be true!
        let mut real_modal = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [40, 44, 48]).unwrap();
        draw_hq_modal_bands(&mut real_modal);
        paste_bgr(&mut real_modal, &title_bgr, 458, 133);
        paste_bgr(&mut real_modal, &cancel_bgr, 432, 568);
        let f_real = make_frame_from_bgr(&real_modal);
        let v_real = FrameView::new(&f_real).unwrap();
        let hit_real = vision
            .detect_high_quality_warning(&v_real, false)
            .expect("real HQ modal");
        assert!(hit_real.template_confirmed());
        assert!(!hit_real.structural_match);
        assert!(hit_real.title_score > 0.99);
        assert!(hit_real.cancel_score > 0.99);
        assert_eq!(hit_real.cancel_point, RefPoint::new(432 + 198 / 2, 568 + 40 / 2));
        assert_eq!(
            hit_real.confirm_point,
            RefPoint::new(432 + 198 / 2 + HQ_CONFIRM_BUTTON_DX, 568 + 40 / 2)
        );

        // 2. Templates ONLY without structural bands -> still template_confirmed() == true
        //    (proves fast-path early exit never drops real template hits).
        let mut tpl_only = make_deterministic_bg();
        paste_bgr(&mut tpl_only, &title_bgr, 458, 133);
        paste_bgr(&mut tpl_only, &cancel_bgr, 432, 568);
        let f_tpl = make_frame_from_bgr(&tpl_only);
        let v_tpl = FrameView::new(&f_tpl).unwrap();
        let hit_tpl = vision
            .detect_high_quality_warning(&v_tpl, false)
            .expect("templates-only HQ hit");
        assert!(hit_tpl.template_confirmed());
        assert!(!hit_tpl.structural_match);

        // 3. Structural bands + title ONLY (cancel obscured) -> structural_match == true, template_confirmed == false
        let mut partial = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [40, 44, 48]).unwrap();
        draw_hq_modal_bands(&mut partial);
        paste_bgr(&mut partial, &title_bgr, 458, 133);
        let f_part = make_frame_from_bgr(&partial);
        let v_part = FrameView::new(&f_part).unwrap();
        let hit_part = vision
            .detect_high_quality_warning(&v_part, false)
            .expect("bands + title structural hit");
        assert!(hit_part.structural_match);
        assert!(!hit_part.template_confirmed());
        assert_eq!(hit_part.cancel_point, HQ_CANCEL_FALLBACK);
        assert_eq!(hit_part.confirm_point, HQ_CONFIRM_FALLBACK);

        // 4. Structural bands ONLY (neither template present):
        //    - allow_structural_fallback=false -> None
        //    - allow_structural_fallback=true  -> Some(structural_match=true, template_confirmed=false)
        let mut bands_only = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [40, 44, 48]).unwrap();
        draw_hq_modal_bands(&mut bands_only);
        let f_bands = make_frame_from_bgr(&bands_only);
        let v_bands = FrameView::new(&f_bands).unwrap();
        assert!(vision.detect_high_quality_warning(&v_bands, false).is_none());
        let hit_fb = vision
            .detect_high_quality_warning(&v_bands, true)
            .expect("structural fallback allowed");
        assert!(hit_fb.structural_match);
        assert!(!hit_fb.template_confirmed());

        // 5. Negative: title alone without cancel and without bands -> None
        let mut title_only = make_deterministic_bg();
        paste_bgr(&mut title_only, &title_bgr, 458, 133);
        let f_to = make_frame_from_bgr(&title_only);
        let v_to = FrameView::new(&f_to).unwrap();
        assert!(vision.detect_high_quality_warning(&v_to, true).is_none());
    }

    #[test]
    fn skip_prompt_reward_screen_and_skip_controller_transitions() {
        let vision = CookingVision::new().unwrap();
        let start_bgr = load_template_bgr_bytes(TPL_START_BTN_PNG).unwrap();
        let reward_title_bgr = load_template_bgr_bytes(TPL_REWARD_TITLE_PNG).unwrap();
        let reward_cont_bgr = load_template_bgr_bytes(TPL_REWARD_CONTINUE_PNG).unwrap();

        // Menu frame
        let mut menu_img = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [90, 100, 110]).unwrap();
        paste_bgr(&mut menu_img, &start_bgr, 1052, 647);
        let f_menu = make_frame_from_bgr(&menu_img);
        let v_menu = FrameView::new(&f_menu).unwrap();

        // Skip frame
        let mut skip_img = make_deterministic_bg();
        paste_rgba(&mut skip_img, &vision.skip.esc, 1127, 31, false);
        paste_rgba(&mut skip_img, &vision.skip.icon, 1229, 30, false);
        let f_skip = make_frame_from_bgr(&skip_img);
        let v_skip = FrameView::new(&f_skip).unwrap();
        let skip_hit = vision.detect_skip_prompt(&v_skip).expect("skip prompt");
        assert_eq!(skip_hit.kind, CookingHitKind::Skip);
        assert!(skip_hit.primary_score > 0.99);
        assert!(skip_hit.secondary_score > 0.99);

        // Bad dx alignment must reject skip prompt
        let mut bad_dx_img = make_deterministic_bg();
        paste_rgba(&mut bad_dx_img, &vision.skip.esc, 1127, 31, false);
        paste_rgba(&mut bad_dx_img, &vision.skip.icon, 1170, 30, false); // dx=43 < 70
        let f_bad_dx = make_frame_from_bgr(&bad_dx_img);
        let v_bad_dx = FrameView::new(&f_bad_dx).unwrap();
        assert!(vision.detect_skip_prompt(&v_bad_dx).is_none());

        // Cutscene frame (blank)
        let cut_img = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [70, 80, 95]).unwrap();
        let f_cut = make_frame_from_bgr(&cut_img);
        let v_cut = FrameView::new(&f_cut).unwrap();

        // Reward fade frame (title only)
        let mut fade_img = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [55, 78, 84]).unwrap();
        paste_bgr(&mut fade_img, &reward_title_bgr, 600, 158);
        let f_fade = make_frame_from_bgr(&fade_img);
        let v_fade = FrameView::new(&f_fade).unwrap();
        assert!(vision.detect_reward_title(&v_fade).is_some());
        assert!(vision.detect_reward_screen(&v_fade).is_none());

        // Full reward frame (with sparkle obscuring left 1/3 of title to test strip fallback!)
        let mut rew_img = fade_img.clone();
        paint_rect(&mut rew_img, 600, 158, 626, 187, [255, 255, 255]); // white sparkle over left third
        paste_bgr(&mut rew_img, &reward_cont_bgr, 589, 649);
        let f_rew = make_frame_from_bgr(&rew_img);
        let v_rew = FrameView::new(&f_rew).unwrap();
        let rew_hit = vision
            .detect_reward_screen(&v_rew)
            .expect("reward screen with sparkle strip fallback");
        assert_eq!(rew_hit.kind, CookingHitKind::Reward);
        assert!(rew_hit.primary_score >= REWARD_TITLE_STRIP_CC_THRESHOLD);
        assert!(rew_hit.secondary_score > 0.99);

        // CookingSkipController full lifecycle:
        let mut ctrl = CookingSkipController::new();
        // 1. Ungated skip prompt is ignored before seeing cook menu.
        let d0 = ctrl.step(&vision, &v_skip, 10.0);
        assert_eq!(d0.action, SkipAction::None);
        assert_eq!(d0.kind, SkipDecisionKind::Idle);

        // 2. Observing cook menu arms gate.
        let d1 = ctrl.step(&vision, &v_menu, 10.5);
        assert_eq!(d1.action, SkipAction::None);
        assert_eq!(d1.kind, SkipDecisionKind::CookMenu);
        assert!(ctrl.is_menu_armed(11.0));

        // 3. Armed skip prompt emits Esc ("skip"), on_acted -> Stage2.
        let d2 = ctrl.step(&vision, &v_skip, 11.0);
        assert_eq!(d2.action, SkipAction::Esc);
        assert_eq!(d2.kind, SkipDecisionKind::Skip);
        ctrl.on_acted(&d2, 11.0);
        assert_eq!(ctrl.phase(), SkipPhase::Stage2);

        // 4. Cutscene emits Stage2 Esc.
        let d3 = ctrl.step(&vision, &v_cut, 11.2);
        assert_eq!(d3.action, SkipAction::Esc);
        assert_eq!(d3.kind, SkipDecisionKind::Stage2);
        ctrl.on_acted(&d3, 11.2);

        // 5. Reward title fading in pauses with RewardFade.
        let d4 = ctrl.step(&vision, &v_fade, 11.5);
        assert_eq!(d4.action, SkipAction::None);
        assert_eq!(d4.kind, SkipDecisionKind::RewardFade);

        // 6. Full reward screen emits Esc ("reward"), on_acted -> RewardClosing.
        let d5 = ctrl.step(&vision, &v_rew, 11.8);
        assert_eq!(d5.action, SkipAction::Esc);
        assert_eq!(d5.kind, SkipDecisionKind::Reward);
        ctrl.on_acted(&d5, 11.8);
        assert_eq!(ctrl.phase(), SkipPhase::RewardClosing);

        // 7. 1st miss stays RewardClosing; 2nd miss transitions cleanly to Done & Idle.
        let d6 = ctrl.step(&vision, &v_cut, 12.2);
        assert_eq!(d6.action, SkipAction::None);
        assert_eq!(d6.kind, SkipDecisionKind::RewardClosing);
        let d7 = ctrl.step(&vision, &v_cut, 12.4);
        assert_eq!(d7.action, SkipAction::None);
        assert_eq!(d7.kind, SkipDecisionKind::Done);
        assert_eq!(ctrl.phase(), SkipPhase::Idle);
    }

    fn synthesize_toast_template(pattern_seed: u32) -> GrayImage {
        let (w, h) = (180u32, 34u32);
        let mut g = GrayImage::filled(w, h, 38).unwrap();
        // Draw dark pill border + crisp bright synthetic glyph strokes unique to `pattern_seed`.
        for y in 4..(h - 4) {
            for x in 12..(w - 12) {
                let cell_x = (x - 12) / 14;
                let cell_y = (y - 4) / 5;
                let hash = (cell_x.wrapping_mul(31) ^ cell_y.wrapping_mul(17) ^ pattern_seed.wrapping_mul(73)) % 5;
                if hash == 0 || hash == 2 {
                    g.set_pixel(x, y, 238);
                }
            }
        }
        g
    }

    #[test]
    fn detect_backpack_full_hits_valid_toast_and_rejects_confusers() {
        let bag_tpl = synthesize_toast_template(1); // represents "背包已满"
        let stamina_tpl = synthesize_toast_template(99); // represents different text "力气已满"

        // 1. Without template loaded -> always None.
        let vision_no_tpl = CookingVision::new().unwrap();
        let mut frame_bag = make_deterministic_bg();
        for y in 0..bag_tpl.height() {
            for x in 0..bag_tpl.width() {
                let v = bag_tpl.pixel(x, y).unwrap();
                frame_bag.set_pixel(550 + x, 145 + y, [v, v, v]);
            }
        }
        let f_bag = make_frame_from_bgr(&frame_bag);
        let v_bag = FrameView::new(&f_bag).unwrap();
        assert!(vision_no_tpl.detect_backpack_full(&v_bag).is_none());

        // 2. With template loaded -> hits inside BACKPACK_TOAST_ROI.
        let vision = CookingVision::new().unwrap().with_bag_full_template(bag_tpl);
        let hit = vision
            .detect_backpack_full(&v_bag)
            .expect("backpack full toast must hit");
        assert_eq!((hit.box_rect.x, hit.box_rect.y), (550, 145));
        assert!(hit.score > 0.99);
        assert!(hit.contrast_std >= BACKPACK_FULL_MIN_STD);

        // 3. Confuser A: different text ("力气已满") in the same ROI -> must NOT trigger.
        let mut frame_stamina = make_deterministic_bg();
        for y in 0..stamina_tpl.height() {
            for x in 0..stamina_tpl.width() {
                let v = stamina_tpl.pixel(x, y).unwrap();
                frame_stamina.set_pixel(550 + x, 145 + y, [v, v, v]);
            }
        }
        let f_stam = make_frame_from_bgr(&frame_stamina);
        let v_stam = FrameView::new(&f_stam).unwrap();
        assert!(
            vision.detect_backpack_full(&v_stam).is_none(),
            "different toast text must not false-trigger backpack full"
        );

        // 4. Confuser B: HQ warning modal title overlapping y=118..180 -> must NOT trigger.
        let hq_title_bgr = load_template_bgr_bytes(TPL_HQ_TITLE_PNG).unwrap();
        let mut frame_hq = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [40, 44, 48]).unwrap();
        draw_hq_modal_bands(&mut frame_hq);
        paste_bgr(&mut frame_hq, &hq_title_bgr, 458, 133);
        let f_hq = make_frame_from_bgr(&frame_hq);
        let v_hq = FrameView::new(&f_hq).unwrap();
        assert!(
            vision.detect_backpack_full(&v_hq).is_none(),
            "HQ warning title overlapping y=118..180 must not trigger backpack full"
        );

        // 5. Confuser C: flat solid frame -> must NOT trigger.
        let flat = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [120, 120, 120]).unwrap();
        let f_flat = make_frame_from_bgr(&flat);
        let v_flat = FrameView::new(&f_flat).unwrap();
        assert!(vision.detect_backpack_full(&v_flat).is_none());
    }

    #[test]
    fn inspect_frame_meets_release_15ms_performance_budget() {
        let vision = CookingVision::new().unwrap();
        let start_bgr = load_template_bgr_bytes(TPL_START_BTN_PNG).unwrap();

        // Build a realistic 720p cooking screen and a 1080p frame (exercising full downscale + gray + all detectors).
        let mut img_720 = make_deterministic_bg();
        paste_bgr(&mut img_720, &start_bgr, 1052, 647);
        draw_slot(&mut img_720, 1206, 322, [198, 203, 203]);
        draw_slot(&mut img_720, 1206, 415, [187, 181, 132]);
        let frame_720 = make_frame_from_bgr(&img_720);

        let mut data_1080 = vec![0u8; 1920 * 1080 * 3];
        for y in 0..1080usize {
            let sy = (y * 2) / 3;
            for x in 0..1920usize {
                let sx = (x * 2) / 3;
                let src_i = (sy * 1280 + sx) * 3;
                let dst_i = (y * 1920 + x) * 3;
                data_1080[dst_i..dst_i + 3].copy_from_slice(&img_720.data()[src_i..src_i + 3]);
            }
        }
        let frame_1080 = Frame {
            seq: 2,
            captured_at: Instant::now(),
            captured_at_reliable: true,
            system_relative_time_100ns: None,
            geometry_epoch: 1,
            width: 1920,
            height: 1080,
            bgr: data_1080,
        };

        // Warmup & functional check
        let view_warm = FrameView::new(&frame_720).unwrap();
        let rep = vision.inspect_frame(&view_warm, CookMaxQuality::Blue);
        assert!(rep.cook_button.is_some());
        assert!(rep.slots.allowed);

        let iters = if cfg!(debug_assertions) { 1 } else { 20 };
        let mut min_720_ms = f64::INFINITY;
        let mut sum_720_ms = 0.0;
        for _ in 0..iters {
            let t0 = Instant::now();
            let v = FrameView::new(&frame_720).unwrap();
            let r = vision.inspect_frame(&v, CookMaxQuality::Blue);
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            assert!(r.cook_button.is_some());
            min_720_ms = min_720_ms.min(ms);
            sum_720_ms += ms;
        }
        let avg_720_ms = sum_720_ms / f64::from(iters);

        let mut min_1080_ms = f64::INFINITY;
        let mut sum_1080_ms = 0.0;
        for _ in 0..iters {
            let t1 = Instant::now();
            let v = FrameView::new(&frame_1080).unwrap();
            let r = vision.inspect_frame(&v, CookMaxQuality::Blue);
            let ms = t1.elapsed().as_secs_f64() * 1000.0;
            assert!(r.slots.slots.len() == 2);
            min_1080_ms = min_1080_ms.min(ms);
            sum_1080_ms += ms;
        }
        let avg_1080_ms = sum_1080_ms / f64::from(iters);

        // Single-frame breakdown for profiling visibility
        let vb = FrameView::new(&frame_720).unwrap();
        let tb0 = Instant::now();
        let _ = vb.as_720_gray().unwrap();
        let ms_gray = tb0.elapsed().as_secs_f64() * 1000.0;
        let tb1 = Instant::now();
        let _ = vision.detect_cook_button(&vb);
        let ms_btn = tb1.elapsed().as_secs_f64() * 1000.0;
        let tb2 = Instant::now();
        let _ = vision.detect_explore_menu(&vb);
        let ms_exp = tb2.elapsed().as_secs_f64() * 1000.0;
        let tb3 = Instant::now();
        let _ = vision.inspect_slots(&vb, CookMaxQuality::Blue);
        let ms_slots = tb3.elapsed().as_secs_f64() * 1000.0;
        let tb4 = Instant::now();
        let _ = vision.detect_high_quality_warning(&vb, false);
        let ms_hq = tb4.elapsed().as_secs_f64() * 1000.0;
        let tb5 = Instant::now();
        let _ = vision.detect_skip_prompt(&vb);
        let ms_skip = tb5.elapsed().as_secs_f64() * 1000.0;
        let tb6 = Instant::now();
        let _ = vision.detect_reward_screen(&vb);
        let ms_rew = tb6.elapsed().as_secs_f64() * 1000.0;

        println!(
            "[PERF] inspect_frame min_720={min_720_ms:.2} ms (mean={avg_720_ms:.2} ms), \
             min_1080={min_1080_ms:.2} ms (mean={avg_1080_ms:.2} ms) (iters={iters}, release={})\n\
             [PERF BREAKDOWN 720p] gray={ms_gray:.2}ms btn={ms_btn:.2}ms exp={ms_exp:.2}ms slots={ms_slots:.2}ms hq={ms_hq:.2}ms skip={ms_skip:.2}ms rew={ms_rew:.2}ms",
            !cfg!(debug_assertions)
        );

        #[cfg(not(debug_assertions))]
        {
            // Assert best single-frame latency (min across 20 runs) stays within the 15 ms budget
            // so parallel CPU contention from sibling tests never causes wall-clock mean flakes
            // while any real algorithmic regression still fails reliably.
            assert!(
                min_720_ms <= 15.0,
                "720p inspect_frame min exceeded 15ms budget: min={min_720_ms:.2} ms (mean={avg_720_ms:.2} ms)"
            );
            assert!(
                min_1080_ms <= 15.0,
                "1080p inspect_frame min exceeded 15ms budget: min={min_1080_ms:.2} ms (mean={avg_1080_ms:.2} ms)"
            );
        }
    }

    fn draw_dimmed_slot(img: &mut BgrImage, cx: i32, cy: i32, rim_bgr: [u8; 3], bg_bgr: [u8; 3]) {
        for dy in -SLOT_PATCH_RADIUS..=SLOT_PATCH_RADIUS {
            for dx in -SLOT_PATCH_RADIUS..=SLOT_PATCH_RADIUS {
                let dist = f64::from(dx).hypot(f64::from(dy));
                let px = (cx + dx) as u32;
                let py = (cy + dy) as u32;
                if (31.5..=35.5).contains(&dist) {
                    img.set_pixel(px, py, rim_bgr);
                } else if dist < 31.5 {
                    img.set_pixel(px, py, bg_bgr);
                }
            }
        }
    }

    #[test]
    fn inspect_slots_fail_closed_on_dimmed_occluded_and_missing_slots_without_false_positives() {
        let vision = CookingVision::new().unwrap();
        let normal = [198u8, 203, 203];
        let blue = [187u8, 181, 132];
        let gold = [60u8, 166, 207];

        // 1. Positive layouts: clean 1/2/3/4-slot recipes across dark, smooth gradient, and
        //    textured backgrounds MUST NOT false-report UnknownSlot.
        let make_gradient_bg = || {
            let mut img = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [0, 0, 0]).unwrap();
            for y in 0..REF_HEIGHT {
                for x in 0..REF_WIDTH {
                    let b = (60 + (y * 120) / REF_HEIGHT) as u8;
                    let g = (70 + (x * 110) / REF_WIDTH) as u8;
                    let r = (80 + ((x + y) * 90) / (REF_WIDTH + REF_HEIGHT)) as u8;
                    img.set_pixel(x, y, [b, g, r]);
                }
            }
            img
        };

        let layouts: &[&[i32]] = &[&[322], &[322, 415], &[229, 322, 415], &[229, 322, 415, 508]];
        for bg_kind in 0..3 {
            // Empty background with 0 slots must return NoSlots (never phantom weak slots).
            let empty_bg = match bg_kind {
                0 => BgrImage::filled(REF_WIDTH, REF_HEIGHT, [80, 90, 100]).unwrap(),
                1 => make_gradient_bg(),
                _ => make_deterministic_bg(),
            };
            let f_e = make_frame_from_bgr(&empty_bg);
            let v_e = FrameView::new(&f_e).unwrap();
            let rep_e = vision.inspect_slots(&v_e, CookMaxQuality::Blue);
            assert!(!rep_e.allowed, "empty bg_kind={bg_kind} must block");
            assert_eq!(
                rep_e.blocked_reason,
                Some(SlotBlockReason::NoSlots),
                "empty bg_kind={bg_kind} must report NoSlots, got {:?}",
                rep_e
            );

            for ys in layouts {
                let mut img = empty_bg.clone();
                for (idx, &cy) in ys.iter().enumerate() {
                    draw_slot(&mut img, 1206, cy, if idx % 2 == 0 { normal } else { blue });
                }
                let f = make_frame_from_bgr(&img);
                let v = FrameView::new(&f).unwrap();
                let rep = vision.inspect_slots(&v, CookMaxQuality::Blue);
                assert!(
                    rep.allowed,
                    "clean {}-slot layout on bg_kind={bg_kind} must be allowed, got {:?}",
                    ys.len(),
                    rep
                );
                assert_eq!(rep.slots.len(), ys.len());
                assert_eq!(rep.blocked_reason, None);
            }
        }

        // 2. Negative A: Normal slot + dimmed Gold slot (50% darkened) & deeply dimmed terminal
        //    Gold slot on BOTH dark background (`[50, 55, 60]`) AND brighter background
        //    (`[80, 90, 100]`, Astra Round 3 #1 where bg is brighter than the `[75, 80, 82]` rim)
        //    MUST fail closed across ALL 4 CookMaxQuality tiers (Astra Round 2 #2)!
        for (bg, rim, interior, label) in [
            (
                [50u8, 55, 60],
                [112u8, 120, 122],
                [30u8, 83, 103],
                "50% dimmed gold on dark bg",
            ),
            (
                [50u8, 55, 60],
                [75u8, 80, 82],
                [20u8, 55, 69],
                "deeply dimmed terminal gold on dark bg",
            ),
            (
                [80u8, 90, 100],
                [75u8, 80, 82],
                [20u8, 55, 69],
                "deeply dimmed terminal gold on brighter bg",
            ),
            (
                [80u8, 90, 100],
                [75u8, 80, 82],
                [55u8, 44, 53],
                "deeply dimmed terminal purple on brighter bg",
            ),
        ] {
            let mut img_dim = BgrImage::filled(REF_WIDTH, REF_HEIGHT, bg).unwrap();
            draw_slot(&mut img_dim, 1206, 322, normal);
            draw_dimmed_slot(&mut img_dim, 1206, 415, rim, interior);
            let f_dg = make_frame_from_bgr(&img_dim);
            let v_dg = FrameView::new(&f_dg).unwrap();
            for tier in [
                CookMaxQuality::White,
                CookMaxQuality::Blue,
                CookMaxQuality::Purple,
                CookMaxQuality::Gold,
            ] {
                let rep_dg = vision.inspect_slots(&v_dg, tier);
                assert!(
                    !rep_dg.allowed,
                    "{label} must fail closed under tier={tier:?}, got {:?}",
                    rep_dg
                );
                assert_eq!(rep_dg.slots.len(), 2, "{label} should retain 2 slots");
                assert!(rep_dg.slots[0].confirmed);
                assert!(!rep_dg.slots[1].confirmed);
                assert_eq!(rep_dg.blocked_reason, Some(SlotBlockReason::UnknownSlot));
            }
        }

        // 3. Negative B: Normal slot + partially occluded Purple or Gold slot (both upper-half
        //    occlusion and lower-half occlusion) MUST fail closed under ALL 4 tiers.
        let purple = [165u8, 133, 159];
        for (swatch, occ_rect, label) in [
            (purple, (1165, 378, 1245, 422), "upper-occluded purple"),
            (gold, (1165, 378, 1245, 422), "upper-occluded gold"),
            (gold, (1165, 410, 1245, 455), "lower-occluded gold"),
        ] {
            let mut img_occ = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [80, 90, 100]).unwrap();
            draw_slot(&mut img_occ, 1206, 322, normal);
            draw_slot(&mut img_occ, 1206, 415, swatch);
            paint_rect(
                &mut img_occ,
                occ_rect.0,
                occ_rect.1,
                occ_rect.2,
                occ_rect.3,
                [45, 50, 55],
            );
            let f_occ = make_frame_from_bgr(&img_occ);
            let v_occ = FrameView::new(&f_occ).unwrap();
            for tier in [
                CookMaxQuality::White,
                CookMaxQuality::Blue,
                CookMaxQuality::Purple,
                CookMaxQuality::Gold,
            ] {
                let rep_occ = vision.inspect_slots(&v_occ, tier);
                assert!(
                    !rep_occ.allowed,
                    "{label} must fail closed under tier={tier:?}, got {:?}",
                    rep_occ
                );
                assert_eq!(rep_occ.slots.len(), 2);
                assert!(!rep_occ.slots[1].confirmed);
            }
        }

        // 4. Negative C: Normal slot + washed-out low-contrast slot (bright rim fails contrast>=24
        //    while interior `[218, 232, 224]` is not itself mistaken for a bright rim pixel).
        let mut img_wash = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [80, 90, 100]).unwrap();
        draw_slot(&mut img_wash, 1206, 322, normal);
        draw_slot(&mut img_wash, 1206, 415, [218, 232, 224]);
        let f_wash = make_frame_from_bgr(&img_wash);
        let v_wash = FrameView::new(&f_wash).unwrap();
        for tier in [CookMaxQuality::Blue, CookMaxQuality::Gold] {
            let rep_wash = vision.inspect_slots(&v_wash, tier);
            assert!(!rep_wash.allowed);
            assert_eq!(rep_wash.blocked_reason, Some(SlotBlockReason::UnknownSlot));
            assert!(!rep_wash.slots[1].confirmed);
        }

        // 5. Negative D: Missing middle slot (y=229 Normal, y=322 completely erased, y=415 Normal)
        //    creates a 186px vertical gap (> 135px) -> MUST fail closed under all tiers!
        let mut img_gap = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [80, 90, 100]).unwrap();
        draw_slot(&mut img_gap, 1206, 229, normal);
        draw_slot(&mut img_gap, 1206, 415, normal);
        let f_gap = make_frame_from_bgr(&img_gap);
        let v_gap = FrameView::new(&f_gap).unwrap();
        for tier in [CookMaxQuality::Blue, CookMaxQuality::Gold] {
            let rep_gap = vision.inspect_slots(&v_gap, tier);
            assert!(
                !rep_gap.allowed,
                "missing middle slot gap must fail closed under tier={tier:?}, got {:?}",
                rep_gap
            );
            assert_eq!(rep_gap.blocked_reason, Some(SlotBlockReason::UnknownSlot));
            assert_eq!(rep_gap.slots.len(), 3);
            assert!(!rep_gap.slots[1].confirmed);
        }

        // 6. Astra #1 regression: high-brightness u8 boundary (245/246/255) & pure white background
        //    MUST NEVER overflow or panic.
        assert!(is_neutral_warm_rim_pixel(255, 255, 255));
        assert!(is_neutral_warm_rim_pixel(245, 246, 255));
        assert!(is_neutral_warm_rim_pixel(246, 246, 246));
        assert!(is_neutral_warm_rim_pixel(255, 250, 245));
        assert!(is_neutral_warm_rim_pixel(245, 255, 246));
        let white_bg = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [255, 255, 255]).unwrap();
        let f_white = make_frame_from_bgr(&white_bg);
        let v_white = FrameView::new(&f_white).unwrap();
        let rep_white = vision.inspect_slots(&v_white, CookMaxQuality::Blue);
        assert!(!rep_white.allowed);
        assert_eq!(rep_white.blocked_reason, Some(SlotBlockReason::NoSlots));

        // 7. Astra #4 regression: bright horizontal bar (`y=465..=482`, `[225, 240, 245]`),
        //    vertical bar, and rectangular panel edge MUST NOT generate phantom weak slots.
        let mut bar_only = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [80, 90, 100]).unwrap();
        paint_rect(&mut bar_only, 1140, 465, 1275, 483, [225, 240, 245]);
        let f_bar = make_frame_from_bgr(&bar_only);
        let v_bar = FrameView::new(&f_bar).unwrap();
        let rep_bar = vision.inspect_slots(&v_bar, CookMaxQuality::Blue);
        assert_eq!(
            rep_bar.blocked_reason,
            Some(SlotBlockReason::NoSlots),
            "bright horizontal bar alone must not create weak slot, got {:?}",
            rep_bar
        );

        let mut single_with_bar = bar_only.clone();
        draw_slot(&mut single_with_bar, 1206, 322, normal);
        let f_sb = make_frame_from_bgr(&single_with_bar);
        let v_sb = FrameView::new(&f_sb).unwrap();
        let rep_sb = vision.inspect_slots(&v_sb, CookMaxQuality::Blue);
        assert!(
            rep_sb.allowed,
            "clean 1-slot + bright horizontal bar must stay allowed, got {:?}",
            rep_sb
        );
        assert_eq!(rep_sb.slots.len(), 1);
        assert!(rep_sb.slots[0].confirmed);

        // Rectangular bright panel edge below a clean 1-slot recipe must also stay allowed.
        let mut single_with_rect = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [80, 90, 100]).unwrap();
        draw_slot(&mut single_with_rect, 1206, 322, normal);
        paint_rect(&mut single_with_rect, 1150, 440, 1270, 560, [225, 240, 245]);
        let f_sr = make_frame_from_bgr(&single_with_rect);
        let v_sr = FrameView::new(&f_sr).unwrap();
        let rep_sr = vision.inspect_slots(&v_sr, CookMaxQuality::Blue);
        assert!(
            rep_sr.allowed,
            "clean 1-slot + bright rectangle edge must stay allowed, got {:?}",
            rep_sr
        );
        assert_eq!(rep_sr.slots.len(), 1);

        // 8. Astra Round 3 #2 regression: narrow vertical bright bar (`x=1173..=1177, y=440..=559`,
        //    `[225, 240, 245]`, plus neighboring widths 4..10px) on `[80, 90, 100]` background
        //    MUST NOT create a phantom weak slot because straight vertical bars lack 2D arc
        //    curvature (even at their top/bottom corners).
        for (x0, x1, label) in [
            (1173u32, 1177u32, "4px vertical bar x=1173..=1176"),
            (1173u32, 1178u32, "5px vertical bar x=1173..=1177"),
            (1172u32, 1178u32, "6px vertical bar x=1172..=1177"),
            (1173u32, 1180u32, "7px vertical bar x=1173..=1179"),
            (1173u32, 1181u32, "8px vertical bar x=1173..=1180"),
            (1173u32, 1183u32, "10px vertical bar x=1173..=1182"),
        ] {
            let mut vbar_only = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [80, 90, 100]).unwrap();
            paint_rect(&mut vbar_only, x0, 440, x1, 560, [225, 240, 245]);
            let f_vb = make_frame_from_bgr(&vbar_only);
            let v_vb = FrameView::new(&f_vb).unwrap();
            let rep_vb = vision.inspect_slots(&v_vb, CookMaxQuality::Blue);
            assert_eq!(
                rep_vb.blocked_reason,
                Some(SlotBlockReason::NoSlots),
                "{label} alone must not create weak slot, got {:?}",
                rep_vb
            );

            let mut single_with_vbar = vbar_only;
            draw_slot(&mut single_with_vbar, 1206, 322, normal);
            let f_svb = make_frame_from_bgr(&single_with_vbar);
            let v_svb = FrameView::new(&f_svb).unwrap();
            let rep_svb = vision.inspect_slots(&v_svb, CookMaxQuality::Blue);
            assert!(
                rep_svb.allowed,
                "clean 1-slot + {label} must stay allowed, got {:?}",
                rep_svb
            );
            assert_eq!(rep_svb.slots.len(), 1);
            assert!(rep_svb.slots[0].confirmed);
        }
    }

    #[test]
    fn skip_controller_blocks_timestamp_zero_and_expired_active_sequence() {
        let vision = CookingVision::new().unwrap();
        let start_bgr = load_template_bgr_bytes(TPL_START_BTN_PNG).unwrap();
        let reward_title_bgr = load_template_bgr_bytes(TPL_REWARD_TITLE_PNG).unwrap();
        let reward_cont_bgr = load_template_bgr_bytes(TPL_REWARD_CONTINUE_PNG).unwrap();

        let mut menu_img = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [90, 100, 110]).unwrap();
        paste_bgr(&mut menu_img, &start_bgr, 1052, 647);
        let f_menu = make_frame_from_bgr(&menu_img);
        let v_menu = FrameView::new(&f_menu).unwrap();

        let mut skip_img = make_deterministic_bg();
        paste_rgba(&mut skip_img, &vision.skip.esc, 1127, 31, false);
        paste_rgba(&mut skip_img, &vision.skip.icon, 1229, 30, false);
        let f_skip = make_frame_from_bgr(&skip_img);
        let v_skip = FrameView::new(&f_skip).unwrap();

        let mut rew_img = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [55, 78, 84]).unwrap();
        paste_bgr(&mut rew_img, &reward_title_bgr, 600, 158);
        paste_bgr(&mut rew_img, &reward_cont_bgr, 589, 649);
        let f_rew = make_frame_from_bgr(&rew_img);
        let v_rew = FrameView::new(&f_rew).unwrap();

        // R2a: Freshly initialized controller at now_sec == 0.0 MUST NOT bypass menu gate.
        let mut ctrl = CookingSkipController::new();
        assert!(!ctrl.is_menu_armed(0.0));
        let d_zero = ctrl.step(&vision, &v_skip, 0.0);
        assert_eq!(d_zero.action, SkipAction::None);
        assert_eq!(d_zero.kind, SkipDecisionKind::Idle);

        // R2b: After arming and calling reset(), now_sec == 0.0 MUST remain ungated.
        ctrl.arm_from_cook_menu(0.0);
        assert!(ctrl.is_menu_armed(0.0));
        ctrl.reset();
        assert!(!ctrl.is_menu_armed(0.0));
        let d_reset_zero = ctrl.step(&vision, &v_skip, 0.0);
        assert_eq!(d_reset_zero.action, SkipAction::None);
        assert_eq!(d_reset_zero.kind, SkipDecisionKind::Idle);

        // R3a: Enter Stage2 after observing menu + skip, then jump past post_skip_window (10s)
        //      with a skip prompt visible -> MUST expire and NOT emit Esc.
        let d_menu = ctrl.step(&vision, &v_menu, 10.0);
        assert_eq!(d_menu.kind, SkipDecisionKind::CookMenu);
        let d_skip = ctrl.step(&vision, &v_skip, 11.0);
        assert_eq!(d_skip.action, SkipAction::Esc);
        assert_eq!(d_skip.kind, SkipDecisionKind::Skip);
        ctrl.on_acted(&d_skip, 11.0);
        assert_eq!(ctrl.phase(), SkipPhase::Stage2);

        let d_expired = ctrl.step(&vision, &v_skip, 25.0);
        assert_eq!(d_expired.action, SkipAction::None);
        assert_eq!(d_expired.kind, SkipDecisionKind::Done);
        assert_eq!(ctrl.phase(), SkipPhase::Idle);
        assert!(!ctrl.is_menu_armed(25.0));

        let d_after = ctrl.step(&vision, &v_skip, 25.5);
        assert_eq!(d_after.action, SkipAction::None);
        assert_eq!(d_after.kind, SkipDecisionKind::Idle);

        // R3b (Astra Round 2 #5): RewardClosing times out (armed_until=14.0) while the residual
        //     cook_menu_armed_until (18.0) would still be active. At t=15.0 with `[Esc] 跳过`
        //     visible, MUST immediately return Done (NOT Skip/Esc) and clear residual arming!
        let mut ctrl_rew = CookingSkipController::new();
        assert_eq!(ctrl_rew.step(&vision, &v_menu, 9.0).kind, SkipDecisionKind::CookMenu);
        let d_s1 = ctrl_rew.step(&vision, &v_skip, 9.5);
        assert_eq!(d_s1.kind, SkipDecisionKind::Skip);
        ctrl_rew.on_acted(&d_s1, 9.5);
        let d_r = ctrl_rew.step(&vision, &v_rew, 10.0);
        assert_eq!(d_r.action, SkipAction::Esc);
        assert_eq!(d_r.kind, SkipDecisionKind::Reward);
        ctrl_rew.on_acted(&d_r, 10.0);
        assert_eq!(ctrl_rew.phase(), SkipPhase::RewardClosing);
        // At t=15.0: > armed_until (14.0), < old cook_menu_armed_until (18.0).
        let d_rew_exp = ctrl_rew.step(&vision, &v_skip, 15.0);
        assert_eq!(d_rew_exp.action, SkipAction::None);
        assert_eq!(d_rew_exp.kind, SkipDecisionKind::Done);
        assert_eq!(ctrl_rew.phase(), SkipPhase::Idle);
        assert!(!ctrl_rew.is_menu_armed(15.0));
        // Subsequent frame at t=15.5 stays Idle (no Esc).
        let d_rew_after = ctrl_rew.step(&vision, &v_skip, 15.5);
        assert_eq!(d_rew_after.action, SkipAction::None);
        assert_eq!(d_rew_after.kind, SkipDecisionKind::Idle);

        // R3c (Astra Round 3 #3): Dialogue spans across RewardClosing expiration (`armed_until=14.0`,
        //     `cook_menu_armed_until=18.0`).
        //     - At t=12.0 with `dialogue_active=true`, sequence is still active (not expired).
        //     - At t=15.0 with `dialogue_active=true`, expiration MUST run `reset()` (clearing
        //       `cook_menu_armed_until` too) and return `Done`.
        //     - At t=15.5 when dialogue ends and `[Esc] 跳过` appears, controller MUST stay `Idle`
        //       and MUST NOT emit `Skip/Esc` via stale menu arming!
        let mut ctrl_dlg = CookingSkipController::new();
        assert_eq!(
            ctrl_dlg.step(&vision, &v_menu, 9.0).kind,
            SkipDecisionKind::CookMenu
        );
        let d_ds1 = ctrl_dlg.step(&vision, &v_skip, 9.5);
        assert_eq!(d_ds1.kind, SkipDecisionKind::Skip);
        ctrl_dlg.on_acted(&d_ds1, 9.5);
        let d_dr = ctrl_dlg.step(&vision, &v_rew, 10.0);
        assert_eq!(d_dr.kind, SkipDecisionKind::Reward);
        ctrl_dlg.on_acted(&d_dr, 10.0);
        assert_eq!(ctrl_dlg.phase(), SkipPhase::RewardClosing);

        let dlg_opts = CookingSkipOptions {
            dialogue_active: true,
            ..Default::default()
        };
        let d_dlg_live = ctrl_dlg.step_with_options(&vision, &v_skip, 12.0, dlg_opts);
        assert_eq!(d_dlg_live.action, SkipAction::None);
        assert_eq!(d_dlg_live.kind, SkipDecisionKind::RewardClosing);
        assert_eq!(ctrl_dlg.phase(), SkipPhase::RewardClosing);
        assert!(ctrl_dlg.is_menu_armed(12.0));

        let d_dlg_exp = ctrl_dlg.step_with_options(&vision, &v_skip, 15.0, dlg_opts);
        assert_eq!(d_dlg_exp.action, SkipAction::None);
        assert_eq!(d_dlg_exp.kind, SkipDecisionKind::Done);
        assert_eq!(ctrl_dlg.phase(), SkipPhase::Idle);
        assert!(!ctrl_dlg.is_menu_armed(15.0));

        let d_dlg_after = ctrl_dlg.step(&vision, &v_skip, 15.5);
        assert_eq!(d_dlg_after.action, SkipAction::None);
        assert_eq!(d_dlg_after.kind, SkipDecisionKind::Idle);
    }

    #[test]
    fn skip_controller_stage2_progressive_backoff_and_press_cap() {
        let vision = CookingVision::new().unwrap();
        let start_bgr = load_template_bgr_bytes(TPL_START_BTN_PNG).unwrap();
        let skip_esc = load_template_rgba_bytes(TPL_SKIP_ESC_PNG).unwrap();
        let skip_icon = load_template_rgba_bytes(TPL_SKIP_ICON_PNG).unwrap();
        let reward_title_bgr = load_template_bgr_bytes(TPL_REWARD_TITLE_PNG).unwrap();
        let reward_cont_bgr = load_template_bgr_bytes(TPL_REWARD_CONTINUE_PNG).unwrap();

        let mut menu_img = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [42, 46, 52]).unwrap();
        paste_bgr(&mut menu_img, &start_bgr, 1055, 646);
        let f_menu = make_frame_from_bgr(&menu_img);
        let v_menu = FrameView::new(&f_menu).unwrap();

        let mut skip_img = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [28, 30, 34]).unwrap();
        paste_rgba(&mut skip_img, &skip_esc, 1127, 31, false);
        paste_rgba(&mut skip_img, &skip_icon, 1221, 31, false);
        let f_skip = make_frame_from_bgr(&skip_img);
        let v_skip = FrameView::new(&f_skip).unwrap();

        let cut_img = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [30, 32, 36]).unwrap();
        let f_cut = make_frame_from_bgr(&cut_img);
        let v_cut = FrameView::new(&f_cut).unwrap();

        let mut rew_img = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [55, 78, 84]).unwrap();
        paste_bgr(&mut rew_img, &reward_title_bgr, 600, 158);
        paste_bgr(&mut rew_img, &reward_cont_bgr, 589, 649);
        let f_rew = make_frame_from_bgr(&rew_img);
        let v_rew = FrameView::new(&f_rew).unwrap();

        let mut ctrl = CookingSkipController::new();
        assert_eq!(ctrl.step(&vision, &v_menu, 10.0).kind, SkipDecisionKind::CookMenu);
        let d_skip = ctrl.step(&vision, &v_skip, 10.5);
        assert_eq!(d_skip.action, SkipAction::Esc);
        assert_eq!(d_skip.kind, SkipDecisionKind::Skip);
        ctrl.on_acted(&d_skip, 10.5);

        let mut cooldowns = Vec::new();
        let mut now = 11.0;
        for _ in 0..ctrl.max_stage2_presses {
            let d = ctrl.step(&vision, &v_cut, now);
            assert_eq!(d.action, SkipAction::Esc);
            assert_eq!(d.kind, SkipDecisionKind::Stage2);
            assert!(d.cooldown >= ctrl.stage2_cooldown);
            assert!(d.cooldown <= ctrl.stage2_max_cooldown);
            cooldowns.push(d.cooldown);
            ctrl.on_acted(&d, now);
            now += d.cooldown;
        }

        // Progressive backoff: later Stage 2 clicks slow down relative to initial clicks.
        assert!(
            cooldowns.last().unwrap() > cooldowns.first().unwrap(),
            "expected progressive Stage 2 backoff, got {cooldowns:?}"
        );
        for w in cooldowns.windows(2) {
            assert!(
                w[1] >= w[0],
                "Stage 2 backoff must be non-decreasing: {cooldowns:?}"
            );
        }

        // Once `max_stage2_presses` is reached, blind clicking MUST stop immediately.
        let d_capped = ctrl.step(&vision, &v_cut, now + 0.5);
        assert_eq!(d_capped.action, SkipAction::None);
        assert_eq!(d_capped.kind, SkipDecisionKind::Stage2);
        assert_eq!(ctrl.phase(), SkipPhase::Stage2);

        // Even after hitting the blind Stage 2 click cap, a late Reward screen MUST still be dismissed.
        let d_rew = ctrl.step(&vision, &v_rew, now + 1.0);
        assert_eq!(d_rew.action, SkipAction::Esc);
        assert_eq!(d_rew.kind, SkipDecisionKind::Reward);
        ctrl.on_acted(&d_rew, now + 1.0);
        assert_eq!(ctrl.phase(), SkipPhase::RewardClosing);
    }

    fn draw_quantity_plus(img: &mut BgrImage, cx: i32, cy: i32, active: bool) {
        let circle_bgr = if active {
            [236u8, 242, 246]
        } else {
            [56u8, 59, 62]
        };
        let cross_bgr = if active {
            [52u8, 56, 62]
        } else {
            [32u8, 34, 38]
        };
        for dy in -17i32..=17 {
            for dx in -17i32..=17 {
                let dist = f64::from(dx).hypot(f64::from(dy));
                if dist <= 17.0 {
                    let is_cross = (dx.abs() <= 2 && dy.abs() <= 7) || (dy.abs() <= 2 && dx.abs() <= 7);
                    let px = (cx + dx) as u32;
                    let py = (cy + dy) as u32;
                    img.set_pixel(px, py, if is_cross { cross_bgr } else { circle_bgr });
                }
            }
        }
    }

    fn draw_quantity_slider(
        img: &mut BgrImage,
        plus_cx: i32,
        plus_cy: i32,
        knob_cx: Option<i32>,
        track_fill_to_x: Option<i32>,
    ) {
        // Dark slider capsule background (strictly surrounding the track & knob).
        let cap_x0 = (plus_cx - 230).max(0) as u32;
        let cap_x1 = (plus_cx - 20).min(REF_WIDTH as i32) as u32;
        let cap_y0 = (plus_cy - 18).max(0) as u32;
        let cap_y1 = (plus_cy + 18).min(REF_HEIGHT as i32) as u32;
        paint_rect(img, cap_x0, cap_y0, cap_x1, cap_y1, [42, 46, 52]);

        let orange_bgr = [38u8, 162, 245]; // OpenCV HSV ~= (19, 215, 245)
        // Optional 20 px tall orange progress fill bar (`qty > 1`).
        if let Some(fill_x1) = track_fill_to_x {
            let fx0 = (plus_cx - 210).max(0) as u32;
            let fx1 = (fill_x1.max(plus_cx - 210)) as u32;
            let fy0 = (plus_cy - 10) as u32;
            let fy1 = (plus_cy + 10) as u32; // height = 20 px (< 23 px opening kernel)
            paint_rect(img, fx0, fy0, fx1, fy1, orange_bgr);
        }

        // Optional circular orange knob (`r = 14`, diameter ~ 29 px >= 23 px).
        if let Some(kcx) = knob_cx {
            for dy in -14i32..=14 {
                for dx in -14i32..=14 {
                    if f64::from(dx).hypot(f64::from(dy)) <= 14.0 {
                        img.set_pixel((kcx + dx) as u32, (plus_cy + dy) as u32, orange_bgr);
                    }
                }
            }
        }
    }

    #[test]
    fn quantity_plus_button_detects_active_and_rejects_dimmed_max_or_disabled_cook() {
        let vision = CookingVision::new().unwrap();
        let start_bgr = load_template_bgr_bytes(TPL_START_BTN_PNG).unwrap();
        let ins_bgr = load_template_bgr_bytes(TPL_INSUFFICIENT_BTN_PNG).unwrap();

        // 1. Active bright cream-white `+` with dark cross left of active `开始烹饪` (bcy = 668).
        let mut img_active = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [42, 46, 52]).unwrap();
        paste_bgr(&mut img_active, &start_bgr, 1052, 647);
        draw_quantity_plus(&mut img_active, 986, 669, true);
        let f_act = make_frame_from_bgr(&img_active);
        let v_act = FrameView::new(&f_act).unwrap();
        let btn = vision.detect_cook_button(&v_act).expect("active cook button");
        let plus = vision
            .detect_quantity_plus_button(&v_act, Some(&btn))
            .expect("active plus button must be detected");
        assert!((plus.click_point.x as i32 - 986).abs() <= 1);
        assert!((plus.click_point.y as i32 - 669).abs() <= 1);
        assert!(plus.contrast >= QUANTITY_PLUS_CONTRAST_MIN);
        assert!(
            vision.detect_quantity_plus_button(&v_act, None).is_some(),
            "auto-detecting cook_btn when None must also succeed"
        );

        // 2. Dimmed MAX state (`V ~ 61`) -> must return None.
        let mut img_dim = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [42, 46, 52]).unwrap();
        paste_bgr(&mut img_dim, &start_bgr, 1052, 647);
        draw_quantity_plus(&mut img_dim, 986, 669, false);
        let f_dim = make_frame_from_bgr(&img_dim);
        let v_dim = FrameView::new(&f_dim).unwrap();
        assert!(
            vision.detect_quantity_plus_button(&v_dim, None).is_none(),
            "dimmed MAX `+` button must return None"
        );

        // 3. Solid bright circle without dark `+` cross -> must return None.
        let mut img_no_cross = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [42, 46, 52]).unwrap();
        paste_bgr(&mut img_no_cross, &start_bgr, 1052, 647);
        for dy in -17i32..=17 {
            for dx in -17i32..=17 {
                if f64::from(dx).hypot(f64::from(dy)) <= 17.0 {
                    img_no_cross.set_pixel((986 + dx) as u32, (669 + dy) as u32, [236, 242, 246]);
                }
            }
        }
        let f_nc = make_frame_from_bgr(&img_no_cross);
        let v_nc = FrameView::new(&f_nc).unwrap();
        assert!(
            vision.detect_quantity_plus_button(&v_nc, None).is_none(),
            "solid white circle without dark `+` cross must be rejected"
        );

        // 4. Disabled `食材不足` cook button -> must return None even if `+` looks bright.
        let mut img_ins = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [42, 46, 52]).unwrap();
        paste_bgr(&mut img_ins, &ins_bgr, 1052, 647);
        draw_quantity_plus(&mut img_ins, 986, 669, true);
        let f_ins = make_frame_from_bgr(&img_ins);
        let v_ins = FrameView::new(&f_ins).unwrap();
        assert!(
            vision.detect_quantity_plus_button(&v_ins, None).is_none(),
            "disabled cook button must short-circuit plus detection to None"
        );
    }

    #[test]
    fn quantity_slider_knob_detects_qty1_and_strips_20px_progress_bar_at_qty_gt1() {
        let vision = CookingVision::new().unwrap();
        let start_bgr = load_template_bgr_bytes(TPL_START_BTN_PNG).unwrap();

        // 1. qty=1 (no orange progress bar) + floating orange quantity bubble above ROI.
        let mut img_q1 = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [42, 46, 52]).unwrap();
        paste_bgr(&mut img_q1, &start_bgr, 1052, 647);
        draw_quantity_plus(&mut img_q1, 986, 669, true);
        draw_quantity_slider(&mut img_q1, 986, 669, Some(795), None);
        // Floating orange quantity bubble (~30 px above knob, strictly outside ±19 px ROI).
        paint_rect(&mut img_q1, 780, 628, 815, 648, [38, 162, 245]);

        let f_q1 = make_frame_from_bgr(&img_q1);
        let v_q1 = FrameView::new(&f_q1).unwrap();
        let knob_q1 = vision
            .detect_quantity_slider_knob(&v_q1, None, None)
            .expect("qty=1 slider knob must be detected");
        assert!((knob_q1.center.x as i32 - 795).abs() <= 1);
        assert!((knob_q1.center.y as i32 - 669).abs() <= 1);
        assert_eq!(knob_q1.drag_end, RefPoint::new(986 - QUANTITY_SLIDER_END_OFFSET, 669));

        // 2. qty>1 (20 px tall orange progress bar attached to left of knob at x=865).
        //    23 px vertical opening MUST completely strip the 20 px bar so centroid stays at ~865.
        let mut img_q3 = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [42, 46, 52]).unwrap();
        paste_bgr(&mut img_q3, &start_bgr, 1052, 647);
        draw_quantity_plus(&mut img_q3, 986, 669, true);
        draw_quantity_slider(&mut img_q3, 986, 669, Some(865), Some(865));

        let f_q3 = make_frame_from_bgr(&img_q3);
        let v_q3 = FrameView::new(&f_q3).unwrap();
        let knob_q3 = vision
            .detect_quantity_slider_knob(&v_q3, None, None)
            .expect("qty>1 slider knob must survive 23px vertical opening");
        assert!(
            (knob_q3.center.x as i32 - 865).abs() <= 2,
            "20px progress bar must be stripped so centroid stays on knob (~865), got {:?}",
            knob_q3
        );
        assert!((knob_q3.center.y as i32 - 669).abs() <= 1);
        assert!(knob_q3.box_rect.w <= QUANTITY_SLIDER_MAX_W);
        assert_eq!(knob_q3.drag_end, RefPoint::new(986 - QUANTITY_SLIDER_END_OFFSET, 669));

        // Verify `inspect_frame` exposes both `quantity_plus` and `quantity_slider_knob`.
        let report = vision.inspect_frame(&v_q3, CookMaxQuality::Blue);
        assert!(report.quantity_plus.is_some());
        assert_eq!(report.quantity_slider_knob, Some(knob_q3));

        // 3. Progress bar alone (20 px tall, no circular knob) -> must return None.
        let mut img_bar_only = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [42, 46, 52]).unwrap();
        paste_bgr(&mut img_bar_only, &start_bgr, 1052, 647);
        draw_quantity_plus(&mut img_bar_only, 986, 669, true);
        draw_quantity_slider(&mut img_bar_only, 986, 669, None, Some(940));
        let f_bar = make_frame_from_bgr(&img_bar_only);
        let v_bar = FrameView::new(&f_bar).unwrap();
        assert!(
            vision.detect_quantity_slider_knob(&v_bar, None, None).is_none(),
            "20px orange track bar alone must be stripped by 23px vertical opening"
        );

        // 4. Knob near right end (already past `plus_cx - 32`? Wait: ROI x1 = plus_cx - 24 = 962,
        //    so knob at x=948 has center=948, drag_end_x=954; verify drag_end clamps to >= center.x
        //    when knob is very close to right edge of ROI).
        let mut img_right = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [42, 46, 52]).unwrap();
        paste_bgr(&mut img_right, &start_bgr, 1052, 647);
        draw_quantity_plus(&mut img_right, 986, 669, true);
        // Knob centered at 947 (within ROI [761..962)) -> distance to drag_end(954) is 7 < 12px.
        draw_quantity_slider(&mut img_right, 986, 669, Some(947), Some(947));
        let f_right = make_frame_from_bgr(&img_right);
        let v_right = FrameView::new(&f_right).unwrap();
        let knob_right = vision
            .detect_quantity_slider_knob(&v_right, None, None)
            .expect("near-right knob should still be detected");
        assert!(knob_right.drag_end.x >= knob_right.center.x);

        // 5. Dimmed `+` (MAX state) -> knob detector must return None.
        let mut img_max = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [42, 46, 52]).unwrap();
        paste_bgr(&mut img_max, &start_bgr, 1052, 647);
        draw_quantity_plus(&mut img_max, 986, 669, false);
        draw_quantity_slider(&mut img_max, 986, 669, Some(940), Some(940));
        let f_max = make_frame_from_bgr(&img_max);
        let v_max = FrameView::new(&f_max).unwrap();
        assert!(vision.detect_quantity_slider_knob(&v_max, None, None).is_none());
    }

    #[test]
    fn morph_open_vertical_matches_opencv_default_border_semantics_r1() {
        let h = 38usize;
        let k = QUANTITY_SLIDER_OPEN_H; // 23 (radius = 11 -> top/bottom min = 12)

        let run_col = |ranges: &[(usize, usize)]| -> Vec<u8> {
            let mut col = vec![0u8; h];
            for &(s, e) in ranges {
                for v in &mut col[s..e] {
                    *v = 1;
                }
            }
            morph_open_vertical(&col, 1, h, k)
        };

        // Top-touching runs: length 11 removed, length 12 survives intact.
        assert_eq!(run_col(&[(0, 11)]), vec![0u8; h]);
        let top12 = run_col(&[(0, 12)]);
        assert!(top12[0..12].iter().all(|&v| v == 1));
        assert!(top12[12..h].iter().all(|&v| v == 0));

        // Bottom-touching runs: length 11 removed, length 12 survives intact.
        assert_eq!(run_col(&[(h - 11, h)]), vec![0u8; h]);
        let bot12 = run_col(&[(h - 12, h)]);
        assert!(bot12[0..(h - 12)].iter().all(|&v| v == 0));
        assert!(bot12[(h - 12)..h].iter().all(|&v| v == 1));

        // Interior runs: length 22 removed, length 23 survives intact.
        assert_eq!(run_col(&[(5, 5 + 22)]), vec![0u8; h]);
        let mid23 = run_col(&[(5, 5 + 23)]);
        assert!(mid23[0..5].iter().all(|&v| v == 0));
        assert!(mid23[5..(5 + 23)].iter().all(|&v| v == 1));
        assert!(mid23[(5 + 23)..h].iter().all(|&v| v == 0));

        // Full-column span survives even when column height < kernel_h.
        let short_full = vec![1u8; 10];
        assert_eq!(morph_open_vertical(&short_full, 1, 10, k), vec![1u8; 10]);
    }

    #[test]
    fn quantity_plus_candidate_selection_preserves_distance_priority_r2() {
        let vision = CookingVision::new().unwrap();
        let start_bgr = load_template_bgr_bytes(TPL_START_BTN_PNG).unwrap();

        let draw_custom_plus = |img: &mut BgrImage,
                                cx: i32,
                                cy: i32,
                                circle_bgr: [u8; 3],
                                cross_bgr: [u8; 3]| {
            for dy in -12i32..=12 {
                for dx in -12i32..=12 {
                    if f64::from(dx).hypot(f64::from(dy)) <= 12.0 {
                        let is_cross = (dx.abs() <= 2 && dy.abs() <= 6)
                            || (dy.abs() <= 2 && dx.abs() <= 6);
                        img.set_pixel(
                            (cx + dx) as u32,
                            (cy + dy) as u32,
                            if is_cross { cross_bgr } else { circle_bgr },
                        );
                    }
                }
            }
        };

        // Case A: First-scanned candidate is farther (dist=16.492) with higher contrast;
        // second candidate is closer (dist=16.000, diff=0.492 < 1.0) with lower contrast.
        // Python's `dist < best_dist || (|diff| < 1.0 && contrast > best_contrast)` picks the closer one!
        let mut img_a = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [42, 46, 52]).unwrap();
        paste_bgr(&mut img_a, &start_bgr, 1052, 647); // bcy = 668 -> expected = (986, 669)
        draw_custom_plus(&mut img_a, 970, 665, [245, 245, 245], [20, 20, 20]); // scanned 1st, dist=16.492, high contrast
        draw_custom_plus(&mut img_a, 1002, 669, [215, 215, 215], [110, 110, 110]); // scanned 2nd, dist=16.000, lower contrast
        let f_a = make_frame_from_bgr(&img_a);
        let v_a = FrameView::new(&f_a).unwrap();
        let hit_a = vision
            .detect_quantity_plus_button(&v_a, None)
            .expect("must detect plus candidate in Case A");
        assert_eq!(
            hit_a.click_point,
            RefPoint::new(1002, 669),
            "closer candidate (dist=16.000 vs 16.492) must win even with lower contrast"
        );

        // Case B: First-scanned candidate is closer (dist=15.524) with lower contrast;
        // second candidate is slightly farther (dist=16.000, diff=0.476 < 1.0) with higher contrast.
        // The `abs(dist - best_dist) < 1.0 && contrast > best_contrast` branch selects the higher-contrast one.
        let mut img_b = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [42, 46, 52]).unwrap();
        paste_bgr(&mut img_b, &start_bgr, 1052, 647);
        draw_custom_plus(&mut img_b, 971, 665, [215, 215, 215], [110, 110, 110]); // scanned 1st, dist=15.524, lower contrast
        draw_custom_plus(&mut img_b, 1002, 669, [245, 245, 245], [20, 20, 20]); // scanned 2nd, dist=16.000, high contrast
        let f_b = make_frame_from_bgr(&img_b);
        let v_b = FrameView::new(&f_b).unwrap();
        let hit_b = vision
            .detect_quantity_plus_button(&v_b, None)
            .expect("must detect plus candidate in Case B");
        assert_eq!(
            hit_b.click_point,
            RefPoint::new(1002, 669),
            "within <1.0 px of best_dist, strictly higher contrast must still win"
        );
    }

    #[test]
    fn quantity_slider_centroid_uses_ties_to_even_rounding_r3() {
        let vision = CookingVision::new().unwrap();
        let start_bgr = load_template_bgr_bytes(TPL_START_BTN_PNG).unwrap();
        let orange_bgr = [38u8, 162, 245];

        // Case 1: plus_cy = 669; orange 20x24 block at y=651..675 (rows 651..=674) has exact
        // centroid y = 662.5. Ties-to-even rounds 662.5 -> 662 -> dy = 7 > 6 -> REJECTED!
        let mut img_reject = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [42, 46, 52]).unwrap();
        paste_bgr(&mut img_reject, &start_bgr, 1052, 647);
        draw_quantity_plus(&mut img_reject, 986, 669, true);
        paint_rect(&mut img_reject, 801, 651, 821, 675, orange_bgr);
        let f_rej = make_frame_from_bgr(&img_reject);
        let v_rej = FrameView::new(&f_rej).unwrap();
        assert!(
            vision.detect_quantity_slider_knob(&v_rej, None, None).is_none(),
            "centroid y=662.5 must round ties-to-even to 662 (dy=7 > 6) and be rejected"
        );

        // Case 2: orange 20x24 block at x=801..821 (cx=810.5 -> 810 even), y=652..676 (cy=663.5 -> 664 even)
        // has dy = |664 - 669| = 5 <= 6 -> ACCEPTED with exact ties-to-even center (810, 664)!
        let mut img_accept = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [42, 46, 52]).unwrap();
        paste_bgr(&mut img_accept, &start_bgr, 1052, 647);
        draw_quantity_plus(&mut img_accept, 986, 669, true);
        paint_rect(&mut img_accept, 801, 652, 821, 676, orange_bgr);
        let f_acc = make_frame_from_bgr(&img_accept);
        let v_acc = FrameView::new(&f_acc).unwrap();
        let knob = vision
            .detect_quantity_slider_knob(&v_acc, None, None)
            .expect("centroid (810.5, 663.5) must round ties-to-even to (810, 664) and pass dy<=6");
        assert_eq!(knob.center, RefPoint::new(810, 664));
    }
}

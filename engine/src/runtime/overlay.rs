//! Cross-platform configuration, view-model, PMv2 DPI layout math, and premultiplied-alpha
//! helpers for the Windows native in-game overlay (`platform::win_overlay`).
//!
//! Safety & UX invariants (R1 / R2 / R4 / R6):
//! - `opacity_pct` is strictly validated fail-closed within `50..=95` (never silently clamped).
//! - Optional `toggle_vk` is strictly validated not to collide with `estop_vk` or `LogicalKey::ALL`.
//! - `OverlayViewModel::interactive_drag_allowed` is unconditionally `false` whenever
//!   `EnginePhase` is `Preflight`, `Running`, or `Stopping` (zero `Alt` tricks, zero mouse
//!   interception during active runs).
//! - When showing `TaskTelemetry::Cooking`, the scope badge locks to `"本次"` and `Expanded` mode
//!   renders a clean cooking summary card (never fishing hourly buckets).
//! - All computed overlay rectangles are clamped inside the nearest active monitor's `rcWork`.

use crate::game::LogicalKey;
use crate::runtime::{CookingLiveTelemetry, EnginePhase, EngineStatus, FishingLiveTelemetry, TaskTelemetry};
use crate::tasks::fishing::FishingDailyReport;
use serde::{Deserialize, Serialize};

/// Minimum allowed overlay opacity percentage (`50%`).
pub const MIN_OVERLAY_OPACITY_PCT: u8 = 50;
/// Maximum allowed overlay opacity percentage (`95%`).
pub const MAX_OVERLAY_OPACITY_PCT: u8 = 95;
/// Default overlay opacity percentage (`88%`).
pub const DEFAULT_OVERLAY_OPACITY_PCT: u8 = 88;
/// Default logical margin in `dp` from the anchor container edge for preset positions.
pub const DEFAULT_OVERLAY_MARGIN_DP: u32 = 16;

/// Compact single-pill logical dimensions (`dp`).
pub const COMPACT_DP_SIZE: [u32; 2] = [380, 58];
/// Expanded fishing daily-report card logical dimensions (`dp`).
pub const EXPANDED_FISHING_DP_SIZE: [u32; 2] = [436, 256];
/// Expanded fishing session-only card logical dimensions (`dp`).
pub const EXPANDED_FISHING_SESSION_DP_SIZE: [u32; 2] = [400, 174];
/// Expanded cooking summary card logical dimensions (`dp`).
pub const EXPANDED_COOKING_DP_SIZE: [u32; 2] = [380, 128];

/// Overlay layout density.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OverlayDisplayMode {
    #[default]
    Compact,
    Expanded,
}

/// Statistics scope displayed on the overlay for fishing runs (`Cooking` always locks to `Session`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OverlayScope {
    #[default]
    Today,
    Session,
}

/// Coordinate anchor reference for the overlay window.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OverlayAnchorMode {
    /// Anchor to the game window client area and auto-hide when the game is unfocused/minimized/closed.
    #[default]
    Game,
    /// Anchor to the desktop work area (`rcWork`).
    Desktop,
}

/// Preset or custom placement within the anchor bounds.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OverlayPosition {
    /// Default top-left avoids `BITE_SEARCH_ROI` and top-center game toasts.
    #[default]
    TopLeft,
    TopCenter,
    TopRight,
    BottomLeft,
    BottomCenter,
    BottomRight,
    Custom,
}

/// Validate `opacity_pct` fail-closed within `[50, 95]`.
pub fn validate_overlay_opacity_pct(value: u8) -> Result<(), String> {
    if !(MIN_OVERLAY_OPACITY_PCT..=MAX_OVERLAY_OPACITY_PCT).contains(&value) {
        return Err(format!(
            "overlay.opacity_pct must be between {MIN_OVERLAY_OPACITY_PCT} and {MAX_OVERLAY_OPACITY_PCT} (got {value})"
        ));
    }
    Ok(())
}

fn deserialize_opacity_pct<'de, D>(deserializer: D) -> Result<u8, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = u8::deserialize(deserializer)?;
    validate_overlay_opacity_pct(value).map_err(serde::de::Error::custom)?;
    Ok(value)
}

/// Validate optional `overlay.toggle_vk` against `estop_vk` and all 9 game `LogicalKey::ALL`
/// bindings (R1: hotkey toggle must never collide with emergency stop or game controls).
pub fn validate_overlay_toggle_vk(estop_vk: u32, toggle_vk: Option<u32>) -> Result<(), String> {
    let Some(vk) = toggle_vk else {
        return Ok(());
    };
    if vk == 0 || vk > 0xFF {
        return Err(format!(
            "overlay.toggle_vk must be a valid Win32 virtual-key code in 1..=255 (got {vk})"
        ));
    }
    if vk == estop_vk {
        return Err(format!(
            "overlay.toggle_vk (0x{vk:02X}) must not collide with estop_vk (0x{estop_vk:02X})"
        ));
    }
    for key in LogicalKey::ALL {
        if vk == u32::from(key.default_vk()) {
            return Err(format!(
                "overlay.toggle_vk (0x{vk:02X}) collides with game keybinding {key:?}"
            ));
        }
    }
    Ok(())
}

/// Persisted overlay configuration stored inside `AppConfig.overlay`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct OverlayConfig {
    pub enabled: bool,
    pub display_mode: OverlayDisplayMode,
    pub scope: OverlayScope,
    pub anchor_mode: OverlayAnchorMode,
    pub position: OverlayPosition,
    /// When `anchor_mode == Desktop`: virtual-screen physical pixel X.
    /// When `anchor_mode == Game`: logical `dp` X offset relative to `game_hwnd` client origin.
    pub custom_x: i32,
    /// When `anchor_mode == Desktop`: virtual-screen physical pixel Y.
    /// When `anchor_mode == Game`: logical `dp` Y offset relative to `game_hwnd` client origin.
    pub custom_y: i32,
    #[serde(deserialize_with = "deserialize_opacity_pct")]
    pub opacity_pct: u8,
    /// Fail-closed `WDA_EXCLUDEFROMCAPTURE` when `true` (default). Users watching through
    /// DesktopTwin viewer or OBS desktop capture can safely disable this because `WgcSdrCapturer`
    /// captures `game_hwnd` via window-scoped `CreateForWindow`.
    pub anti_capture: bool,
    /// Optional Win32 virtual-key code for `RegisterHotKey(..., MOD_NOREPEAT, vk)` toggling
    /// `Compact <-> Expanded` during active runs without unlocking the 3D cursor.
    pub toggle_vk: Option<u32>,
}

impl Default for OverlayConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            display_mode: OverlayDisplayMode::Compact,
            scope: OverlayScope::Today,
            anchor_mode: OverlayAnchorMode::Game,
            position: OverlayPosition::TopLeft,
            custom_x: 24,
            custom_y: 24,
            opacity_pct: DEFAULT_OVERLAY_OPACITY_PCT,
            anti_capture: true,
            toggle_vk: None,
        }
    }
}

/// Physical-pixel rectangle (`left < right`, `top < bottom`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RectI32 {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

impl RectI32 {
    pub const fn new(left: i32, top: i32, right: i32, bottom: i32) -> Self {
        Self {
            left,
            top,
            right,
            bottom,
        }
    }

    pub const fn from_xywh(x: i32, y: i32, w: i32, h: i32) -> Self {
        Self {
            left: x,
            top: y,
            right: x.saturating_add(w),
            bottom: y.saturating_add(h),
        }
    }

    pub const fn width(self) -> i32 {
        let d = self.right.saturating_sub(self.left);
        if d > 0 { d } else { 0 }
    }

    pub const fn height(self) -> i32 {
        let d = self.bottom.saturating_sub(self.top);
        if d > 0 { d } else { 0 }
    }
}

/// Scale logical `dp` units to physical pixels under PMv2 `dpi` (`96` = 100%, `120` = 125%, `144` = 150%).
pub fn scale_dp_to_px(dp: u32, dpi: u32) -> i32 {
    let eff_dpi = dpi.max(96) as f64;
    ((dp as f64) * eff_dpi / 96.0).round().max(1.0) as i32
}

/// Convert a signed `dp` offset to physical pixels under PMv2 `dpi`.
pub fn scale_dp_offset_to_px(dp: i32, dpi: u32) -> i32 {
    let eff_dpi = dpi.max(96) as f64;
    ((dp as f64) * eff_dpi / 96.0).round() as i32
}

/// Convert a physical-pixel offset back to logical `dp` under PMv2 `dpi` (used after idle drag).
pub fn px_offset_to_dp(px: i32, dpi: u32) -> i32 {
    let eff_dpi = dpi.max(96) as f64;
    ((px as f64) * 96.0 / eff_dpi).round() as i32
}

/// Inverse of [`compute_overlay_rect`]'s `Custom` branch: convert a dragged window's top-left
/// physical-pixel origin `(win_left, win_top)` back into persisted `(custom_x, custom_y)` values.
///
/// - `Game` anchor mode: logical `dp` offset relative to `game_client.unwrap_or(monitor_work)`.
/// - `Desktop` anchor mode: virtual-screen physical pixel coordinates `(win_left, win_top)`.
pub fn drag_window_origin_to_custom_coords(
    anchor_mode: OverlayAnchorMode,
    win_left: i32,
    win_top: i32,
    dpi: u32,
    game_client: Option<RectI32>,
    monitor_work: RectI32,
) -> (i32, i32) {
    match anchor_mode {
        OverlayAnchorMode::Game => {
            let anchor = game_client.unwrap_or(monitor_work);
            (
                px_offset_to_dp(win_left - anchor.left, dpi),
                px_offset_to_dp(win_top - anchor.top, dpi),
            )
        }
        OverlayAnchorMode::Desktop => (win_left, win_top),
    }
}

/// Choose the probe rectangle passed to `MonitorFromRect(..., MONITOR_DEFAULTTONEAREST)` to
/// resolve the target monitor's `rcWork`.
///
/// When `anchor_mode == Desktop` and `position == Custom`, probes at `(cfg.custom_x, cfg.custom_y)`
/// so secondary-monitor custom coordinates stay on their intended display instead of being
/// clamped back to the primary monitor where the HWND was initially created.
pub fn select_monitor_probe_rect(
    cfg: &OverlayConfig,
    game_client: Option<RectI32>,
    fallback_win_rect: RectI32,
) -> RectI32 {
    if let Some(gc) = game_client {
        return gc;
    }
    if cfg.anchor_mode == OverlayAnchorMode::Desktop && cfg.position == OverlayPosition::Custom {
        return RectI32::from_xywh(cfg.custom_x, cfg.custom_y, 1, 1);
    }
    fallback_win_rect
}

/// Compute the final physical-pixel overlay rectangle for `cfg` and `dp_size`, clamped strictly
/// inside `monitor_work` (`rcWork` of the nearest active monitor).
pub fn compute_overlay_rect(
    cfg: &OverlayConfig,
    dp_size: [u32; 2],
    dpi: u32,
    game_client: Option<RectI32>,
    monitor_work: RectI32,
) -> RectI32 {
    let w = scale_dp_to_px(dp_size[0], dpi).min(monitor_work.width().max(1));
    let h = scale_dp_to_px(dp_size[1], dpi).min(monitor_work.height().max(1));
    let margin = scale_dp_to_px(DEFAULT_OVERLAY_MARGIN_DP, dpi);

    let anchor = match cfg.anchor_mode {
        OverlayAnchorMode::Game => game_client.unwrap_or(monitor_work),
        OverlayAnchorMode::Desktop => monitor_work,
    };

    let (raw_x, raw_y) = match cfg.position {
        OverlayPosition::TopLeft => (anchor.left + margin, anchor.top + margin),
        OverlayPosition::TopCenter => (
            anchor.left + (anchor.width() - w) / 2,
            anchor.top + margin,
        ),
        OverlayPosition::TopRight => (anchor.right - w - margin, anchor.top + margin),
        OverlayPosition::BottomLeft => (anchor.left + margin, anchor.bottom - h - margin),
        OverlayPosition::BottomCenter => (
            anchor.left + (anchor.width() - w) / 2,
            anchor.bottom - h - margin,
        ),
        OverlayPosition::BottomRight => (anchor.right - w - margin, anchor.bottom - h - margin),
        OverlayPosition::Custom => match cfg.anchor_mode {
            OverlayAnchorMode::Game => (
                anchor.left + scale_dp_offset_to_px(cfg.custom_x, dpi),
                anchor.top + scale_dp_offset_to_px(cfg.custom_y, dpi),
            ),
            OverlayAnchorMode::Desktop => (cfg.custom_x, cfg.custom_y),
        },
    };

    let max_x = monitor_work.right.saturating_sub(w).max(monitor_work.left);
    let max_y = monitor_work.bottom.saturating_sub(h).max(monitor_work.top);
    let clamped_x = raw_x.clamp(monitor_work.left, max_x);
    let clamped_y = raw_y.clamp(monitor_work.top, max_y);

    RectI32::from_xywh(clamped_x, clamped_y, w, h)
}

/// Key-value or hourly text row rendered inside `Expanded` overlay mode.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OverlayDetailRow {
    pub left: String,
    pub right: String,
    pub highlight: bool,
}

/// Platform-independent view-model consumed by the Win32 Direct2D/GDI renderer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OverlayViewModel {
    pub visible: bool,
    /// Strictly `true` ONLY during explicit `Idle`/`Stopped` preview mode; unconditionally `false`
    /// while `EnginePhase` is `Preflight`, `Running`, or `Stopping` (R1).
    pub interactive_drag_allowed: bool,
    pub mode: OverlayDisplayMode,
    pub dp_size: [u32; 2],
    pub title: String,
    pub scope_badge: String,
    pub phase_badge: String,
    pub danger: bool,
    pub headline: String,
    pub subline: String,
    pub detail_rows: Vec<OverlayDetailRow>,
    pub opacity_alpha: u8,
}

fn format_mm_ss(total_secs: u64) -> String {
    let h = total_secs / 3600;
    let m = (total_secs % 3600) / 60;
    let s = total_secs % 60;
    if h > 0 {
        format!("{h}:{m:02}:{s:02}")
    } else {
        format!("{m:02}:{s:02}")
    }
}

fn fishing_phase_zh(phase: &str) -> &'static str {
    match phase {
        "patrol" => "巡逻",
        "approach" => "靠近",
        "aim" => "瞄准",
        "wait_bite" => "等咬钩",
        "reel" => "拉线",
        "auto_eat" => "进食",
        "sidestep" => "侧移",
        "turnaround" => "掉头",
        _ => "运行",
    }
}

fn cooking_phase_zh(phase: &str) -> &'static str {
    match phase {
        "preflight" => "预检",
        "menu" => "菜单",
        "fire" => "开火",
        "cutscene" => "过场",
        _ => "做菜",
    }
}

/// Build the platform-independent [`OverlayViewModel`] from current engine state, daily report,
/// config, and optional `display_mode` hotkey override.
pub fn build_overlay_view_model(
    cfg: &OverlayConfig,
    status: &EngineStatus,
    daily_report: Option<&FishingDailyReport>,
    preview_active: bool,
    hotkey_mode_override: Option<OverlayDisplayMode>,
) -> OverlayViewModel {
    let is_active_engine = matches!(
        status.phase,
        EnginePhase::Preflight | EnginePhase::Running { .. } | EnginePhase::Stopping
    );
    let interactive_drag_allowed = preview_active && !is_active_engine;
    let mode = hotkey_mode_override.unwrap_or(cfg.display_mode);
    let opacity_alpha = ((u16::from(cfg.opacity_pct.clamp(MIN_OVERLAY_OPACITY_PCT, MAX_OVERLAY_OPACITY_PCT)) * 255 + 50) / 100) as u8;

    if !cfg.enabled && !preview_active {
        return OverlayViewModel {
            visible: false,
            interactive_drag_allowed: false,
            mode,
            dp_size: COMPACT_DP_SIZE,
            title: String::new(),
            scope_badge: String::new(),
            phase_badge: String::new(),
            danger: false,
            headline: String::new(),
            subline: String::new(),
            detail_rows: Vec::new(),
            opacity_alpha,
        };
    }

    let visible = preview_active || is_active_engine;
    if !visible {
        return OverlayViewModel {
            visible: false,
            interactive_drag_allowed: false,
            mode,
            dp_size: COMPACT_DP_SIZE,
            title: String::new(),
            scope_badge: String::new(),
            phase_badge: String::new(),
            danger: false,
            headline: String::new(),
            subline: String::new(),
            detail_rows: Vec::new(),
            opacity_alpha,
        };
    }

    if matches!(status.phase, EnginePhase::Preflight) {
        return OverlayViewModel {
            visible: true,
            interactive_drag_allowed: false,
            mode: OverlayDisplayMode::Compact,
            dp_size: COMPACT_DP_SIZE,
            title: "petit-kit".into(),
            scope_badge: "预检".into(),
            phase_badge: "准备中".into(),
            danger: false,
            headline: "正在预检并准备采集…".into(),
            subline: "切回游戏窗口后自动开始".into(),
            detail_rows: Vec::new(),
            opacity_alpha,
        };
    }

    match status.telemetry.as_ref() {
        Some(TaskTelemetry::Cooking(cook)) => build_cooking_view_model(
            cook,
            mode,
            interactive_drag_allowed,
            opacity_alpha,
            preview_active,
        ),
        Some(TaskTelemetry::Fishing(fish)) => build_fishing_view_model(
            Some(fish),
            daily_report,
            cfg.scope,
            mode,
            is_active_engine,
            interactive_drag_allowed,
            opacity_alpha,
            preview_active,
        ),
        None => {
            let is_cooking_task = matches!(
                &status.phase,
                EnginePhase::Running { task_name, .. } if task_name == "cooking"
            );
            if is_cooking_task {
                let placeholder = CookingLiveTelemetry {
                    phase: "preflight".into(),
                    detail: "等待首帧做菜状态".into(),
                    rounds_completed: 0,
                    max_rounds: 0,
                    hq_confirmed: 0,
                    elapsed_secs: 0,
                    rounds_per_hour: 0.0,
                };
                build_cooking_view_model(
                    &placeholder,
                    mode,
                    interactive_drag_allowed,
                    opacity_alpha,
                    preview_active,
                )
            } else {
                build_fishing_view_model(
                    None,
                    daily_report,
                    cfg.scope,
                    mode,
                    is_active_engine,
                    interactive_drag_allowed,
                    opacity_alpha,
                    preview_active,
                )
            }
        }
    }
}

fn build_cooking_view_model(
    cook: &CookingLiveTelemetry,
    mode: OverlayDisplayMode,
    interactive_drag_allowed: bool,
    opacity_alpha: u8,
    preview_active: bool,
) -> OverlayViewModel {
    // Cooking has no daily ledger: ALWAYS lock scope badge to "本次" and never show fishing rows.
    let round_str = if cook.max_rounds > 0 {
        format!("{}/{} 轮", cook.rounds_completed, cook.max_rounds)
    } else {
        format!("{} 轮", cook.rounds_completed)
    };
    let headline = format!(
        "{round_str} · {:.1} 轮/h{}",
        cook.rounds_per_hour,
        if cook.hq_confirmed > 0 {
            format!(" · 高品质确认 {}", cook.hq_confirmed)
        } else {
            String::new()
        }
    );
    let subline = if preview_active {
        format!("{} · 拖拽预览位置", cook.detail)
    } else {
        format!("{} · 已运行 {}", cook.detail, format_mm_ss(cook.elapsed_secs))
    };

    let (dp_size, detail_rows) = if mode == OverlayDisplayMode::Expanded {
        (
            EXPANDED_COOKING_DP_SIZE,
            vec![
                OverlayDetailRow {
                    left: "已完成轮次".into(),
                    right: round_str,
                    highlight: false,
                },
                OverlayDetailRow {
                    left: "平均效率 / 高品质确认".into(),
                    right: format!("{:.1} 轮/h · {} 次", cook.rounds_per_hour, cook.hq_confirmed),
                    highlight: false,
                },
                OverlayDetailRow {
                    left: "运行时长".into(),
                    right: format_mm_ss(cook.elapsed_secs),
                    highlight: false,
                },
            ],
        )
    } else {
        (COMPACT_DP_SIZE, Vec::new())
    };

    OverlayViewModel {
        visible: true,
        interactive_drag_allowed,
        mode,
        dp_size,
        title: "自动做菜".into(),
        scope_badge: "本次".into(),
        phase_badge: cooking_phase_zh(&cook.phase).into(),
        danger: false,
        headline,
        subline,
        detail_rows,
        opacity_alpha,
    }
}

#[allow(clippy::too_many_arguments)]
fn build_fishing_view_model(
    live: Option<&FishingLiveTelemetry>,
    daily: Option<&FishingDailyReport>,
    scope: OverlayScope,
    mode: OverlayDisplayMode,
    is_active_engine: bool,
    interactive_drag_allowed: bool,
    opacity_alpha: u8,
    preview_active: bool,
) -> OverlayViewModel {
    let title = match live.map(|l| l.mode.as_str()) {
        Some("coastal") => "海钓",
        Some("pond") => "池塘钓鱼",
        _ => "钓鱼日报",
    }
    .to_string();

    let use_today = scope == OverlayScope::Today && daily.is_some();
    let scope_badge = if use_today { "今日" } else { "本次" }.to_string();

    let danger = is_active_engine && live.is_some_and(|l| l.danger);
    let phase_badge = if preview_active && !is_active_engine {
        "拖拽定位".to_string()
    } else if let Some(l) = live {
        if danger {
            format!("{}·红线", fishing_phase_zh(&l.phase))
        } else {
            fishing_phase_zh(&l.phase).to_string()
        }
    } else {
        "空闲".to_string()
    };

    let (headline, subline) = if use_today {
        let d = daily.expect("checked is_some");
        let h = format!(
            "钓获 {} · 金影 {} · {:.1}/h · 命中 {:.0}%",
            d.stats.catches, d.stats.gold_shadow_catches, d.catches_per_hour, d.catch_rate_pct
        );
        let s = if let Some(l) = live {
            format!(
                "{} · 本次 {} 条 · {}",
                l.detail,
                l.stats.catches,
                format_mm_ss(l.elapsed_secs)
            )
        } else if preview_active {
            format!(
                "06:00 日切 ({}) · 左键拖动可调整位置",
                d.game_day
            )
        } else {
            format!(
                "池塘 {} / 海钓 {} · 有效 {}",
                d.pond_catches,
                d.coastal_catches,
                format_mm_ss(d.active_secs)
            )
        };
        (h, s)
    } else if let Some(l) = live {
        let h = format!(
            "钓获 {} · 金影 {} · {:.1}/h · 命中 {:.0}%",
            l.stats.catches, l.stats.gold_shadow_catches, l.catches_per_hour, l.catch_rate_pct
        );
        let s = format!("{} · 已运行 {}", l.detail, format_mm_ss(l.elapsed_secs));
        (h, s)
    } else {
        (
            "钓获 0 · 金影 0 · 0.0/h · 命中 0%".into(),
            if preview_active {
                "悬浮窗预览 · 左键拖动可调整位置".into()
            } else {
                "等待钓鱼统计数据".into()
            },
        )
    };

    let (dp_size, detail_rows) = if mode == OverlayDisplayMode::Expanded {
        let mut rows = Vec::new();
        if scope == OverlayScope::Session {
            if let Some(f) = live {
                rows.push(OverlayDetailRow {
                    left: "本次钓获 / 抛竿".into(),
                    right: format!(
                        "{} 条 / {} 竿 ({:.0}%)",
                        f.stats.catches, f.stats.casts, f.catch_rate_pct
                    ),
                    highlight: true,
                });
                rows.push(OverlayDetailRow {
                    left: "金影 / 新图鉴".into(),
                    right: format!(
                        "金影 {} · 新图鉴 {}",
                        f.stats.gold_shadow_catches, f.stats.new_catches
                    ),
                    highlight: false,
                });
                rows.push(OverlayDetailRow {
                    left: "脱钩 / 取消 / 超时".into(),
                    right: format!(
                        "{} / {} / {}",
                        f.stats.escaped, f.stats.cancelled, f.stats.timed_out
                    ),
                    highlight: false,
                });
                rows.push(OverlayDetailRow {
                    left: "红线松手 / 自动进食".into(),
                    right: format!(
                        "红线 {} · 进食 {}",
                        f.stats.red_line_releases, f.stats.auto_eats
                    ),
                    highlight: false,
                });
                rows.push(OverlayDetailRow {
                    left: "本次时长 / 效率".into(),
                    right: format!(
                        "{} · {:.1} 条/h",
                        format_mm_ss(f.elapsed_secs),
                        f.catches_per_hour
                    ),
                    highlight: false,
                });
            } else {
                rows.push(OverlayDetailRow {
                    left: "统计口径".into(),
                    right: "本次会话实时计数（暂无数据）".into(),
                    highlight: false,
                });
            }
            (EXPANDED_FISHING_SESSION_DP_SIZE, rows)
        } else if let Some(d) = daily {
            rows.push(OverlayDetailRow {
                left: format!("今日 {} ({} 场)", d.game_day, d.sessions),
                right: format!(
                    "池塘 {} / 海钓 {} · 进食 {} · 红线 {}",
                    d.pond_catches, d.coastal_catches, d.stats.auto_eats, d.stats.red_line_releases
                ),
                highlight: false,
            });
            let prev_rate = d
                .previous_hour_per_hour
                .map(|r| format!("{r:.1}/h"))
                .unwrap_or_else(|| "--".into());
            let cur_est = d
                .current_hour_estimated_per_hour
                .map(|r| format!("{r:.1}/h"))
                .unwrap_or_else(|| "--".into());
            rows.push(OverlayDetailRow {
                left: format!("上小时 {:02}:00  {}条 ({prev_rate})", d.previous_hour, d.previous_hour_catches),
                right: format!("本小时 {:02}:00  {}条 (预估 {cur_est})", d.current_hour, d.current_hour_catches),
                highlight: false,
            });
            let start = d.hourly_slots.len().saturating_sub(6);
            for slot in &d.hourly_slots[start..] {
                let rate = slot
                    .catches_per_hour
                    .map(|r| format!("{r:.0}/h"))
                    .unwrap_or_else(|| "--".into());
                rows.push(OverlayDetailRow {
                    left: format!(
                        "{}{}",
                        slot.label,
                        if slot.is_current_hour { " (当前)" } else { "" }
                    ),
                    right: format!(
                        "{} 条 · 金影 {} · {rate}",
                        slot.catches, slot.gold_shadow_catches
                    ),
                    highlight: slot.is_current_hour,
                });
            }
            if d.hourly_slots.is_empty() {
                rows.push(OverlayDetailRow {
                    left: "分时段记录".into(),
                    right: "今日暂无分时段数据".into(),
                    highlight: false,
                });
            }
            (EXPANDED_FISHING_DP_SIZE, rows)
        } else {
            rows.push(OverlayDetailRow {
                left: "统计口径".into(),
                right: "今日暂无钓鱼日报数据".into(),
                highlight: false,
            });
            (EXPANDED_FISHING_DP_SIZE, rows)
        }
    } else {
        (COMPACT_DP_SIZE, Vec::new())
    };

    OverlayViewModel {
        visible: true,
        interactive_drag_allowed,
        mode,
        dp_size,
        title,
        scope_badge,
        phase_badge,
        danger,
        headline,
        subline,
        detail_rows,
        opacity_alpha,
    }
}

/// Premultiplied-alpha fixup for 32-bit BGRA DIB buffers produced by GDI fallback rendering (R6).
///
/// Classic GDI (`DrawTextW`, `FillRect`, `RoundRect`) writes `Alpha = 0` into 32bpp DIBs, which
/// causes `UpdateLayeredWindow(..., ULW_ALPHA)` (`AC_SRC_ALPHA`) to render transparent holes.
/// Filling the card with a sentinel `A = 0` background (`bg_bgr`), drawing opaque GDI text/shapes,
/// and running this pass assigns crisp opaque alpha (`255` for drawn foreground/text pixels and
/// `card_alpha` for the card background) and premultiplies `(B, G, R)` by `A / 255`.
pub fn fixup_gdi_premultiplied_bgra(
    pixels_bgra: &mut [u8],
    bg_bgr: [u8; 3],
    card_alpha: u8,
) {
    for px in pixels_bgra.chunks_exact_mut(4) {
        let is_bg = px[0] == bg_bgr[0] && px[1] == bg_bgr[1] && px[2] == bg_bgr[2];
        let a = if is_bg { card_alpha } else { 255u8 };
        let a16 = u16::from(a);
        px[0] = ((u16::from(px[0]) * a16 + 127) / 255) as u8;
        px[1] = ((u16::from(px[1]) * a16 + 127) / 255) as u8;
        px[2] = ((u16::from(px[2]) * a16 + 127) / 255) as u8;
        px[3] = a;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tasks::fishing::{FishingSessionStats, HourlySlotReport};

    fn sample_daily_report() -> FishingDailyReport {
        FishingDailyReport {
            game_day: "2027-01-01".into(),
            reset_hour: 6,
            sessions: 2,
            pond_catches: 12,
            coastal_catches: 4,
            stats: FishingSessionStats {
                casts: 20,
                catches: 16,
                new_catches: 1,
                gold_shadow_catches: 3,
                escaped: 2,
                cancelled: 1,
                timed_out: 1,
                red_line_releases: 5,
                dialogues_dismissed: 1,
                auto_eats: 2,
                ..FishingSessionStats::default()
            },
            active_secs: 1800,
            catches_per_hour: 32.0,
            catch_rate_pct: 80.0,
            current_hour: 1,
            current_hour_catches: 2,
            current_hour_active_secs: 45,
            current_hour_estimated_per_hour: None,
            previous_hour: 0,
            previous_hour_catches: 8,
            previous_hour_active_secs: 900,
            previous_hour_per_hour: Some(32.0),
            hourly_slots: vec![
                HourlySlotReport {
                    hour: 23,
                    label: "23:00".into(),
                    catches: 6,
                    casts: 8,
                    gold_shadow_catches: 1,
                    auto_eats: 1,
                    active_secs: 855,
                    catches_per_hour: Some(25.3),
                    is_current_hour: false,
                },
                HourlySlotReport {
                    hour: 1,
                    label: "01:00".into(),
                    catches: 2,
                    casts: 3,
                    gold_shadow_catches: 1,
                    auto_eats: 0,
                    active_secs: 45,
                    catches_per_hour: None,
                    is_current_hour: true,
                },
            ],
        }
    }

    #[test]
    fn overlay_config_validates_opacity_and_toggle_vk_fail_closed() {
        assert!(serde_json::from_str::<OverlayConfig>(r#"{"opacity_pct": 50}"#).is_ok());
        assert!(serde_json::from_str::<OverlayConfig>(r#"{"opacity_pct": 95}"#).is_ok());
        assert!(serde_json::from_str::<OverlayConfig>(r#"{"opacity_pct": 49}"#).is_err());
        assert!(serde_json::from_str::<OverlayConfig>(r#"{"opacity_pct": 96}"#).is_err());
        assert!(serde_json::from_str::<OverlayConfig>(r#"{"unknown_field": 1}"#).is_err());

        // Toggle hotkey must not collide with estop_vk (F10 = 0x79) or any LogicalKey::ALL.
        assert!(validate_overlay_toggle_vk(0x79, None).is_ok());
        assert!(validate_overlay_toggle_vk(0x79, Some(0x78)).is_ok()); // F9 OK
        assert!(validate_overlay_toggle_vk(0x79, Some(0x79)).is_err()); // collides with estop
        assert!(validate_overlay_toggle_vk(0x79, Some(0x57)).is_err()); // collides with W
        assert!(validate_overlay_toggle_vk(0x79, Some(0x1B)).is_err()); // collides with Esc
        assert!(validate_overlay_toggle_vk(0x79, Some(0x5A)).is_err()); // collides with Z
        assert!(validate_overlay_toggle_vk(0x79, Some(0)).is_err());
    }

    #[test]
    fn view_model_locks_cooking_scope_and_disables_drag_during_active_phases() {
        let mut cfg = OverlayConfig::default();
        cfg.scope = OverlayScope::Today;
        cfg.display_mode = OverlayDisplayMode::Expanded;
        let report = sample_daily_report();

        let cook_status = EngineStatus {
            phase: EnginePhase::Running {
                run_id: 1,
                task_name: "cooking".into(),
                phase_label: "cooking_cutscene".into(),
                started_ms: 1000,
            },
            estop_vk: 0x79,
            freeze_threshold_ms: 1500,
            telemetry: Some(TaskTelemetry::Cooking(CookingLiveTelemetry {
                phase: "cutscene".into(),
                detail: "跳过过场".into(),
                rounds_completed: 4,
                max_rounds: 20,
                hq_confirmed: 1,
                elapsed_secs: 120,
                rounds_per_hour: 120.0,
            })),
        };

        // Even with preview_active = true, active Running phase MUST keep interactive_drag_allowed = false!
        let vm = build_overlay_view_model(&cfg, &cook_status, Some(&report), true, None);
        assert!(vm.visible);
        assert!(!vm.interactive_drag_allowed, "R1: drag MUST be disabled while Running");
        assert_eq!(vm.scope_badge, "本次", "Cooking must lock scope badge to 本次");
        assert!(
            !vm.detail_rows.iter().any(|r| r.left.contains("23:00") || r.left.contains("01:00")),
            "Cooking expanded card must never render fishing hourly buckets"
        );

        // Preflight and Stopping also strictly forbid drag interaction.
        for active_phase in [EnginePhase::Preflight, EnginePhase::Stopping] {
            let st = EngineStatus {
                phase: active_phase,
                estop_vk: 0x79,
                freeze_threshold_ms: 1500,
                telemetry: None,
            };
            let vm_active = build_overlay_view_model(&cfg, &st, Some(&report), true, None);
            assert!(!vm_active.interactive_drag_allowed);
        }

        // Idle preview allows drag and renders fishing daily report cleanly.
        let idle_status = EngineStatus {
            phase: EnginePhase::Idle,
            estop_vk: 0x79,
            freeze_threshold_ms: 1500,
            telemetry: None,
        };
        let vm_preview = build_overlay_view_model(&cfg, &idle_status, Some(&report), true, None);
        assert!(vm_preview.visible);
        assert!(vm_preview.interactive_drag_allowed);
        assert_eq!(vm_preview.scope_badge, "今日");
        assert!(vm_preview.detail_rows.iter().any(|r| r.left.contains("23:00")));
        assert!(vm_preview.detail_rows.iter().any(|r| r.left.contains("01:00")));
    }

    #[test]
    fn compute_overlay_rect_handles_six_presets_dpi_scaling_and_rc_work_clamp() {
        let monitor = RectI32::new(0, 0, 1920, 1040);
        let game = RectI32::new(100, 50, 1380, 770);

        // Verify DPI scaling at 100% (96), 125% (120), 150% (144).
        assert_eq!(scale_dp_to_px(380, 96), 380);
        assert_eq!(scale_dp_to_px(380, 120), 475);
        assert_eq!(scale_dp_to_px(380, 144), 570);

        for preset in [
            OverlayPosition::TopLeft,
            OverlayPosition::TopCenter,
            OverlayPosition::TopRight,
            OverlayPosition::BottomLeft,
            OverlayPosition::BottomCenter,
            OverlayPosition::BottomRight,
        ] {
            let mut cfg = OverlayConfig::default();
            cfg.position = preset;
            let r = compute_overlay_rect(&cfg, COMPACT_DP_SIZE, 120, Some(game), monitor);
            assert_eq!(r.width(), 475);
            assert!(r.left >= monitor.left && r.right <= monitor.right);
            assert!(r.top >= monitor.top && r.bottom <= monitor.bottom);
        }

        // Unplugged secondary monitor custom coordinate (e.g. x=5000, y=-400) clamps inside rcWork!
        let mut custom = OverlayConfig::default();
        custom.anchor_mode = OverlayAnchorMode::Desktop;
        custom.position = OverlayPosition::Custom;
        custom.custom_x = 5000;
        custom.custom_y = -400;
        let clamped = compute_overlay_rect(&custom, COMPACT_DP_SIZE, 96, None, monitor);
        assert_eq!(clamped.right, monitor.right);
        assert_eq!(clamped.top, monitor.top);
    }

    #[test]
    fn gdi_premultiplied_bgra_fixup_prevents_zero_alpha_holes() {
        let bg = [0x1E, 0x1A, 0x18];
        // Pixel 0: background (GDI left alpha=0); Pixel 1: white text (GDI left alpha=0).
        let mut buf = vec![bg[0], bg[1], bg[2], 0, 255, 255, 255, 0];
        fixup_gdi_premultiplied_bgra(&mut buf, bg, 224);
        assert_eq!(buf[3], 224, "card background must get non-zero alpha");
        assert_eq!(&buf[4..8], &[255, 255, 255, 255], "text pixel must be fully opaque");
    }

    #[test]
    fn drag_origin_roundtrip_at_125_dpi_and_secondary_monitor_probe() {
        let sec_monitor = RectI32::new(1920, 0, 3840, 1040);
        let dpi = 120; // Stage 0 125% DPI

        // 1. Game anchor with NO game window open: fallback anchor is `monitor_work`, and drag
        // roundtrips cleanly in dp without 1.25x jump or monitor-origin shift.
        let (cx, cy) = drag_window_origin_to_custom_coords(
            OverlayAnchorMode::Game,
            2045, // 1920 + 125 px = +100 dp at 125% DPI
            100,  // 0 + 100 px = +80 dp at 125% DPI
            dpi,
            None,
            sec_monitor,
        );
        assert_eq!((cx, cy), (100, 80));
        let mut cfg = OverlayConfig::default();
        cfg.anchor_mode = OverlayAnchorMode::Game;
        cfg.position = OverlayPosition::Custom;
        cfg.custom_x = cx;
        cfg.custom_y = cy;
        let placed = compute_overlay_rect(&cfg, COMPACT_DP_SIZE, dpi, None, sec_monitor);
        assert_eq!((placed.left, placed.top), (2045, 100));

        // 2. Desktop + Custom on secondary monitor probes `(custom_x, custom_y)` rather than (0, 0).
        let mut desk = OverlayConfig::default();
        desk.anchor_mode = OverlayAnchorMode::Desktop;
        desk.position = OverlayPosition::Custom;
        desk.custom_x = 2200;
        desk.custom_y = 120;
        let probe = select_monitor_probe_rect(&desk, None, RectI32::new(0, 0, 380, 58));
        assert_eq!(probe, RectI32::from_xywh(2200, 120, 1, 1));
        let desk_rect = compute_overlay_rect(&desk, COMPACT_DP_SIZE, 96, None, sec_monitor);
        assert_eq!((desk_rect.left, desk_rect.top), (2200, 120));
    }

    #[test]
    fn cooking_running_placeholder_and_fishing_session_scope_expanded_rows() {
        let mut cfg = OverlayConfig::default();
        cfg.display_mode = OverlayDisplayMode::Expanded;
        cfg.scope = OverlayScope::Session;
        let report = sample_daily_report();

        // Cooking Running before first telemetry frame -> cooking placeholder, zero fishing rows.
        let cooking_boot = EngineStatus {
            phase: EnginePhase::Running {
                run_id: 2,
                task_name: "cooking".into(),
                phase_label: "preflight".into(),
                started_ms: 0,
            },
            estop_vk: 0x79,
            freeze_threshold_ms: 1500,
            telemetry: None,
        };
        let vm_cook = build_overlay_view_model(&cfg, &cooking_boot, Some(&report), false, None);
        assert_eq!(vm_cook.title, "自动做菜");
        assert_eq!(vm_cook.scope_badge, "本次");
        assert!(vm_cook.detail_rows.iter().all(|r| !r.left.contains("23:00")));

        // Fishing Expanded with Session scope renders session stats instead of daily hourly table.
        let fish_running = EngineStatus {
            phase: EnginePhase::Running {
                run_id: 3,
                task_name: "pond_fishing".into(),
                phase_label: "patrol".into(),
                started_ms: 0,
            },
            estop_vk: 0x79,
            freeze_threshold_ms: 1500,
            telemetry: Some(TaskTelemetry::Fishing(FishingLiveTelemetry {
                mode: "pond".into(),
                phase: "reel".into(),
                danger: false,
                progress: Some(0.5),
                detail: "持续拉线".into(),
                stats: FishingSessionStats {
                    casts: 5,
                    catches: 4,
                    new_catches: 1,
                    gold_shadow_catches: 2,
                    escaped: 1,
                    cancelled: 0,
                    timed_out: 0,
                    red_line_releases: 3,
                    dialogues_dismissed: 1,
                    auto_eats: 1,
                    ..FishingSessionStats::default()
                },
                elapsed_secs: 300,
                catches_per_hour: 48.0,
                catch_rate_pct: 80.0,
                last_catch_ms: None,
            })),
        };
        let vm_session = build_overlay_view_model(&cfg, &fish_running, Some(&report), false, None);
        assert_eq!(vm_session.scope_badge, "本次");
        assert!(vm_session.detail_rows.iter().any(|r| r.left.contains("本次钓获")));
        assert!(vm_session.detail_rows.iter().all(|r| !r.left.contains("23:00")));
    }
}

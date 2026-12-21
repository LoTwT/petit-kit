//! Unified `contour_2d` wooden-pier obstacle bypass policy (Stage 2 PR-8b).
//!
//! Implements [`CoastalContourObstaclePolicy`] without 3-DOF SIFT pose estimation or any external
//! vision libraries (User Decision Q1): merges `coastal_seg` class 2 (`wooden_pier`) directly into
//! the quarter-resolution blocked mask before `distance_transform_l2_5x5` so the equidistant
//! shoreline contour smoothly curves inland around the pier and returns to the shore afterward.
//!
//! ## Core Safeguards
//! - **Full-Resolution 8-CC Filtering, Per-Component Gating & Conservative 1/4-Res Projection**:
//!   - Runs full-resolution 8-connected component filtering (`connected_components_8` on
//!     `seg.pier_mask`, enforcing `area >= max(4000, min_component_small_cells * cell_area_full)`)
//!     WITHOUT falling back to raw noise pixels when all components are rejected, avoiding
//!     boundary loss from 4× nearest-neighbor downsampling.
//!   - Runs [`analyze_pier_obstacle`] and `pier_bottom_y` / `pier_top_y` geometry gating
//!     independently per surviving full-resolution component so disconnected regions (e.g. a
//!     distant top-horizon pier plus a pier already behind feet) can never splice their statistics.
//!   - Conservatively projects ONLY the selected obstructing full-resolution components onto the
//!     quarter-resolution (`small_w × small_h`) grid, applies lightweight elliptical safety
//!     dilation (`pier_pad_px`) for piling/railing clearance, and OR-merges into `blocked_small`.
//! - **2-Frame Anti-Flicker Debounce**:
//!   - Entry requires `>= 2` consecutive frames with a single denoised pier component satisfying
//!     both `triggers_bypass` and `pier_bottom_y` / `pier_top_y` approach-band gating.
//!   - Exit requires `>= 2` consecutive frames with no obstructing pier component. During a
//!     1-frame dropout or pure-noise frame while active, the last valid quarter-resolution pier
//!     mask is preserved untouched so the contour never snaps back into the pier or caches noise.
//! - **`pier_bottom_y` Gating & Hysteresis**:
//!   - Distant piers near the top horizon (`pier_bottom_y < enter_min_bottom_y`) and piers already
//!     behind the player (`pier_top_y > enter_max_top_y`) never trigger needless inland detours.
//!   - Active bypass uses a lower `active_min_bottom_y` hysteresis threshold and tracks side-front
//!     clearance (`side_front_px` / `pier_top_y < player_feet_y + clear_foot_margin_px`) so the
//!     player stays clear until the pier has fully passed behind.

use crate::game::{REF_HEIGHT, REF_WIDTH};
use crate::tasks::coastal::patrol::{
    CoastalContourObstaclePolicy, CoastalObstacleAugment, OceanSide,
};
use crate::tasks::fishing::ai::{
    analyze_pier_obstacle, CoastalSegResult, PierObstacle, DEFAULT_PLAYER_XY,
};
use crate::vision::ops::{connected_components_8, dilate_u8, morph_ellipse_kernel};

/// Default minimum forward pier pixels passed to [`analyze_pier_obstacle`] (matches `coastal_ai.py`).
pub const DEFAULT_PIER_AHEAD_MIN_PX: usize = 16_000;
/// Default consecutive frames required to activate wooden-pier bypass.
pub const DEFAULT_PIER_ENTER_CONFIRM_FRAMES: usize = 2;
/// Default consecutive non-obstructing frames required to exit wooden-pier bypass.
pub const DEFAULT_PIER_EXIT_CONFIRM_FRAMES: usize = 2;
/// Minimum 720p `pier_bottom_y` required to ENTER bypass (rejects distant piers at top horizon).
pub const DEFAULT_PIER_ENTER_MIN_BOTTOM_Y: f64 = 200.0;
/// Lower 720p `pier_bottom_y` hysteresis floor while bypass is already active.
pub const DEFAULT_PIER_ACTIVE_MIN_BOTTOM_Y: f64 = 170.0;
/// Maximum 720p `pier_top_y` allowed to ENTER bypass (rejects piers already behind player feet).
pub const DEFAULT_PIER_ENTER_MAX_TOP_Y: f64 = 430.0;
/// Minimum 720p `pier_bottom_y` marking the pier as beside/near the player during active bypass.
pub const DEFAULT_PIER_BESIDE_MIN_BOTTOM_Y: f64 = 260.0;
/// Vertical margin below player feet (`DEFAULT_PLAYER_XY.1 + 40.0 = 460.0`) within which a
/// visible side-front pier still holds active bypass (mirrors `coastal_fishing.py`).
pub const DEFAULT_PIER_CLEAR_FOOT_MARGIN_PX: f64 = 40.0;
/// Minimum forward pier pixels keeping an already-active bypass engaged.
pub const DEFAULT_PIER_ACTIVE_AHEAD_MIN_PX: usize = 4_000;
/// Minimum side-front (`y < 0.64 * h`) pier pixels keeping an already-active bypass engaged.
pub const DEFAULT_PIER_ACTIVE_SIDE_FRONT_MIN_PX: usize = 2_000;
/// Lightweight safety dilation padding (720p px) around `wooden_pier` for railing/piling clearance.
pub const DEFAULT_PIER_EXTRA_PAD_PX: f64 = 24.0;
/// Tighter Pure Pursuit lookahead (720p px) while actively curving around a wooden pier.
pub const DEFAULT_PIER_BYPASS_LOOKAHEAD_PX: f64 = 135.0;
/// Minimum connected-component area in quarter-res cells (`320×180`) to keep as real pier body.
pub const DEFAULT_PIER_MIN_COMPONENT_SMALL_CELLS: u32 = 12;

/// Minimum full-resolution pixels (`analyze_pier_obstacle` returns `Absent` below `4000`).
const MIN_DETECTED_PIER_FULL_PX: usize = 4_000;

/// Tuning parameters for [`UnifiedPierBypassPolicy`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UnifiedPierBypassConfig {
    /// Forward pier pixel threshold forwarded to [`analyze_pier_obstacle`].
    pub ahead_min_px: usize,
    /// Consecutive qualifying frames required to activate bypass (`>= 1`, default `2`).
    pub enter_confirm_frames: usize,
    /// Consecutive cleared/non-obstructing frames required to deactivate bypass (`>= 1`, default `2`).
    pub exit_confirm_frames: usize,
    /// Minimum 720p `pier_bottom_y` to enter bypass (ignores far-top piers).
    pub enter_min_bottom_y: f64,
    /// Lower 720p `pier_bottom_y` hysteresis threshold to stay active once entered.
    pub active_min_bottom_y: f64,
    /// Maximum 720p `pier_top_y` to enter bypass (ignores piers already behind feet).
    pub enter_max_top_y: f64,
    /// Minimum 720p `pier_bottom_y` reporting `pier_beside_player = true` while active.
    pub beside_min_bottom_y: f64,
    /// Margin past `player_feet_y` (`420 + 40 = 460`) above which a pier is still side-front.
    pub clear_foot_margin_px: f64,
    /// Player feet Y coordinate in canonical 720p coordinates.
    pub player_feet_y: f64,
    /// Minimum `ahead_px` keeping an active bypass engaged while passing beside the pier.
    pub active_ahead_min_px: usize,
    /// Minimum `side_front_px` keeping an active bypass engaged when `pier_top_y` is not past feet.
    pub active_side_front_min_px: usize,
    /// Safety dilation padding (720p px) applied to the quarter-res pier mask before OR-merging.
    pub pier_pad_px: f64,
    /// Optional Pure Pursuit lookahead override (720p px) while actively bypassing a pier.
    pub lookahead_override_px: Option<f64>,
    /// Minimum quarter-res connected-component area kept when denoising the pier mask.
    pub min_component_small_cells: u32,
}

impl Default for UnifiedPierBypassConfig {
    fn default() -> Self {
        Self {
            ahead_min_px: DEFAULT_PIER_AHEAD_MIN_PX,
            enter_confirm_frames: DEFAULT_PIER_ENTER_CONFIRM_FRAMES,
            exit_confirm_frames: DEFAULT_PIER_EXIT_CONFIRM_FRAMES,
            enter_min_bottom_y: DEFAULT_PIER_ENTER_MIN_BOTTOM_Y,
            active_min_bottom_y: DEFAULT_PIER_ACTIVE_MIN_BOTTOM_Y,
            enter_max_top_y: DEFAULT_PIER_ENTER_MAX_TOP_Y,
            beside_min_bottom_y: DEFAULT_PIER_BESIDE_MIN_BOTTOM_Y,
            clear_foot_margin_px: DEFAULT_PIER_CLEAR_FOOT_MARGIN_PX,
            player_feet_y: DEFAULT_PLAYER_XY.1,
            active_ahead_min_px: DEFAULT_PIER_ACTIVE_AHEAD_MIN_PX,
            active_side_front_min_px: DEFAULT_PIER_ACTIVE_SIDE_FRONT_MIN_PX,
            pier_pad_px: DEFAULT_PIER_EXTRA_PAD_PX,
            lookahead_override_px: Some(DEFAULT_PIER_BYPASS_LOOKAHEAD_PX),
            min_component_small_cells: DEFAULT_PIER_MIN_COMPONENT_SMALL_CELLS,
        }
    }
}

/// Per-component evaluated wooden-pier candidate after full-resolution 8-connected denoising.
struct EvaluatedPierComponent {
    label: u32,
    bbox_x0: usize,
    bbox_y0: usize,
    bbox_x1: usize,
    bbox_y1: usize,
    obstacle: PierObstacle,
    top_y_720: f64,
    bottom_y_720: f64,
    qualifies_entry: bool,
    still_obstructing: bool,
    beside_player: bool,
}

/// Stateful Stage 2 PR-8b wooden-pier bypass policy implementing [`CoastalContourObstaclePolicy`].
///
/// Merges denoised, component-gated `coastal_seg` class 2 (`wooden_pier`) into `contour_2d`'s
/// quarter-resolution blocked mask with 2-frame enter/exit debounce and `pier_bottom_y`
/// gating/hysteresis.
#[derive(Debug, Clone)]
pub struct UnifiedPierBypassPolicy {
    cfg: UnifiedPierBypassConfig,
    active: bool,
    enter_streak: usize,
    clear_streak: usize,
    last_pier_small: Option<Vec<u8>>,
    last_small_dims: (u32, u32),
    last_pier_bottom_y: Option<f64>,
    last_pier_top_y: Option<f64>,
    last_pier_beside: bool,
}

impl Default for UnifiedPierBypassPolicy {
    fn default() -> Self {
        Self::new(UnifiedPierBypassConfig::default())
    }
}

impl UnifiedPierBypassPolicy {
    pub fn new(cfg: UnifiedPierBypassConfig) -> Self {
        Self {
            cfg,
            active: false,
            enter_streak: 0,
            clear_streak: 0,
            last_pier_small: None,
            last_small_dims: (0, 0),
            last_pier_bottom_y: None,
            last_pier_top_y: None,
            last_pier_beside: false,
        }
    }

    pub const fn config(&self) -> &UnifiedPierBypassConfig {
        &self.cfg
    }

    /// Returns `true` when unified wooden-pier bypass is actively engaged.
    pub const fn is_active(&self) -> bool {
        self.active
    }

    /// Current consecutive enter-debounce frame count (`0` when idle or active).
    pub const fn enter_streak(&self) -> usize {
        self.enter_streak
    }

    /// Current consecutive clear-debounce frame count while active (`0` when not clearing).
    pub const fn clear_streak(&self) -> usize {
        self.clear_streak
    }

    /// Last observed 720p `pier_bottom_y` (if any credible pier component was detected or held).
    pub const fn last_pier_bottom_y(&self) -> Option<f64> {
        self.last_pier_bottom_y
    }

    /// Read-only view of the cached quarter-resolution dilated pier mask (if any).
    pub fn cached_pier_mask_small(&self) -> Option<&[u8]> {
        self.last_pier_small.as_deref()
    }

    /// Evaluate whether a single component's `PierObstacle` qualifies to ENTER bypass.
    fn qualifies_for_entry(&self, obstacle: &PierObstacle, y_scale_to_720: f64) -> bool {
        match *obstacle {
            PierObstacle::Absent { .. } => false,
            PierObstacle::Detected {
                pier_top_y,
                pier_bottom_y,
                triggers_bypass,
                ..
            } => {
                if !triggers_bypass || !pier_top_y.is_finite() || !pier_bottom_y.is_finite() {
                    return false;
                }
                let top_y = pier_top_y * y_scale_to_720;
                let bottom_y = pier_bottom_y * y_scale_to_720;
                bottom_y >= self.cfg.enter_min_bottom_y && top_y <= self.cfg.enter_max_top_y
            }
        }
    }

    /// Evaluate whether a single component's `PierObstacle` still obstructs or sits beside the
    /// player while bypass is already active (`pier_bottom_y` hysteresis + side-front clearance).
    fn still_obstructing_while_active(&self, obstacle: &PierObstacle, y_scale_to_720: f64) -> bool {
        match *obstacle {
            PierObstacle::Absent { .. } => false,
            PierObstacle::Detected {
                ahead_px,
                pier_top_y,
                pier_bottom_y,
                side_front_px,
                blocking_center,
                triggers_bypass,
                ..
            } => {
                if !pier_top_y.is_finite() || !pier_bottom_y.is_finite() {
                    return false;
                }
                let top_y = pier_top_y * y_scale_to_720;
                let bottom_y = pier_bottom_y * y_scale_to_720;
                let active_min_bottom = self
                    .cfg
                    .active_min_bottom_y
                    .min(self.cfg.enter_min_bottom_y);
                if bottom_y < active_min_bottom {
                    return false;
                }
                let foot_clear_y = self.cfg.player_feet_y + self.cfg.clear_foot_margin_px;
                if triggers_bypass && top_y <= self.cfg.enter_max_top_y {
                    return true;
                }
                if blocking_center && top_y < foot_clear_y {
                    return true;
                }
                if ahead_px >= self.cfg.active_ahead_min_px && top_y < foot_clear_y {
                    return true;
                }
                side_front_px >= self.cfg.active_side_front_min_px && top_y < foot_clear_y
            }
        }
    }

    fn is_pier_beside_player(&self, obstacle: &PierObstacle, y_scale_to_720: f64) -> bool {
        match *obstacle {
            PierObstacle::Absent { .. } => false,
            PierObstacle::Detected {
                pier_top_y,
                pier_bottom_y,
                near_feet_px,
                ..
            } => {
                if !pier_top_y.is_finite() || !pier_bottom_y.is_finite() {
                    return false;
                }
                let top_y = pier_top_y * y_scale_to_720;
                let bottom_y = pier_bottom_y * y_scale_to_720;
                let foot_clear_y = self.cfg.player_feet_y + self.cfg.clear_foot_margin_px;
                bottom_y >= self.cfg.beside_min_bottom_y
                    && (top_y < foot_clear_y || near_feet_px > 0)
            }
        }
    }

    /// Segment `pier_mask` into independent full-resolution 8-connected components so unaligned
    /// pier boundaries never lose pixels to 4× nearest-neighbor downsampling (RR3), sub-threshold
    /// noise specks are discarded without raw-noise fallback (R3), and each surviving candidate
    /// pier body is evaluated independently via [`analyze_pier_obstacle`] (R2).
    fn evaluate_denoised_components(
        &self,
        pier_mask: &[u8],
        src_w: u32,
        src_h: u32,
        small_w: u32,
        small_h: u32,
        y_scale_to_720: f64,
    ) -> Option<(Vec<u32>, Vec<EvaluatedPierComponent>)> {
        let expected_src = (src_w as usize).checked_mul(src_h as usize)?;
        let expected_small = (small_w as usize).checked_mul(small_h as usize)?;
        if src_w == 0
            || src_h == 0
            || small_w == 0
            || small_h == 0
            || pier_mask.len() != expected_src
            || expected_small == 0
        {
            return None;
        }

        // Minimum full-resolution component area: respects both `MIN_DETECTED_PIER_FULL_PX` (4000)
        // and any stricter caller-configured `min_component_small_cells`.
        let cell_area_full =
            (f64::from(src_w) / f64::from(small_w)) * (f64::from(src_h) / f64::from(small_h));
        let min_full_px = MIN_DETECTED_PIER_FULL_PX.max(
            (f64::from(self.cfg.min_component_small_cells.max(1)) * cell_area_full).round()
                as usize,
        );

        // Fast-path: skip full-res connected components when total non-zero pixels cannot form
        // even a single credible pier body.
        let total_nonzero = pier_mask.iter().filter(|&&v| v > 0).count();
        if total_nonzero < min_full_px {
            return None;
        }

        let cc = connected_components_8(pier_mask, src_w, src_h).ok()?;
        let src_w_u = src_w as usize;
        let src_h_u = src_h as usize;
        let qualifying_stats: Vec<_> = cc
            .stats
            .iter()
            .filter(|st| (st.area as usize) >= min_full_px)
            .collect();
        if qualifying_stats.is_empty() {
            return None;
        }

        let mut comp_full_buf = vec![0u8; expected_src];
        let mut evaluated = Vec::with_capacity(qualifying_stats.len());

        for st in qualifying_stats {
            let fx0 = (st.left as usize).min(src_w_u);
            let fy0 = (st.top as usize).min(src_h_u);
            let fx1 = ((st.left + st.width) as usize).min(src_w_u);
            let fy1 = ((st.top + st.height) as usize).min(src_h_u);

            for fy in fy0..fy1 {
                let row_off = fy * src_w_u;
                let label_row = &cc.labels[row_off..row_off + src_w_u];
                let dst_row = &mut comp_full_buf[row_off..row_off + src_w_u];
                for fx in fx0..fx1 {
                    if label_row[fx] == st.label {
                        dst_row[fx] = 255;
                    }
                }
            }

            let obs = analyze_pier_obstacle(&comp_full_buf, src_w, src_h, self.cfg.ahead_min_px);
            if let PierObstacle::Detected {
                pier_top_y,
                pier_bottom_y,
                ..
            } = obs
            {
                if pier_top_y.is_finite() && pier_bottom_y.is_finite() {
                    let qualifies_entry = self.qualifies_for_entry(&obs, y_scale_to_720);
                    let still_obstructing =
                        self.still_obstructing_while_active(&obs, y_scale_to_720);
                    let beside_player = self.is_pier_beside_player(&obs, y_scale_to_720);
                    evaluated.push(EvaluatedPierComponent {
                        label: st.label,
                        bbox_x0: fx0,
                        bbox_y0: fy0,
                        bbox_x1: fx1,
                        bbox_y1: fy1,
                        obstacle: obs,
                        top_y_720: pier_top_y * y_scale_to_720,
                        bottom_y_720: pier_bottom_y * y_scale_to_720,
                        qualifies_entry,
                        still_obstructing,
                        beside_player,
                    });
                }
            }

            // Clear only the touched bounding-box rows so the buffer can be reused in O(bbox).
            for fy in fy0..fy1 {
                let dst_row = &mut comp_full_buf[fy * src_w_u..(fy + 1) * src_w_u];
                dst_row[fx0..fx1].fill(0);
            }
        }

        if evaluated.is_empty() {
            None
        } else {
            Some((cc.labels, evaluated))
        }
    }

    /// Conservatively downsample only the selected full-resolution obstructing pier components
    /// into a quarter-resolution mask and apply lightweight elliptical safety dilation
    /// (`pier_pad_px`) for piling/railing clearance.
    fn build_dilated_mask_for_components(
        &self,
        full_labels: &[u32],
        src_w: u32,
        src_h: u32,
        selected: &[&EvaluatedPierComponent],
        small_w: u32,
        small_h: u32,
    ) -> Option<(Vec<u8>, usize)> {
        let expected_src = (src_w as usize).checked_mul(src_h as usize)?;
        let expected_small = (small_w as usize).checked_mul(small_h as usize)?;
        if selected.is_empty() || full_labels.len() != expected_src || expected_small == 0 {
            return None;
        }
        let src_w_u = src_w as usize;
        let src_h_u = src_h as usize;
        let sw_u = small_w as usize;
        let sh_u = small_h as usize;

        let mut clean_s = vec![0u8; expected_small];
        let mut clean_nonzero = 0usize;
        for comp in selected {
            for fy in comp.bbox_y0..comp.bbox_y1 {
                let sy = ((fy * sh_u) / src_h_u).min(sh_u - 1);
                let label_row = &full_labels[fy * src_w_u..(fy + 1) * src_w_u];
                let dst_row = &mut clean_s[sy * sw_u..(sy + 1) * sw_u];
                for fx in comp.bbox_x0..comp.bbox_x1 {
                    if label_row[fx] == comp.label {
                        let sx = ((fx * sw_u) / src_w_u).min(sw_u - 1);
                        if dst_row[sx] == 0 {
                            dst_row[sx] = 255;
                            clean_nonzero += 1;
                        }
                    }
                }
            }
        }
        if clean_nonzero == 0 {
            return None;
        }

        let pad_px = if self.cfg.pier_pad_px.is_finite() && self.cfg.pier_pad_px > 0.0 {
            self.cfg.pier_pad_px
        } else {
            0.0
        };
        let final_s = if pad_px > 0.0 {
            let scale_to_small = f64::from(small_w) / f64::from(REF_WIDTH);
            let pad_r = ((pad_px * scale_to_small).round() as u32).max(1);
            let k_sz = pad_r.saturating_mul(2).saturating_add(1).min(31);
            if let Ok(kernel) = morph_ellipse_kernel(k_sz, k_sz) {
                dilate_u8(&clean_s, small_w, small_h, &kernel).unwrap_or(clean_s)
            } else {
                clean_s
            }
        } else {
            clean_s
        };

        let merged_cells = final_s.iter().filter(|&&v| v > 0).count();
        if merged_cells == 0 {
            None
        } else {
            Some((final_s, merged_cells))
        }
    }

    fn effective_lookahead_override(&self) -> Option<f64> {
        self.cfg
            .lookahead_override_px
            .filter(|v| v.is_finite() && *v > 0.0)
    }
}

fn component_rank_key(c: &EvaluatedPierComponent) -> (u8, usize, usize) {
    let priority = if c.qualifies_entry {
        3
    } else if c.still_obstructing {
        2
    } else {
        1
    };
    let (ahead_px, total_px) = match c.obstacle {
        PierObstacle::Detected {
            ahead_px, total_px, ..
        } => (ahead_px, total_px),
        PierObstacle::Absent { total_px } => (0, total_px),
    };
    (priority, ahead_px, total_px)
}

impl CoastalContourObstaclePolicy for UnifiedPierBypassPolicy {
    fn augment_blocked_mask(
        &mut self,
        seg: &CoastalSegResult,
        _ocean_side: OceanSide,
        blocked_small: &mut [u8],
        small_w: u32,
        small_h: u32,
    ) -> CoastalObstacleAugment {
        let Some(expected_small) = (small_w as usize).checked_mul(small_h as usize) else {
            return CoastalObstacleAugment::default();
        };
        if small_w == 0 || small_h == 0 || blocked_small.len() != expected_small {
            return CoastalObstacleAugment::default();
        }
        if self.last_small_dims != (small_w, small_h) {
            self.last_pier_small = None;
            self.last_small_dims = (small_w, small_h);
        }

        let valid_pier_plane = seg.width > 0
            && seg.height > 0
            && (seg.width as usize)
                .checked_mul(seg.height as usize)
                .is_some_and(|n| seg.pier_mask.len() == n);

        let y_scale_to_720 = if valid_pier_plane {
            f64::from(REF_HEIGHT) / f64::from(seg.height)
        } else {
            1.0
        };

        // 1. Run full-resolution 8-CC filtering on `wooden_pier` and evaluate each surviving
        //    component independently via `analyze_pier_obstacle` + geometry gating (prevents
        //    4x downscale boundary loss, cross-pier splicing, and raw-noise reintroduction);
        //    only selected obstructing components are conservatively projected to 1/4 res below.
        let denoised = if valid_pier_plane {
            self.evaluate_denoised_components(
                &seg.pier_mask,
                seg.width,
                seg.height,
                small_w,
                small_h,
                y_scale_to_720,
            )
        } else {
            None
        };

        let any_qualifies_entry = denoised
            .as_ref()
            .is_some_and(|(_, comps)| comps.iter().any(|c| c.qualifies_entry));
        let any_still_obstructing = denoised
            .as_ref()
            .is_some_and(|(_, comps)| comps.iter().any(|c| c.still_obstructing));
        let any_beside_player = denoised
            .as_ref()
            .is_some_and(|(_, comps)| comps.iter().any(|c| c.still_obstructing && c.beside_player));

        let primary_obs = denoised.as_ref().and_then(|(_, comps)| {
            comps
                .iter()
                .max_by_key(|c| component_rank_key(c))
                .map(|c| (c.top_y_720, c.bottom_y_720))
        });
        let (obs_top_y, obs_bottom_y) = match primary_obs {
            Some((top, bottom)) => (Some(top), Some(bottom)),
            None => (None, None),
        };

        let enter_req = self.cfg.enter_confirm_frames.max(1);
        let exit_req = self.cfg.exit_confirm_frames.max(1);

        // 2. Update 2-frame anti-flicker debounce state machine.
        if !self.active {
            if any_qualifies_entry {
                self.enter_streak = self.enter_streak.saturating_add(1);
                if self.enter_streak >= enter_req {
                    self.active = true;
                    self.enter_streak = 0;
                    self.clear_streak = 0;
                }
            } else {
                self.enter_streak = 0;
            }
        } else if any_still_obstructing {
            self.clear_streak = 0;
        } else {
            self.clear_streak = self.clear_streak.saturating_add(1);
            if self.clear_streak >= exit_req {
                self.reset();
                return CoastalObstacleAugment {
                    obstacle_active: false,
                    allow_without_ocean: false,
                    lookahead_override_px: None,
                    standoff_bonus_px: 0.0,
                    pier_beside_player: false,
                    merged_pier_cells: 0,
                    pier_bottom_y: obs_bottom_y,
                    pier_top_y: obs_top_y,
                    enter_debounce_frames: 0,
                    clear_debounce_frames: 0,
                };
            }
        }

        if !self.active {
            self.last_pier_bottom_y = obs_bottom_y;
            self.last_pier_top_y = obs_top_y;
            self.last_pier_beside = false;
            return CoastalObstacleAugment {
                obstacle_active: false,
                allow_without_ocean: false,
                lookahead_override_px: None,
                standoff_bonus_px: 0.0,
                pier_beside_player: false,
                merged_pier_cells: 0,
                pier_bottom_y: obs_bottom_y,
                pier_top_y: obs_top_y,
                enter_debounce_frames: self.enter_streak,
                clear_debounce_frames: 0,
            };
        }

        // 3. Active bypass: merge ONLY denoised obstructing pier components into `blocked_small`
        //    and update cache; on a 1-frame dropout / non-obstructing / pure-noise frame
        //    (`clear_streak > 0`), hold the existing valid cached mask without overwriting it.
        let current_obstructing = if any_still_obstructing {
            denoised.as_ref().and_then(|(full_labels, comps)| {
                let active_comps: Vec<&EvaluatedPierComponent> =
                    comps.iter().filter(|c| c.still_obstructing).collect();
                self.build_dilated_mask_for_components(
                    full_labels,
                    seg.width,
                    seg.height,
                    &active_comps,
                    small_w,
                    small_h,
                )
            })
        } else {
            None
        };

        let merged_pier_cells = if let Some((pier_s, cells)) = current_obstructing {
            for (dst, &src) in blocked_small.iter_mut().zip(pier_s.iter()) {
                if src > 0 {
                    *dst = 255;
                }
            }
            self.last_pier_small = Some(pier_s);
            self.last_small_dims = (small_w, small_h);
            self.last_pier_bottom_y = obs_bottom_y;
            self.last_pier_top_y = obs_top_y;
            self.last_pier_beside = any_beside_player;
            cells
        } else if let Some(ref cached) = self.last_pier_small {
            if cached.len() == expected_small {
                let mut cells = 0usize;
                for (dst, &src) in blocked_small.iter_mut().zip(cached.iter()) {
                    if src > 0 {
                        *dst = 255;
                        cells += 1;
                    }
                }
                cells
            } else {
                0
            }
        } else {
            0
        };

        CoastalObstacleAugment {
            obstacle_active: true,
            allow_without_ocean: merged_pier_cells > 0,
            lookahead_override_px: self.effective_lookahead_override(),
            standoff_bonus_px: 0.0,
            pier_beside_player: self.last_pier_beside,
            merged_pier_cells,
            pier_bottom_y: obs_bottom_y.or(self.last_pier_bottom_y),
            pier_top_y: obs_top_y.or(self.last_pier_top_y),
            enter_debounce_frames: 0,
            clear_debounce_frames: self.clear_streak,
        }
    }

    fn reset(&mut self) {
        self.active = false;
        self.enter_streak = 0;
        self.clear_streak = 0;
        self.last_pier_small = None;
        self.last_small_dims = (0, 0);
        self.last_pier_bottom_y = None;
        self.last_pier_top_y = None;
        self.last_pier_beside = false;
    }
}

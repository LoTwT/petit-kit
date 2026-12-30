//! Shared fishing target quality policy, stop-limit guardrails, stamina safety stop,
//! and press-only `PreEmitHook` popup/dialogue/stamina protection.

use crate::game::LogicalKey;
use crate::platform::{Frame, HeldInputs, InputAction};
use crate::runtime::{
    EmitBlockReason, EmitGuardDecision, PreEmitHook, RuntimeError, TaskContext,
};
use crate::tasks::coastal::CoastalFishingConfig;
use crate::tasks::fishing::ai::FishDetection;
use crate::tasks::fishing::vision::{
    DialogueDetector, DialogueKind, StaminaVision, EMPTY_SLOT_GRAY_CC_THRESHOLD,
};
use crate::tasks::pond::PondFishingConfig;
use crate::vision::cv::FrameView;
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Prefix used in [`EmitBlockReason::Other`] when [`FishingPreEmitGuard`] blocks a press due to
/// a zero-OCR stamina alert, allowing callers to distinguish stamina stops from dialogue blocks.
pub const FISHING_STAMINA_EMIT_BLOCK_PREFIX: &str = "fishing_stamina_alert:";

/// Target fish quality filter applied to `fish_det` detections (`All` by default).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TargetFishQuality {
    /// Catch both normal and gold-rimmed fish (default).
    #[default]
    All,
    /// Only target gold-rimmed (`is_gold == true`) fish.
    GoldOnly,
    /// Only target normal (`is_gold == false`) fish.
    NormalOnly,
}

impl TargetFishQuality {
    /// Returns `true` if a fish with `is_gold` matches this quality filter.
    pub const fn matches_fish(self, is_gold: bool) -> bool {
        match self {
            Self::All => true,
            Self::GoldOnly => is_gold,
            Self::NormalOnly => !is_gold,
        }
    }

    /// Returns `true` if `det` matches this quality filter.
    pub const fn matches_detection(self, det: &FishDetection) -> bool {
        self.matches_fish(det.is_gold)
    }

    /// Filter a slice of `fish_det` detections while preserving input ranking order.
    pub fn filter_detections(self, detections: &[FishDetection]) -> Vec<FishDetection> {
        detections
            .iter()
            .filter(|det| self.matches_detection(det))
            .cloned()
            .collect()
    }
}

/// Zero-OCR stamina check policy controlling which [`StaminaVision`] signals trigger `SafetyStop`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct StaminaGuardPolicy {
    /// Trigger `SafetyStop` when hollow orange `'0'` hunger icon is detected (default `true`).
    pub stop_on_zero_hunger: bool,
    /// Trigger `SafetyStop` when top-center `"没有力气"` toast icon is detected (default `true`).
    pub stop_on_no_stamina_icon: bool,
    /// Trigger `SafetyStop` on language-agnostic top-center dark toast pill (default `false`;
    /// explicit opt-in only, because dark farmland + white patrol lines can pass through the top
    /// toast ROI. Default authoritative zero-OCR signals are `stop_on_no_stamina_icon` and
    /// `stop_on_zero_hunger`).
    pub stop_on_center_toast_pill: bool,
    /// Trigger `SafetyStop` when the quick-eat food slot displays the empty placeholder icon alone
    /// without zero hunger (default `false` so players with full stamina and no equipped quick-food
    /// are not falsely halted; zero hunger always reports whether the food slot is empty).
    pub stop_on_empty_food_slot: bool,
}

impl Default for StaminaGuardPolicy {
    fn default() -> Self {
        Self {
            stop_on_zero_hunger: true,
            stop_on_no_stamina_icon: true,
            stop_on_center_toast_pill: false,
            stop_on_empty_food_slot: false,
        }
    }
}

impl StaminaGuardPolicy {
    /// Strict policy enabling all four zero-OCR stamina signals, including standalone empty food slot.
    pub const fn all_signals() -> Self {
        Self {
            stop_on_zero_hunger: true,
            stop_on_no_stamina_icon: true,
            stop_on_center_toast_pill: true,
            stop_on_empty_food_slot: true,
        }
    }
}

/// Snapshot of all zero-OCR [`StaminaVision`] signals evaluated on a single frame.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StaminaSnapshot {
    pub zero_hunger: bool,
    pub no_stamina_icon: bool,
    pub center_toast_pill: bool,
    #[serde(default)]
    pub food_hud_visible: bool,
    pub food_slot_empty: bool,
    #[serde(default)]
    pub food_ui_blocked: bool,
}

impl StaminaSnapshot {
    /// Evaluate all zero-OCR signals on `view`.
    pub fn inspect(stamina: &StaminaVision, view: &FrameView<'_>) -> Self {
        let key_xy = stamina.locate_z_keycap(view);
        let food_hud_visible = key_xy.is_some();
        let food_slot_empty = key_xy
            .is_some_and(|xy| stamina.empty_slot_score_above(view, xy) >= EMPTY_SLOT_GRAY_CC_THRESHOLD);
        Self {
            zero_hunger: stamina.is_zero_hunger(view),
            no_stamina_icon: stamina.has_no_stamina_icon(view),
            center_toast_pill: stamina.has_center_toast_pill(view),
            food_hud_visible,
            food_slot_empty,
            food_ui_blocked: stamina.is_food_ui_blocked(view),
        }
    }

    /// Evaluate zero-OCR stamina signals needed for `policy` (skips `[Z]` keycap / empty-slot
    /// matching on healthy frames when `stop_on_empty_food_slot == false`).
    pub fn inspect_for_policy(
        stamina: &StaminaVision,
        view: &FrameView<'_>,
        policy: StaminaGuardPolicy,
    ) -> Self {
        let zero_hunger = stamina.is_zero_hunger(view);
        let no_stamina_icon = stamina.has_no_stamina_icon(view);
        let center_toast_pill = if policy.stop_on_center_toast_pill {
            stamina.has_center_toast_pill(view)
        } else {
            false
        };
        let (food_hud_visible, food_slot_empty) =
            if policy.stop_on_empty_food_slot || zero_hunger || no_stamina_icon {
                let key_xy = stamina.locate_z_keycap(view);
                let empty = key_xy.is_some_and(|xy| {
                    stamina.empty_slot_score_above(view, xy) >= EMPTY_SLOT_GRAY_CC_THRESHOLD
                });
                (key_xy.is_some(), empty)
            } else {
                (false, false)
            };
        Self {
            zero_hunger,
            no_stamina_icon,
            center_toast_pill,
            food_hud_visible,
            food_slot_empty,
            food_ui_blocked: false,
        }
    }

    /// Returns `true` ONLY when `[Z]` keycap is visible AND the quick-food slot is not empty.
    pub const fn has_quick_food_available(self) -> bool {
        self.food_hud_visible && !self.food_slot_empty
    }

    /// Evaluate whether this snapshot violates `policy` and return the primary alert reason.
    pub const fn first_alert(self, policy: StaminaGuardPolicy) -> Option<StaminaAlert> {
        if policy.stop_on_no_stamina_icon && self.no_stamina_icon {
            return Some(StaminaAlert::NoStaminaIcon);
        }
        if policy.stop_on_zero_hunger && self.zero_hunger {
            return Some(StaminaAlert::ZeroHunger {
                food_slot_empty: self.food_slot_empty,
            });
        }
        if policy.stop_on_center_toast_pill && self.center_toast_pill {
            return Some(StaminaAlert::CenterToastPill);
        }
        if policy.stop_on_empty_food_slot && self.food_slot_empty {
            return Some(StaminaAlert::FoodSlotEmpty);
        }
        None
    }
}

/// Specific zero-OCR stamina safety condition that triggered a stop.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum StaminaAlert {
    ZeroHunger { food_slot_empty: bool },
    NoStaminaIcon,
    CenterToastPill,
    FoodSlotEmpty,
}

impl StaminaAlert {
    /// Stable machine-readable code placed in `RuntimeError::SafetyStop` / `StopReason::SafetyStop`.
    pub const fn code(self) -> &'static str {
        match self {
            Self::ZeroHunger { .. } => "stamina_zero_hunger",
            Self::NoStaminaIcon => "stamina_no_stamina_icon",
            Self::CenterToastPill => "stamina_center_toast",
            Self::FoodSlotEmpty => "stamina_food_slot_empty",
        }
    }

    /// Human-readable diagnostic message explaining the safety stop.
    pub fn message(self) -> String {
        match self {
            Self::ZeroHunger {
                food_slot_empty: true,
            } => "zero hunger detected and quick food slot is empty; auto-eating is disabled, stopping safely".into(),
            Self::ZeroHunger {
                food_slot_empty: false,
            } => "zero hunger detected; auto-eating is disabled, stopping safely".into(),
            Self::NoStaminaIcon => {
                "low-stamina toast icon detected; auto-eating is disabled, stopping safely".into()
            }
            Self::CenterToastPill => {
                "top-center low-stamina toast pill detected; stopping safely".into()
            }
            Self::FoodSlotEmpty => {
                "quick food slot is empty under strict stamina guard; stopping safely".into()
            }
        }
    }
}

/// Shared stop-condition policy resolved from `PondFishingConfig` or `CoastalFishingConfig`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FishingStopPolicy {
    /// Maximum caught fish before stopping (`0` = unlimited).
    pub max_catches: u32,
    /// Maximum active run duration in minutes (`0` = unlimited).
    pub max_duration_min: u32,
    /// Stop if no fish is caught within this many minutes (`default = 5`, `0` = disabled).
    pub no_catch_timeout_min: u32,
    /// Desired fish quality filter (`All` by default).
    pub target_quality: TargetFishQuality,
    /// Zero-OCR stamina guard policy.
    pub stamina_policy: StaminaGuardPolicy,
    /// Whether to enqueue a UID-masked diagnostic PNG on stamina safety stop (default `true`).
    pub save_safety_diagnostics: bool,
    /// Whether recoverable low-stamina stops will be intercepted by the shared zero-OCR auto-eat
    /// recovery loop (default `false` in standalone `FishingStopPolicy::default()`, populated from
    /// `PondFishingConfig::auto_eat` / `CoastalFishingConfig::auto_eat`).
    #[serde(default)]
    pub auto_eat: bool,
}

impl Default for FishingStopPolicy {
    fn default() -> Self {
        Self {
            max_catches: 0,
            max_duration_min: 0,
            no_catch_timeout_min: 5,
            target_quality: TargetFishQuality::All,
            stamina_policy: StaminaGuardPolicy::default(),
            save_safety_diagnostics: true,
            auto_eat: false,
        }
    }
}

impl From<&PondFishingConfig> for FishingStopPolicy {
    fn from(cfg: &PondFishingConfig) -> Self {
        Self {
            max_catches: cfg.max_catches,
            max_duration_min: cfg.max_duration_min,
            no_catch_timeout_min: cfg.no_catch_timeout_min,
            target_quality: cfg.target_quality,
            stamina_policy: StaminaGuardPolicy::default(),
            save_safety_diagnostics: true,
            auto_eat: cfg.auto_eat,
        }
    }
}

impl From<&CoastalFishingConfig> for FishingStopPolicy {
    fn from(cfg: &CoastalFishingConfig) -> Self {
        Self {
            max_catches: cfg.max_catches,
            max_duration_min: cfg.max_duration_min,
            no_catch_timeout_min: cfg.no_catch_timeout_min,
            target_quality: cfg.target_quality,
            stamina_policy: StaminaGuardPolicy::default(),
            save_safety_diagnostics: true,
            auto_eat: cfg.auto_eat,
        }
    }
}

/// Returns `true` if `alert` is a low-stamina condition eligible for automatic portable food
/// recovery when `auto_eat == true`.
pub const fn is_recoverable_stamina_alert(alert: StaminaAlert) -> bool {
    matches!(
        alert,
        StaminaAlert::ZeroHunger { .. }
            | StaminaAlert::NoStaminaIcon
            | StaminaAlert::CenterToastPill
    )
}

/// Returns `true` if a `SafetyStop` code came from a low-stamina trigger eligible for automatic
/// portable food recovery when `auto_eat == true`.
pub fn is_recoverable_stamina_stop_code(code: &str) -> bool {
    matches!(
        code,
        "stamina_zero_hunger" | "stamina_no_stamina_icon" | "stamina_center_toast"
    )
}

/// Extract the recoverable low-stamina stop code from `err`, if any.
pub fn recoverable_stamina_code(err: &RuntimeError) -> Option<&str> {
    match err {
        RuntimeError::SafetyStop { code, .. } if is_recoverable_stamina_stop_code(code) => {
            Some(code.as_str())
        }
        _ => None,
    }
}

/// Configured stop limit reached during a fishing session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "limit", rename_all = "snake_case")]
pub enum FishingStopTrigger {
    MaxCatches(u32),
    MaxDurationMin(u32),
    NoCatchTimeoutMin(u32),
}

/// Cumulative counters for a fishing session.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FishingSessionStats {
    pub casts: u32,
    pub catches: u32,
    pub new_catches: u32,
    pub escaped: u32,
    pub cancelled: u32,
    pub timed_out: u32,
    pub red_line_releases: u32,
    pub dialogues_dismissed: u32,
    #[serde(default)]
    pub auto_eats: u32,
}

/// Summary outcome returned by shared fishing session orchestrators.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FishingCoreOutcome {
    pub stop_trigger: Option<FishingStopTrigger>,
    pub stats: FishingSessionStats,
}

/// Stateful stop-condition, catch-progress, and zero-OCR stamina safety guard.
pub struct FishingStopGuard {
    policy: FishingStopPolicy,
    started_at: Instant,
    last_catch_at: Instant,
    stats: FishingSessionStats,
    diag_counter: AtomicU64,
    pre_emit_guard: Option<Arc<FishingPreEmitGuard>>,
}

impl FishingStopGuard {
    /// Construct a new guard anchored to `started_at` (typically `ctx.now()`).
    pub fn new(policy: FishingStopPolicy, started_at: Instant) -> Self {
        Self {
            policy,
            started_at,
            last_catch_at: started_at,
            stats: FishingSessionStats::default(),
            diag_counter: AtomicU64::new(0),
            pre_emit_guard: None,
        }
    }

    /// Attach the shared [`FishingPreEmitGuard`] so every fishing press entry point (`rod`, `cast`,
    /// `wait_for_bite`, `reel`) consumes the same latched [`StaminaAlertEvent`] context once.
    pub fn with_pre_emit_guard(mut self, pre_emit_guard: Arc<FishingPreEmitGuard>) -> Self {
        self.pre_emit_guard = Some(pre_emit_guard);
        self
    }

    /// Return the attached shared [`FishingPreEmitGuard`], if any.
    pub fn pre_emit_guard(&self) -> Option<&FishingPreEmitGuard> {
        self.pre_emit_guard.as_deref()
    }

    pub const fn policy(&self) -> &FishingStopPolicy {
        &self.policy
    }

    pub const fn stats(&self) -> &FishingSessionStats {
        &self.stats
    }

    pub const fn target_quality(&self) -> TargetFishQuality {
        self.policy.target_quality
    }

    pub fn elapsed(&self, now: Instant) -> Duration {
        now.saturating_duration_since(self.started_at)
    }

    pub fn since_last_catch(&self, now: Instant) -> Duration {
        now.saturating_duration_since(self.last_catch_at)
    }

    pub fn note_cast(&mut self) {
        self.stats.casts = self.stats.casts.saturating_add(1);
    }

    pub fn note_catch(&mut self, now: Instant, is_new: bool) {
        self.stats.catches = self.stats.catches.saturating_add(1);
        if is_new {
            self.stats.new_catches = self.stats.new_catches.saturating_add(1);
        }
        self.last_catch_at = now;
    }

    pub fn note_escaped(&mut self) {
        self.stats.escaped = self.stats.escaped.saturating_add(1);
    }

    pub fn note_cancelled(&mut self) {
        self.stats.cancelled = self.stats.cancelled.saturating_add(1);
    }

    pub fn note_timed_out(&mut self) {
        self.stats.timed_out = self.stats.timed_out.saturating_add(1);
    }

    pub fn note_red_line_releases(&mut self, count: u32) {
        self.stats.red_line_releases = self.stats.red_line_releases.saturating_add(count);
    }

    pub fn note_dialogue_dismissed(&mut self) {
        self.stats.dialogues_dismissed = self.stats.dialogues_dismissed.saturating_add(1);
    }

    pub fn note_auto_eat(&mut self) {
        self.stats.auto_eats = self.stats.auto_eats.saturating_add(1);
    }

    /// Save a UID-masked diagnostic screenshot for a fishing safety event if enabled in policy.
    pub fn save_safety_diagnostic_png(&self, ctx: &TaskContext, code: &str, frame: &Arc<Frame>) {
        if self.policy.save_safety_diagnostics {
            let seq = self.diag_counter.fetch_add(1, Ordering::Relaxed) + 1;
            let filename = format!("fishing_{code}_{}_{}.png", frame.seq, seq);
            let _ = ctx.save_diagnostic(filename, Arc::clone(frame), Vec::new(), None);
        }
    }

    /// Reset the no-catch timer window (e.g., after a deliberate recovery or catch).
    pub fn restart_no_catch_timer(&mut self, now: Instant) {
        self.last_catch_at = now;
    }

    /// Check `max_catches`, `max_duration_min`, and `no_catch_timeout_min` at `now`.
    pub fn check_limits(&self, now: Instant) -> Option<FishingStopTrigger> {
        if self.policy.max_catches > 0 && self.stats.catches >= self.policy.max_catches {
            return Some(FishingStopTrigger::MaxCatches(self.policy.max_catches));
        }
        let duration_due = if self.policy.max_duration_min > 0 {
            let limit = Duration::from_secs(u64::from(self.policy.max_duration_min) * 60);
            self.elapsed(now) >= limit
        } else {
            false
        };
        let no_catch_due = if self.policy.no_catch_timeout_min > 0 {
            let limit = Duration::from_secs(u64::from(self.policy.no_catch_timeout_min) * 60);
            self.since_last_catch(now) >= limit
        } else {
            false
        };
        if duration_due {
            return Some(FishingStopTrigger::MaxDurationMin(
                self.policy.max_duration_min,
            ));
        }
        if no_catch_due {
            return Some(FishingStopTrigger::NoCatchTimeoutMin(
                self.policy.no_catch_timeout_min,
            ));
        }
        None
    }

    /// Build a [`FishingCoreOutcome`] snapshot from the current session counters.
    pub fn outcome(&self, stop_trigger: Option<FishingStopTrigger>) -> FishingCoreOutcome {
        FishingCoreOutcome {
            stop_trigger,
            stats: self.stats.clone(),
        }
    }

    /// Execute the unified stamina safety stop (or auto-eat routing) sequence for a confirmed `alert`:
    /// 1. Immediately releases all held keys & mouse buttons via the TTL-exempt pure-release path
    ///    (never emitting `MoveAbs`).
    /// 2. When routing a recoverable low-stamina alert to `auto_eat`, logs `tracing::info!` without
    ///    saving a stop diagnostic here; when performing an actual safety stop, optionally enqueues
    ///    a UID-masked diagnostic screenshot of the exact triggering `frame` and emits `tracing::warn!`.
    /// 3. Returns `RuntimeError::SafetyStop { code, message }`.
    pub fn trigger_stamina_safety_stop(
        &self,
        ctx: &TaskContext,
        alert: StaminaAlert,
        snap: StaminaSnapshot,
        frame: &Arc<Frame>,
    ) -> RuntimeError {
        // Pure-release all held keys & mouse buttons immediately (TTL- and hook-exempt).
        let _ = ctx.set_held_inputs(&HeldInputs::empty(), frame);
        if let Some(ref pre) = self.pre_emit_guard {
            let _ = pre.take_latched_stamina_alert();
        }
        // Only save a stop diagnostic and emit a `warn` when auto-eat is disabled (or the alert is
        // non-recoverable); when auto-eat is enabled for a recoverable alert, this return value
        // routes internally into `recover_stamina_via_auto_eat` (which logs/writes diagnostics if
        // eating is blocked, empty, ineffective, or fails).
        let route_to_auto_eat = self.policy.auto_eat && is_recoverable_stamina_alert(alert);
        if !route_to_auto_eat {
            self.save_safety_diagnostic_png(ctx, alert.code(), frame);
            tracing::warn!(
                code = alert.code(),
                frame_seq = frame.seq,
                zero_hunger = snap.zero_hunger,
                no_stamina_icon = snap.no_stamina_icon,
                center_toast_pill = snap.center_toast_pill,
                food_hud_visible = snap.food_hud_visible,
                food_slot_empty = snap.food_slot_empty,
                food_ui_blocked = snap.food_ui_blocked,
                auto_eat = self.policy.auto_eat,
                "fishing stamina safety stop triggered"
            );
        } else {
            tracing::info!(
                code = alert.code(),
                frame_seq = frame.seq,
                zero_hunger = snap.zero_hunger,
                no_stamina_icon = snap.no_stamina_icon,
                center_toast_pill = snap.center_toast_pill,
                food_hud_visible = snap.food_hud_visible,
                food_slot_empty = snap.food_slot_empty,
                food_ui_blocked = snap.food_ui_blocked,
                auto_eat = self.policy.auto_eat,
                "fishing low-stamina alert detected; routing to auto-eat recovery"
            );
        }
        RuntimeError::SafetyStop {
            code: alert.code().to_string(),
            message: alert.message(),
        }
    }

    /// Evaluate all four zero-OCR stamina signals on `view`.
    ///
    /// When an alert triggers under `self.policy.stamina_policy`, delegates to
    /// [`Self::trigger_stamina_safety_stop`] (immediate release + optional UID-masked diagnostic +
    /// `RuntimeError::SafetyStop`).
    pub fn check_stamina(
        &self,
        ctx: &TaskContext,
        stamina: &StaminaVision,
        frame: &Arc<Frame>,
        view: &FrameView<'_>,
    ) -> Result<StaminaSnapshot, RuntimeError> {
        let snap = StaminaSnapshot::inspect(stamina, view);
        if let Some(alert) = snap.first_alert(self.policy.stamina_policy) {
            return Err(self.trigger_stamina_safety_stop(ctx, alert, snap, frame));
        }
        Ok(snap)
    }
}

// ===========================================================================
// Press-Only `PreEmitHook` Safety Guard (Dialogue / Stamina)
// ===========================================================================

/// Latched stamina alert captured by [`FishingPreEmitGuard`] on a live frame during press gating,
/// retaining the exact triggering frame so callers route it into [`FishingStopGuard::trigger_stamina_safety_stop`]
/// even if a brief stamina toast disappears on subsequent frames.
#[derive(Debug, Clone)]
pub struct StaminaAlertEvent {
    pub alert: StaminaAlert,
    pub snapshot: StaminaSnapshot,
    pub frame: Arc<Frame>,
}

#[derive(Debug, Clone, Copy, Default)]
struct CachedGuardFrame {
    seq: u64,
    dialogue_kind: Option<DialogueKind>,
    stamina_snapshot: StaminaSnapshot,
    stamina_alert: Option<StaminaAlert>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DialoguePermitEntry {
    token: u64,
    frame_seq: u64,
    expected_kind: DialogueKind,
    allow_recoverable_stamina: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FrameBoundPermitEntry {
    token: u64,
    frame_seq: u64,
}

/// Shared state driving the press-only fishing [`PreEmitHook`].
///
/// - **Never blocks pure releases** (`*Up`, `ReleaseAll`, pure-release `set_held_inputs`) or
///   cursor/camera movement (`MoveAbs`, `MoveRel3d`), because `TaskContext::run_pre_emit_hooks`
///   exclusively invokes hooks for press-class actions (`KeyDown`, `MouseLeftDown`, `MouseRightDown`).
/// - Requires a single-use frame-bound [`QuickFoodEatPermit`] on a dialogue-free frame for every
///   `KeyDown(LogicalKey::QuickFood)` press (exempting it from `stamina_alert` without latching a
///   stop alert, while strictly blocking unpermitted, stale-frame, dialogue-occluded, or reused
///   `Z` presses).
/// - Supports a scoped [`AutoEatRecoveryGuard`] during active `auto_eat` recovery sessions so
///   controlled pre-eat [`DialogueDismissPermit`] (`F`) and [`StaminaRecoveryRetractPermit`] (3D
///   left-mouse line retraction) bypass `stamina_alert` without deadlocking or latching stops.
/// - Outside recovery (including whenever `auto_eat == false`), blocks press-class actions on any
///   zero-OCR stamina alert and latches the exact [`StaminaAlertEvent`].
/// - Blocks press-class actions during unexpected dialogues; a [`DialogueDismissPermit`] scopes
///   authorization to a single advanceable `(frame_seq, DialogueKind)` (`Typing`/`Teardrop`/`Choice`,
///   never `Waiting` and never after the dialogue clears) and uses unique tokens so nested permits
///   never prematurely revoke an outer permit.
pub struct FishingPreEmitGuard {
    dialogue: Arc<DialogueDetector>,
    stamina: Arc<StaminaVision>,
    stamina_policy: StaminaGuardPolicy,
    next_permit_token: AtomicU64,
    auto_eat_recovery_depth: AtomicUsize,
    dialogue_permits: Mutex<Vec<DialoguePermitEntry>>,
    quick_food_permits: Mutex<Vec<FrameBoundPermitEntry>>,
    retract_permits: Mutex<Vec<FrameBoundPermitEntry>>,
    latched_stamina: Mutex<Option<StaminaAlertEvent>>,
    cache: Mutex<Option<CachedGuardFrame>>,
}

/// RAII scope authorizing a single frame- and kind-bound `LogicalKey::Interact` dialogue advance
/// press in [`FishingPreEmitGuard`].
pub struct DialogueDismissPermit<'a> {
    guard: &'a FishingPreEmitGuard,
    token: u64,
}

impl Drop for DialogueDismissPermit<'_> {
    fn drop(&mut self) {
        let mut permits = self
            .guard
            .dialogue_permits
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        permits.retain(|entry| entry.token != self.token);
    }
}

/// RAII scope authorizing a single frame-bound `KeyDown(LogicalKey::QuickFood)` (`Z`) press on a
/// dialogue-free frame, atomically consumed on first match without latching a stamina stop alert.
pub struct QuickFoodEatPermit<'a> {
    guard: &'a FishingPreEmitGuard,
    token: u64,
}

impl Drop for QuickFoodEatPermit<'_> {
    fn drop(&mut self) {
        let mut permits = self
            .guard
            .quick_food_permits
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        permits.retain(|entry| entry.token != self.token);
    }
}

/// RAII scope authorizing a single frame-bound 3D left-mouse line-retraction press on a
/// dialogue-free frame during an active `auto_eat` recovery session.
pub struct StaminaRecoveryRetractPermit<'a> {
    guard: &'a FishingPreEmitGuard,
    token: u64,
}

impl Drop for StaminaRecoveryRetractPermit<'_> {
    fn drop(&mut self) {
        let mut permits = self
            .guard
            .retract_permits
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        permits.retain(|entry| entry.token != self.token);
    }
}

/// RAII scope marking an active `auto_eat` recovery session in [`FishingPreEmitGuard`] so
/// controlled pre-eat [`DialogueDismissPermit`] (`F`) and [`StaminaRecoveryRetractPermit`]
/// (3D left-mouse line retraction) are exempted from `stamina_alert` blocking.
pub struct AutoEatRecoveryGuard<'a> {
    guard: &'a FishingPreEmitGuard,
}

impl Drop for AutoEatRecoveryGuard<'_> {
    fn drop(&mut self) {
        self.guard
            .auto_eat_recovery_depth
            .fetch_sub(1, Ordering::SeqCst);
    }
}

impl FishingPreEmitGuard {
    pub fn new(
        dialogue: Arc<DialogueDetector>,
        stamina: Arc<StaminaVision>,
        stamina_policy: StaminaGuardPolicy,
    ) -> Arc<Self> {
        Arc::new(Self {
            dialogue,
            stamina,
            stamina_policy,
            next_permit_token: AtomicU64::new(0),
            auto_eat_recovery_depth: AtomicUsize::new(0),
            dialogue_permits: Mutex::new(Vec::new()),
            quick_food_permits: Mutex::new(Vec::new()),
            retract_permits: Mutex::new(Vec::new()),
            latched_stamina: Mutex::new(None),
            cache: Mutex::new(None),
        })
    }

    /// Enter a scoped `auto_eat` recovery session (ref-counted RAII guard).
    pub fn enter_auto_eat_recovery(&self) -> AutoEatRecoveryGuard<'_> {
        self.auto_eat_recovery_depth.fetch_add(1, Ordering::SeqCst);
        AutoEatRecoveryGuard { guard: self }
    }

    /// Returns `true` while an [`AutoEatRecoveryGuard`] is active on this guard.
    pub fn is_in_auto_eat_recovery(&self) -> bool {
        self.auto_eat_recovery_depth.load(Ordering::SeqCst) > 0
    }

    /// Authorize a single `KeyDown(LogicalKey::QuickFood)` (`Z`) press strictly on `frame_seq`
    /// when no dialogue is present. Atomically consumed on first allow without latching stamina.
    pub fn allow_quick_food_eat_for_frame(&self, frame_seq: u64) -> QuickFoodEatPermit<'_> {
        let token = self.next_permit_token.fetch_add(1, Ordering::Relaxed) + 1;
        let mut permits = self
            .quick_food_permits
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        permits.push(FrameBoundPermitEntry { token, frame_seq });
        QuickFoodEatPermit { guard: self, token }
    }

    /// Authorize a single 3D left-mouse line-retraction press strictly on `frame_seq` when no
    /// dialogue is present during an active `auto_eat` recovery session.
    pub fn allow_stamina_recovery_retract_for_frame(
        &self,
        frame_seq: u64,
    ) -> StaminaRecoveryRetractPermit<'_> {
        let token = self.next_permit_token.fetch_add(1, Ordering::Relaxed) + 1;
        let mut permits = self
            .retract_permits
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        permits.push(FrameBoundPermitEntry { token, frame_seq });
        StaminaRecoveryRetractPermit { guard: self, token }
    }

    /// Authorize a single `LogicalKey::Interact` press strictly while the live frame has
    /// `frame.seq == frame_seq` AND still displays `expected_kind`.
    ///
    /// Returns `None` for [`DialogueKind::Waiting`] (waiting animations must never be advanced).
    pub fn allow_dialogue_advance_for_frame(
        &self,
        frame_seq: u64,
        expected_kind: DialogueKind,
    ) -> Option<DialogueDismissPermit<'_>> {
        self.allow_dialogue_advance_for_frame_with_stamina_exempt(frame_seq, expected_kind, false)
    }

    /// Authorize a single `LogicalKey::Interact` press bound to `(frame_seq, expected_kind)`,
    /// optionally allowing recoverable low-stamina alerts (`ZeroHunger` / `NoStaminaIcon` /
    /// `CenterToastPill`) to be bypassed without latching a stop alert so catch-dialogue
    /// settlement completes before `auto_eat` runs.
    pub fn allow_dialogue_advance_for_frame_with_stamina_exempt(
        &self,
        frame_seq: u64,
        expected_kind: DialogueKind,
        allow_recoverable_stamina: bool,
    ) -> Option<DialogueDismissPermit<'_>> {
        if expected_kind == DialogueKind::Waiting {
            return None;
        }
        let token = self.next_permit_token.fetch_add(1, Ordering::Relaxed) + 1;
        let mut permits = self
            .dialogue_permits
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        permits.push(DialoguePermitEntry {
            token,
            frame_seq,
            expected_kind,
            allow_recoverable_stamina,
        });
        Some(DialogueDismissPermit { guard: self, token })
    }

    /// Returns `true` if the hook has latched an unconsumed stamina alert.
    pub fn has_latched_stamina_alert(&self) -> bool {
        self.latched_stamina
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .is_some()
    }

    /// Consume and return any latched [`StaminaAlertEvent`] captured by the hook.
    pub fn take_latched_stamina_alert(&self) -> Option<StaminaAlertEvent> {
        self.latched_stamina
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take()
    }

    /// If a stamina alert was latched by the hook, immediately convert it into a unified
    /// [`RuntimeError::SafetyStop`] via `guard.trigger_stamina_safety_stop`.
    pub fn check_latched_stamina(
        &self,
        ctx: &TaskContext,
        guard: &FishingStopGuard,
    ) -> Result<(), RuntimeError> {
        self.check_latched_stamina_optional(ctx, Some(guard))
    }

    /// If a stamina alert was latched by the hook, immediately consume it and convert it into a
    /// unified [`RuntimeError::SafetyStop`] (using `guard` when present or standalone diagnostic
    /// fallback otherwise) without requiring a fresh frame capture.
    pub fn check_latched_stamina_optional(
        &self,
        ctx: &TaskContext,
        guard: Option<&FishingStopGuard>,
    ) -> Result<(), RuntimeError> {
        if let Some(ev) = self.take_latched_stamina_alert() {
            return Err(match guard {
                Some(g) => g.trigger_stamina_safety_stop(ctx, ev.alert, ev.snapshot, &ev.frame),
                None => trigger_standalone_stamina_safety_stop(
                    ctx,
                    ev.alert,
                    ev.snapshot,
                    &ev.frame,
                ),
            });
        }
        Ok(())
    }

    fn inspect_cached(&self, frame: &Frame) -> CachedGuardFrame {
        {
            let guard = self
                .cache
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if let Some(cached) = *guard {
                if cached.seq == frame.seq {
                    return cached;
                }
            }
        }

        let computed = match FrameView::new(frame) {
            Ok(view) => {
                let stamina_snapshot =
                    StaminaSnapshot::inspect_for_policy(&self.stamina, &view, self.stamina_policy);
                let stamina_alert = stamina_snapshot.first_alert(self.stamina_policy);
                let dialogue_kind = self.dialogue.detect_dialogue(&view).map(|h| h.kind);
                CachedGuardFrame {
                    seq: frame.seq,
                    dialogue_kind,
                    stamina_snapshot,
                    stamina_alert,
                }
            }
            Err(_) => CachedGuardFrame {
                seq: frame.seq,
                dialogue_kind: None,
                stamina_snapshot: StaminaSnapshot::default(),
                stamina_alert: None,
            },
        };

        let mut guard = self
            .cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *guard = Some(computed);
        computed
    }

    /// Evaluate the press-only pre-emit decision for `action` against `frame`.
    pub fn evaluate(&self, frame: &Frame, action: &InputAction) -> EmitGuardDecision {
        let state = self.inspect_cached(frame);

        // 1. `KeyDown(LogicalKey::QuickFood)` ALWAYS requires a single-use frame-bound
        //    `QuickFoodEatPermit` on a dialogue-free frame. Bypasses `stamina_alert` without
        //    latching `latched_stamina`; unpermitted, stale-frame, dialogue-present, or reused
        //    `Z` presses are strictly aborted.
        if matches!(action, InputAction::KeyDown(LogicalKey::QuickFood)) {
            let mut permits = self
                .quick_food_permits
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if state.dialogue_kind.is_none() {
                if let Some(idx) = permits.iter().rposition(|p| p.frame_seq == frame.seq) {
                    permits.remove(idx);
                    return EmitGuardDecision::Allow;
                }
            }
            return EmitGuardDecision::Abort(EmitBlockReason::Other(
                "fishing_quick_food_permit_required".into(),
            ));
        }

        // 2. Controlled exemptions bypassing `stamina_alert` without latching a stop:
        //    - Frame- & kind-bound `DialogueDismissPermit` (`KeyDown(Interact)` on non-`Waiting`
        //      dialogue) when either inside `auto_eat` recovery OR granted with
        //      `allow_recoverable_stamina == true` (for catch dialogue settlement under
        //      `auto_eat == true`) while any active alert is recoverable.
        //    - Frame-bound `StaminaRecoveryRetractPermit` (`MouseLeftDown` on dialogue-free frame)
        //      during an active `auto_eat` recovery session.
        let in_recovery = self.is_in_auto_eat_recovery();
        if matches!(action, InputAction::KeyDown(LogicalKey::Interact)) {
            let stamina_is_recoverable = state
                .stamina_alert
                .is_none_or(is_recoverable_stamina_alert);
            let mut permits = self
                .dialogue_permits
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if !permits.is_empty() {
                let any_exempt = in_recovery
                    || (stamina_is_recoverable
                        && permits.iter().any(|p| p.allow_recoverable_stamina));
                if any_exempt {
                    if let Some(kind) = state.dialogue_kind {
                        if kind != DialogueKind::Waiting {
                            if let Some(idx) = permits.iter().rposition(|p| {
                                p.frame_seq == frame.seq
                                    && p.expected_kind == kind
                                    && (in_recovery
                                        || (p.allow_recoverable_stamina && stamina_is_recoverable))
                            }) {
                                permits.remove(idx);
                                return EmitGuardDecision::Allow;
                            }
                        }
                    }
                    return EmitGuardDecision::Abort(EmitBlockReason::Other(
                        "fishing_dialogue_permit_mismatch".into(),
                    ));
                }
            }
        }

        if in_recovery && matches!(action, InputAction::MouseLeftDown(_)) {
            let mut permits = self
                .retract_permits
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if !permits.is_empty() {
                if state.dialogue_kind.is_none() {
                    if let Some(idx) = permits.iter().rposition(|p| p.frame_seq == frame.seq) {
                        permits.remove(idx);
                        return EmitGuardDecision::Allow;
                    }
                }
                return EmitGuardDecision::Abort(EmitBlockReason::Other(
                    "fishing_retract_permit_mismatch".into(),
                ));
            }
        }

        if let Some(alert) = state.stamina_alert {
            let mut latched = self
                .latched_stamina
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if latched.is_none() {
                *latched = Some(StaminaAlertEvent {
                    alert,
                    snapshot: state.stamina_snapshot,
                    frame: Arc::new(frame.clone()),
                });
            }
            return EmitGuardDecision::Abort(EmitBlockReason::Other(format!(
                "{FISHING_STAMINA_EMIT_BLOCK_PREFIX}{}",
                alert.code()
            )));
        }

        let mut permits = self
            .dialogue_permits
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if !permits.is_empty() {
            if matches!(action, InputAction::KeyDown(LogicalKey::Interact)) {
                if let Some(kind) = state.dialogue_kind {
                    if kind != DialogueKind::Waiting {
                        if let Some(idx) = permits
                            .iter()
                            .rposition(|p| p.frame_seq == frame.seq && p.expected_kind == kind)
                        {
                            // Atomically consume this single-use permit on first match so it
                            // cannot authorize repeated presses within the same scope.
                            permits.remove(idx);
                            return EmitGuardDecision::Allow;
                        }
                    }
                }
            }
            return EmitGuardDecision::Abort(EmitBlockReason::Other(
                "fishing_dialogue_permit_mismatch".into(),
            ));
        }

        if state.dialogue_kind.is_some() {
            return EmitGuardDecision::Abort(EmitBlockReason::Other(
                "fishing_dialogue_blocking_press".into(),
            ));
        }

        EmitGuardDecision::Allow
    }

    /// Build a [`PreEmitHook`] closure backed by this guard.
    pub fn into_hook(self: &Arc<Self>) -> PreEmitHook {
        let guard = Arc::clone(self);
        Arc::new(move |frame, action| guard.evaluate(frame, action))
    }

    /// Register this guard on `ctx`.
    pub fn register_on(self: &Arc<Self>, ctx: &TaskContext) {
        ctx.register_pre_emit_hook(self.into_hook());
    }
}

/// Extract the stamina alert code if `reason` came from a [`FishingPreEmitGuard`] stamina block.
pub fn stamina_code_from_emit_block(reason: &EmitBlockReason) -> Option<&str> {
    match reason {
        EmitBlockReason::Other(msg) => msg.strip_prefix(FISHING_STAMINA_EMIT_BLOCK_PREFIX),
        EmitBlockReason::HighQualityModal { .. } => None,
    }
}

static STANDALONE_STAMINA_DIAG_SEQ: AtomicU64 = AtomicU64::new(0);

fn trigger_standalone_stamina_safety_stop(
    ctx: &TaskContext,
    alert: StaminaAlert,
    snap: StaminaSnapshot,
    frame: &Arc<Frame>,
) -> RuntimeError {
    let _ = ctx.set_held_inputs(&HeldInputs::empty(), frame);
    let seq = STANDALONE_STAMINA_DIAG_SEQ.fetch_add(1, Ordering::Relaxed) + 1;
    let filename = format!("fishing_{}_{}_{}.png", alert.code(), frame.seq, seq);
    let _ = ctx.save_diagnostic(filename, Arc::clone(frame), Vec::new(), None);
    tracing::warn!(
        code = alert.code(),
        frame_seq = frame.seq,
        zero_hunger = snap.zero_hunger,
        no_stamina_icon = snap.no_stamina_icon,
        center_toast_pill = snap.center_toast_pill,
        food_slot_empty = snap.food_slot_empty,
        "fishing stamina safety stop triggered (standalone hook path)"
    );
    RuntimeError::SafetyStop {
        code: alert.code().to_string(),
        message: alert.message(),
    }
}

/// Convert a press-blocking error into a unified stamina [`RuntimeError::SafetyStop`] whenever
/// either the shared [`FishingPreEmitGuard`] (passed directly or attached to `guard`) latched a
/// [`StaminaAlertEvent`] or `err` carries a stamina block code.
///
/// Consumes any latched [`StaminaAlertEvent`] atomically ONCE, guarantees held inputs are released
/// first, and saves a UID-masked diagnostic of the exact triggering frame.
pub fn resolve_stamina_emit_block(
    ctx: &TaskContext,
    guard: Option<&FishingStopGuard>,
    pre_emit_guard: Option<&FishingPreEmitGuard>,
    fallback_frame: &Arc<Frame>,
    err: RuntimeError,
) -> RuntimeError {
    let effective_pre = pre_emit_guard.or_else(|| guard.and_then(FishingStopGuard::pre_emit_guard));
    if let Some(ev) = effective_pre.and_then(FishingPreEmitGuard::take_latched_stamina_alert) {
        return match guard {
            Some(g) => g.trigger_stamina_safety_stop(ctx, ev.alert, ev.snapshot, &ev.frame),
            None => trigger_standalone_stamina_safety_stop(ctx, ev.alert, ev.snapshot, &ev.frame),
        };
    }
    if let RuntimeError::EmitBlocked(ref reason) = err {
        if let Some(code) = stamina_code_from_emit_block(reason) {
            let alert = match code {
                "stamina_zero_hunger" => StaminaAlert::ZeroHunger {
                    food_slot_empty: false,
                },
                "stamina_no_stamina_icon" => StaminaAlert::NoStaminaIcon,
                "stamina_center_toast" => StaminaAlert::CenterToastPill,
                "stamina_food_slot_empty" => StaminaAlert::FoodSlotEmpty,
                _ => StaminaAlert::NoStaminaIcon,
            };
            let trig_frame = ctx
                .latest_frame()
                .unwrap_or_else(|| Arc::clone(fallback_frame));
            return match guard {
                Some(g) => g.trigger_stamina_safety_stop(
                    ctx,
                    alert,
                    StaminaSnapshot::default(),
                    &trig_frame,
                ),
                None => trigger_standalone_stamina_safety_stop(
                    ctx,
                    alert,
                    StaminaSnapshot::default(),
                    &trig_frame,
                ),
            };
        }
    }
    err
}

//! Shared fishing target quality policy, stop-limit guardrails, stamina safety stop,
//! and press-only `PreEmitHook` popup/dialogue/stamina protection.

use crate::game::LogicalKey;
use crate::platform::{Frame, HeldInputs, InputAction};
use crate::runtime::{
    compute_catch_rate_pct, compute_fishing_progress, compute_rate_per_hour, EmitBlockReason,
    EmitGuardDecision, FishingLiveTelemetry, PreEmitHook, RuntimeError, TaskContext, TaskTelemetry,
};
use crate::tasks::coastal::CoastalFishingConfig;
use crate::tasks::fishing::ai::FishDetection;
use crate::tasks::fishing::ledger::FishingLedgerStore;
use crate::tasks::fishing::vision::{
    DialogueDetector, DialogueKind, StaminaVision, EMPTY_SLOT_GRAY_CC_THRESHOLD,
};
use crate::tasks::pond::PondFishingConfig;
use crate::vision::cv::FrameView;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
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

fn is_zero_u32(v: &u32) -> bool {
    *v == 0
}

/// Cumulative counters for a fishing session.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FishingSessionStats {
    pub casts: u32,
    pub catches: u32,
    pub new_catches: u32,
    #[serde(default)]
    pub gold_shadow_catches: u32,
    pub escaped: u32,
    pub cancelled: u32,
    pub timed_out: u32,
    pub red_line_releases: u32,
    pub dialogues_dismissed: u32,
    #[serde(default)]
    pub auto_eats: u32,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub cancel_reasons: BTreeMap<String, u32>,
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub approach_blocked: u32,
}

impl FishingSessionStats {
    /// Compute monotonic per-field increments since `prev` (for incremental ledger accounting).
    pub fn delta_since(&self, prev: &Self) -> Self {
        let mut cancel_reasons = BTreeMap::new();
        for (k, &v) in &self.cancel_reasons {
            let prev_v = prev.cancel_reasons.get(k).copied().unwrap_or(0);
            let diff = v.saturating_sub(prev_v);
            if diff > 0 {
                cancel_reasons.insert(k.clone(), diff);
            }
        }
        Self {
            casts: self.casts.saturating_sub(prev.casts),
            catches: self.catches.saturating_sub(prev.catches),
            new_catches: self.new_catches.saturating_sub(prev.new_catches),
            gold_shadow_catches: self
                .gold_shadow_catches
                .saturating_sub(prev.gold_shadow_catches),
            escaped: self.escaped.saturating_sub(prev.escaped),
            cancelled: self.cancelled.saturating_sub(prev.cancelled),
            timed_out: self.timed_out.saturating_sub(prev.timed_out),
            red_line_releases: self
                .red_line_releases
                .saturating_sub(prev.red_line_releases),
            dialogues_dismissed: self
                .dialogues_dismissed
                .saturating_sub(prev.dialogues_dismissed),
            auto_eats: self.auto_eats.saturating_sub(prev.auto_eats),
            cancel_reasons,
            approach_blocked: self.approach_blocked.saturating_sub(prev.approach_blocked),
        }
    }

    /// Add incremental `delta` into `self` with saturating arithmetic.
    pub fn add_assign_delta(&mut self, delta: &Self) {
        self.casts = self.casts.saturating_add(delta.casts);
        self.catches = self.catches.saturating_add(delta.catches);
        self.new_catches = self.new_catches.saturating_add(delta.new_catches);
        self.gold_shadow_catches = self
            .gold_shadow_catches
            .saturating_add(delta.gold_shadow_catches);
        self.escaped = self.escaped.saturating_add(delta.escaped);
        self.cancelled = self.cancelled.saturating_add(delta.cancelled);
        self.timed_out = self.timed_out.saturating_add(delta.timed_out);
        self.red_line_releases = self
            .red_line_releases
            .saturating_add(delta.red_line_releases);
        self.dialogues_dismissed = self
            .dialogues_dismissed
            .saturating_add(delta.dialogues_dismissed);
        self.auto_eats = self.auto_eats.saturating_add(delta.auto_eats);
        for (k, &v) in &delta.cancel_reasons {
            if v > 0 {
                let entry = self.cancel_reasons.entry(k.clone()).or_insert(0);
                *entry = entry.saturating_add(v);
            }
        }
        self.approach_blocked = self.approach_blocked.saturating_add(delta.approach_blocked);
    }

    /// Returns `true` when every counter is zero.
    pub fn is_zero(&self) -> bool {
        self.casts == 0
            && self.catches == 0
            && self.new_catches == 0
            && self.gold_shadow_catches == 0
            && self.escaped == 0
            && self.cancelled == 0
            && self.timed_out == 0
            && self.red_line_releases == 0
            && self.dialogues_dismissed == 0
            && self.auto_eats == 0
            && self.cancel_reasons.values().all(|&v| v == 0)
            && self.approach_blocked == 0
    }
}

/// Minimum interval between pure timer/progress telemetry updates (phase, `danger`, and counter
/// transitions bypass this throttle and publish immediately).
const TELEMETRY_THROTTLE_INTERVAL: Duration = Duration::from_millis(150);

struct LiveTrackingState {
    mode: &'static str,
    ledger: Option<Arc<FishingLedgerStore>>,
    session_registered: bool,
    synced_stats: FishingSessionStats,
    last_ledger_sync_at: Instant,
    last_catch_wall_ms: Option<u64>,
    last_emitted_at: Option<Instant>,
    last_emitted_phase: &'static str,
    last_emitted_danger: bool,
    last_emitted_stats: FishingSessionStats,
    last_catches_seen: u32,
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
    active_cast_is_gold: Option<bool>,
    live_tracking: Option<LiveTrackingState>,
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
            active_cast_is_gold: None,
            live_tracking: None,
            diag_counter: AtomicU64::new(0),
            pre_emit_guard: None,
        }
    }

    /// Enable throttled live telemetry publishing (`TaskContext::update_telemetry`) and incremental
    /// daily ledger accounting (`FishingLedgerStore`) for this fishing session (`"pond"` / `"coastal"`).
    pub fn configure_live_tracking(
        &mut self,
        mode: &'static str,
        ledger: Option<Arc<FishingLedgerStore>>,
    ) {
        self.live_tracking = Some(LiveTrackingState {
            mode,
            ledger,
            session_registered: false,
            synced_stats: self.stats.clone(),
            last_ledger_sync_at: self.started_at,
            last_catch_wall_ms: None,
            last_emitted_at: None,
            last_emitted_phase: "",
            last_emitted_danger: false,
            last_emitted_stats: self.stats.clone(),
            last_catches_seen: self.stats.catches,
        });
    }

    /// Record whether the currently aimed/cast target is a gold-shadow fish (`fish_det.is_gold`).
    /// Consumed and cleared automatically in `note_catch`, `note_escaped`, `note_cancelled`, and
    /// `note_timed_out` so all catch paths (`CaughtIdle`, `NewCatchDialogue`, `EarlyDialogue`) stay
    /// consistent without widening `run_reel_loop`'s signature (R7).
    pub fn set_active_cast_is_gold(&mut self, is_gold: bool) {
        self.active_cast_is_gold = Some(is_gold);
    }

    /// Clear any pending active-cast gold-shadow tag without incrementing a counter.
    pub fn clear_active_cast_target(&mut self) {
        self.active_cast_is_gold = None;
    }

    /// Publish a live fishing telemetry snapshot and commit incremental deltas to the ledger.
    ///
    /// - Emits immediately on phase change, `danger` toggle, counter change, or `force == true`.
    /// - Throttles unchanged timer-only refreshes (e.g. `22 ms` `run_reel_loop` polls) to
    ///   `150 ms` so unchanged frames perform zero heap allocations.
    pub fn publish_telemetry(
        &mut self,
        ctx: &TaskContext,
        phase: &'static str,
        danger: bool,
        detail: &str,
        force: bool,
    ) {
        let Some(ref mut lt) = self.live_tracking else {
            return;
        };
        let now = ctx.now();
        let phase_changed = lt.last_emitted_phase != phase;
        let danger_changed = lt.last_emitted_danger != danger;
        let stats_changed = lt.last_emitted_stats != self.stats;
        let interval_due = lt
            .last_emitted_at
            .map_or(true, |prev| now.saturating_duration_since(prev) >= TELEMETRY_THROTTLE_INTERVAL);

        if !force && !phase_changed && !danger_changed && !stats_changed && !interval_due {
            return;
        }

        let wall_ms = ctx.system_time_ms();
        if self.stats.catches > lt.last_catches_seen {
            lt.last_catch_wall_ms = Some(wall_ms);
            lt.last_catches_seen = self.stats.catches;
        }

        let elapsed_secs = now.saturating_duration_since(self.started_at).as_secs();
        let telemetry = TaskTelemetry::Fishing(FishingLiveTelemetry {
            mode: lt.mode.to_string(),
            phase: phase.to_string(),
            danger,
            progress: compute_fishing_progress(
                self.stats.catches,
                self.policy.max_catches,
                elapsed_secs,
                self.policy.max_duration_min,
            ),
            detail: detail.to_string(),
            stats: self.stats.clone(),
            elapsed_secs,
            catches_per_hour: compute_rate_per_hour(self.stats.catches, elapsed_secs),
            catch_rate_pct: compute_catch_rate_pct(self.stats.catches, self.stats.casts),
            last_catch_ms: lt.last_catch_wall_ms,
        });
        ctx.update_telemetry(telemetry);

        lt.last_emitted_at = Some(now);
        lt.last_emitted_phase = phase;
        lt.last_emitted_danger = danger;
        lt.last_emitted_stats = self.stats.clone();

        if let Some(ref ledger) = lt.ledger {
            let delta = self.stats.delta_since(&lt.synced_stats);
            let whole_secs = now
                .saturating_duration_since(lt.last_ledger_sync_at)
                .as_secs();
            let new_session = !lt.session_registered;
            if !delta.is_zero() || whole_secs > 0 || new_session || force {
                if let Err(err) = ledger.record_delta(
                    wall_ms,
                    lt.mode,
                    &delta,
                    whole_secs,
                    new_session,
                    force,
                ) {
                    tracing::warn!(error = %err, "failed to persist fishing ledger checkpoint");
                }
                lt.session_registered = true;
                lt.synced_stats = self.stats.clone();
                if whole_secs > 0 {
                    lt.last_ledger_sync_at += Duration::from_secs(whole_secs);
                }
            }
        }
    }

    /// Force a final telemetry snapshot and synchronous ledger persistence checkpoint on exit.
    pub fn finish_live_tracking(&mut self, ctx: &TaskContext, detail: &str) {
        let phase = self
            .live_tracking
            .as_ref()
            .map(|lt| {
                if lt.last_emitted_phase.is_empty() {
                    "patrol"
                } else {
                    lt.last_emitted_phase
                }
            })
            .unwrap_or("patrol");
        self.publish_telemetry(ctx, phase, false, detail, true);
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

    /// Clone the attached shared [`Arc<FishingPreEmitGuard>`], if any (avoids holding an immutable
    /// borrow on `self` when `&mut FishingStopGuard` is also needed for telemetry updates).
    pub fn pre_emit_guard_arc(&self) -> Option<Arc<FishingPreEmitGuard>> {
        self.pre_emit_guard.clone()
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
        if self.active_cast_is_gold.take() == Some(true) {
            self.stats.gold_shadow_catches = self.stats.gold_shadow_catches.saturating_add(1);
        }
        self.last_catch_at = now;
    }

    pub fn note_escaped(&mut self) {
        self.active_cast_is_gold = None;
        self.stats.escaped = self.stats.escaped.saturating_add(1);
    }

    pub fn note_cancelled(&mut self) {
        self.active_cast_is_gold = None;
        self.stats.cancelled = self.stats.cancelled.saturating_add(1);
    }

    pub fn note_cancelled_reason(&mut self, reason: &str) {
        self.active_cast_is_gold = None;
        self.stats.cancelled = self.stats.cancelled.saturating_add(1);
        let entry = self
            .stats
            .cancel_reasons
            .entry(reason.to_string())
            .or_insert(0);
        *entry = entry.saturating_add(1);
    }

    pub fn note_approach_blocked(&mut self) {
        self.stats.approach_blocked = self.stats.approach_blocked.saturating_add(1);
    }

    pub fn note_timed_out(&mut self) {
        self.active_cast_is_gold = None;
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

    /// Save a UID-masked diagnostic screenshot + atomic JSON sidecar for a fishing safety event if enabled in policy.
    pub fn save_safety_diagnostic_png(&self, ctx: &TaskContext, code: &str, frame: &Arc<Frame>) {
        if self.policy.save_safety_diagnostics {
            let seq = self.diag_counter.fetch_add(1, Ordering::Relaxed) + 1;
            let filename = format!("fishing_{code}_{}_{}.png", frame.seq, seq);
            let meta = serde_json::json!({
                "code": code,
                "frame_seq": frame.seq,
                "stats": self.stats,
            });
            let json_str = serde_json::to_string_pretty(&meta).unwrap_or_else(|_| "{}".into());
            let _ = ctx.save_diagnostic_with_metadata(
                filename,
                Arc::clone(frame),
                Vec::new(),
                None,
                json_str,
            );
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
    let meta = serde_json::json!({
        "code": alert.code(),
        "frame_seq": frame.seq,
        "zero_hunger": snap.zero_hunger,
        "no_stamina_icon": snap.no_stamina_icon,
        "center_toast_pill": snap.center_toast_pill,
        "food_slot_empty": snap.food_slot_empty,
    });
    let json_str = serde_json::to_string_pretty(&meta).unwrap_or_else(|_| "{}".into());
    let _ = ctx.save_diagnostic_with_metadata(
        filename,
        Arc::clone(frame),
        Vec::new(),
        None,
        json_str,
    );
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::platform::{Clock, FrameSlot, MockClock, MockInputController};
    use crate::runtime::{DiagnosticWriter, StopSignal, TaskTelemetry};
    use crate::tasks::fishing::ledger::FishingLedgerMode;

    fn utc_ms(year: i32, month: u8, day: u8, hour: u8, minute: u8, second: u8) -> u64 {
        let y = i64::from(year) - i64::from(month <= 2);
        let era = if y >= 0 { y } else { y - 399 } / 400;
        let yoe = (y - era * 400) as u64;
        let m = u64::from(month);
        let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + u64::from(day) - 1;
        let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
        let days = era * 146_097 + (doe as i64) - 719_468;
        let secs = (days as u64) * 86_400
            + u64::from(hour) * 3_600
            + u64::from(minute) * 60
            + u64::from(second);
        secs * 1_000
    }

    #[test]
    fn stop_guard_gold_shadow_throttled_telemetry_and_mock_clock_cutover() {
        // Anchor MockClock at 2027-01-02 05:59:40 UTC (20s before 06:00 game-day rollover).
        let t0_ms = utc_ms(2027, 1, 2, 5, 59, 40);
        let clock = Arc::new(MockClock::with_system_time_ms(t0_ms));
        let ledger = FishingLedgerStore::new_with_options(FishingLedgerMode::MemoryOnly, 30_000, true);
        let published: Arc<Mutex<Vec<TaskTelemetry>>> = Arc::new(Mutex::new(Vec::new()));
        let pub_clone = Arc::clone(&published);

        let ctx = TaskContext::new(
            1,
            Arc::new(FrameSlot::new()),
            Arc::new(MockInputController::new()),
            Arc::new(StopSignal::new()),
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(DiagnosticWriter::with_defaults(std::env::temp_dir())),
            None,
        )
        .with_telemetry_updater(Some(Arc::new(move |t| {
            pub_clone.lock().unwrap().push(t);
        })))
        .with_fishing_ledger(Some(Arc::clone(&ledger)));

        let mut guard = FishingStopGuard::new(FishingStopPolicy::default(), ctx.now());
        guard.configure_live_tracking("pond", ctx.fishing_ledger().cloned());

        // 1. Gold target caught via CaughtIdle (`is_new = false`) -> gold_shadow_catches = 1.
        guard.set_active_cast_is_gold(true);
        guard.note_cast();
        guard.note_catch(ctx.now(), false);
        guard.publish_telemetry(&ctx, "reel", false, "钓获成功", false);
        assert_eq!(guard.stats().catches, 1);
        assert_eq!(guard.stats().gold_shadow_catches, 1);

        // 2. Gold target escapes -> clears gold tag; next normal catch must NOT increment gold.
        guard.set_active_cast_is_gold(true);
        guard.note_cast();
        guard.note_escaped();
        guard.note_cast();
        guard.note_catch(ctx.now(), true); // normal fish (`is_new = true`, no gold tag set)
        assert_eq!(guard.stats().catches, 2);
        assert_eq!(guard.stats().new_catches, 1);
        assert_eq!(guard.stats().gold_shadow_catches, 1);

        // 3. Throttling on 22 ms reel polls: 5 unchanged polls emit only once (after stats change),
        //    while toggling `danger: false -> true` emits IMMEDIATELY 22 ms later.
        published.lock().unwrap().clear();
        guard.publish_telemetry(&ctx, "reel", false, "拉线中", false);
        assert_eq!(published.lock().unwrap().len(), 1);
        for _ in 0..4 {
            clock.advance(Duration::from_millis(22));
            guard.publish_telemetry(&ctx, "reel", false, "拉线中", false);
        }
        assert_eq!(
            published.lock().unwrap().len(),
            1,
            "unchanged 22 ms reel polls within 150 ms must throttle without emitting"
        );
        clock.advance(Duration::from_millis(22));
        guard.publish_telemetry(&ctx, "reel", true, "红线松手避险", false);
        assert_eq!(
            published.lock().unwrap().len(),
            2,
            "danger toggle must bypass throttle and emit immediately"
        );

        // 4. Advance MockClock past 06:00:00 UTC (+30s -> 06:00:10) and catch another gold fish.
        clock.advance(Duration::from_secs(30));
        guard.set_active_cast_is_gold(true);
        guard.note_cast();
        guard.note_catch(ctx.now(), true);
        guard.finish_live_tracking(&ctx, "任务完成");

        assert_eq!(guard.stats().catches, 3);
        assert_eq!(guard.stats().gold_shadow_catches, 2);

        // Verify ledger attribution across 05:59 -> 06:00 with ZERO double-counting:
        let before_cut = ledger.daily_report(t0_ms);
        assert_eq!(before_cut.game_day, "2027-01-01");
        assert_eq!(before_cut.stats.catches, 2);
        assert_eq!(before_cut.stats.gold_shadow_catches, 1);

        let after_cut = ledger.daily_report(ctx.system_time_ms());
        assert_eq!(after_cut.game_day, "2027-01-02");
        assert_eq!(after_cut.stats.catches, 1);
        assert_eq!(after_cut.stats.gold_shadow_catches, 1);
        assert_eq!(
            before_cut.stats.catches + after_cut.stats.catches,
            guard.stats().catches,
            "total catches across rollover must match session catches with zero double-counting"
        );
    }
}

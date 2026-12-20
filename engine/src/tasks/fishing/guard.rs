//! Shared fishing target quality policy, stop-limit guardrails, stamina safety stop,
//! and press-only `PreEmitHook` popup/dialogue/stamina protection.

use crate::game::LogicalKey;
use crate::platform::{Frame, HeldInputs, InputAction};
use crate::runtime::{
    EmitBlockReason, EmitGuardDecision, PreEmitHook, RuntimeError, TaskContext,
};
use crate::tasks::coastal::CoastalFishingConfig;
use crate::tasks::fishing::ai::FishDetection;
use crate::tasks::fishing::vision::{DialogueDetector, StaminaVision};
use crate::tasks::pond::PondFishingConfig;
use crate::vision::cv::FrameView;
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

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
    /// Trigger `SafetyStop` on language-agnostic top-center dark toast pill (default `true`).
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
            stop_on_center_toast_pill: true,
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

/// Snapshot of all four zero-OCR [`StaminaVision`] signals evaluated on a single frame.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StaminaSnapshot {
    pub zero_hunger: bool,
    pub no_stamina_icon: bool,
    pub center_toast_pill: bool,
    pub food_slot_empty: bool,
}

impl StaminaSnapshot {
    /// Evaluate all four zero-OCR signals on `view`.
    pub fn inspect(stamina: &StaminaVision, view: &FrameView<'_>) -> Self {
        Self {
            zero_hunger: stamina.is_zero_hunger(view),
            no_stamina_icon: stamina.has_no_stamina_icon(view),
            center_toast_pill: stamina.has_center_toast_pill(view),
            food_slot_empty: stamina.is_food_slot_empty(view),
        }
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
        }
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
        }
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

    /// Evaluate all four zero-OCR stamina signals on `view`.
    ///
    /// When an alert triggers under `self.policy.stamina_policy`:
    /// 1. Immediately releases all held keys & mouse buttons via the TTL-exempt pure-release path
    ///    (never emitting `MoveAbs`).
    /// 2. Optionally enqueues a UID-masked diagnostic screenshot (`DiagnosticWriter`).
    /// 3. Returns `Err(RuntimeError::SafetyStop { code, message })`.
    pub fn check_stamina(
        &self,
        ctx: &TaskContext,
        stamina: &StaminaVision,
        frame: &Arc<Frame>,
        view: &FrameView<'_>,
    ) -> Result<StaminaSnapshot, RuntimeError> {
        let snap = StaminaSnapshot::inspect(stamina, view);
        if let Some(alert) = snap.first_alert(self.policy.stamina_policy) {
            // Pure-release all held keys & mouse buttons immediately (TTL- and hook-exempt).
            let _ = ctx.set_held_inputs(&HeldInputs::empty(), frame);
            if self.policy.save_safety_diagnostics {
                let seq = self.diag_counter.fetch_add(1, Ordering::Relaxed) + 1;
                let filename = format!("fishing_{}_{}_{}.png", alert.code(), frame.seq, seq);
                let _ = ctx.save_diagnostic(filename, Arc::clone(frame), Vec::new(), None);
            }
            tracing::warn!(
                code = alert.code(),
                frame_seq = frame.seq,
                zero_hunger = snap.zero_hunger,
                no_stamina_icon = snap.no_stamina_icon,
                center_toast_pill = snap.center_toast_pill,
                food_slot_empty = snap.food_slot_empty,
                "fishing stamina safety stop triggered"
            );
            return Err(RuntimeError::SafetyStop {
                code: alert.code().to_string(),
                message: alert.message(),
            });
        }
        Ok(snap)
    }
}

// ===========================================================================
// Press-Only `PreEmitHook` Safety Guard (Dialogue / Stamina)
// ===========================================================================

#[derive(Debug, Clone, Copy, Default)]
struct CachedGuardFrame {
    seq: u64,
    dialogue_present: bool,
    stamina_alert: Option<StaminaAlert>,
}

/// Shared state driving the press-only fishing [`PreEmitHook`].
///
/// - **Never blocks pure releases** (`*Up`, `ReleaseAll`, pure-release `set_held_inputs`) or
///   cursor/camera movement (`MoveAbs`, `MoveRel3d`), because `TaskContext::run_pre_emit_hooks`
///   exclusively invokes hooks for press-class actions (`KeyDown`, `MouseLeftDown`, `MouseRightDown`).
/// - Blocks unexpected press-class actions whenever a zero-OCR stamina alert or unpermitted
///   dialogue overlay is visible on the latest frame.
/// - While a [`DialogueDismissPermit`] is held, permits `KeyDown(LogicalKey::Interact)` (and
///   optionally `KeyDown(LogicalKey::Cancel)`) to dismiss catch dialogues while still blocking
///   stray movement or casting presses.
pub struct FishingPreEmitGuard {
    dialogue: Arc<DialogueDetector>,
    stamina: Arc<StaminaVision>,
    stamina_policy: StaminaGuardPolicy,
    allow_dialogue_dismiss: AtomicBool,
    cache: Mutex<Option<CachedGuardFrame>>,
}

/// RAII scope authorizing dialogue dismissal presses (`LogicalKey::Interact`) in [`FishingPreEmitGuard`].
pub struct DialogueDismissPermit<'a> {
    guard: &'a FishingPreEmitGuard,
}

impl Drop for DialogueDismissPermit<'_> {
    fn drop(&mut self) {
        self.guard
            .allow_dialogue_dismiss
            .store(false, Ordering::Release);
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
            allow_dialogue_dismiss: AtomicBool::new(false),
            cache: Mutex::new(None),
        })
    }

    /// Authorize dialogue-dismissal key taps (`LogicalKey::Interact`) until the returned permit drops.
    pub fn allow_dialogue_dismiss(&self) -> DialogueDismissPermit<'_> {
        self.allow_dialogue_dismiss.store(true, Ordering::Release);
        DialogueDismissPermit { guard: self }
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
                let stamina_alert = StaminaSnapshot::inspect(&self.stamina, &view)
                    .first_alert(self.stamina_policy);
                let dialogue_present = self.dialogue.detect_dialogue(&view).is_some();
                CachedGuardFrame {
                    seq: frame.seq,
                    dialogue_present,
                    stamina_alert,
                }
            }
            Err(_) => CachedGuardFrame {
                seq: frame.seq,
                dialogue_present: false,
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

        if let Some(alert) = state.stamina_alert {
            return EmitGuardDecision::Abort(EmitBlockReason::Other(format!(
                "fishing_stamina_alert:{}",
                alert.code()
            )));
        }

        if state.dialogue_present {
            let dismiss_allowed = self.allow_dialogue_dismiss.load(Ordering::Acquire);
            if dismiss_allowed && matches!(action, InputAction::KeyDown(LogicalKey::Interact)) {
                return EmitGuardDecision::Allow;
            }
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

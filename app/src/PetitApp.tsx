import { cleanup, Scroll, signal, Text, View } from "nsh";
import { Tab, Tabs } from "nsh/base";
import { Application, Window } from "nsh/desktop";
import {
  type BridgeClient,
  canonicalStopReasonKey,
  cloneAppConfig,
  configsEqual,
  createFallbackConfig,
  formatEngineError,
  formatStopReason,
  isEngineActivePhase,
  isNormalStopReason,
  NativeBridgeClient,
  parseStopReasonDetail,
} from "./bridge";
import { AlertBanner, type DismissibleAlert } from "./components/AlertBanner";
import { CoastalTab } from "./components/CoastalTab";
import { ControlHeader } from "./components/ControlHeader";
import { CookingTab } from "./components/CookingTab";
import { U32_MAX } from "./components/FormPrimitives";
import { LiveTelemetryStrip } from "./components/LiveTelemetryStrip";
import { type ClipboardWriteFn, LogPanel } from "./components/LogPanel";
import { PondTab } from "./components/PondTab";
import {
  type DiagnosticsErrorState,
  SettingsTab,
} from "./components/SettingsTab";
import type {
  AppConfig,
  BridgeError,
  CookMaxQuality,
  EngineStatusSnapshot,
  FishingDailyReport,
  LogEntry,
  LogLevelFilter,
  OverlayAnchorMode,
  OverlayDisplayMode,
  OverlayPosition,
  OverlayScope,
  PondAimMode,
  PondPatrolMode,
  PondRouteMode,
  ReadinessReport,
  ResolvedAssets,
  StopReason,
  TabId,
  TargetFishQuality,
  TaskKind,
  ValidationReport,
} from "./types";

const MAX_UI_LOGS = 500;
const LOG_POLL_LIMIT = 512;
const DEFAULT_POLL_INTERVAL_MS = 250;

export interface PetitAppProps {
  bridge?: BridgeClient;
  writeClipboardText?: ClipboardWriteFn;
  pollIntervalMs?: number;
}

const FALLBACK_STATUS: EngineStatusSnapshot = {
  phase: { kind: "idle" },
  estop_vk: 0x79,
  freeze_threshold_ms: 1500,
  telemetry: null,
  starting: false,
  wedged: false,
  tracing_degraded: false,
  backend: "live",
  config_path: "petit-kit.json",
  base_dir: ".",
  config_load_error: null,
};

const TAB_ITEMS: ReadonlyArray<{
  id: TabId;
  label: string;
  testID: string;
}> = [
  { id: "cooking", label: "自动做菜", testID: "tab-cooking" },
  { id: "pond", label: "池塘钓鱼", testID: "tab-pond" },
  { id: "coastal", label: "海钓", testID: "tab-coastal" },
  { id: "settings", label: "设置", testID: "tab-settings" },
];

function formatErrorSummary(err: BridgeError): string {
  const formatted = formatEngineError(err);
  return formatted.detail
    ? `${formatted.title}：${formatted.detail}`
    : formatted.title;
}

function makeStopKey(
  epoch: number,
  runId: number,
  reason: StopReason,
): string {
  return `${epoch}:${runId}:${canonicalStopReasonKey(reason)}`;
}

export function PetitApp(props: PetitAppProps) {
  const ownsBridge = !props.bridge;
  const bridge: BridgeClient = props.bridge ?? new NativeBridgeClient();
  const pollMs = props.pollIntervalMs ?? DEFAULT_POLL_INTERVAL_MS;

  const initialStatusRes = bridge.statusSnapshot();
  const initialStatus: EngineStatusSnapshot = initialStatusRes.ok
    ? initialStatusRes.data
    : { ...FALLBACK_STATUS };

  const initialConfigRes = bridge.loadConfig();
  const initialSavedConfig: AppConfig | null = initialConfigRes.ok
    ? cloneAppConfig(initialConfigRes.data.config)
    : null;
  const initialDraftConfig: AppConfig = initialSavedConfig
    ? cloneAppConfig(initialSavedConfig)
    : createFallbackConfig();
  const initialResolvedAssets: ResolvedAssets | null = initialConfigRes.ok
    ? initialConfigRes.data.resolved_assets
    : null;
  const initialConfigPath = initialConfigRes.ok
    ? initialConfigRes.data.config_path
    : initialStatus.config_path;
  const initialConfigUnavailableError: string | null =
    !initialConfigRes.ok && initialStatus.config_load_error === null
      ? formatErrorSummary(initialConfigRes.error)
      : null;

  const initialLogsRes = bridge.logsAfter(0, LOG_POLL_LIMIT);
  const initialLogEntries: LogEntry[] = initialLogsRes.ok
    ? initialLogsRes.data.entries.slice(-MAX_UI_LOGS)
    : [];
  let lastFetchedSeq = initialLogsRes.ok ? initialLogsRes.data.latest_seq : 0;
  // RR5: Track whether the log cursor has been established (even when initial latest_seq === 0).
  let logCursorInitialized = initialLogsRes.ok;
  let clearedBeforeSeq = 0;

  const initialDailyRes = bridge.fishingDailyReport();
  const initialDailyReport: FishingDailyReport | null = initialDailyRes.ok
    ? initialDailyRes.data
    : null;

  const status = signal<EngineStatusSnapshot>(initialStatus);
  const dailyReport = signal<FishingDailyReport | null>(initialDailyReport);
  const nowMs = signal<number>(Date.now());
  const activeTab = signal<TabId>("cooking");
  const selectedTask = signal<TaskKind>("cooking");

  const savedConfig = signal<AppConfig | null>(initialSavedConfig);
  const draftConfig = signal<AppConfig>(initialDraftConfig);
  const resolvedAssets = signal<ResolvedAssets | null>(initialResolvedAssets);
  const configPath = signal<string>(initialConfigPath);
  const configUnavailableError = signal<string | null>(
    initialConfigUnavailableError,
  );
  const emptyFields = signal<Record<string, boolean>>({});

  const readiness = signal<ReadinessReport | null>(null);
  const readinessError = signal<string | null>(null);
  const refreshingReadiness = signal<boolean>(true);
  const validation = signal<ValidationReport | null>(null);
  const validationLoading = signal<boolean>(true);

  const startInFlight = signal<boolean>(false);
  const stopInFlight = signal<boolean>(false);
  // RR1: Synchronous quit lock preventing new launches/mutations during async quitRequest.
  const quitting = signal<boolean>(false);
  // RR2: Retain authoritative running handle when statusSnapshot polling fails after startTask ok.
  const confirmedRunningRunId = signal<number | null>(
    initialStatus.phase.kind === "running" ? initialStatus.phase.run_id : null,
  );
  const statusPollError = signal<string | null>(
    initialStatusRes.ok ? null : formatErrorSummary(initialStatusRes.error),
  );
  const logsPollError = signal<string | null>(
    initialLogsRes.ok ? null : formatErrorSummary(initialLogsRes.error),
  );

  const alert = signal<DismissibleAlert | null>(null);
  const diagnosticsError = signal<DiagnosticsErrorState | null>(null);
  const logsError = signal<DiagnosticsErrorState | null>(null);
  const saveFeedback = signal<string | null>(null);
  const overlayPreview = signal<boolean>(
    Boolean(initialStatus.overlay_preview),
  );

  const logs = signal<LogEntry[]>(initialLogEntries);
  const droppedLogCount = signal<number>(0);
  const logFilter = signal<LogLevelFilter>("ALL");

  let readinessReqId = 0;
  let validateReqId = 0;
  let openDiagGen = 0;
  let openLogsGen = 0;
  let activeStartGen = 0;
  let preemptedStartGen = 0;
  // RR3: Only advance uiEpoch / clear handledStopKey on authoritative new-run proof
  // (leaving historical Stopped or receiving startTask ok:true), never merely on clicking Start.
  let uiEpoch = 0;
  let leftPreviousStopped = initialStatus.phase.kind !== "stopped";
  let handledStopKey: string | null =
    initialStatus.phase.kind === "stopped"
      ? makeStopKey(0, initialStatus.phase.run_id, initialStatus.phase.reason)
      : null;
  // R3-2: Track a structured StopReason already surfaced from a failed startTask while status
  // polling was degraded, so subsequent poll recovery with that same StopReason does not re-pop.
  let shownStartFailureReasonJson: string | null = null;
  // R4-1: Track a stop event already handled by polling/stop reconciliation during the current
  // in-flight start generation, so a delayed startTask failure with the same reason never re-pops
  // a banner the user already saw and dismissed.
  let handledStopDuringStart: { startGen: number; reasonKey: string } | null =
    null;
  // RR4: Preserve user draft when retrying a failed loadConfig() after a dirty start.
  let preserveDraftOnRetry = false;
  let exitStopDone = false;
  let disposed = false;
  let feedbackTimer: ReturnType<typeof setTimeout> | null = null;
  let lastStatusJson = JSON.stringify(initialStatus);
  let lastDailyReportJson = JSON.stringify(initialDailyReport);
  let dailyReportPollTick = 0;

  const syncDailyReport = () => {
    const res = bridge.fishingDailyReport();
    if (!res.ok) return;
    const nextJson = JSON.stringify(res.data);
    if (nextJson !== lastDailyReportJson) {
      lastDailyReportJson = nextJson;
      dailyReport.set(res.data);
    }
  };

  const combinedPollError = () => {
    const sErr = statusPollError();
    const lErr = logsPollError();
    if (sErr && lErr) return `${sErr}；${lErr}`;
    return sErr ?? lErr;
  };

  const isDirty = () => {
    const saved = savedConfig();
    if (!saved) return false;
    return !configsEqual(saved, draftConfig());
  };

  const isDiagnosticsDirDirty = () => {
    const saved = savedConfig();
    if (!saved) return false;
    return saved.diagnostics_dir !== draftConfig().diagnostics_dir;
  };

  const isLogsDirDirty = () => {
    const saved = savedConfig();
    if (!saved) return false;
    return saved.logs_dir !== draftConfig().logs_dir;
  };

  const isOverlayDirty = () => {
    const saved = savedConfig();
    if (!saved) return false;
    return JSON.stringify(saved.overlay) !== JSON.stringify(draftConfig().overlay);
  };

  const hasEmptyFields = () =>
    Object.values(emptyFields()).some((isEmpty) => isEmpty);

  const isEmptyField = (key: string) => Boolean(emptyFields()[key]);

  const setFieldEmpty = (key: string, empty: boolean) => {
    emptyFields.update((prev) => {
      if (Boolean(prev[key]) === empty) return prev;
      const next = { ...prev };
      if (empty) {
        next[key] = true;
      } else {
        delete next[key];
      }
      return next;
    });
  };

  const isConfigBlocked = () =>
    status().config_load_error !== null ||
    configUnavailableError() !== null ||
    savedConfig() === null;

  const isEditingDisabled = () => {
    const s = status();
    return (
      quitting() ||
      s.wedged ||
      statusPollError() !== null ||
      isConfigBlocked() ||
      startInFlight() ||
      stopInFlight() ||
      confirmedRunningRunId() !== null ||
      isEngineActivePhase(s.phase, s.starting)
    );
  };

  const canStart = () => {
    const s = status();
    if (quitting() || s.wedged || statusPollError() !== null || isConfigBlocked()) {
      return false;
    }
    if (startInFlight() || stopInFlight() || confirmedRunningRunId() !== null) {
      return false;
    }
    if (isEngineActivePhase(s.phase, s.starting)) return false;
    if (hasEmptyFields()) return false;
    if (validationLoading()) return false;
    const v = validation();
    return v !== null && v.valid;
  };

  const hasOverlayToggleConflict = () => {
    const cfg = draftConfig();
    return cfg.overlay.toggle_vk !== null && cfg.overlay.toggle_vk === cfg.estop_vk;
  };

  const canSave = () => {
    const s = status();
    if (quitting() || s.wedged || statusPollError() !== null || isConfigBlocked()) {
      return false;
    }
    if (startInFlight() || stopInFlight() || confirmedRunningRunId() !== null) {
      return false;
    }
    if (isEngineActivePhase(s.phase, s.starting)) return false;
    if (hasEmptyFields()) return false;
    if (hasOverlayToggleConflict()) return false;
    return true;
  };

  const showSaveFeedback = (msg: string) => {
    saveFeedback.set(msg);
    if (feedbackTimer !== null) {
      clearTimeout(feedbackTimer);
    }
    feedbackTimer = setTimeout(() => {
      feedbackTimer = null;
      if (!disposed) saveFeedback.set(null);
    }, 2000);
  };

  const showStopReasonBanner = (reason: StopReason, idSuffix: string) => {
    if (isNormalStopReason(reason)) return;
    const formatted = formatStopReason(reason);
    alert.set({
      id: `stop-${idSuffix}`,
      tone: reason.kind === "safety_stop" ? "warning" : "error",
      title: formatted.title,
      detail: formatted.detail,
    });
  };

  const showBridgeErrorBanner = (err: BridgeError, idPrefix: string) => {
    if (err.code === "engine_wedged") {
      return;
    }
    const formatted = formatEngineError(err);
    alert.set({
      id: `${idPrefix}-${Date.now()}`,
      tone: "error",
      title: formatted.title,
      detail: formatted.detail || null,
    });
  };

  const applyLoadedConfig = (data: {
    config: AppConfig;
    config_path: string;
    resolved_assets: ResolvedAssets;
  }) => {
    savedConfig.set(cloneAppConfig(data.config));
    draftConfig.set(cloneAppConfig(data.config));
    resolvedAssets.set(data.resolved_assets);
    configPath.set(data.config_path);
    configUnavailableError.set(null);
    preserveDraftOnRetry = false;
    emptyFields.set({});
  };

  const applySavedBaselineOnly = (data: {
    config: AppConfig;
    config_path: string;
    resolved_assets: ResolvedAssets;
  }) => {
    savedConfig.set(cloneAppConfig(data.config));
    resolvedAssets.set(data.resolved_assets);
    configPath.set(data.config_path);
    configUnavailableError.set(null);
    preserveDraftOnRetry = false;
  };

  const triggerValidation = (taskKind: TaskKind, cfg: AppConfig) => {
    const reqId = ++validateReqId;
    if (hasEmptyFields()) {
      validationLoading.set(false);
      validation.set(null);
      return;
    }
    validationLoading.set(true);
    const useNullOverride = isConfigBlocked();
    const payload = useNullOverride ? null : JSON.stringify(cfg);

    void bridge.validateTask(taskKind, payload).then((res) => {
      if (disposed || reqId !== validateReqId) return;
      validationLoading.set(false);
      if (res.ok) {
        validation.set(res.data);
      } else {
        validation.set({
          valid: false,
          blockers: [{ code: res.error.code, message: res.error.message }],
          warnings: [],
        });
      }
    });
  };

  const triggerReadiness = (revalidate = true) => {
    const reqId = ++readinessReqId;
    refreshingReadiness.set(true);
    void bridge.refreshReadiness().then((res) => {
      if (disposed || reqId !== readinessReqId) return;
      refreshingReadiness.set(false);
      if (res.ok) {
        readinessError.set(null);
        readiness.set(res.data);
        if (revalidate) {
          triggerValidation(selectedTask(), draftConfig());
        }
      } else {
        readinessError.set(formatErrorSummary(res.error));
      }
    });
  };

  const reconcilePhaseStopBanner = (phase: EngineStatusSnapshot["phase"]) => {
    // RR3: Only unlock a new Stopped epoch once we have authoritatively left a prior Stopped
    // phase (observed idle/preflight/running/stopping) or received startTask ok:true.
    if (phase.kind !== "stopped") {
      leftPreviousStopped = true;
      shownStartFailureReasonJson = null;
      return;
    }
    if (leftPreviousStopped) {
      uiEpoch += 1;
      handledStopKey = null;
      leftPreviousStopped = false;
    }
    const stopKey = makeStopKey(uiEpoch, phase.run_id, phase.reason);
    if (handledStopKey !== stopKey) {
      handledStopKey = stopKey;
      const reasonKey = canonicalStopReasonKey(phase.reason);
      if (startInFlight()) {
        handledStopDuringStart = { startGen: activeStartGen, reasonKey };
      }
      if (
        shownStartFailureReasonJson !== null &&
        shownStartFailureReasonJson === reasonKey
      ) {
        // R3-2: Already surfaced from startTask error while status polling was degraded.
        shownStartFailureReasonJson = null;
        return;
      }
      shownStartFailureReasonJson = null;
      showStopReasonBanner(phase.reason, `${uiEpoch}-${phase.run_id}`);
    }
  };

  const syncStatusAndLogs = () => {
    if (disposed) return;

    const snapRes = bridge.statusSnapshot();
    if (snapRes.ok) {
      if (statusPollError() !== null) {
        statusPollError.set(null);
      }
      const next = snapRes.data;
      const nextJson = JSON.stringify(next);
      const statusChanged = nextJson !== lastStatusJson;
      if (statusChanged) {
        lastStatusJson = nextJson;
        status.set(next);
      }
      const nextPreview = Boolean(next.overlay_preview);
      if (nextPreview !== overlayPreview()) {
        overlayPreview.set(nextPreview);
      }
      if (next.overlay_dragged_custom) {
        const [dx, dy] = next.overlay_dragged_custom;
        applyDraggedOverlayPosition(dx, dy);
      }
      dailyReportPollTick = (dailyReportPollTick + 1) % 4;
      if (statusChanged || dailyReportPollTick === 0) {
        syncDailyReport();
      }
      if (next.config_path !== configPath()) {
        configPath.set(next.config_path);
      }
      if (next.phase.kind === "running") {
        confirmedRunningRunId.set(next.phase.run_id);
        const now = Date.now();
        if (Math.floor(now / 1000) !== Math.floor(nowMs() / 1000)) {
          nowMs.set(now);
        }
      } else if (
        !next.starting &&
        (next.phase.kind === "idle" || next.phase.kind === "stopped")
      ) {
        if (confirmedRunningRunId() !== null) {
          confirmedRunningRunId.set(null);
        }
      }

      reconcilePhaseStopBanner(next.phase);
    } else {
      const nextErr = formatErrorSummary(snapRes.error);
      if (statusPollError() !== nextErr) {
        statusPollError.set(nextErr);
      }
    }

    const prevSeq = lastFetchedSeq;
    const logRes = bridge.logsAfter(prevSeq, LOG_POLL_LIMIT);
    if (logRes.ok) {
      if (logsPollError() !== null) {
        logsPollError.set(null);
      }
      const { entries, latest_seq } = logRes.data;
      // RR5: Detect overflow gaps once the log cursor is initialized, even from initial seq 0.
      if (
        logCursorInitialized &&
        entries.length > 0 &&
        entries[0].seq > prevSeq + 1
      ) {
        const gap = entries[0].seq - (prevSeq + 1);
        droppedLogCount.update((n) => n + gap);
      }
      logCursorInitialized = true;
      if (latest_seq > lastFetchedSeq) {
        lastFetchedSeq = latest_seq;
      }
      if (entries.length > 0) {
        const fresh = entries.filter((e) => e.seq > clearedBeforeSeq);
        if (fresh.length > 0) {
          logs.update((prev) => {
            const existingSeqs = new Set(prev.map((item) => item.seq));
            const appended = fresh.filter((item) => !existingSeqs.has(item.seq));
            if (appended.length === 0) return prev;
            const merged = prev.concat(appended);
            return merged.length > MAX_UI_LOGS
              ? merged.slice(merged.length - MAX_UI_LOGS)
              : merged;
          });
        }
      }
    } else {
      const nextErr = formatErrorSummary(logRes.error);
      if (logsPollError() !== nextErr) {
        logsPollError.set(nextErr);
      }
    }
  };

  const applyDraggedOverlayPosition = (dx: number, dy: number) => {
    setFieldEmpty("settings.overlay.custom_x", false);
    setFieldEmpty("settings.overlay.custom_y", false);
    updateDraft((cfg) => {
      cfg.overlay.position = "custom";
      cfg.overlay.custom_x = dx;
      cfg.overlay.custom_y = dy;
      return cfg;
    });
  };

  const handleToggleOverlayPreview = () => {
    if (quitting() || isEditingDisabled()) return;
    const nextEnabled = !overlayPreview();
    if (nextEnabled && isOverlayDirty()) return;
    const res = bridge.setOverlayPreview(nextEnabled);
    if (res.ok) {
      overlayPreview.set(res.data.preview_active);
      if (
        res.data.dragged_custom_x !== null &&
        res.data.dragged_custom_y !== null
      ) {
        applyDraggedOverlayPosition(
          res.data.dragged_custom_x,
          res.data.dragged_custom_y,
        );
      }
    } else {
      showBridgeErrorBanner(res.error, "overlay-preview");
    }
    syncStatusAndLogs();
  };

  const updateDraft = (updater: (cfg: AppConfig) => AppConfig) => {
    const next = updater(cloneAppConfig(draftConfig()));
    draftConfig.set(next);
    triggerValidation(selectedTask(), next);
  };

  const updateNonNegativeIntField = (
    fieldKey: string,
    raw: number | null,
    min: number,
    max: number | null,
    apply: (cfg: AppConfig, value: number) => void,
  ) => {
    if (raw === null || !Number.isFinite(raw)) {
      validateReqId += 1;
      setFieldEmpty(fieldKey, true);
      validationLoading.set(false);
      validation.set(null);
      return;
    }
    let val = Math.round(raw);
    if (val < min) val = min;
    if (max !== null && val > max) val = max;
    setFieldEmpty(fieldKey, false);
    updateDraft((cfg) => {
      apply(cfg, val);
      return cfg;
    });
  };

  const handleSelectTab = (tab: TabId) => {
    activeTab.set(tab);
    if (tab !== "settings") {
      const changed = selectedTask() !== tab;
      selectedTask.set(tab);
      if (changed) {
        triggerValidation(tab, draftConfig());
      }
    }
  };

  const handleStartFailureError = (
    err: BridgeError,
    myStartGen: number,
    wasPreempted: boolean,
    syncedNewStop: boolean,
  ) => {
    if (err.code === "engine_wedged") {
      return;
    }
    if (err.code === "stopped") {
      const reason = parseStopReasonDetail(err.detail);
      if (reason !== null) {
        if (isNormalStopReason(reason)) {
          return;
        }
        const reasonKey = canonicalStopReasonKey(reason);
        const currentPhase = status().phase;
        // R3-2 + R4-1: Skip only if this exact start generation already surfaced the identical
        // StopReason (either during the final sync or via an earlier poll while startTask was
        // still pending); historical Stopped snapshots from prior runs never match myStartGen.
        const handledByFinalSync =
          syncedNewStop &&
          statusPollError() === null &&
          currentPhase.kind === "stopped" &&
          canonicalStopReasonKey(currentPhase.reason) === reasonKey &&
          handledStopKey ===
            makeStopKey(uiEpoch, currentPhase.run_id, currentPhase.reason);
        const handledDuringThisStart =
          handledStopDuringStart !== null &&
          handledStopDuringStart.startGen === myStartGen &&
          handledStopDuringStart.reasonKey === reasonKey;
        if (!handledByFinalSync && !handledDuringThisStart) {
          shownStartFailureReasonJson = reasonKey;
          showStopReasonBanner(reason, `start-${uiEpoch}-${myStartGen}`);
        }
        return;
      }
      if (wasPreempted) {
        return;
      }
      const currentPhase = status().phase;
      if (
        syncedNewStop &&
        statusPollError() === null &&
        currentPhase.kind === "stopped" &&
        isNormalStopReason(currentPhase.reason)
      ) {
        return;
      }
    }
    if (wasPreempted) {
      return;
    }
    showBridgeErrorBanner(err, "start");
  };

  const handleStart = async () => {
    if (quitting() || !canStart() || startInFlight() || stopInFlight()) return;
    const gen = ++activeStartGen;
    exitStopDone = false;
    shownStartFailureReasonJson = null;
    handledStopDuringStart = null;

    startInFlight.set(true);
    alert.set(null);

    const dirty = isDirty();
    const payload = dirty ? JSON.stringify(draftConfig()) : null;
    const taskKind = selectedTask();

    const res = await bridge.startTask(taskKind, payload);
    if (disposed) return;

    // R2 + RR4: Whenever configJson was submitted, ALWAYS re-sync authoritative savedConfig via
    // loadConfig() regardless of startTask success or failure. On reload failure, preserve draft
    // for retry so user edits are never lost.
    if (payload !== null) {
      const reloadRes = bridge.loadConfig();
      if (reloadRes.ok) {
        if (res.ok) {
          applyLoadedConfig(reloadRes.data);
        } else {
          applySavedBaselineOnly(reloadRes.data);
        }
      } else {
        savedConfig.set(null);
        preserveDraftOnRetry = true;
        if (status().config_load_error === null) {
          configUnavailableError.set(formatErrorSummary(reloadRes.error));
        }
      }
    }

    if (res.ok) {
      // RR2: Mark run confirmed active until a later successful snapshot confirms idle/stopped.
      confirmedRunningRunId.set(res.data.run_id);
      // RR3: Authoritative new run started -> advance epoch so even rebuilt Engine reusing run_id=1
      // with immediate stop surfaces its StopReason cleanly.
      uiEpoch += 1;
      handledStopKey = null;
      leftPreviousStopped = false;
      shownStartFailureReasonJson = null;
    }

    if (gen === activeStartGen) {
      startInFlight.set(false);
    }

    const prevHandledStopKey = handledStopKey;
    syncStatusAndLogs();
    const syncedNewStop = handledStopKey !== prevHandledStopKey;

    if (!res.ok) {
      handleStartFailureError(
        res.error,
        gen,
        preemptedStartGen >= gen,
        syncedNewStop,
      );
    }
  };

  const handleStop = async () => {
    if (quitting() || status().wedged || stopInFlight()) return;
    // R1: Allow immediate stop to preempt an in-flight startTask (e.g. preflight_hold).
    preemptedStartGen = activeStartGen;
    stopInFlight.set(true);

    const res = await bridge.stopTask();
    if (disposed) return;

    if (res.ok) {
      const stopData = res.data;
      const isTerminal =
        stopData.phase.kind === "idle" || stopData.phase.kind === "stopped";
      if (stopData.stopped && isTerminal) {
        confirmedRunningRunId.set(null);
      }
      // R3-1: Reconcile cached status from authoritative stopTask response so UI leaves
      // `running`/`stopping` even when subsequent statusSnapshot() polling continues to fail.
      const prev = status();
      const reconciled: EngineStatusSnapshot = {
        ...prev,
        phase: stopData.phase,
        wedged: prev.wedged || stopData.wedged,
        starting: stopData.stopped && isTerminal ? false : prev.starting,
      };
      const nextJson = JSON.stringify(reconciled);
      if (nextJson !== lastStatusJson) {
        lastStatusJson = nextJson;
        status.set(reconciled);
      }
      reconcilePhaseStopBanner(reconciled.phase);
    }

    stopInFlight.set(false);
    syncStatusAndLogs();
    if (!res.ok) {
      showBridgeErrorBanner(res.error, "stop");
    }
  };

  const handleSaveConfig = () => {
    if (quitting() || !canSave()) return;
    openDiagGen += 1;
    openLogsGen += 1;
    diagnosticsError.set(null);
    logsError.set(null);
    const res = bridge.saveConfig(JSON.stringify(draftConfig()));
    syncStatusAndLogs();
    if (res.ok) {
      applyLoadedConfig(res.data);
      alert.set(null);
      showSaveFeedback("已保存配置");
      triggerReadiness();
      triggerValidation(selectedTask(), res.data.config);
    } else {
      showBridgeErrorBanner(res.error, "save");
    }
  };

  const handleResetConfig = () => {
    const s = status();
    if (
      quitting() ||
      s.wedged ||
      statusPollError() !== null ||
      startInFlight() ||
      stopInFlight() ||
      confirmedRunningRunId() !== null ||
      isEngineActivePhase(s.phase, s.starting)
    ) {
      return;
    }
    openDiagGen += 1;
    openLogsGen += 1;
    diagnosticsError.set(null);
    logsError.set(null);
    const res = bridge.resetConfig();
    syncStatusAndLogs();
    if (res.ok) {
      applyLoadedConfig(res.data);
      alert.set(null);
      showSaveFeedback("已恢复默认配置");
      triggerReadiness();
      triggerValidation(selectedTask(), res.data.config);
    } else {
      showBridgeErrorBanner(res.error, "reset");
    }
  };

  const handleRetryLoadConfig = () => {
    const s = status();
    if (
      quitting() ||
      s.wedged ||
      startInFlight() ||
      stopInFlight() ||
      confirmedRunningRunId() !== null ||
      isEngineActivePhase(s.phase, s.starting)
    ) {
      return;
    }
    syncStatusAndLogs();
    const res = bridge.loadConfig();
    if (res.ok) {
      if (preserveDraftOnRetry) {
        // RR4: Restore authoritative savedConfig baseline while keeping user's edited draft intact.
        applySavedBaselineOnly(res.data);
        triggerReadiness(false);
        triggerValidation(selectedTask(), draftConfig());
      } else {
        applyLoadedConfig(res.data);
        triggerReadiness(false);
        triggerValidation(selectedTask(), res.data.config);
      }
    } else if (status().config_load_error === null) {
      configUnavailableError.set(formatErrorSummary(res.error));
    }
  };

  const extractCopyablePath = (err: BridgeError): string | null => {
    if (err.code === "path_conflict") return null;
    const detail = err.detail;
    if (detail && typeof detail === "object" && "path" in detail) {
      const candidate = (detail as { path?: unknown }).path;
      if (typeof candidate === "string" && candidate.trim().length > 0) {
        return candidate;
      }
    }
    return null;
  };

  const handleOpenDiagnosticsDir = async () => {
    if (quitting() || isDiagnosticsDirDirty()) {
      return;
    }
    const gen = ++openDiagGen;
    diagnosticsError.set(null);
    const openRes = await bridge.openDiagnosticsDir();
    if (disposed || gen !== openDiagGen) return;
    if (!openRes.ok) {
      const fallbackPath = extractCopyablePath(openRes.error);
      diagnosticsError.set({
        message: fallbackPath
          ? `无法自动打开目录（${fallbackPath}）：${openRes.error.message}`
          : formatErrorSummary(openRes.error),
        copyablePath: fallbackPath,
      });
      return;
    }
    if (!openRes.data.opened) {
      const absPath = openRes.data.path;
      diagnosticsError.set({
        message: `无法自动打开目录（${absPath}）`,
        copyablePath: absPath,
      });
    }
  };

  const handleOpenLogsDir = async () => {
    if (quitting() || isLogsDirDirty()) {
      return;
    }
    const gen = ++openLogsGen;
    logsError.set(null);
    const openRes = await bridge.openLogsDir();
    if (disposed || gen !== openLogsGen) return;
    if (!openRes.ok) {
      const fallbackPath = extractCopyablePath(openRes.error);
      const errMsg = fallbackPath
        ? `无法自动打开目录（${fallbackPath}）：${openRes.error.message}`
        : formatErrorSummary(openRes.error);
      logsError.set({
        message: errMsg,
        copyablePath: fallbackPath,
      });
      if (activeTab() !== "settings") {
        alert.set({
          id: `open-logs-${Date.now()}`,
          tone: "error",
          title: "无法打开日志目录",
          detail: errMsg,
        });
      }
      return;
    }
    if (!openRes.data.opened) {
      const absPath = openRes.data.path;
      logsError.set({
        message: `无法自动打开目录（${absPath}）`,
        copyablePath: absPath,
      });
    }
  };

  const handleClearLogView = () => {
    clearedBeforeSeq = Math.max(clearedBeforeSeq, lastFetchedSeq);
    logs.set([]);
    droppedLogCount.set(0);
  };

  // R3 + RR1 + RR2: Unified, idempotent exit emergency-stop entry point that never relies solely
  // on stale 250ms polled `status()` and runs before listener teardown or `bridge.dispose()`.
  const clearOverlayPreviewIfActive = () => {
    if (overlayPreview()) {
      overlayPreview.set(false);
      bridge.setOverlayPreview(false);
    }
  };

  const ensureStoppedOnExit = () => {
    clearOverlayPreviewIfActive();
    if (exitStopDone) return;
    let needsStop =
      startInFlight() ||
      (stopInFlight() && !quitting()) ||
      confirmedRunningRunId() !== null ||
      isEngineActivePhase(status().phase, status().starting);
    if (!needsStop) {
      const liveSnap = bridge.statusSnapshot();
      if (!liveSnap.ok) {
        needsStop = true;
      } else if (
        isEngineActivePhase(liveSnap.data.phase, liveSnap.data.starting)
      ) {
        needsStop = true;
      }
    }
    exitStopDone = true;
    if (needsStop) {
      bridge.stopSync();
    }
  };

  const teardownOnQuit = () => {
    disposed = true;
    clearInterval(pollTimer);
    if (feedbackTimer !== null) {
      clearTimeout(feedbackTimer);
      feedbackTimer = null;
    }
    ensureStoppedOnExit();
    if (ownsBridge) {
      bridge.dispose();
    }
  };

  // Initial asynchronous readiness & validation probes (deferred off component body so no signal
  // is written synchronously during initial render).
  queueMicrotask(() => {
    if (disposed) return;
    triggerReadiness(false);
    triggerValidation(selectedTask(), draftConfig());
  });

  // 250 ms polling for EngineStatusSnapshot + incremental logsAfter (limit 512).
  const pollTimer = setInterval(syncStatusAndLogs, pollMs);

  // Desktop application lifecycle hooks (H1 singleInstance focus, C3 bounded stop on quit).
  const unsubHooks: Array<() => void> = [];
  try {
    unsubHooks.push(
      Application.on("secondInstance", () => {
        try {
          const w = Window.get("main");
          w?.restore();
          w?.focus();
        } catch {
          // Ignore when running off desktop window host.
        }
      }),
    );
  } catch {
    // Ignore in environments without Application.on("secondInstance").
  }

  try {
    unsubHooks.push(
      Application.on("quit", () => {
        teardownOnQuit();
      }),
    );
  } catch {
    // Ignore in environments without Application.on("quit").
  }

  // NSH desktop.d.ts: register quitRequest listener BEFORE calling setQuitRequestOptions({ system: true }),
  // keeping each step in its own try/catch so a failure in one never swallows the other.
  try {
    unsubHooks.push(
      Application.on("quitRequest", async () => {
        // RR1: Immediately engage synchronous quit lock so no new start/config mutation can slip
        // in while stopTask() is awaiting.
        quitting.set(true);
        stopInFlight.set(true);
        clearOverlayPreviewIfActive();
        const startGenAtQuit = activeStartGen;
        const hadInFlightStart = startInFlight();
        try {
          const res = await bridge.stopTask();
          if (
            quitting() &&
            !hadInFlightStart &&
            !startInFlight() &&
            activeStartGen === startGenAtQuit &&
            res.ok &&
            res.data.stopped
          ) {
            confirmedRunningRunId.set(null);
            exitStopDone = true;
          }
        } finally {
          Application.quit();
        }
      }),
    );
  } catch {
    // Ignore in headless/non-standalone environments without Application.on("quitRequest").
  }

  try {
    Application.setQuitRequestOptions({ system: true });
  } catch {
    // Ignore in headless/non-standalone environments without quitRequest options.
  }

  cleanup(() => {
    disposed = true;
    clearInterval(pollTimer);
    if (feedbackTimer !== null) {
      clearTimeout(feedbackTimer);
      feedbackTimer = null;
    }
    // R3: Guarantee emergency stop BEFORE detaching listeners or disposing the native bridge.
    ensureStoppedOnExit();
    for (const off of unsubHooks) {
      try {
        off();
      } catch {
        // Ignore teardown errors.
      }
    }
    if (ownsBridge) {
      bridge.dispose();
    }
  });

  return (
    <Window
      id="main"
      title="petit-kit"
      defaultSize={{ width: 760, height: 620 }}
      minSize={{ width: 640, height: 520 }}
      closeOnPress={true}
      onClosePress={() => {
        ensureStoppedOnExit();
      }}
    >
      <View class="flex-1 bg-background">
        <ControlHeader
          status={status}
          selectedTask={selectedTask}
          nowMs={nowMs}
          canStart={canStart}
          startInFlight={startInFlight}
          stopInFlight={stopInFlight}
          confirmedRunning={() => confirmedRunningRunId() !== null}
          statusDegraded={() => statusPollError() !== null}
          quitting={quitting}
          onStart={() => {
            void handleStart();
          }}
          onStop={() => {
            void handleStop();
          }}
        />

        <AlertBanner
          wedged={() => status().wedged}
          configLoadError={() => status().config_load_error}
          configUnavailableError={configUnavailableError}
          pollError={combinedPollError}
          alert={alert}
          resetDisabled={() =>
            quitting() ||
            status().wedged ||
            statusPollError() !== null ||
            startInFlight() ||
            stopInFlight() ||
            confirmedRunningRunId() !== null ||
            isEngineActivePhase(status().phase, status().starting)
          }
          onResetCorruptConfig={handleResetConfig}
          onRetryLoadConfig={handleRetryLoadConfig}
          onDismissAlert={() => alert.set(null)}
        />

        <LiveTelemetryStrip
          phase={() => status().phase}
          starting={() => status().starting || startInFlight()}
          telemetry={() => status().telemetry}
        />

        <View class="px-4 border-b border-border bg-background">
          <Tabs
            orientation="horizontal"
            accessibilityLabel="功能面板"
            indicatorClass="bottom-0 h-[2px] bg-primary"
            class="flex-row items-center gap-2"
          >
            {TAB_ITEMS.map((item) => (
              <Tab
                testID={item.testID}
                selected={activeTab() === item.id}
                onPress={() => handleSelectTab(item.id)}
                class="px-3 py-3"
              >
                <Text
                  class={
                    activeTab() === item.id
                      ? "text-[13px] font-semibold text-foreground"
                      : "text-[13px] font-medium text-muted-foreground"
                  }
                >
                  {item.label}
                </Text>
              </Tab>
            ))}
          </Tabs>
        </View>

        <Scroll class="flex-1 px-4 py-4">
          {activeTab() === "cooking" && (
            <CookingTab
              config={() => draftConfig().cooking}
              disabled={isEditingDisabled}
              isEmptyField={isEmptyField}
              readiness={readiness}
              readinessError={readinessError}
              validation={validation}
              validationLoading={validationLoading}
              onNumberChange={(field, value) => {
                updateNonNegativeIntField(
                  `cooking.${field}`,
                  value,
                  0,
                  U32_MAX,
                  (cfg, v) => {
                    cfg.cooking[field] = v;
                  },
                );
              }}
              onQualityChange={(quality: CookMaxQuality) => {
                updateDraft((cfg) => {
                  cfg.cooking.max_quality = quality;
                  return cfg;
                });
              }}
              onAutoMaxBatchChange={(enabled: boolean) => {
                updateDraft((cfg) => {
                  cfg.cooking.auto_max_batch = enabled;
                  return cfg;
                });
              }}
            />
          )}

          {activeTab() === "pond" && (
            <PondTab
              config={() => draftConfig().pond}
              disabled={isEditingDisabled}
              isEmptyField={isEmptyField}
              readiness={readiness}
              readinessError={readinessError}
              dailyReport={dailyReport}
              validation={validation}
              validationLoading={validationLoading}
              onNumberChange={(field, value) => {
                updateNonNegativeIntField(
                  `pond.${field}`,
                  value,
                  0,
                  U32_MAX,
                  (cfg, v) => {
                    cfg.pond[field] = v;
                  },
                );
              }}
              onTargetQualityChange={(quality: TargetFishQuality) => {
                updateDraft((cfg) => {
                  cfg.pond.target_quality = quality;
                  return cfg;
                });
              }}
              onPatrolModeChange={(mode: PondPatrolMode) => {
                updateDraft((cfg) => {
                  cfg.pond.patrol_mode = mode;
                  return cfg;
                });
              }}
              onRouteModeChange={(mode: PondRouteMode) => {
                updateDraft((cfg) => {
                  cfg.pond.route_mode = mode;
                  return cfg;
                });
              }}
              onAimModeChange={(mode: PondAimMode) => {
                updateDraft((cfg) => {
                  cfg.pond.aim_mode = mode;
                  return cfg;
                });
              }}
              onAutoEatChange={(enabled: boolean) => {
                updateDraft((cfg) => {
                  cfg.pond.auto_eat = enabled;
                  return cfg;
                });
              }}
              onKnockSoundGateChange={(enabled: boolean) => {
                updateDraft((cfg) => {
                  cfg.pond.knock_sound_gate = enabled;
                  return cfg;
                });
              }}
            />
          )}

          {activeTab() === "coastal" && (
            <CoastalTab
              config={() => draftConfig().coastal}
              disabled={isEditingDisabled}
              isEmptyField={isEmptyField}
              readiness={readiness}
              readinessError={readinessError}
              dailyReport={dailyReport}
              validation={validation}
              validationLoading={validationLoading}
              onNumberChange={(field, value) => {
                updateNonNegativeIntField(
                  `coastal.${field}`,
                  value,
                  0,
                  U32_MAX,
                  (cfg, v) => {
                    cfg.coastal[field] = v;
                  },
                );
              }}
              onTargetQualityChange={(quality: TargetFishQuality) => {
                updateDraft((cfg) => {
                  cfg.coastal.target_quality = quality;
                  return cfg;
                });
              }}
              onPierBypassChange={(enabled: boolean) => {
                updateDraft((cfg) => {
                  cfg.coastal.pier_bypass_enabled = enabled;
                  return cfg;
                });
              }}
              onAutoEatChange={(enabled: boolean) => {
                updateDraft((cfg) => {
                  cfg.coastal.auto_eat = enabled;
                  return cfg;
                });
              }}
            />
          )}

          {activeTab() === "settings" && (
            <SettingsTab
              config={draftConfig}
              configPath={configPath}
              resolvedAssets={resolvedAssets}
              readiness={readiness}
              readinessError={readinessError}
              disabled={isEditingDisabled}
              isDirty={isDirty}
              diagnosticsDirDirty={isDiagnosticsDirDirty}
              logsDirDirty={isLogsDirDirty}
              overlayDirty={isOverlayDirty}
              overlayPreview={overlayPreview}
              canSave={canSave}
              isEmptyField={isEmptyField}
              diagnosticsError={diagnosticsError}
              logsError={logsError}
              saveFeedback={saveFeedback}
              refreshingReadiness={refreshingReadiness}
              writeClipboardText={props.writeClipboardText}
              onEstopVkChange={(vk: number) => {
                updateDraft((cfg) => {
                  cfg.estop_vk = vk;
                  return cfg;
                });
              }}
              onFreezeThresholdChange={(value) => {
                updateNonNegativeIntField(
                  "settings.freeze_threshold_ms",
                  value,
                  500,
                  10000,
                  (cfg, v) => {
                    cfg.freeze_threshold_ms = v;
                  },
                );
              }}
              onDiagnosticMaxFilesChange={(value) => {
                updateNonNegativeIntField(
                  "settings.diagnostic_max_files",
                  value,
                  1,
                  500,
                  (cfg, v) => {
                    cfg.diagnostic_max_files = v;
                  },
                );
              }}
              onDiagnosticsDirChange={(value: string) => {
                openDiagGen += 1;
                diagnosticsError.set(null);
                updateDraft((cfg) => {
                  cfg.diagnostics_dir = value;
                  return cfg;
                });
              }}
              onLogMaxFilesChange={(value) => {
                updateNonNegativeIntField(
                  "settings.log_max_files",
                  value,
                  1,
                  90,
                  (cfg, v) => {
                    cfg.log_max_files = v;
                  },
                );
              }}
              onLogsDirChange={(value: string) => {
                openLogsGen += 1;
                logsError.set(null);
                updateDraft((cfg) => {
                  cfg.logs_dir = value;
                  return cfg;
                });
              }}
              onOverlayEnabledChange={(enabled: boolean) => {
                updateDraft((cfg) => {
                  cfg.overlay.enabled = enabled;
                  return cfg;
                });
              }}
              onOverlayDisplayModeChange={(mode: OverlayDisplayMode) => {
                updateDraft((cfg) => {
                  cfg.overlay.display_mode = mode;
                  return cfg;
                });
              }}
              onOverlayScopeChange={(scope: OverlayScope) => {
                updateDraft((cfg) => {
                  cfg.overlay.scope = scope;
                  return cfg;
                });
              }}
              onOverlayAnchorModeChange={(mode: OverlayAnchorMode) => {
                updateDraft((cfg) => {
                  cfg.overlay.anchor_mode = mode;
                  return cfg;
                });
              }}
              onOverlayPositionChange={(pos: OverlayPosition) => {
                if (pos !== "custom") {
                  setFieldEmpty("settings.overlay.custom_x", false);
                  setFieldEmpty("settings.overlay.custom_y", false);
                }
                updateDraft((cfg) => {
                  cfg.overlay.position = pos;
                  return cfg;
                });
              }}
              onOverlayCustomXChange={(value) => {
                updateNonNegativeIntField(
                  "settings.overlay.custom_x",
                  value,
                  -15360,
                  15360,
                  (cfg, v) => {
                    cfg.overlay.custom_x = v;
                  },
                );
              }}
              onOverlayCustomYChange={(value) => {
                updateNonNegativeIntField(
                  "settings.overlay.custom_y",
                  value,
                  -8640,
                  8640,
                  (cfg, v) => {
                    cfg.overlay.custom_y = v;
                  },
                );
              }}
              onOverlayOpacityChange={(value) => {
                updateNonNegativeIntField(
                  "settings.overlay.opacity_pct",
                  value,
                  50,
                  95,
                  (cfg, v) => {
                    cfg.overlay.opacity_pct = v;
                  },
                );
              }}
              onOverlayAntiCaptureChange={(enabled: boolean) => {
                updateDraft((cfg) => {
                  cfg.overlay.anti_capture = enabled;
                  return cfg;
                });
              }}
              onOverlayToggleVkChange={(vk: number | null) => {
                updateDraft((cfg) => {
                  cfg.overlay.toggle_vk = vk;
                  return cfg;
                });
              }}
              onToggleOverlayPreview={handleToggleOverlayPreview}
              onOpenDiagnosticsDir={() => {
                void handleOpenDiagnosticsDir();
              }}
              onOpenLogsDir={() => {
                void handleOpenLogsDir();
              }}
              onSaveConfig={handleSaveConfig}
              onRefreshReadiness={() => triggerReadiness(true)}
              onResetConfig={handleResetConfig}
            />
          )}
        </Scroll>

        <LogPanel
          entries={logs}
          droppedCount={droppedLogCount}
          filter={logFilter}
          openLogsDisabled={() => isEditingDisabled() || isLogsDirDirty()}
          writeClipboardText={props.writeClipboardText}
          onFilterChange={(next) => logFilter.set(next)}
          onOpenLogsDir={() => {
            void handleOpenLogsDir();
          }}
          onClearView={handleClearLogView}
        />
      </View>
    </Window>
  );
}

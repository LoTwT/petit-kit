import { host, mount, signal, Storage, View } from "nsh";
import {
  type BridgeClient,
  cloneAppConfig,
  createFallbackConfig,
} from "../bridge";
import { PetitApp } from "../PetitApp";
import type {
  AppConfig,
  BridgeEnvelope,
  EnginePhase,
  EngineStatusSnapshot,
  EnsureDiagnosticsDirData,
  FishingDailyReport,
  LoadConfigData,
  LogEntry,
  LogsAfterData,
  OpenDiagnosticsDirData,
  OrtDylibReadiness,
  OverlayPreviewData,
  ReadinessReport,
  StartTaskData,
  StopReason,
  StopTaskData,
  TaskKind,
  TaskTelemetry,
  ValidationIssue,
  ValidationReport,
} from "../types";

export interface MockScenarioParams {
  backend?: "live" | "mock";
  wedged?: boolean;
  tracingDegraded?: boolean;
  bagFullError?: string | null;
  ortDylibReadiness?: OrtDylibReadiness | null;
  configLoadError?: string | null;
  loadConfigError?: { code: string; message: string } | null;
  readinessError?: { code: string; message: string } | null;
  validationBlockers?: ValidationIssue[];
  validationBlockersByTask?: Partial<Record<TaskKind, ValidationIssue[]>>;
  validationWarnings?: ValidationIssue[];
  validateDelayMs?: number;
  startError?: {
    code: string;
    message: string;
    detail?: unknown;
    persistBeforeFail?: boolean;
    triggerStatusError?: { code: string; message: string } | null;
    backendStoppedReason?: StopReason | null;
  } | null;
  preflightHold?: boolean;
  startPrePublishHold?: boolean;
  stopTaskDelayMs?: number;
  stopTaskIgnoresPendingStart?: boolean;
  statusFailAfterStart?: { code: string; message: string } | null;
  immediateStopOnStart?: StopReason | null;
  resetRunIdOnSave?: boolean;
  initialLogs?: Array<{ level: string; message: string; timestamp_ms?: number }>;
  openPathError?: string | null;
  ensureDirError?: { code: string; message: string } | null;
  clipboardResult?: "written" | "failed" | "requested" | "throw";
  pollIntervalMs?: number;
  initialPhase?: EnginePhase;
  initialTelemetry?: TaskTelemetry | null;
  initialDailyReport?: FishingDailyReport | null;
}

function makeEmptyDailyReport(): FishingDailyReport {
  return {
    game_day: "2027-01-01",
    reset_hour: 6,
    sessions: 0,
    pond_catches: 0,
    coastal_catches: 0,
    stats: {
      casts: 0,
      catches: 0,
      new_catches: 0,
      gold_shadow_catches: 0,
      escaped: 0,
      cancelled: 0,
      timed_out: 0,
      red_line_releases: 0,
      dialogues_dismissed: 0,
      auto_eats: 0,
    },
    active_secs: 0,
    catches_per_hour: 0,
    catch_rate_pct: 0,
    current_hour: 12,
    current_hour_catches: 0,
    current_hour_active_secs: 0,
    current_hour_estimated_per_hour: null,
    previous_hour: 11,
    previous_hour_catches: 0,
    previous_hour_active_secs: 0,
    previous_hour_per_hour: null,
    hourly_slots: [],
  };
}

interface RecordedCall {
  method: string;
  args: unknown[];
}

function makeDefaultReadiness(
  cfg: AppConfig,
  bagFullError: string | null = null,
  ortDylibOverride: OrtDylibReadiness | null = null,
): ReadinessReport {
  return {
    templates: {
      dir: "/mock/assets/templates",
      embedded_core_count: 10,
      embedded_ready: true,
      bag_full_path: "/mock/assets/templates/cooking/cook_bag_full.png",
      bag_full_present: bagFullError === null,
      bag_full_error: bagFullError,
    },
    pond_models: {
      dir: "/mock/assets/models",
      ready: true,
      files: [
        {
          name: "inland_seg",
          path: "/mock/assets/models/inland_seg.onnx",
          exists: true,
          non_empty: true,
          size_bytes: 1024,
        },
      ],
      error: null,
    },
    coastal_models: {
      dir: "/mock/assets/models",
      ready: true,
      files: [
        {
          name: "coastal_seg",
          path: "/mock/assets/models/coastal_seg.onnx",
          exists: true,
          non_empty: true,
          size_bytes: 1024,
        },
      ],
      error: null,
    },
    ort_dylib: ortDylibOverride ?? {
      status: "system_default",
      path: null,
      ready: true,
      detail: "Using system/default ONNX Runtime library resolution",
    },
    calibration: {
      path: "/mock/fishing_calibration.json",
      exists: false,
      conflict: null,
    },
    ledger: {
      path: "/mock/fishing_ledger.json",
      exists: false,
      conflict: null,
    },
    diagnostics_dir: {
      path: `/mock/${cfg.diagnostics_dir}`,
      exists: true,
      conflict: null,
    },
    logs_dir: {
      path: `/mock/${cfg.logs_dir}`,
      exists: true,
      conflict: null,
    },
  };
}

function MockBridgeHarness() {
  const params = (host.params ?? {}) as MockScenarioParams;
  const mounted = signal<boolean>(true);

  let config: AppConfig = createFallbackConfig();
  let configLoadError: string | null = params.configLoadError ?? null;
  let loadConfigError = params.loadConfigError ?? null;
  let readinessError = params.readinessError ?? null;
  let statusError: { code: string; message: string } | null = null;
  let logsError: { code: string; message: string } | null = null;
  let wedged = Boolean(params.wedged);
  let starting = false;
  let phase: EnginePhase = params.initialPhase ?? { kind: "idle" };
  let telemetry: TaskTelemetry | null = params.initialTelemetry ?? null;
  let dailyReport: FishingDailyReport =
    params.initialDailyReport ?? makeEmptyDailyReport();
  let overlayPreview = false;
  let overlayDraggedCustom: [number, number] | null = null;
  let runSeq = 0;
  let nextLogSeq = 0;
  const logEntries: LogEntry[] = [];
  const calls: RecordedCall[] = [];
  let validationBlockers: ValidationIssue[] = params.validationBlockers ?? [];
  const validationBlockersByTask = params.validationBlockersByTask ?? {};
  let validationWarnings: ValidationIssue[] = params.validationWarnings ?? [];
  let validateDelayMs = params.validateDelayMs ?? 0;
  let openPathError = params.openPathError ?? null;
  let startError = params.startError ?? null;
  let preflightHold = Boolean(params.preflightHold);
  let startPrePublishHold = Boolean(params.startPrePublishHold);
  let stopTaskDelayMs = params.stopTaskDelayMs ?? 0;
  let statusFailAfterStart = params.statusFailAfterStart ?? null;
  let immediateStopOnStart: StopReason | null =
    params.immediateStopOnStart ?? null;
  let pendingStartResolve: ((res: BridgeEnvelope<StartTaskData>) => void) | null =
    null;

  const record = (method: string, ...args: unknown[]) => {
    calls.push({ method, args });
    void Storage.setItem("mock_calls", JSON.stringify(calls));
  };

  const pushLog = (
    level: string,
    message: string,
    timestampMs?: number,
    explicitSeq?: number,
  ) => {
    nextLogSeq = explicitSeq !== undefined ? explicitSeq : nextLogSeq + 1;
    logEntries.push({
      seq: nextLogSeq,
      timestamp_ms: timestampMs ?? 1766329000000 + nextLogSeq * 1000,
      level,
      message,
    });
    // Simulate native 512-entry bounded LogRing.
    if (logEntries.length > 512) {
      logEntries.splice(0, logEntries.length - 512);
    }
  };

  for (const item of params.initialLogs ?? []) {
    pushLog(item.level, item.message, item.timestamp_ms);
  }

  const makeLoadConfigData = (): LoadConfigData => ({
    config: cloneAppConfig(config),
    config_path: "/mock/petit-kit.json",
    base_dir: "/mock",
    resolved_assets: {
      templates_dir: "/mock/assets/templates",
      models_dir: "/mock/assets/models",
      ort_dylib: null,
      calibration_path: "/mock/fishing_calibration.json",
      ledger_path: "/mock/fishing_ledger.json",
      diagnostics_dir: `/mock/${config.diagnostics_dir}`,
      logs_dir: `/mock/${config.logs_dir}`,
    },
  });

  const makeSnapshot = (): EngineStatusSnapshot => {
    const dragged = overlayDraggedCustom;
    overlayDraggedCustom = null;
    return {
      phase,
      estop_vk: config.estop_vk,
      freeze_threshold_ms: config.freeze_threshold_ms,
      telemetry,
      starting,
      wedged,
      tracing_degraded: Boolean(params.tracingDegraded),
      backend: params.backend ?? "mock",
      config_path: "/mock/petit-kit.json",
      base_dir: "/mock",
      config_load_error: configLoadError,
      overlay_preview: overlayPreview,
      overlay_dragged_custom: dragged,
    };
  };

  // Live host command channel for deterministic state-machine transitions in tests.
  host.on<{
    type: string;
    reason?: StopReason;
    level?: string;
    message?: string;
    count?: number;
    startSeq?: number;
    wedged?: boolean;
    blockers?: ValidationIssue[];
    startError?: MockScenarioParams["startError"];
    loadConfigError?: { code: string; message: string } | null;
    readinessError?: { code: string; message: string } | null;
    statusError?: { code: string; message: string } | null;
    logsError?: { code: string; message: string } | null;
    immediateStopOnStart?: StopReason | null;
    startPrePublishHold?: boolean;
    resolvePrePublish?: BridgeEnvelope<StartTaskData>;
    openPathError?: string | null;
    validateDelayMs?: number;
    telemetry?: TaskTelemetry | null;
    dailyReport?: FishingDailyReport;
    draggedCustom?: [number, number] | null;
  }>("mock_cmd", (cmd) => {
    if (!cmd) return;
    if (cmd.type === "set_telemetry") {
      telemetry = cmd.telemetry ?? null;
    } else if (cmd.type === "set_daily_report" && cmd.dailyReport) {
      dailyReport = cmd.dailyReport;
    } else if (cmd.type === "set_overlay_dragged") {
      overlayDraggedCustom = cmd.draggedCustom ?? null;
    } else if (cmd.type === "set_stopped" && cmd.reason) {
      runSeq += 1;
      starting = false;
      phase = { kind: "stopped", run_id: runSeq, reason: cmd.reason };
    } else if (cmd.type === "push_log" && cmd.level && cmd.message) {
      pushLog(cmd.level, cmd.message, undefined, cmd.startSeq);
    } else if (cmd.type === "push_log_burst" && cmd.count) {
      const baseSeq = cmd.startSeq ?? nextLogSeq + 1;
      for (let i = 0; i < cmd.count; i += 1) {
        const seq = baseSeq + i;
        const lvl = i === 0 ? "ERROR" : "INFO";
        pushLog(lvl, `burst-msg-${seq}`, undefined, seq);
      }
    } else if (cmd.type === "set_wedged") {
      wedged = Boolean(cmd.wedged);
    } else if (cmd.type === "set_blockers" && cmd.blockers) {
      validationBlockers = cmd.blockers;
    } else if (cmd.type === "set_start_error") {
      startError = cmd.startError ?? null;
    } else if (cmd.type === "set_load_config_error") {
      loadConfigError = cmd.loadConfigError ?? null;
    } else if (cmd.type === "set_readiness_error") {
      readinessError = cmd.readinessError ?? null;
    } else if (cmd.type === "set_poll_errors") {
      statusError = cmd.statusError ?? null;
      logsError = cmd.logsError ?? null;
    } else if (cmd.type === "set_immediate_stop") {
      immediateStopOnStart = cmd.immediateStopOnStart ?? null;
    } else if (cmd.type === "set_prepublish_hold") {
      startPrePublishHold = Boolean(cmd.startPrePublishHold);
    } else if (cmd.type === "resolve_prepublish" && cmd.resolvePrePublish) {
      starting = false;
      const resolve = pendingStartResolve;
      pendingStartResolve = null;
      if (resolve) {
        resolve(cmd.resolvePrePublish);
      }
    } else if (cmd.type === "set_open_path_error") {
      openPathError = cmd.openPathError ?? null;
    } else if (cmd.type === "set_validate_delay") {
      validateDelayMs = cmd.validateDelayMs ?? 0;
    } else if (cmd.type === "unmount") {
      mounted.set(false);
    }
  });

  const bridge: BridgeClient = {
    statusSnapshot(): BridgeEnvelope<EngineStatusSnapshot> {
      if (statusError) {
        return {
          ok: false,
          error: {
            code: statusError.code,
            message: statusError.message,
            detail: null,
          },
        };
      }
      return { ok: true, data: makeSnapshot() };
    },

    fishingDailyReport(): BridgeEnvelope<FishingDailyReport> {
      return { ok: true, data: dailyReport };
    },

    setOverlayPreview(enabled: boolean): BridgeEnvelope<OverlayPreviewData> {
      record("setOverlayPreview", enabled);
      if (enabled && (wedged || starting || phase.kind === "running" || phase.kind === "preflight")) {
        return {
          ok: false,
          error: {
            code: wedged ? "engine_wedged" : "engine_busy",
            message: "engine busy",
            detail: null,
          },
        };
      }
      overlayPreview = enabled;
      const dragged = overlayDraggedCustom;
      overlayDraggedCustom = null;
      return {
        ok: true,
        data: {
          preview_active: overlayPreview,
          dragged_custom_x: dragged ? dragged[0] : null,
          dragged_custom_y: dragged ? dragged[1] : null,
        },
      };
    },

    loadConfig(): BridgeEnvelope<LoadConfigData> {
      if (configLoadError !== null) {
        return {
          ok: false,
          error: {
            code: "config_io",
            message: configLoadError,
            detail: { recoverable_with_reset: true },
          },
        };
      }
      if (loadConfigError !== null) {
        return {
          ok: false,
          error: {
            code: loadConfigError.code,
            message: loadConfigError.message,
            detail: null,
          },
        };
      }
      return { ok: true, data: makeLoadConfigData() };
    },

    saveConfig(configJson: string): BridgeEnvelope<LoadConfigData> {
      record("saveConfig", configJson);
      if (wedged) {
        return {
          ok: false,
          error: {
            code: "engine_wedged",
            message: "engine wedged",
            detail: null,
          },
        };
      }
      try {
        config = JSON.parse(configJson) as AppConfig;
        configLoadError = null;
        loadConfigError = null;
        if (params.resetRunIdOnSave) {
          runSeq = 0;
          phase = { kind: "idle" };
        }
        return { ok: true, data: makeLoadConfigData() };
      } catch (err) {
        return {
          ok: false,
          error: {
            code: "invalid_json",
            message: String(err),
            detail: null,
          },
        };
      }
    },

    resetConfig(): BridgeEnvelope<LoadConfigData> {
      record("resetConfig");
      if (wedged) {
        return {
          ok: false,
          error: {
            code: "engine_wedged",
            message: "engine wedged",
            detail: null,
          },
        };
      }
      config = createFallbackConfig();
      configLoadError = null;
      loadConfigError = null;
      validationBlockers = [];
      if (params.resetRunIdOnSave) {
        runSeq = 0;
        phase = { kind: "idle" };
      }
      return { ok: true, data: makeLoadConfigData() };
    },

    logsAfter(afterSeq: number, limit: number): BridgeEnvelope<LogsAfterData> {
      if (logsError) {
        return {
          ok: false,
          error: {
            code: logsError.code,
            message: logsError.message,
            detail: null,
          },
        };
      }
      const matched = logEntries.filter((e) => e.seq > afterSeq);
      const sliced = matched.length > limit ? matched.slice(-limit) : matched;
      return {
        ok: true,
        data: { entries: sliced, latest_seq: nextLogSeq },
      };
    },

    recentLogs(limit: number): BridgeEnvelope<LogsAfterData> {
      return this.logsAfter(0, limit);
    },

    ensureDiagnosticsDir(): BridgeEnvelope<EnsureDiagnosticsDirData> {
      record("ensureDiagnosticsDir");
      if (params.ensureDirError) {
        return {
          ok: false,
          error: {
            code: params.ensureDirError.code,
            message: params.ensureDirError.message,
            detail: null,
          },
        };
      }
      return { ok: true, data: { path: `/mock/${config.diagnostics_dir}` } };
    },

    async openDiagnosticsDir(): Promise<BridgeEnvelope<OpenDiagnosticsDirData>> {
      const absPath = `/mock/${config.diagnostics_dir}`;
      record("openDiagnosticsDir", absPath);
      if (params.ensureDirError) {
        return {
          ok: false,
          error: {
            code: params.ensureDirError.code,
            message: params.ensureDirError.message,
            detail: null,
          },
        };
      }
      if (openPathError) {
        return {
          ok: false,
          error: {
            code: "io_error",
            message: openPathError,
            detail: { path: absPath, opened: false },
          },
        };
      }
      return { ok: true, data: { path: absPath, opened: true } };
    },

    ensureLogsDir(): BridgeEnvelope<EnsureDiagnosticsDirData> {
      record("ensureLogsDir");
      if (params.ensureDirError) {
        return {
          ok: false,
          error: {
            code: params.ensureDirError.code,
            message: params.ensureDirError.message,
            detail: null,
          },
        };
      }
      return { ok: true, data: { path: `/mock/${config.logs_dir}` } };
    },

    async openLogsDir(): Promise<BridgeEnvelope<OpenDiagnosticsDirData>> {
      const absPath = `/mock/${config.logs_dir}`;
      record("openLogsDir", absPath);
      if (params.ensureDirError) {
        return {
          ok: false,
          error: {
            code: params.ensureDirError.code,
            message: params.ensureDirError.message,
            detail: null,
          },
        };
      }
      if (openPathError) {
        return {
          ok: false,
          error: {
            code: "io_error",
            message: openPathError,
            detail: { path: absPath, opened: false },
          },
        };
      }
      return { ok: true, data: { path: absPath, opened: true } };
    },

    stopSync(): BridgeEnvelope<StopTaskData> {
      record("stopSync");
      starting = false;
      if (pendingStartResolve) {
        const resolve = pendingStartResolve;
        pendingStartResolve = null;
        phase = {
          kind: "stopped",
          run_id: Math.max(1, runSeq),
          reason: { kind: "user_requested" },
        };
        resolve({
          ok: false,
          error: {
            code: "stopped",
            message: "startup cancelled (Some(UserRequested))",
            detail: { kind: "user_requested" },
          },
        });
      } else if (phase.kind === "running" || phase.kind === "preflight") {
        phase = {
          kind: "stopped",
          run_id: Math.max(1, runSeq),
          reason: { kind: "user_requested" },
        };
      }
      return {
        ok: true,
        data: {
          stopped: true,
          timed_out: false,
          wedged,
          reason: { kind: "user_requested" },
          phase,
        },
      };
    },

    async startTask(
      taskKind: TaskKind,
      configJson?: string | null,
    ): Promise<BridgeEnvelope<StartTaskData>> {
      record("startTask", taskKind, configJson ?? null);
      if (wedged) {
        return {
          ok: false,
          error: {
            code: "engine_wedged",
            message: "engine wedged",
            detail: null,
          },
        };
      }
      if (startPrePublishHold) {
        // Keep historical `phase` intact (e.g. previous Stopped) while setting `starting = true`.
        starting = true;
        return new Promise<BridgeEnvelope<StartTaskData>>((resolve) => {
          pendingStartResolve = resolve;
        });
      }
      if (preflightHold) {
        starting = true;
        phase = { kind: "preflight" };
        return new Promise<BridgeEnvelope<StartTaskData>>((resolve) => {
          pendingStartResolve = resolve;
        });
      }
      if (startError) {
        if (configJson && startError.persistBeforeFail) {
          config = JSON.parse(configJson) as AppConfig;
          configLoadError = null;
        }
        if (startError.backendStoppedReason) {
          runSeq += 1;
          phase = {
            kind: "stopped",
            run_id: runSeq,
            reason: startError.backendStoppedReason,
          };
        }
        if (startError.triggerStatusError) {
          statusError = startError.triggerStatusError;
        }
        return {
          ok: false,
          error: {
            code: startError.code,
            message: startError.message,
            detail: startError.detail ?? null,
          },
        };
      }
      if (configJson) {
        config = JSON.parse(configJson) as AppConfig;
        configLoadError = null;
      }
      overlayPreview = false;
      runSeq += 1;
      if (immediateStopOnStart) {
        phase = {
          kind: "stopped",
          run_id: runSeq,
          reason: immediateStopOnStart,
        };
        return { ok: true, data: { run_id: runSeq } };
      }
      phase = {
        kind: "running",
        run_id: runSeq,
        task_name: taskKind,
        phase_label: "patrol",
        started_ms: Date.now(),
      };
      if (statusFailAfterStart) {
        statusError = statusFailAfterStart;
      }
      pushLog("INFO", `started mock task ${taskKind} run #${runSeq}`);
      return { ok: true, data: { run_id: runSeq } };
    },

    async stopTask(): Promise<BridgeEnvelope<StopTaskData>> {
      record("stopTask");
      if (stopTaskDelayMs > 0) {
        await new Promise<void>((resolve) =>
          setTimeout(resolve, stopTaskDelayMs),
        );
      }
      if (params.stopTaskIgnoresPendingStart) {
        // Simulate an older/empty stopTask target returning stopped=true while a concurrent
        // startTask is still in flight in preflight_hold.
        return {
          ok: true,
          data: {
            stopped: true,
            timed_out: false,
            wedged,
            reason: null,
            phase: { kind: "idle" },
          },
        };
      }
      starting = false;
      phase = {
        kind: "stopped",
        run_id: Math.max(1, runSeq),
        reason: { kind: "user_requested" },
      };
      if (pendingStartResolve) {
        const resolve = pendingStartResolve;
        pendingStartResolve = null;
        // Resolve delayed startTask slightly after stopTask so R1 stale-response handling is exercised.
        setTimeout(() => {
          resolve({
            ok: false,
            error: {
              code: "stopped",
              message: "startup cancelled (Some(UserRequested))",
              detail: { kind: "user_requested" },
            },
          });
        }, 10);
      }
      pushLog("INFO", `stopped mock run #${Math.max(1, runSeq)}`);
      return {
        ok: true,
        data: {
          stopped: true,
          timed_out: false,
          wedged,
          reason: { kind: "user_requested" },
          phase,
        },
      };
    },

    async refreshReadiness(): Promise<BridgeEnvelope<ReadinessReport>> {
      record("refreshReadiness");
      if (readinessError) {
        return {
          ok: false,
          error: {
            code: readinessError.code,
            message: readinessError.message,
            detail: null,
          },
        };
      }
      return {
        ok: true,
        data: makeDefaultReadiness(
          config,
          params.bagFullError ?? null,
          params.ortDylibReadiness ?? null,
        ),
      };
    },

    async validateTask(
      taskKind: TaskKind,
      configJson?: string | null,
    ): Promise<BridgeEnvelope<ValidationReport>> {
      record("validateTask", taskKind, configJson ?? null);
      if (validateDelayMs > 0) {
        await new Promise<void>((resolve) =>
          setTimeout(resolve, validateDelayMs),
        );
      }
      const blockers: ValidationIssue[] = [];
      if (wedged) {
        blockers.push({ code: "engine_wedged", message: "engine wedged" });
      }
      if (configLoadError !== null) {
        blockers.push({
          code: "config_load_error",
          message: configLoadError,
        });
      }
      blockers.push(...validationBlockers);
      const taskSpecific = validationBlockersByTask[taskKind];
      if (taskSpecific) {
        blockers.push(...taskSpecific);
      }
      return {
        ok: true,
        data: {
          valid: blockers.length === 0,
          blockers,
          warnings: validationWarnings,
        },
      };
    },

    dispose(): void {
      record("dispose");
    },
  };

  const writeClipboardText = params.clipboardResult
    ? async (text: string): Promise<"written" | "failed" | "requested"> => {
        record("clipboardWrite", text);
        if (params.clipboardResult === "throw") {
          throw new Error("clipboard unavailable");
        }
        return params.clipboardResult!;
      }
    : undefined;

  return (
    <View class="flex-1">
      {mounted() && (
        <PetitApp
          bridge={bridge}
          writeClipboardText={writeClipboardText}
          pollIntervalMs={params.pollIntervalMs ?? 50}
        />
      )}
    </View>
  );
}

mount(MockBridgeHarness);

import { host, mount, Storage } from "nsh";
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
  LoadConfigData,
  LogEntry,
  LogsAfterData,
  ReadinessReport,
  StartTaskData,
  StopReason,
  StopTaskData,
  TaskKind,
  ValidationIssue,
  ValidationReport,
} from "../types";

export interface MockScenarioParams {
  backend?: "live" | "mock";
  wedged?: boolean;
  configLoadError?: string | null;
  validationBlockers?: ValidationIssue[];
  validationWarnings?: ValidationIssue[];
  startError?: { code: string; message: string; detail?: unknown } | null;
  initialLogs?: Array<{ level: string; message: string; timestamp_ms?: number }>;
  openPathError?: string | null;
  ensureDirError?: { code: string; message: string } | null;
  pollIntervalMs?: number;
}

interface RecordedCall {
  method: string;
  args: unknown[];
}

function makeDefaultReadiness(cfg: AppConfig): ReadinessReport {
  return {
    templates: {
      dir: "/mock/assets/templates",
      embedded_core_count: 10,
      embedded_ready: true,
      bag_full_path: "/mock/assets/templates/cooking/cook_bag_full.png",
      bag_full_present: true,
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
    ort_dylib: {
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
    diagnostics_dir: {
      path: `/mock/${cfg.diagnostics_dir}`,
      exists: true,
      conflict: null,
    },
  };
}

function MockBridgeHarness() {
  const params = (host.params ?? {}) as MockScenarioParams;

  let config: AppConfig = createFallbackConfig();
  let configLoadError: string | null = params.configLoadError ?? null;
  let wedged = Boolean(params.wedged);
  let phase: EnginePhase = { kind: "idle" };
  let runSeq = 0;
  let nextLogSeq = 0;
  const logEntries: LogEntry[] = [];
  const calls: RecordedCall[] = [];
  let validationBlockers: ValidationIssue[] = params.validationBlockers ?? [];
  let validationWarnings: ValidationIssue[] = params.validationWarnings ?? [];
  let startError = params.startError ?? null;

  const record = (method: string, ...args: unknown[]) => {
    calls.push({ method, args });
    void Storage.setItem("mock_calls", JSON.stringify(calls));
  };

  const pushLog = (level: string, message: string, timestampMs?: number) => {
    nextLogSeq += 1;
    logEntries.push({
      seq: nextLogSeq,
      timestamp_ms: timestampMs ?? 1766329000000 + nextLogSeq * 1000,
      level,
      message,
    });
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
      diagnostics_dir: `/mock/${config.diagnostics_dir}`,
    },
  });

  const makeSnapshot = (): EngineStatusSnapshot => ({
    phase,
    estop_vk: config.estop_vk,
    freeze_threshold_ms: config.freeze_threshold_ms,
    starting: false,
    wedged,
    backend: params.backend ?? "mock",
    config_path: "/mock/petit-kit.json",
    base_dir: "/mock",
    config_load_error: configLoadError,
  });

  // Live host command channel for deterministic state-machine transitions in tests.
  host.on<{
    type: string;
    reason?: StopReason;
    level?: string;
    message?: string;
    wedged?: boolean;
    blockers?: ValidationIssue[];
    startError?: { code: string; message: string; detail?: unknown } | null;
  }>("mock_cmd", (cmd) => {
    if (!cmd) return;
    if (cmd.type === "set_stopped" && cmd.reason) {
      runSeq += 1;
      phase = { kind: "stopped", run_id: runSeq, reason: cmd.reason };
    } else if (cmd.type === "push_log" && cmd.level && cmd.message) {
      pushLog(cmd.level, cmd.message);
    } else if (cmd.type === "set_wedged") {
      wedged = Boolean(cmd.wedged);
    } else if (cmd.type === "set_blockers" && cmd.blockers) {
      validationBlockers = cmd.blockers;
    } else if (cmd.type === "set_start_error") {
      startError = cmd.startError ?? null;
    }
  });

  const bridge: BridgeClient = {
    statusSnapshot(): BridgeEnvelope<EngineStatusSnapshot> {
      return { ok: true, data: makeSnapshot() };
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
      validationBlockers = [];
      return { ok: true, data: makeLoadConfigData() };
    },

    logsAfter(afterSeq: number, limit: number): BridgeEnvelope<LogsAfterData> {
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

    stopSync(): BridgeEnvelope<StopTaskData> {
      record("stopSync");
      if (phase.kind === "running" || phase.kind === "preflight") {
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
      if (startError) {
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
      runSeq += 1;
      phase = {
        kind: "running",
        run_id: runSeq,
        task_name: taskKind,
        phase_label: "patrol",
        started_ms: Date.now(),
      };
      pushLog("INFO", `started mock task ${taskKind} run #${runSeq}`);
      return { ok: true, data: { run_id: runSeq } };
    },

    async stopTask(): Promise<BridgeEnvelope<StopTaskData>> {
      record("stopTask");
      phase = {
        kind: "stopped",
        run_id: Math.max(1, runSeq),
        reason: { kind: "user_requested" },
      };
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
      return { ok: true, data: makeDefaultReadiness(config) };
    },

    async validateTask(
      taskKind: TaskKind,
      configJson?: string | null,
    ): Promise<BridgeEnvelope<ValidationReport>> {
      record("validateTask", taskKind, configJson ?? null);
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
      // No native resources in mock bridge.
    },
  };

  const openPathFn = async (path: string): Promise<void> => {
    record("openPath", path);
    if (params.openPathError) {
      throw new Error(params.openPathError);
    }
  };

  return (
    <PetitApp
      bridge={bridge}
      openPathFn={openPathFn}
      pollIntervalMs={params.pollIntervalMs ?? 50}
    />
  );
}

mount(MockBridgeHarness);

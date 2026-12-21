import { cleanup, Scroll, signal, Text, View } from "nsh";
import { Tab, Tabs } from "nsh/base";
import { Application, openPath, Window } from "nsh/desktop";
import {
  type BridgeClient,
  cloneAppConfig,
  configsEqual,
  createFallbackConfig,
  formatEngineError,
  formatStopReason,
  isEngineActivePhase,
  isNormalStopReason,
  NativeBridgeClient,
} from "./bridge";
import { AlertBanner, type DismissibleAlert } from "./components/AlertBanner";
import { CoastalTab } from "./components/CoastalTab";
import { ControlHeader } from "./components/ControlHeader";
import { CookingTab } from "./components/CookingTab";
import { LogPanel } from "./components/LogPanel";
import { PondTab } from "./components/PondTab";
import { SettingsTab } from "./components/SettingsTab";
import type {
  AppConfig,
  CookMaxQuality,
  EngineStatusSnapshot,
  LogEntry,
  LogLevelFilter,
  PondAimMode,
  PondPatrolMode,
  PondRouteMode,
  ReadinessReport,
  ResolvedAssets,
  TabId,
  TargetFishQuality,
  TaskKind,
  ValidationReport,
} from "./types";

const MAX_UI_LOGS = 500;
const LOG_POLL_LIMIT = 200;
const DEFAULT_POLL_INTERVAL_MS = 250;

export interface PetitAppProps {
  bridge?: BridgeClient;
  openPathFn?: (path: string) => Promise<void>;
  pollIntervalMs?: number;
}

const FALLBACK_STATUS: EngineStatusSnapshot = {
  phase: { kind: "idle" },
  estop_vk: 0x79,
  freeze_threshold_ms: 1500,
  starting: false,
  wedged: false,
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

export function PetitApp(props: PetitAppProps) {
  const ownsBridge = !props.bridge;
  const bridge: BridgeClient = props.bridge ?? new NativeBridgeClient();
  const openDirPath = props.openPathFn ?? openPath;
  const pollMs = props.pollIntervalMs ?? DEFAULT_POLL_INTERVAL_MS;

  const initialStatusRes = bridge.statusSnapshot();
  const initialStatus: EngineStatusSnapshot = initialStatusRes.ok
    ? initialStatusRes.data
    : {
        ...FALLBACK_STATUS,
        config_load_error: initialStatusRes.error.message,
      };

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

  const initialLogsRes = bridge.logsAfter(0, LOG_POLL_LIMIT);
  const initialLogEntries: LogEntry[] = initialLogsRes.ok
    ? initialLogsRes.data.entries.slice(-MAX_UI_LOGS)
    : [];
  let lastFetchedSeq = initialLogsRes.ok ? initialLogsRes.data.latest_seq : 0;
  let clearedBeforeSeq = 0;

  const status = signal<EngineStatusSnapshot>(initialStatus);
  const nowMs = signal<number>(Date.now());
  const activeTab = signal<TabId>("cooking");
  const selectedTask = signal<TaskKind>("cooking");

  const savedConfig = signal<AppConfig | null>(initialSavedConfig);
  const draftConfig = signal<AppConfig>(initialDraftConfig);
  const resolvedAssets = signal<ResolvedAssets | null>(initialResolvedAssets);
  const configPath = signal<string>(initialConfigPath);
  const emptyFields = signal<Record<string, boolean>>({});

  const readiness = signal<ReadinessReport | null>(null);
  const refreshingReadiness = signal<boolean>(true);
  const validation = signal<ValidationReport | null>(null);
  const validationLoading = signal<boolean>(true);

  const actionPending = signal<boolean>(false);
  const alert = signal<DismissibleAlert | null>(null);
  const diagnosticsError = signal<string | null>(null);
  const saveFeedback = signal<string | null>(null);

  const logs = signal<LogEntry[]>(initialLogEntries);
  const logFilter = signal<LogLevelFilter>("ALL");

  let readinessReqId = 0;
  let validateReqId = 0;
  let actionReqId = 0;
  let disposed = false;
  let feedbackTimer: ReturnType<typeof setTimeout> | null = null;
  let lastObservedStoppedRunId: number | null =
    initialStatus.phase.kind === "stopped" ? initialStatus.phase.run_id : null;

  const isDirty = () => {
    const saved = savedConfig();
    if (!saved) return false;
    return !configsEqual(saved, draftConfig());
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

  const isEditingDisabled = () => {
    const s = status();
    return (
      s.wedged ||
      s.config_load_error !== null ||
      isEngineActivePhase(s.phase, s.starting) ||
      actionPending()
    );
  };

  const canStart = () => {
    const s = status();
    if (s.wedged || s.config_load_error !== null) return false;
    if (isEngineActivePhase(s.phase, s.starting)) return false;
    if (hasEmptyFields()) return false;
    if (validationLoading()) return false;
    const v = validation();
    return v !== null && v.valid;
  };

  const canSave = () => {
    const s = status();
    if (s.wedged || s.config_load_error !== null) return false;
    if (isEngineActivePhase(s.phase, s.starting)) return false;
    if (hasEmptyFields()) return false;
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

  const showBridgeErrorBanner = (
    err: { code: string; message: string; detail: unknown },
    idPrefix: string,
  ) => {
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
    emptyFields.set({});
  };

  const triggerValidation = (taskKind: TaskKind, cfg: AppConfig) => {
    const reqId = ++validateReqId;
    if (hasEmptyFields()) {
      validationLoading.set(false);
      return;
    }
    validationLoading.set(true);
    const hasCorruptConfig = status().config_load_error !== null;
    const payload = hasCorruptConfig ? null : JSON.stringify(cfg);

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
        readiness.set(res.data);
        if (revalidate) {
          triggerValidation(selectedTask(), draftConfig());
        }
      }
    });
  };

  let lastStatusJson = JSON.stringify(initialStatus);

  const syncStatusAndLogs = () => {
    if (disposed) return;

    const snapRes = bridge.statusSnapshot();
    if (snapRes.ok) {
      const next = snapRes.data;
      const nextJson = JSON.stringify(next);
      if (nextJson !== lastStatusJson) {
        lastStatusJson = nextJson;
        status.set(next);
      }
      if (next.config_path !== configPath()) {
        configPath.set(next.config_path);
      }
      if (next.phase.kind === "running") {
        const now = Date.now();
        if (Math.floor(now / 1000) !== Math.floor(nowMs() / 1000)) {
          nowMs.set(now);
        }
      }

      if (next.phase.kind === "stopped") {
        if (lastObservedStoppedRunId !== next.phase.run_id) {
          lastObservedStoppedRunId = next.phase.run_id;
          if (!isNormalStopReason(next.phase.reason)) {
            const formatted = formatStopReason(next.phase.reason);
            alert.set({
              id: `stop-${next.phase.run_id}`,
              tone:
                next.phase.reason.kind === "safety_stop" ? "warning" : "error",
              title: formatted.title,
              detail: formatted.detail,
            });
          }
        }
      }
    }

    const logRes = bridge.logsAfter(lastFetchedSeq, LOG_POLL_LIMIT);
    if (logRes.ok) {
      const { entries, latest_seq } = logRes.data;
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
    }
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
      setFieldEmpty(fieldKey, true);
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

  const handleStart = async () => {
    if (!canStart() || actionPending()) return;
    const reqId = ++actionReqId;
    actionPending.set(true);
    alert.set(null);

    const dirty = isDirty();
    const payload = dirty ? JSON.stringify(draftConfig()) : null;
    const taskKind = selectedTask();

    const res = await bridge.startTask(taskKind, payload);
    if (disposed) return;

    syncStatusAndLogs();
    if (res.ok) {
      if (dirty) {
        const reloadRes = bridge.loadConfig();
        if (reloadRes.ok) {
          applyLoadedConfig(reloadRes.data);
        } else {
          savedConfig.set(cloneAppConfig(draftConfig()));
        }
      }
    } else {
      showBridgeErrorBanner(res.error, "start");
    }

    if (reqId === actionReqId) {
      actionPending.set(false);
    }
  };

  const handleStop = async () => {
    if (status().wedged || actionPending()) return;
    const reqId = ++actionReqId;
    actionPending.set(true);

    const res = await bridge.stopTask();
    if (disposed) return;

    syncStatusAndLogs();
    if (!res.ok) {
      showBridgeErrorBanner(res.error, "stop");
    }

    if (reqId === actionReqId) {
      actionPending.set(false);
    }
  };

  const handleSaveConfig = () => {
    if (!canSave()) return;
    diagnosticsError.set(null);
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
    if (s.wedged || isEngineActivePhase(s.phase, s.starting) || actionPending()) {
      return;
    }
    diagnosticsError.set(null);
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

  const handleOpenDiagnosticsDir = async () => {
    diagnosticsError.set(null);
    const dirRes = bridge.ensureDiagnosticsDir();
    if (!dirRes.ok) {
      const formatted = formatEngineError(dirRes.error);
      diagnosticsError.set(
        formatted.detail
          ? `${formatted.title}：${formatted.detail}`
          : formatted.title,
      );
      return;
    }
    try {
      await openDirPath(dirRes.data.path);
    } catch (err) {
      const reason = err instanceof Error ? err.message : String(err);
      diagnosticsError.set(`无法打开目录 (${dirRes.data.path})：${reason}`);
    }
  };

  const handleClearLogView = () => {
    clearedBeforeSeq = Math.max(clearedBeforeSeq, lastFetchedSeq);
    logs.set([]);
  };

  const stopIfActiveSync = () => {
    const s = status();
    if (isEngineActivePhase(s.phase, s.starting)) {
      bridge.stopSync();
    }
  };

  // Initial asynchronous readiness & validation probes (deferred off component body so no signal
  // is written synchronously during initial render).
  queueMicrotask(() => {
    if (disposed) return;
    triggerReadiness(false);
    triggerValidation(selectedTask(), draftConfig());
  });

  // 250 ms polling for EngineStatusSnapshot + incremental logsAfter.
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
        bridge.stopSync();
      }),
    );
  } catch {
    // Ignore in environments without Application.on("quit").
  }

  try {
    Application.setQuitRequestOptions({ system: true });
    unsubHooks.push(
      Application.on("quitRequest", async () => {
        try {
          await bridge.stopTask();
        } finally {
          Application.quit();
        }
      }),
    );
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
    for (const off of unsubHooks) {
      try {
        off();
      } catch {
        // Ignore teardown errors.
      }
    }
    stopIfActiveSync();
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
        bridge.stopSync();
      }}
    >
      <View class="flex-1 bg-background">
        <ControlHeader
          status={status}
          selectedTask={selectedTask}
          nowMs={nowMs}
          canStart={canStart}
          actionPending={actionPending}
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
          alert={alert}
          resetDisabled={() =>
            status().wedged ||
            isEngineActivePhase(status().phase, status().starting) ||
            actionPending()
          }
          onResetCorruptConfig={handleResetConfig}
          onDismissAlert={() => alert.set(null)}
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
              validation={validation}
              validationLoading={validationLoading}
              onNumberChange={(field, value) => {
                updateNonNegativeIntField(
                  `cooking.${field}`,
                  value,
                  0,
                  null,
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
              validation={validation}
              validationLoading={validationLoading}
              onNumberChange={(field, value) => {
                updateNonNegativeIntField(
                  `pond.${field}`,
                  value,
                  0,
                  null,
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
            />
          )}

          {activeTab() === "coastal" && (
            <CoastalTab
              config={() => draftConfig().coastal}
              disabled={isEditingDisabled}
              isEmptyField={isEmptyField}
              readiness={readiness}
              validation={validation}
              validationLoading={validationLoading}
              onNumberChange={(field, value) => {
                updateNonNegativeIntField(
                  `coastal.${field}`,
                  value,
                  0,
                  null,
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
            />
          )}

          {activeTab() === "settings" && (
            <SettingsTab
              config={draftConfig}
              configPath={configPath}
              resolvedAssets={resolvedAssets}
              readiness={readiness}
              disabled={isEditingDisabled}
              isDirty={isDirty}
              canSave={canSave}
              isEmptyField={isEmptyField}
              diagnosticsError={diagnosticsError}
              saveFeedback={saveFeedback}
              refreshingReadiness={refreshingReadiness}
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
                diagnosticsError.set(null);
                updateDraft((cfg) => {
                  cfg.diagnostics_dir = value;
                  return cfg;
                });
              }}
              onOpenDiagnosticsDir={() => {
                void handleOpenDiagnosticsDir();
              }}
              onSaveConfig={handleSaveConfig}
              onRefreshReadiness={triggerReadiness}
              onResetConfig={handleResetConfig}
            />
          )}
        </Scroll>

        <LogPanel
          entries={logs}
          filter={logFilter}
          onFilterChange={(next) => logFilter.set(next)}
          onClearView={handleClearLogView}
        />
      </View>
    </Window>
  );
}

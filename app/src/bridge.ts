import { PetitBridge } from "petit-native";
import type {
  AppConfig,
  BridgeEnvelope,
  BridgeError,
  EnginePhase,
  EngineStatusSnapshot,
  EnsureDiagnosticsDirData,
  FishingDailyReport,
  LoadConfigData,
  LogEntry,
  LogLevelFilter,
  LogsAfterData,
  OpenDiagnosticsDirData,
  OverlayConfig,
  OverlayPreviewData,
  ReadinessReport,
  StartTaskData,
  StopReason,
  StopTaskData,
  TaskKind,
  ValidationReport,
} from "./types";

export interface BridgeClient {
  statusSnapshot(): BridgeEnvelope<EngineStatusSnapshot>;
  fishingDailyReport(): BridgeEnvelope<FishingDailyReport>;
  setOverlayPreview(enabled: boolean): BridgeEnvelope<OverlayPreviewData>;
  loadConfig(): BridgeEnvelope<LoadConfigData>;
  saveConfig(configJson: string): BridgeEnvelope<LoadConfigData>;
  resetConfig(): BridgeEnvelope<LoadConfigData>;
  logsAfter(afterSeq: number, limit: number): BridgeEnvelope<LogsAfterData>;
  recentLogs(limit: number): BridgeEnvelope<LogsAfterData>;
  ensureDiagnosticsDir(): BridgeEnvelope<EnsureDiagnosticsDirData>;
  openDiagnosticsDir(): Promise<BridgeEnvelope<OpenDiagnosticsDirData>>;
  ensureLogsDir(): BridgeEnvelope<EnsureDiagnosticsDirData>;
  openLogsDir(): Promise<BridgeEnvelope<OpenDiagnosticsDirData>>;
  stopSync(): BridgeEnvelope<StopTaskData>;
  startTask(
    taskKind: TaskKind,
    configJson?: string | null,
  ): Promise<BridgeEnvelope<StartTaskData>>;
  stopTask(): Promise<BridgeEnvelope<StopTaskData>>;
  refreshReadiness(): Promise<BridgeEnvelope<ReadinessReport>>;
  validateTask(
    taskKind: TaskKind,
    configJson?: string | null,
  ): Promise<BridgeEnvelope<ValidationReport>>;
  dispose(): void;
}

export function parseEnvelope<T>(raw: string): BridgeEnvelope<T> {
  try {
    const parsed = JSON.parse(raw) as unknown;
    if (
      parsed &&
      typeof parsed === "object" &&
      "ok" in parsed &&
      typeof (parsed as { ok: unknown }).ok === "boolean"
    ) {
      const obj = parsed as {
        ok: boolean;
        data?: T;
        error?: Partial<BridgeError>;
      };
      if (obj.ok) {
        if (!("data" in obj) || obj.data === undefined) {
          return {
            ok: false,
            error: {
              code: "invalid_json",
              message: "桥接成功响应缺少 data 字段",
              detail: null,
            },
          };
        }
        return { ok: true, data: obj.data as T };
      }
      const err = obj.error;
      return {
        ok: false,
        error: {
          code: typeof err?.code === "string" ? err.code : "internal",
          message:
            typeof err?.message === "string" ? err.message : "未知桥接错误",
          detail: err?.detail ?? null,
        },
      };
    }
    return {
      ok: false,
      error: {
        code: "invalid_json",
        message: "桥接响应缺少有效 envelope 结构",
        detail: null,
      },
    };
  } catch (err) {
    return {
      ok: false,
      error: {
        code: "invalid_json",
        message: `解析桥接 JSON 失败: ${err instanceof Error ? err.message : String(err)}`,
        detail: null,
      },
    };
  }
}

export class NativeBridgeClient implements BridgeClient {
  private readonly inner: PetitBridge;
  private disposed = false;

  constructor(inner?: PetitBridge) {
    this.inner = inner ?? new PetitBridge();
  }

  statusSnapshot(): BridgeEnvelope<EngineStatusSnapshot> {
    return parseEnvelope<EngineStatusSnapshot>(this.inner.statusSnapshot());
  }

  fishingDailyReport(): BridgeEnvelope<FishingDailyReport> {
    return parseEnvelope<FishingDailyReport>(this.inner.fishingDailyReport());
  }

  setOverlayPreview(enabled: boolean): BridgeEnvelope<OverlayPreviewData> {
    return parseEnvelope<OverlayPreviewData>(
      this.inner.setOverlayPreview(enabled),
    );
  }

  loadConfig(): BridgeEnvelope<LoadConfigData> {
    return parseEnvelope<LoadConfigData>(this.inner.loadConfig());
  }

  saveConfig(configJson: string): BridgeEnvelope<LoadConfigData> {
    return parseEnvelope<LoadConfigData>(this.inner.saveConfig(configJson));
  }

  resetConfig(): BridgeEnvelope<LoadConfigData> {
    return parseEnvelope<LoadConfigData>(this.inner.resetConfig());
  }

  logsAfter(afterSeq: number, limit: number): BridgeEnvelope<LogsAfterData> {
    return parseEnvelope<LogsAfterData>(this.inner.logsAfter(afterSeq, limit));
  }

  recentLogs(limit: number): BridgeEnvelope<LogsAfterData> {
    return parseEnvelope<LogsAfterData>(this.inner.recentLogs(limit));
  }

  ensureDiagnosticsDir(): BridgeEnvelope<EnsureDiagnosticsDirData> {
    return parseEnvelope<EnsureDiagnosticsDirData>(
      this.inner.ensureDiagnosticsDir(),
    );
  }

  async openDiagnosticsDir(): Promise<BridgeEnvelope<OpenDiagnosticsDirData>> {
    try {
      const raw = await this.inner.openDiagnosticsDir();
      return parseEnvelope<OpenDiagnosticsDirData>(raw);
    } catch (err) {
      return {
        ok: false,
        error: {
          code: "internal",
          message: err instanceof Error ? err.message : String(err),
          detail: null,
        },
      };
    }
  }

  ensureLogsDir(): BridgeEnvelope<EnsureDiagnosticsDirData> {
    return parseEnvelope<EnsureDiagnosticsDirData>(this.inner.ensureLogsDir());
  }

  async openLogsDir(): Promise<BridgeEnvelope<OpenDiagnosticsDirData>> {
    try {
      const raw = await this.inner.openLogsDir();
      return parseEnvelope<OpenDiagnosticsDirData>(raw);
    } catch (err) {
      return {
        ok: false,
        error: {
          code: "internal",
          message: err instanceof Error ? err.message : String(err),
          detail: null,
        },
      };
    }
  }

  stopSync(): BridgeEnvelope<StopTaskData> {
    return parseEnvelope<StopTaskData>(this.inner.stopSync());
  }

  async startTask(
    taskKind: TaskKind,
    configJson?: string | null,
  ): Promise<BridgeEnvelope<StartTaskData>> {
    try {
      const raw = await this.inner.startTask(taskKind, configJson ?? null);
      return parseEnvelope<StartTaskData>(raw);
    } catch (err) {
      return {
        ok: false,
        error: {
          code: "internal",
          message: err instanceof Error ? err.message : String(err),
          detail: null,
        },
      };
    }
  }

  async stopTask(): Promise<BridgeEnvelope<StopTaskData>> {
    try {
      const raw = await this.inner.stopTask();
      return parseEnvelope<StopTaskData>(raw);
    } catch (err) {
      return {
        ok: false,
        error: {
          code: "internal",
          message: err instanceof Error ? err.message : String(err),
          detail: null,
        },
      };
    }
  }

  async refreshReadiness(): Promise<BridgeEnvelope<ReadinessReport>> {
    try {
      const raw = await this.inner.refreshReadiness();
      return parseEnvelope<ReadinessReport>(raw);
    } catch (err) {
      return {
        ok: false,
        error: {
          code: "internal",
          message: err instanceof Error ? err.message : String(err),
          detail: null,
        },
      };
    }
  }

  async validateTask(
    taskKind: TaskKind,
    configJson?: string | null,
  ): Promise<BridgeEnvelope<ValidationReport>> {
    try {
      const raw = await this.inner.validateTask(taskKind, configJson ?? null);
      return parseEnvelope<ValidationReport>(raw);
    } catch (err) {
      return {
        ok: false,
        error: {
          code: "internal",
          message: err instanceof Error ? err.message : String(err),
          detail: null,
        },
      };
    }
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    try {
      this.inner.dispose();
    } catch {
      // Ignore double-dispose during teardown.
    }
  }
}

export const ESTOP_VK_PRESETS: ReadonlyArray<{
  vk: number;
  label: string;
  shortLabel: string;
}> = [
  { vk: 0x78, label: "F9", shortLabel: "F9" },
  { vk: 0x79, label: "F10 (默认)", shortLabel: "F10" },
  { vk: 0x7a, label: "F11", shortLabel: "F11" },
  { vk: 0x7b, label: "F12", shortLabel: "F12" },
  { vk: 0x13, label: "Pause", shortLabel: "Pause" },
  { vk: 0x23, label: "End", shortLabel: "End" },
];

export function formatVkLabel(vk: number): string {
  const preset = ESTOP_VK_PRESETS.find((item) => item.vk === vk);
  if (preset) return preset.shortLabel;
  return `0x${vk.toString(16).toUpperCase().padStart(2, "0")}`;
}

export function formatTaskLabel(task: TaskKind): string {
  switch (task) {
    case "cooking":
      return "自动做菜";
    case "pond":
      return "池塘钓鱼";
    case "coastal":
      return "海钓";
  }
}

export function isNormalStopReason(reason: StopReason): boolean {
  return (
    reason.kind === "completed" ||
    reason.kind === "user_requested" ||
    reason.kind === "hotkey" ||
    reason.kind === "focus_lost"
  );
}

export function canonicalStopReasonKey(reason: StopReason): string {
  switch (reason.kind) {
    case "safety_stop":
      return JSON.stringify([
        "safety_stop",
        reason.detail.code,
        reason.detail.message,
      ]);
    case "task_error":
      return JSON.stringify(["task_error", reason.detail]);
    case "panic":
      return JSON.stringify(["panic", reason.detail]);
    default:
      return reason.kind;
  }
}

export function parseStopReasonDetail(detail: unknown): StopReason | null {
  if (!detail || typeof detail !== "object") return null;
  const obj = detail as { kind?: unknown; detail?: unknown };
  if (typeof obj.kind !== "string") return null;
  switch (obj.kind) {
    case "hotkey":
    case "focus_lost":
    case "frozen":
    case "geometry_changed":
    case "window_closed":
    case "device_lost":
    case "user_requested":
    case "completed":
      return { kind: obj.kind };
    case "safety_stop": {
      if (obj.detail && typeof obj.detail === "object") {
        const inner = obj.detail as { code?: unknown; message?: unknown };
        if (
          typeof inner.code === "string" &&
          typeof inner.message === "string"
        ) {
          return {
            kind: "safety_stop",
            detail: { code: inner.code, message: inner.message },
          };
        }
      }
      return null;
    }
    case "task_error":
    case "panic":
      if (typeof obj.detail === "string") {
        return { kind: obj.kind, detail: obj.detail };
      }
      return null;
    default:
      return null;
  }
}

export interface FormattedStopReason {
  label: string;
  title: string;
  detail: string | null;
  code: string;
  isNormal: boolean;
}

export function formatStopReason(reason: StopReason): FormattedStopReason {
  switch (reason.kind) {
    case "completed":
      return {
        label: "已完成",
        title: "任务已完成",
        detail: null,
        code: "completed",
        isNormal: true,
      };
    case "user_requested":
      return {
        label: "手动停止",
        title: "已按请求停止",
        detail: null,
        code: "user_requested",
        isNormal: true,
      };
    case "hotkey":
      return {
        label: "热键急停",
        title: "已由急停热键停止",
        detail: null,
        code: "hotkey",
        isNormal: true,
      };
    case "focus_lost":
      return {
        label: "窗口失焦",
        title: "游戏窗口失焦，已自动停止",
        detail: null,
        code: "focus_lost",
        isNormal: true,
      };
    case "safety_stop":
      return {
        label: "安全停机",
        title: `安全停机 (${reason.detail.code})`,
        detail: reason.detail.message,
        code: reason.detail.code,
        isNormal: false,
      };
    case "frozen":
      return {
        label: "画面冻帧",
        title: "触发冻帧急停 (frozen)",
        detail: "画面在阈值时间内未更新，已释放所有输入并停机。",
        code: "frozen",
        isNormal: false,
      };
    case "device_lost":
      return {
        label: "采集设备丢失",
        title: "图形采集设备丢失 (device_lost)",
        detail: "WGC 图形设备重置或丢失，请确认游戏画面正常后重试。",
        code: "device_lost",
        isNormal: false,
      };
    case "window_closed":
      return {
        label: "游戏窗口已关闭",
        title: "目标游戏窗口已关闭 (window_closed)",
        detail: "游戏窗口关闭，任务已停止并释放所有输入。",
        code: "window_closed",
        isNormal: false,
      };
    case "geometry_changed":
      return {
        label: "窗口尺寸变更",
        title: "窗口几何尺寸变更 (geometry_changed)",
        detail: "游戏客户区尺寸或位置变化，任务已自动停止。",
        code: "geometry_changed",
        isNormal: false,
      };
    case "task_error":
      return {
        label: "任务异常",
        title: "任务运行出错 (task_error)",
        detail: reason.detail,
        code: "task_error",
        isNormal: false,
      };
    case "panic":
      return {
        label: "内部崩溃",
        title: "工作线程异常终止 (panic)",
        detail: reason.detail,
        code: "panic",
        isNormal: false,
      };
  }
}

export function formatPhaseLabel(
  phase: EnginePhase,
  starting: boolean,
  wedged = false,
): string {
  if (wedged) return "异常锁定 · 需重启";
  if (starting || phase.kind === "preflight") return "启动预检中";
  switch (phase.kind) {
    case "idle":
      return "空闲";
    case "running": {
      const stage = phase.phase_label.trim();
      return stage ? `运行中 · ${stage}` : "运行中";
    }
    case "stopping":
      return "正在停止";
    case "stopped": {
      const formatted = formatStopReason(phase.reason);
      return `已停止 · ${formatted.label}`;
    }
  }
}

export function isEngineActivePhase(
  phase: EnginePhase,
  starting: boolean,
): boolean {
  return (
    starting ||
    phase.kind === "preflight" ||
    phase.kind === "running" ||
    phase.kind === "stopping"
  );
}

export interface FormattedError {
  title: string;
  detail: string;
}

export function formatEngineError(err: BridgeError): FormattedError {
  const code = err.code || "internal";
  const prefixMap: Record<string, string> = {
    invalid_json: "配置参数无效",
    engine_busy: "引擎正在运行或处理中",
    engine_wedged: "后台线程未及时退出，请重启应用",
    config_io: "配置文件读写失败",
    path_conflict: "文件路径存在冲突或不安全",
    io_error: "文件系统操作失败",
    task_already_running: "已有任务正在运行",
    preflight_failed: "启动前检查未通过",
    window_unavailable: "未找到可用的游戏窗口",
    window_closed: "目标游戏窗口已关闭",
    hdr_unsupported: "检测到 HDR 显示模式（当前仅支持 SDR）",
    invalid_aspect_ratio: "游戏客户区不是 16:9 比例",
    model_load: "ONNX 模型加载失败",
    stopped: "启动已取消",
    platform: "平台接口调用失败",
    unsupported_os: "当前操作系统不支持实机运行（需 Windows 10/11）",
    internal: "内部错误",
  };
  const label = prefixMap[code] ?? "操作失败";
  const detailParts: string[] = [];
  if (err.message) {
    detailParts.push(err.message);
  }
  if (err.detail !== null && err.detail !== undefined) {
    const serialized =
      typeof err.detail === "string" ? err.detail : JSON.stringify(err.detail);
    if (serialized && (!err.message || !err.message.includes(serialized))) {
      detailParts.push(serialized);
    }
  }
  return {
    title: `${label} (${code})`,
    detail: detailParts.join(" · "),
  };
}

export function formatElapsedMs(elapsedMs: number): string {
  const totalSec = Math.max(0, Math.floor(elapsedMs / 1000));
  const hours = Math.floor(totalSec / 3600);
  const mins = Math.floor((totalSec % 3600) / 60);
  const secs = totalSec % 60;
  const pad2 = (n: number) => String(n).padStart(2, "0");
  if (hours > 0) {
    return `${pad2(hours)}:${pad2(mins)}:${pad2(secs)}`;
  }
  return `${pad2(mins)}:${pad2(secs)}`;
}

export function formatLogTimestamp(timestampMs: number): string {
  const date = new Date(timestampMs);
  if (Number.isNaN(date.getTime())) return "--:--:--.---";
  const pad2 = (n: number) => String(n).padStart(2, "0");
  const pad3 = (n: number) => String(n).padStart(3, "0");
  return `${pad2(date.getHours())}:${pad2(date.getMinutes())}:${pad2(date.getSeconds())}.${pad3(date.getMilliseconds())}`;
}

export function matchesLogFilter(
  entry: LogEntry,
  filter: LogLevelFilter,
): boolean {
  if (filter === "ALL") return true;
  const lvl = entry.level.toUpperCase();
  if (filter === "ERROR") {
    return lvl === "ERROR";
  }
  return lvl === "WARN" || lvl === "WARNING" || lvl === "ERROR";
}

export const DEFAULT_OVERLAY_CONFIG: OverlayConfig = {
  enabled: true,
  display_mode: "compact",
  scope: "today",
  anchor_mode: "game",
  position: "top_left",
  custom_x: 24,
  custom_y: 24,
  opacity_pct: 88,
  anti_capture: true,
  toggle_vk: null,
};

export function cloneAppConfig(cfg: AppConfig): AppConfig {
  return {
    estop_vk: cfg.estop_vk,
    freeze_threshold_ms: cfg.freeze_threshold_ms,
    diagnostic_max_files: cfg.diagnostic_max_files,
    diagnostics_dir: cfg.diagnostics_dir,
    logs_dir: cfg.logs_dir,
    log_max_files: cfg.log_max_files,
    cooking: { ...cfg.cooking },
    pond: { ...cfg.pond },
    coastal: { ...cfg.coastal },
    overlay: { ...(cfg.overlay ?? DEFAULT_OVERLAY_CONFIG) },
  };
}

export function createFallbackConfig(): AppConfig {
  return {
    estop_vk: 0x79,
    freeze_threshold_ms: 1500,
    diagnostic_max_files: 50,
    diagnostics_dir: "diagnostics",
    logs_dir: "logs",
    log_max_files: 14,
    cooking: {
      max_rounds: 20,
      max_quality: "blue",
      auto_max_batch: true,
    },
    pond: {
      intra_threads: 4,
      inter_threads: 1,
      use_directml: false,
      max_catches: 0,
      max_duration_min: 0,
      no_catch_timeout_min: 5,
      target_quality: "all",
      patrol_mode: "auto",
      route_mode: "loop",
      aim_mode: "predictive_flick",
      auto_eat: true,
      knock_sound_gate: false,
    },
    coastal: {
      intra_threads: 4,
      inter_threads: 1,
      use_directml: false,
      max_catches: 0,
      max_duration_min: 0,
      no_catch_timeout_min: 5,
      target_quality: "all",
      pier_bypass_enabled: true,
      auto_eat: true,
    },
    overlay: { ...DEFAULT_OVERLAY_CONFIG },
  };
}

export function configsEqual(a: AppConfig | null, b: AppConfig | null): boolean {
  if (a === b) return true;
  if (!a || !b) return false;
  return JSON.stringify(a) === JSON.stringify(b);
}

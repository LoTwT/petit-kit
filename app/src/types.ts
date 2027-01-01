export type TaskKind = "cooking" | "pond" | "coastal";

export type TabId = TaskKind | "settings";

export type CookMaxQuality = "white" | "blue" | "purple" | "gold";

export type TargetFishQuality = "all" | "gold_only" | "normal_only";

export type PondPatrolMode = "auto" | "white_line" | "water_edge";

export type PondRouteMode = "loop" | "turnaround";

export type PondAimMode = "predictive_flick" | "direct_flick";

export type BackendKind = "live" | "mock";

export type LogLevelFilter = "ALL" | "WARN" | "ERROR";

export interface CookingConfig {
  max_rounds: number;
  max_quality: CookMaxQuality;
  auto_max_batch: boolean;
}

export interface PondFishingConfig {
  intra_threads: number;
  inter_threads: number;
  use_directml: boolean;
  max_catches: number;
  max_duration_min: number;
  no_catch_timeout_min: number;
  target_quality: TargetFishQuality;
  patrol_mode: PondPatrolMode;
  route_mode: PondRouteMode;
  aim_mode: PondAimMode;
  auto_eat: boolean;
}

export interface CoastalFishingConfig {
  intra_threads: number;
  inter_threads: number;
  use_directml: boolean;
  max_catches: number;
  max_duration_min: number;
  no_catch_timeout_min: number;
  target_quality: TargetFishQuality;
  pier_bypass_enabled: boolean;
  auto_eat: boolean;
}

export interface AppConfig {
  estop_vk: number;
  freeze_threshold_ms: number;
  diagnostic_max_files: number;
  diagnostics_dir: string;
  logs_dir: string;
  log_max_files: number;
  cooking: CookingConfig;
  pond: PondFishingConfig;
  coastal: CoastalFishingConfig;
}

export type StopReason =
  | { kind: "hotkey" }
  | { kind: "focus_lost" }
  | { kind: "frozen" }
  | { kind: "geometry_changed" }
  | { kind: "window_closed" }
  | { kind: "device_lost" }
  | { kind: "user_requested" }
  | { kind: "completed" }
  | { kind: "safety_stop"; detail: { code: string; message: string } }
  | { kind: "task_error"; detail: string }
  | { kind: "panic"; detail: string };

export type EnginePhase =
  | { kind: "idle" }
  | { kind: "preflight" }
  | {
      kind: "running";
      run_id: number;
      task_name: string;
      phase_label: string;
      started_ms: number;
    }
  | { kind: "stopping" }
  | { kind: "stopped"; run_id: number; reason: StopReason };

export interface EngineStatusSnapshot {
  phase: EnginePhase;
  estop_vk: number;
  freeze_threshold_ms: number;
  starting: boolean;
  wedged: boolean;
  tracing_degraded: boolean;
  backend: BackendKind;
  config_path: string;
  base_dir: string;
  config_load_error: string | null;
}

export interface ResolvedAssets {
  templates_dir: string;
  models_dir: string;
  ort_dylib: string | null;
  calibration_path: string | null;
  diagnostics_dir: string;
  logs_dir: string;
}

export interface LoadConfigData {
  config: AppConfig;
  config_path: string;
  base_dir: string;
  resolved_assets: ResolvedAssets;
}

export interface LogEntry {
  seq: number;
  timestamp_ms: number;
  level: string;
  message: string;
}

export interface LogsAfterData {
  entries: LogEntry[];
  latest_seq: number;
}

export interface StartTaskData {
  run_id: number;
}

export interface StopTaskData {
  stopped: boolean;
  timed_out: boolean;
  wedged: boolean;
  reason: StopReason | null;
  phase: EnginePhase;
}

export interface EnsureDiagnosticsDirData {
  path: string;
}

export interface OpenDiagnosticsDirData {
  path: string;
  opened: boolean;
}

export interface ModelFileProbe {
  name: string;
  path: string;
  exists: boolean;
  non_empty: boolean;
  size_bytes: number;
}

export interface ModelPoolReadiness {
  dir: string;
  ready: boolean;
  files: ModelFileProbe[];
  error: string | null;
}

export interface TemplatesReadiness {
  dir: string;
  embedded_core_count: number;
  embedded_ready: boolean;
  bag_full_path: string;
  bag_full_present: boolean;
  bag_full_error: string | null;
}

export type OrtDylibStatus =
  | "bundled_ready"
  | "bundled_missing"
  | "custom_ready"
  | "custom_missing"
  | "system_default";

export interface OrtDylibReadiness {
  status: OrtDylibStatus;
  path: string | null;
  ready: boolean;
  detail: string | null;
}

export interface PathStatus {
  path: string | null;
  exists: boolean;
  conflict: string | null;
}

export interface ReadinessReport {
  templates: TemplatesReadiness;
  pond_models: ModelPoolReadiness;
  coastal_models: ModelPoolReadiness;
  ort_dylib: OrtDylibReadiness;
  calibration: PathStatus;
  diagnostics_dir: PathStatus;
  logs_dir: PathStatus;
}

export interface ValidationIssue {
  code: string;
  message: string;
}

export interface ValidationReport {
  valid: boolean;
  blockers: ValidationIssue[];
  warnings: ValidationIssue[];
}

export interface BridgeError {
  code: string;
  message: string;
  detail: unknown;
}

export type BridgeEnvelope<T> =
  | { ok: true; data: T }
  | { ok: false; error: BridgeError };

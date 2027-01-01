# Stage 3 NSH 原生桥接契约（`app/ext/petit-native`）

> 本文档定义 `petit-kit` Stage 3 桌面壳（`app/`）与核心引擎（`engine/`）之间原生桥接 crate `app/ext/petit-native`（NSH 0.10.0 `nshm`）的接口契约、JSON Envelope 与 DTO 结构、错误码、同步/异步线程模型、200 ms 退出预算、路径解析规则、离线 Mock 隔离策略以及跨进程说明。

## 章节结构

1. [职责边界与 Crate 形态](#1-职责边界与-crate-形态)
2. [统一 JSON Envelope 与错误码](#2-统一-json-envelope-与错误码)
3. [方法列表与同步/异步调用表](#3-方法列表与同步异步调用表)
4. [DTO 字段规格](#4-dto-字段规格)
5. [跨线程并发状态机与 200 ms 退出预算](#5-跨线程并发状态机与-200-ms-退出预算)
6. [路径解析顺序与持久化不变量](#6-路径解析顺序与持久化不变量)
7. [编译隔离的离线 Mock 后端](#7-编译隔离的离线-mock-后端)
8. [GUI 与 `petit-cli` 跨进程说明](#8-gui-与-petit-cli-跨进程说明)

---

## 1. 职责边界与 Crate 形态

- **路径**：`app/ext/petit-native`（独立 `[workspace]`，不将 `nsh-core` 引入根 `Cargo.toml`）。
- **依赖边界**：
  - `engine/` 严禁引入任何 NSH 依赖；根 `Cargo.toml` 精确锁定 `ort = "=2.0.0-rc.15"`，确保根 workspace 与 `app/ext/petit-native` 解析同一 `ort` 版本。
  - `app/ext/petit-native` 仅依赖 `nsh-core = "0.10.0"`（锁文件当前解析版本 `nsh-core 0.10.1`，对应 NSH CLI `nsh 0.10.0`）与 `petit-engine`，**不依赖 `nsh-base`**（Rust 侧零 UI 组件）。
  - `tracing-subscriber` 显式配置 `default-features = false, features = ["registry", "env-filter", "fmt"]`，禁用 `tracing-log` feature，避免与 NSH 宿主 `log::set_logger` 冲突。
- **内部拆分**：
  - `src/bridge.rs`：纯 Rust `PetitBridgeCore`（零 `nsh-core` 依赖，可直接 `cargo test` 完整单测）。
  - `src/lib.rs`：NSH `#[native_module("petit-native")]` 与唯一导出的 `#[class] PetitBridge`。
  - `src/mock.rs`：受 `#[cfg(any(test, debug_assertions, feature = "mock"))]` 编译隔离的离线 Mock 后端与脚本 runner。
- **单实例**：`app/nsh.json` 开启 `"singleInstance": true`，由 NSH 宿主保障桌面端单 GUI 实例。

---

## 2. 统一 JSON Envelope 与错误码

所有暴露给 TSX 的 `PetitBridge` 方法一律返回 JSON 字符串，**不依赖 `Result::Err` 触发 JS reject**，确保 `EngineError.code` 与 `EngineError.detail` 完整无损透传到 TSX：

```json
// 成功
{ "ok": true, "data": { ... } }

// 失败
{ "ok": false, "error": { "code": "...", "message": "...", "detail": null } }
```

### 错误码表

| `error.code` | 来源 | 语义与处理建议 |
|---|---|---|
| `invalid_json` | 桥接层 | 传入的 `configJson` 无法反序列化为 `AppConfig`（含顶层未知字段 `deny_unknown_fields`、废弃字段、空/纯空白串 `""`/`"   "` 或空 `diagnostics_dir`）或 `taskKind` 非法。 |
| `engine_busy` | 桥接层 | `starting == true`、配置更新进行中或 `phase` 不在 `{idle, stopped}` 时调用 `startTask` / `saveConfig` / `resetConfig`。 |
| `engine_wedged` | 桥接层 | 活跃任务在 `stopTask` / `stopSync` 超时未退出（含发布 `Stopped` 后 OS 线程/TLS 析构卡死或在途输入排空超时），或配置重建前 `try_reclaim_exited_worker` 超时，已标记 `wedged = true`；拒绝后续启动与配置修改，需重启应用。 |
| `config_io` | 桥接层 | 已有 `petit-kit.json` 启动加载失败（fail-closed，`loadConfig` 与无论是否传参的 `startTask` 均返回此码，仅显式 `saveConfig` 或 `resetConfig` 可恢复），或 `AppConfig::save()` 原子写盘失败（原有 `petit-kit.json` 保持完整）。 |
| `path_conflict` | 桥接层 | `config_path` 与同级 `fishing_calibration.json` 或 `fishing_ledger.json` 实时解析为同一文件（含大小写与符号链接冲突），或 `diagnostics_dir` / `logs_dir` 为空/纯空白、为 Windows 盘符相对路径（如 `C:foo` / `D:sub\dir`）或无盘符根相对路径（`\foo` 及 Windows 下的 `/foo`）、包含符号链接 / Windows Reparse Point 或非目录路径段。 |
| `io_error` | 桥接层 | `ensureDiagnosticsDir()` / `openDiagnosticsDir()` 创建目录或拉起系统文件管理器失败等文件系统/进程 I/O 错误（拉起文件管理器失败时在 `detail.path` 返回已校验目录路径供前端降级复制）。 |
| `internal` | 桥接层 / `EngineError` | 阻塞任务线程 panic/取消或其他未归类内部错误。 |
| `task_already_running` / `preflight_failed` / `window_unavailable` / `window_closed` / `hdr_unsupported` / `invalid_aspect_ratio` / `model_load` / `stopped` / `platform` / `unsupported_os` | `EngineError` 透传 | 原样保留 `EngineError` 的 `snake_case` `code`、`Display` `message` 与结构化 `detail`（如 `{"white_nits": 400.0}` 或 `StopReason`）。 |

---

## 3. 方法列表与同步/异步调用表

TypeScript 声明由 NSH 自动生成至 `app/.nsh/types/petit-native.d.ts`（`import { PetitBridge } from "petit-native"`）。

| TSX 方法签名 | 同步/异步 | 执行线程 | 持有 `BridgeState` 锁行为 | 备注 |
|---|---|---|---|---|
| `new PetitBridge()` | 同步 | NSH core | 初始化 `OnceLock` `LogRing` + 急停钩子 | 永不暴露 mock 构造参数。 |
| `statusSnapshot(): string` | 同步 | NSH core | 短暂加锁读取快照 | 毫秒级返回，阻塞启动期可观测 `phase="preflight", starting=true`，并透传 `telemetry`。 |
| `fishingDailyReport(): string` | 同步 | NSH core | 仅 clone `Arc<FishingLedgerStore>` 后释锁，零磁盘 I/O 读取内存态 | 返回 06:00 游戏日 `FishingDailyReport`；跨空闲 `Engine` 重建共享同一账本实例，Mock / 配置损坏态为 `MemoryOnly` 零落盘。 |
| `setOverlayPreview(enabled: boolean): string` | 同步 | NSH core | 短锁校验可变更状态并更新 `overlay_preview` 后释锁，Live 态锁外驱动 `OverlayController` | 仅空闲/停止态允许开启可拖拽预览；活跃态启用返回 `engine_busy`；启动任务时自动置 `false`；Mock / 配置损坏态绝不拉起 Win32 线程或窗口。 |
| `loadConfig(): string` | 同步 | NSH core | 短暂加锁读取内存配置并实时解析路径 | 若已有 `petit-kit.json` 启动加载失败，fail-closed 返回 `config_io`（含 `recoverable_with_reset: true`）。 |
| `saveConfig(configJson: string): string` | 同步 | NSH core | 短锁预占 → 锁外有界回收旧 worker、实时冲突/目录校验与原子写盘 → 短锁替换并锁外 `drop` 旧 `Engine` | 运行/启动中或 `wedged` 时立即返回 `engine_busy` / `engine_wedged`；成功写入后清除 `config_load_error`。 |
| `resetConfig(): string` | 同步 | NSH core | 同 `saveConfig`，写入 `AppConfig::default()` | 同上；显式恢复损坏/废弃配置文件。 |
| `logsAfter(afterSeq: number, limit: number): string` | 同步 | NSH core | 仅 clone `Arc<LogRing>` 后释放锁 | 增量拉取 `seq > afterSeq`（升序，超出 `limit` 取最新 `limit` 条，最大 512）。 |
| `recentLogs(limit: number): string` | 同步 | NSH core | 同上 | 兼容窄接口，等价 `logsAfter(0, limit)`。 |
| `ensureDiagnosticsDir(): string` | 同步 | NSH core | 读路径后释放锁 → 校验非空与逐级防符号链接/Reparse Point 建目录 | 返回绝对路径；空路径、盘符/根相对路径或符号链接穿透返回 `path_conflict`。 |
| `openDiagnosticsDir(): Promise<string>` | 异步 | `nsh_core::blocking` | 锁内拷贝路径与后端标识后释锁 → 复用 `ensureDiagnosticsDir` 全链校验与建目录 | Live 模式按平台无 shell 拉起系统文件管理器（Windows `explorer.exe` / macOS `open` / Linux `xdg-open`，不放宽 `app/nsh.json` `capabilities.fs.read`）；Mock 模式严禁拉起真实进程。 |
| `ensureLogsDir(): string` | 同步 | NSH core | 同 `ensureDiagnosticsDir`（作用于 `logs_dir`） | 返回绝对路径；空路径、盘符/根相对路径或符号链接穿透返回 `path_conflict`。 |
| `openLogsDir(): Promise<string>` | 异步 | `nsh_core::blocking` | 同 `openDiagnosticsDir`（作用于 `logs_dir`） | Live 模式打开运行日志目录；Mock 模式严禁拉起真实进程。 |
| `stopSync(): string` | 同步 | NSH core | 短锁触发代次 `StopSignal` 并 clone `Arc<Engine>` 后释锁 | **专供 `Application.on("quit")` / 窗口关闭**：入口单 deadline（100 ms）覆盖急停与退出，按后端隔离急停释放（详见第 5 节）。 |
| `startTask(taskKind: string, configJson?: string \| null): Promise<string>` | 异步 | `nsh_core::blocking` | core 线程零磁盘 I/O（仅严格解析入参并预留启动代次与 `StopSignal`）；落盘、冲突校验、worker 回收、重建与 `Engine::start_with_stop_signal` 全在阻塞线程池执行 | `taskKind` 接受 `"cooking"` / `"pond"` / `"coastal"`；`configJson` 传入空/空白串严格返回 `invalid_json`；`config_load_error` 未恢复时拒绝 `null` 启动。 |
| `stopTask(): Promise<string>` | 异步 | `nsh_core::blocking` | core 线程同步快照目标 `StopTarget`、锚定 3 s deadline 并取消 `pending_start` 后释锁 → 阻塞线程池调用 `Engine::stop_run_with_outcome_until(expected_run_id, deadline)` | 活跃态超时未停机（含工作线程卡死在 TLS 析构）时标记 `wedged = true`。 |
| `refreshReadiness(): Promise<string>` | 异步 | `nsh_core::blocking` | 锁内拷贝只读上下文后释锁 | 纯只读文件系统探测，**绝不初始化 ONNX Runtime 或写盘**。 |
| `validateTask(taskKind: string, configJson?: string \| null): Promise<string>` | 异步 | `nsh_core::blocking` | 锁内拷贝只读上下文后释锁 | 直接复用 `engine` 的 `validate_prestart` 与模型文件校验，TSX 零业务规则重复。 |

---

## 4. DTO 字段规格

### `statusSnapshot()`
```json
{
  "ok": true,
  "data": {
    "phase": { "kind": "idle" },
    "estop_vk": 121,
    "freeze_threshold_ms": 1500,
    "telemetry": null,
    "starting": false,
    "wedged": false,
    "tracing_degraded": false,
    "backend": "live",
    "config_path": "/abs/path/to/petit-kit.json",
    "base_dir": "/abs/path/to",
    "config_load_error": null,
    "overlay_preview": false,
    "overlay_dragged_custom": null
  }
}
```
- `phase` 对应 `EnginePhase`：`idle` | `preflight` | `running { run_id, task_name, phase_label, started_ms }` | `stopping` | `stopped { run_id, reason }`。
- `telemetry` 对应 `Option<TaskTelemetry>`（`fishing` / `cooking` 零 OCR 实时遥测，在 `stopped` 态保留、下次进入 `preflight` 时原子清空）。
- `overlay_preview` / `overlay_dragged_custom`：当前空闲拖拽预览状态及用户最近一次拖拽后的自定义坐标 `[x, y]`（消费一次即清空）。
- `tracing_degraded`：若进程内已存在其他全局 `tracing` subscriber 导致 `tracing_subscriber::try_init()` 失败且 `LogRingLayer` 未挂上，桥接层会立即向 `LogRing` 写入一条 `WARN` 日志并将该字段置为 `true`。
- `backend`：`"live" | "mock"`。

### `setOverlayPreview(enabled)`
- 返回 `{ "preview_active": boolean, "dragged_custom_x": number | null, "dragged_custom_y": number | null }`；开启预览时若引擎处于活跃/`wedged`/配置加载失败态则 fail-closed 拒绝。Live 模式关闭预览或轮询 `statusSnapshot()` 时返回最新拖拽坐标供前端回填 `AppConfig.overlay.custom_x/y`。

### `fishingDailyReport()`
- 同步零磁盘 I/O 读取当前进程内共享 `Arc<FishingLedgerStore>` 内存态，返回 06:00 游戏日 `FishingDailyReport` JSON（包含 `game_day`、`sessions`、`pond_catches`、`coastal_catches`、`stats`、`active_secs`、`catches_per_hour`、`catch_rate_pct`、上小时/本小时对比及按 `(hour + 24 - reset_hour) % 24` 排序的 `hourly_slots`）；Mock 与配置损坏态保持 `MemoryOnly` 零落盘，空闲重建 `Engine` 不丢失内存账本。

### `loadConfig()` / `saveConfig()` / `resetConfig()`
```json
{
  "ok": true,
  "data": {
    "config": { "...": "AppConfig 原值（保留相对路径）" },
    "config_path": "/abs/path/to/petit-kit.json",
    "base_dir": "/abs/path/to",
    "resolved_assets": {
      "templates_dir": "/abs/path/to/assets/templates",
      "models_dir": "/abs/path/to/assets/models",
      "ort_dylib": null,
      "calibration_path": "/abs/path/to/fishing_calibration.json",
      "ledger_path": "/abs/path/to/fishing_ledger.json",
      "diagnostics_dir": "/abs/path/to/diagnostics",
      "logs_dir": "/abs/path/to/logs"
    }
  }
}
```

### `logsAfter(afterSeq, limit)` / `recentLogs(limit)`
```json
{
  "ok": true,
  "data": {
    "entries": [
      { "seq": 1, "timestamp_ms": 1766329000000, "level": "INFO", "message": "..." }
    ],
    "latest_seq": 1
  }
}
```
- 底层调用 `LogRing::since_with_latest(after_seq, limit)` 在单次持锁下原子读取 `(entries, latest_seq)`，避免增量轮询丢日志；当新日志条数超过 `limit` 时按时间升序返回**最新** `limit` 条，确保 UI 尾部跟踪不积压。

### `startTask(taskKind, configJson?)`
- 成功：`{ "ok": true, "data": { "run_id": 1 } }`
- 失败：透传 `EngineError` 或桥接错误码（`engine_busy` / `engine_wedged` / `invalid_json` / `config_io` / `path_conflict`）。

### `stopTask()` / `stopSync()`
```json
{
  "ok": true,
  "data": {
    "stopped": true,
    "timed_out": false,
    "wedged": false,
    "reason": { "kind": "user_requested" },
    "phase": { "kind": "stopped", "run_id": 1, "reason": { "kind": "user_requested" } }
  }
}
```

### `ensureDiagnosticsDir()`
- 成功：`{ "ok": true, "data": { "path": "/abs/path/to/diagnostics" } }`

### `openDiagnosticsDir()`
- 成功：`{ "ok": true, "data": { "path": "/abs/path/to/diagnostics", "opened": true } }`
- 失败：路径非法/符号链接穿透返回 `path_conflict`；目录已校验存在但拉起系统文件管理器失败返回 `io_error` 且 `error.detail = { "path": "/abs/path/to/diagnostics", "opened": false }`，供设置页展示降级路径与「复制路径」按钮。

### `refreshReadiness()`
```json
{
  "ok": true,
  "data": {
    "templates": {
      "dir": "/abs/path/to/assets/templates",
      "embedded_core_count": 10,
      "embedded_ready": true,
      "bag_full_path": "/abs/path/to/assets/templates/cooking/cook_bag_full.png",
      "bag_full_present": false,
      "bag_full_error": null
    },
    "pond_models": {
      "dir": "/abs/path/to/assets/models",
      "ready": false,
      "files": [
        { "name": "inland_seg", "path": "...", "exists": false, "non_empty": false, "size_bytes": 0 }
      ],
      "error": "..."
    },
    "coastal_models": { "dir": "...", "ready": false, "files": [], "error": "..." },
    "ort_dylib": {
      "status": "system_default",
      "path": null,
      "ready": true,
      "detail": "Using system/default ONNX Runtime library resolution (no custom override set)"
    },
    "calibration": { "path": "/abs/path/to/fishing_calibration.json", "exists": false, "conflict": null },
    "ledger": { "path": "/abs/path/to/fishing_ledger.json", "exists": false, "conflict": null },
    "diagnostics_dir": { "path": "/abs/path/to/diagnostics", "exists": false, "conflict": null },
    "logs_dir": { "path": "/abs/path/to/logs", "exists": false, "conflict": null }
  }
}
```
- `templates.embedded_ready` 通过 `CookingVision::from_embedded_only()` 独立校验 10 张编译期内嵌核心模板；外部可选 `cook_bag_full.png` 通过 `CookingVision::load_optional_bag_full_template()` 使用 `fs::metadata` 独立探测解码，仅在 `ErrorKind::NotFound` 时视为未提供，遇到目录占位、权限/I/O 错误、损坏 PNG 或超尺寸（超过 `BACKPACK_TOAST_ROI` `550×135`）时均将 `bag_full_present` 置为 `false` 并在 `bag_full_error` 报告原因，绝不误将 `embedded_ready` 置为 `false` 或误报未提供。
- `ort_dylib.status` 取值（5 态）：
  - `"bundled_ready"`：Windows x64 默认内置路径且通过 `validate_ort_dylib_file`（普通文件且非空，`ready: true`）；
  - `"bundled_missing"`：Windows x64 默认内置路径但文件缺失/非文件/0 字节（`ready: false`，`pond`/`coastal` 产出 `ort_dylib_missing` blocker，`cooking` 零阻断）；
  - `"custom_ready"`：已通过 CLI/环境变量配置自定义路径且通过 `validate_ort_dylib_file`（`ready: true`）；
  - `"custom_missing"`：已配置自定义路径但缺失/非文件/0 字节（`ready: false`，`pond`/`coastal` 产出 `ort_dylib_missing` blocker，`cooking` 零阻断）；
  - `"system_default"`：非 Windows x64（或启用 `ort-download`）且未配置自定义路径（`path: null, ready: true`，绝不误报缺失）。

### `validateTask(taskKind, configJson?)`
```json
{
  "ok": true,
  "data": {
    "valid": true,
    "blockers": [],
    "warnings": [
      { "code": "bag_full_template_missing", "message": "..." }
    ]
  }
}
```
- `cooking`：直接复用 `petit_engine::tasks::cooking::validate_prestart`（零 ONNX 检查）；`max_rounds` 默认 `20`，设为 `0`（一直做到材料不足）即使未提供 `cook_bag_full.png` 也允许启动（`valid: true`，仅产出非阻断 `bag_full_template_missing` warning）。
- `pond`：直接复用 `petit_engine::tasks::pond::validate_prestart` + `validate_pond_model_files` + `validate_ort_dylib_file`（`Bundled`/`Custom` 缺失或 0 字节时产出 `ort_dylib_missing` blocker，`SystemDefault` 不报错）；当 `target_quality == GoldOnly` 且 `no_catch_timeout_min ∈ 1..=10` 时，额外返回非阻断 `gold_only_short_no_catch_timeout` warning（保持 `valid: blockers.is_empty()`，提示将无鱼超时调大至 15 分钟以上或设为 `0` 并配合最大时长/钓获上限；`no_catch_timeout_min == 0`、`> 10` 或非 `GoldOnly` 不触发）。
- `coastal`：直接复用 `petit_engine::tasks::coastal::validate_prestart` + `validate_coastal_model_files` + `validate_ort_dylib_file`（同上；当 `target_quality == GoldOnly` 且 `no_catch_timeout_min ∈ 1..=10` 时同样返回非阻断 `gold_only_short_no_catch_timeout` warning）。

---

## 5. 跨线程并发状态机与 200 ms 退出预算

1. **进程级全局日志与急停初始化**：
   - `PetitBridgeCore::new()` 通过 `OnceLock` 仅初始化一次 `tracing_subscriber` + `LogRingLayer`，若 `try_init()` 因宿主已安装全局 subscriber 返回 `Err`，立即向 `LogRing` 写入 `WARN` 记录并在 `statusSnapshot()` 中暴露 `tracing_degraded: true`；同一 `Arc<LogRing>` 通过 `Engine::new_with_log_ring` 传入每一代重建的空闲 `Engine`，保证日志 `seq` 跨代连续不断流。Live 模式且无 `config_load_error` 时向 `LogRing` 挂载懒初始化 `FileLogWriter`（`petit-log-writer` 线程，有界队列 1024，满队丢弃不阻塞；按本地日期落盘 `petit_kit_YYYY-MM-DD.log`、10 MiB 切段、仅裁剪自有前缀至 `log_max_files ∈ 1..=90`），在 `saveConfig` / `resetConfig` / 脏启动保存后原地热切换 sink；Mock 模式、回放与 `config_load_error` 期间保持未挂载（零落盘）。`stopSync()` 在完成 100 ms 输入急停与 worker 停机后仅触发非阻塞 `request_file_flush()`，绝不挤占退出预算。
   - 初始化时立即安装 `install_panic_emergency_hook()` 与 `install_console_ctrl_emergency_handler()`。
2. **串行化、零取消空窗与零 UI 线程磁盘 I/O（C1 / C2 / R1 / R5 / R6）**：
   - `BridgeState` 互斥锁保护 `engine`、`fishing_ledger`（跨空闲重建共享的 `Arc<FishingLedgerStore>`，Live 模式 R8 冲突解除或配置恢复后在锁外升级为 `ReadWrite`）、`overlay`（跨空闲重建共享的 `Arc<OverlayController>`，Live 态按配置原地更新，Mock / 配置损坏态零启动，`stopSync()` 在 100 ms 停机预算完成后仅发非阻塞 `WM_CLOSE`）、`overlay_preview`、`config`、`config_load_error`、`assets`、`pending_start`（含单调 `launch_gen` 与预创建 `Arc<StopSignal>`）、`config_op_in_flight`、`wedged`。
   - `startTask` 在 NSH core 线程**仅**校验入参（R9 严格校验，含 `AppConfig` `deny_unknown_fields` 与拒绝空白串）并预留 `PendingStart { launch_gen, stop }`（零磁盘 I/O，R5）；随后在 `nsh_core::prelude::blocking` 阻塞线程池执行旧 worker 有界回收（`try_reclaim_exited_worker`，R6）、实时路径冲突与 `diagnostics_dir` 校验（R8/R10）、可选原子写盘与空闲 `Engine` 重建（替换出的旧 `Engine` 严格在释锁后 `drop`，R6），并将同一 `Arc<StopSignal>` 直接传入 `Engine::start_with_stop_signal`（R1：从预留启动到 `RunHandle` 发布全程零取消空窗）。
   - 只要 `pending_start.is_some() || config_op_in_flight || wedged || phase ∉ {Idle, Stopped}`，`saveConfig`、`resetConfig` 与并发 `startTask` 一律以 `engine_busy` / `engine_wedged` 拒绝。
3. **单 deadline 200 ms 退出预算、后端隔离急停与 `wedged` 保护（C3 / M5 / R2 / R3 / R4）**：
   - NSH `Application.on("quit")` 总异步等待预算为 200 ms；`stopSync()` 在入口处即建立统一 `deadline = Instant::now() + 100ms`（R2）。
   - 锁内立即触发任何 `pending_start.stop`（R1），随后释放锁并按后端隔离执行急停释放（R4）：Mock 模式仅更新模拟计数与 `MockInputController`、**绝不**调用 `trigger_process_emergency_release()` 或物理 `SendInput`；Live 模式在 `Preflight` 活跃态执行无锁 `trigger_raw_whitelist_release_nonblocking()`（零阻塞回调），并调用 `Engine::stop_run_with_outcome_until(expected_run_id, deadline)`。
   - `Engine::stop_run_with_outcome_until(expected_run_id, deadline)` 立即触发 `StopSignal`、关闭 `FrameSource`、无锁 disarm 并执行首轮白名单释放，然后在同一 `deadline` 内排空在途输入 syscall 与等待 OS 工作线程（含 TLS 析构）退出；若输入排空超时则交由后台 `petit-emergency-drain` 线程完成尾部补释（完整保留不变量 1），绝不阻塞退出预算。
   - `EngineStopOutcome` 显式区分 `NoRun` / `SelfStop` / `Completed` / `TimedOut`（R3）：即便工作线程已发布 `Stopped` 但在 TLS 析构中卡死，仍精确返回 `TimedOut`，桥接层据此返回 `stopped: false, timed_out: true, wedged: true` 并置 `wedged = true`（保守 fail-closed，需重启应用恢复）。

---

## 6. 路径解析顺序与持久化不变量

1. **`base_dir` 与 `config_path` 解析顺序（C4）**：
   1. 环境变量 `PETIT_CONFIG_PATH`（非空；若为相对路径则相对 `cwd` 补全为绝对路径，`base_dir` 取其父目录）。
   2. `current_exe()` 所在目录 `exe_dir`：若存在 `exe_dir/petit-kit.json` 或 `exe_dir/assets/`，则 `base_dir = exe_dir`（规避 Windows 快捷方式/开始菜单启动时 `cwd = System32` 的问题）。
   3. 回退发现逻辑：若 `cwd/assets/` 存在则取 `cwd`；否则复用引擎有界 5 层祖先仓库根双指纹探测 `find_repo_root_ancestor`（同时满足 `anc/assets/models/` 为目录且 `anc/engine/Cargo.toml` 为文件），依次从 `cwd` 与 `exe_dir` 向上探测，覆盖 `nsh run app` / `nsh test app`（`cwd == <repo>/app`）与直接启动开发构建产物 `<repo>/app/.nsh/out/petit-kit/petit-kit.exe`；仍未命中时兜底返回 `cwd`。
2. **相对路径不反向污染磁盘与安全校验（C4 / R7 / R8 / R10）**：
   - `AssetPaths`（`templates_dir` / `models_dir` / `ort_dylib`）与传给 `Engine` 的 `diagnostics_dir` 均按 `base_dir` 解析为绝对路径；所有启动、校验、保存与就绪探测均**实时**校验 `config_path` 与同级 `fishing_calibration.json` / `fishing_ledger.json` 冲突（R8，零过期缓存），冲突返回 `path_conflict`（且 `refreshReadiness()` 中 `calibration` 与 `ledger` 冲突字段独立上报）。
   - `diagnostics_dir` 统一拒绝空/纯空白字符串、Windows 盘符相对路径（`C:` / `C:foo` / `D:sub\dir`）、无盘符根相对路径（`\` / `\foo`，以及 Windows 下的 `/` / `/logs`）及任何祖先/末段符号链接或 Windows Reparse Point（R10），并在 `refreshReadiness().diagnostics_dir.conflict`、`validateTask`（`diagnostics_dir_invalid`）、`ensureDiagnosticsDir` 与 `openDiagnosticsDir`（`path_conflict`）中保持一致；建目录逐级检验不跟随符号链接，`DiagnosticWriter` 工作线程亦会在写 PNG 前与滚动裁剪前均执行路径级非符号链接/Reparse Point 复核（结合末段 `create_new(true)` 与逐文件 `symlink_metadata` 校验；v1 不承诺抵御本地特权/并发攻击者在编码/裁剪窗口中原子替换父目录的内核级目录句柄 TOCTOU）。
   - `AppConfig::load_or_default()` 仅在 `ErrorKind::NotFound` 时回退默认配置；已有 `petit-kit.json` 读取或解析失败（含权限拒绝、目录占位、废弃字段或未知顶层字段）时，启动期保留 `config_load_error` 且 fail-closed（`loadConfig()` 与无论是否传参的 `startTask` 均返回 `config_io`，`validateTask` 同步报 `config_load_error` blocker），绝不静默以默认值运行或覆盖原文件；仅允许用户显式 `saveConfig` 或 `resetConfig` 后清除（R7 / R7.1）。
   - 写回 `petit-kit.json` 始终保存用户原始 `AppConfig`（例如 `"diagnostics_dir": "diagnostics"`），绝不把展开后的绝对路径反向写回配置文件。
   - `AppConfig::save()` 采用与 `fishing_calibration.json` 一致的原子写盘协议：同目录 `create_new(true)` 独占临时文件 → 写入完整 JSON → `sync_all()` → 关闭句柄 → `fs::rename`（Windows 对瞬态 `PermissionDenied` 最多 5 次尝试 / 4 次 15 ms 退避），失败时 Drop 清理临时文件且保持原文件完好。

---

## 7. 编译隔离的离线 Mock 后端

- 全部 Mock 代码（`src/mock.rs`）严格位于 `#[cfg(any(test, debug_assertions, feature = "mock"))]` 下；Release 构建（未启用 `mock` feature）**不编译**任何 Mock 代码，且 JS 层不暴露任何切换 Mock 的方法或参数（H2）。
- 仅在 Debug / Test / `feature = "mock"` 构建中，当环境变量 `PETIT_BRIDGE_MOCK=1`（或 `true`）时进入 Mock 后端，并可选读取 `PETIT_BRIDGE_MOCK_SCENARIO`：
  - `running_hold`（默认）：预检通过后停留在 `Running` 等待 `StopSignal`。
  - `preflight_hold`：停留在 `Preflight`（`ensure_foreground`），响应 `StopSignal` 立即退出。
  - `safety_stop`：进入运行后立即返回结构化 `SafetyStop`。
  - `wedged`：忽略 `StopSignal`，用于验证超时急停与 `wedged` fail-closed。
  - `quick_complete`：立即正常完成（`StopReason::Completed`）。
  - `preflight_error`：返回 `HdrUnsupported { white_nits: 400.0 }`，验证 `EngineError` 透传。
- **NSH 无头测试环境变量穿透实测**：已在 NSH 0.10.0 无头测试宿主中实测确认 `PETIT_BRIDGE_MOCK=1 nsh test app` 会将环境变量透传至原生 Rust 模块（未设环境变量时 `statusSnapshot().backend == "live"`；设置 `PETIT_BRIDGE_MOCK=1` 时 `statusSnapshot().backend == "mock"`）。因此 PR-10b 可直接使用 `PETIT_BRIDGE_MOCK=1`（及 `PETIT_BRIDGE_MOCK_SCENARIO`）在无头 `nsh test app` 中驱动全状态机交互测试。

---

## 8. GUI 与 `petit-cli` 跨进程说明

- 同一进程内（包括重建后的多代 `Engine`）共享 `petit-engine` 的 `process_run_lock()`，由 `Engine::new_with_log_ring` 强制保障单任务互斥。
- GUI 自身的多开由 `app/nsh.json` 的 `"singleInstance": true` 在操作系统层防止。
- **GUI 与 `petit-cli` 属于不同 OS 进程**：`process_run_lock()` 与 `singleInstance` 均不跨 `petit-kit` GUI 与 `petit-cli` 生效。严禁在同一台 Windows 机器上同时启动 GUI 任务与 `petit-cli run` 操控同一游戏窗口；如确需脚本化运行，请先停止 GUI 任务或关闭 GUI。

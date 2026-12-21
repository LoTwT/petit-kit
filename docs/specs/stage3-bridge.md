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
  - `app/ext/petit-native` 仅依赖 `nsh-core = "0.10.0"` 与 `petit-engine`，**不依赖 `nsh-base`**（Rust 侧零 UI 组件）。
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
| `invalid_json` | 桥接层 | 传入的 `configJson` 无法反序列化为 `AppConfig`（含未知字段/废弃字段）或 `taskKind` 非法。 |
| `engine_busy` | 桥接层 | `starting == true` 或 `phase` 不在 `{idle, stopped}` 时调用 `startTask` / `saveConfig` / `resetConfig`。 |
| `engine_wedged` | 桥接层 | 活跃任务在 `stopTask` / `stopSync` 超时后仍未退出，已标记 `wedged = true`；拒绝后续启动与配置修改，需重启应用。 |
| `config_io` | 桥接层 | `AppConfig::save()` 原子写盘失败（原有 `petit-kit.json` 保持完整）。 |
| `path_conflict` | 桥接层 | `config_path` 与同级 `fishing_calibration.json` 解析为同一文件（含大小写与符号链接冲突）。 |
| `io_error` | 桥接层 | `ensureDiagnosticsDir()` 创建目录失败等文件系统 I/O 错误。 |
| `internal` | 桥接层 / `EngineError` | 阻塞任务线程 panic/取消或其他未归类内部错误。 |
| `task_already_running` / `preflight_failed` / `window_unavailable` / `window_closed` / `hdr_unsupported` / `invalid_aspect_ratio` / `model_load` / `stopped` / `platform` / `unsupported_os` | `EngineError` 透传 | 原样保留 `EngineError` 的 `snake_case` `code`、`Display` `message` 与结构化 `detail`（如 `{"white_nits": 400.0}` 或 `StopReason`）。 |

---

## 3. 方法列表与同步/异步调用表

TypeScript 声明由 NSH 自动生成至 `app/.nsh/types/petit-native.d.ts`（`import { PetitBridge } from "petit-native"`）。

| TSX 方法签名 | 同步/异步 | 执行线程 | 持有 `BridgeState` 锁行为 | 备注 |
|---|---|---|---|---|
| `new PetitBridge()` | 同步 | NSH core | 初始化 `OnceLock` `LogRing` + 急停钩子 | 永不暴露 mock 构造参数。 |
| `statusSnapshot(): string` | 同步 | NSH core | 短暂加锁读取快照 | 毫秒级返回，阻塞启动期可观测 `phase="preflight", starting=true`。 |
| `loadConfig(): string` | 同步 | NSH core | 短暂加锁读取内存配置与路径 | 返回原始配置及解析后的绝对路径。 |
| `saveConfig(configJson: string): string` | 同步 | NSH core | 持锁校验空闲态 → 原子写盘 → 重建空闲 `Engine` | 运行/启动中或 `wedged` 时立即返回 `engine_busy` / `engine_wedged`。 |
| `resetConfig(): string` | 同步 | NSH core | 同 `saveConfig`，写入 `AppConfig::default()` | 同上。 |
| `logsAfter(afterSeq: number, limit: number): string` | 同步 | NSH core | 仅 clone `Arc<LogRing>` 后释放锁 | 增量拉取 `seq > afterSeq`（升序，超出 `limit` 取最新 `limit` 条，最大 512）。 |
| `recentLogs(limit: number): string` | 同步 | NSH core | 同上 | 兼容窄接口，等价 `logsAfter(0, limit)`。 |
| `ensureDiagnosticsDir(): string` | 同步 | NSH core | 读路径后释放锁 → `create_dir_all` | 返回绝对路径供 `openPath` / `revealPath` 使用。 |
| `stopSync(): string` | 同步 | NSH core | 读状态并 clone `Arc<Engine>` 后释放锁 | **专供 `Application.on("quit")` / 窗口关闭**：100 ms 预算 + 急停释放（详见第 5 节）。 |
| `startTask(taskKind: string, configJson?: string \| null): Promise<string>` | 异步 | `nsh_core::blocking` | 锁内校验/可选保存重建并置 `starting=true` → 释锁执行 `Engine::start` | `taskKind` 接受 `"cooking"` / `"pond"` / `"coastal"`；Drop 守卫确保 `starting` 必复位。 |
| `stopTask(): Promise<string>` | 异步 | `nsh_core::blocking` | 锁内 clone `Arc<Engine>` 后释锁 → `stop_with_timeout(3s)` | 活跃态超时未停机时标记 `wedged = true`。 |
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
    "starting": false,
    "wedged": false,
    "backend": "live",
    "config_path": "/abs/path/to/petit-kit.json",
    "base_dir": "/abs/path/to"
  }
}
```
- `phase` 对应 `EnginePhase`：`idle` | `preflight` | `running { run_id, task_name, phase_label, started_ms }` | `stopping` | `stopped { run_id, reason }`。
- `backend`：`"live" | "mock"`。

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
      "diagnostics_dir": "/abs/path/to/diagnostics"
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
      "bag_full_present": false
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
    "diagnostics_dir": { "path": "/abs/path/to/diagnostics", "exists": false, "conflict": null }
  }
}
```
- `ort_dylib.status` 取值：`"system_default"`（`ort_dylib == null`，`ready: true`，绝不误报缺失）、`"custom_ready"`（已配置路径且文件存在）、`"custom_missing"`（已配置路径但文件不存在）。

### `validateTask(taskKind, configJson?)`
```json
{
  "ok": true,
  "data": {
    "valid": false,
    "blockers": [
      { "code": "bag_full_template_missing_unlimited_rounds", "message": "..." }
    ],
    "warnings": []
  }
}
```
- `cooking`：直接复用 `petit_engine::tasks::cooking::validate_prestart`（零 ONNX 检查）。
- `pond`：直接复用 `petit_engine::tasks::pond::validate_prestart` + `validate_pond_model_files` + `ort_dylib` 校验（`None` 不报错）。
- `coastal`：直接复用 `petit_engine::tasks::coastal::validate_prestart` + `validate_coastal_model_files` + `ort_dylib` 校验（`None` 不报错）。

---

## 5. 跨线程并发状态机与 200 ms 退出预算

1. **进程级全局日志与急停初始化**：
   - `PetitBridgeCore::new()` 通过 `OnceLock` 仅初始化一次 `tracing_subscriber` + `LogRingLayer`，并将同一个 `Arc<LogRing>` 通过 `Engine::new_with_log_ring` 传入每一代重建的空闲 `Engine`，保证日志 `seq` 跨代连续不断流。
   - 初始化时立即安装 `install_panic_emergency_hook()` 与 `install_console_ctrl_emergency_handler()`。
2. **串行化与零竞态（C1 / C2）**：
   - `BridgeState` 互斥锁保护 `engine`、`config`、`assets`、`starting`、`wedged`。
   - `startTask` 在持锁阶段完成校验、可选原子写盘与空闲 `Engine` 重建，置 `starting = true` 并 clone `Arc<Engine>` 后**立即释放锁**，随后通过 `nsh_core::prelude::blocking` 在阻塞线程池运行 `Engine::start`。`StartingResetGuard` 随闭包移入阻塞线程，无论成功、错误、取消或 panic 都在 `Engine::start` 返回后复位 `starting = false`。
   - 只要 `starting || wedged || phase ∉ {Idle, Stopped}`，`saveConfig`、`resetConfig` 与并发 `startTask` 一律以 `engine_busy` / `engine_wedged` 拒绝，绝不替换活跃 `Engine`。
3. **200 ms 退出预算与 `wedged` 保护（C3 / M5）**：
   - NSH `Application.on("quit")` 总异步等待预算为 200 ms；同步 `stopSync()` 必须在退出回调中无阻塞挂起风险地完成急停。
   - `stopSync()` 在锁内仅 clone `Arc<Engine>` 并判定 `was_active`；释锁后在活跃态先执行无锁 `trigger_process_emergency_release()`，再调用 `engine.stop_with_timeout(Duration::from_millis(100))`（其内部 `initiate_stop()` 同步触发 `StopSignal` + `emergency_release_all()` + `frames.close()`，随后至多等待 100 ms），保证在 150 ms 内返回。
   - 若调用前处于活跃态且超时后仍未到达 `Stopped`，锁内将 `wedged` 置为 `true`（保守 fail-closed，需重启应用恢复）。

---

## 6. 路径解析顺序与持久化不变量

1. **`base_dir` 与 `config_path` 解析顺序（C4）**：
   1. 环境变量 `PETIT_CONFIG_PATH`（非空；若为相对路径则相对 `cwd` 补全为绝对路径，`base_dir` 取其父目录）。
   2. `current_exe()` 所在目录 `exe_dir`：若存在 `exe_dir/petit-kit.json` 或 `exe_dir/assets/`，则 `base_dir = exe_dir`（规避 Windows 快捷方式/开始菜单启动时 `cwd = System32` 的问题）。
   3. 回退 `current_dir()`（开发期 `nsh run app` / `nsh test app` 若 `cwd` 为 `<repo>/app` 且自身无 `assets/` 而父目录同时含 `assets/` 与 `engine/`，自动识别仓库根目录为 `base_dir`）。
2. **相对路径不反向污染磁盘（C4）**：
   - `AssetPaths`（`templates_dir` / `models_dir` / `ort_dylib`）与传给 `Engine` 的 `diagnostics_dir` 均按 `base_dir` 解析为绝对路径；同时校验 `try_with_config_path(&config_path)` 绑定同级 `fishing_calibration.json`（冲突返回 `path_conflict`）。
   - 写回 `petit-kit.json` 始终保存用户原始 `AppConfig`（例如 `"diagnostics_dir": "diagnostics"`），绝不把展开后的绝对路径反向写回配置文件。
   - `AppConfig::save()` 采用与 `fishing_calibration.json` 一致的原子写盘协议：同目录 `create_new(true)` 独占临时文件 → 写入完整 JSON → `sync_all()` → 关闭句柄 → `fs::rename`（Windows 对瞬态 `PermissionDenied` 至多重试 5 次 × 15 ms），失败时 Drop 清理临时文件且保持原文件完好。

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

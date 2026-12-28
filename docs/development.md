# 开发与验证指南

> 本文档记录 `petit-kit` 的本地开发环境、Rust 引擎与 NSH 0.10.0 原生桥接层的常用构建/测试命令以及提交前门禁检查。

## 章节结构

1. [仓库工作区说明](#1-仓库工作区说明)
2. [常用验证命令（门禁）](#2-常用验证命令门禁)
3. [NSH 桌面壳与离线 Mock 调试](#3-nsh-桌面壳与离线-mock-调试)
4. [编码与路径约束](#4-编码与路径约束)

---

## 1. 仓库工作区说明

`petit-kit` 包含两个刻意隔离的 Rust Workspace：

| 路径 | 职责 | 隔离规则 |
|---|---|---|
| 根目录 `Cargo.toml`（成员 `engine/`） | 核心引擎库 `petit-engine` + `petit-cli` + `petit-probe` | **严禁引入任何 NSH 依赖**；精确锁定 `ort = "=2.0.0-rc.15"`。 |
| `app/ext/petit-native/Cargo.toml` | NSH 0.10.0 `nshm` 原生桥接 crate（`petit-native`） | 保留独立 `[workspace]`，仅依赖 `nsh-core = "0.10.0"` 与 `petit-engine`，**不依赖 `nsh-base`**，禁用 `tracing-subscriber` 默认 `tracing-log` feature；启用 `[profile.dev.package.petit-engine] opt-level = 3` 以避免 `nsh run app` 开发宿主下视觉/像素循环以 `opt-level = 0` 运行。 |

---

## 2. 常用验证命令（门禁）

提交或发布 PR 前，按变更范围运行以下检查并确保 **0 警告、0 失败**：

```bash
# 1. 引擎与 CLI 单元/集成测试（Debug & Release）
cargo test --workspace
cargo test --release --workspace

# 2. Windows MSVC 交叉检查（默认 CPU + 可选 DirectML）
cargo check --target x86_64-pc-windows-msvc --workspace
cargo check --target x86_64-pc-windows-msvc --features directml --workspace

# 3. 原生桥接 crate 单元测试、Release 检查与 Windows 交叉检查
cargo test --manifest-path app/ext/petit-native/Cargo.toml
cargo check --manifest-path app/ext/petit-native/Cargo.toml --release
cargo check --manifest-path app/ext/petit-native/Cargo.toml --target x86_64-pc-windows-msvc

# 4. NSH 类型检查与无头 TSX 控制面板测试（live、离线 mock 与外部模型目录覆盖模式）
nsh check app
nsh test app
PETIT_BRIDGE_MOCK=1 nsh test app
PETIT_MODELS_DIR=/tmp/petit-empty-models-test nsh test app

# 5. 格式与空白检查
git diff --check
```

### Windows 独立便携打包

在 Windows x64 上执行以下脚本即可打包自包含便携分发包（同步 4 个锁定 `.onnx` 模型、内置 Windows x64 纯 CPU ORT `1.24.4` 动态库与许可及模板说明，校验非空并生成 `app/.nsh/out/petit-kit.zip`）：

```powershell
powershell -ExecutionPolicy Bypass -File scripts\package-windows.ps1
```

---

## 3. NSH 桌面壳与离线 Mock 调试

- **类型声明生成**：执行 `nsh check app` 或 `nsh test app` 时，NSH 会自动编译 `app/ext/petit-native` 并在 `app/.nsh/types/petit-native.d.ts` 生成 `PetitBridge` 的 TypeScript 声明（`.nsh/` 已在 `.gitignore` 中忽略）。
- **离线 Mock 后端（仅 Debug / Test / `--features mock`）**：
  - 设置环境变量 `PETIT_BRIDGE_MOCK=1` 可在非 Windows 宿主机或无游戏窗口环境下驱动 `PetitBridge` 的确定性状态机；配合 `PETIT_BRIDGE_MOCK_SCENARIO` 可切换场景（`running_hold` / `preflight_hold` / `safety_stop` / `wedged` / `quick_complete` / `preflight_error`）。已实测确认 `PETIT_BRIDGE_MOCK=1 nsh test app` 可将该环境变量透传至 NSH 0.10.0 无头测试宿主（默认 `backend = "live"`，`PETIT_BRIDGE_MOCK=1` 下 `backend = "mock"`）。
  - Release 构建（未开启 `mock` feature）完全剔除 `src/mock.rs`，永不进入 Mock 模式。
- **配置路径覆盖**：可通过 `PETIT_CONFIG_PATH=/abs/or/rel/petit-kit.json` 指定自定义配置文件与基准目录；详细解析顺序见 [stage3-bridge.md](specs/stage3-bridge.md)。
- **无头 UI 测试套件（`app/App.test.tsx`）**：
  - 在 Windows 视口（`760×620` 与最小窗口 `640×520`）下分层覆盖：默认 `live` 模式执行初始化状态、后端标识（`live`）、4 页签渲染与只读原生契约检查（`statusSnapshot` / `validateTask` / `refreshReadiness` / `openDiagnosticsDir` 导出检查 / 空闲 `stopSync`）；`PETIT_BRIDGE_MOCK=1` 模式额外执行真实 `PetitBridge` 启停闭环（运行中锁控件、增量 `LogRing`、正常停机不弹错误横幅）；可注入 `BridgeClient` 用例覆盖配置脏状态、保存与脏启动重同步、预检急停抢占、退出幂等 `stopSync`、Rust `validateTask` 阻断、`SafetyStop`/异常横幅 vs 正常停机无弹窗、`wedged` 锁定、损坏/不可用配置恢复、诊断目录脏路径防护与 `openDiagnosticsDir` 失败路径复制恢复、512 批量日志/溢出提示与剪贴板返回态。
  - 所有无头测试用例保持零仓库落盘残留（不产生 `petit-kit.json` 或 `diagnostics/`）。

---

## 4. 编码与路径约束

- 配置文件持久化统一走 `AppConfig::save()` 原子写盘（同目录独占临时文件 → `sync_all` → 关闭句柄 → `fs::rename`），禁止直接 `fs::write` 覆写 `petit-kit.json`。
- 相对路径仅在构造 `Engine` 或执行文件探测时按 `base_dir` 解析为绝对路径，绝不反向写回 `petit-kit.json`。
- 所有落盘诊断图与录制帧必须保持右下角 UID 强制全零遮黑（见 [architecture.md](architecture.md) 不变量 5）。
- 不要同时在同一台 Windows 主机上并行运行 GUI 任务与 `petit-cli run`。

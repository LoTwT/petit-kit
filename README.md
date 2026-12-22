# petit-kit

《星布谷地》(Petit Planet) 个人自用 Lite 自动化工具箱。

## 约束边界（v1 锁死）

- **运行环境**：仅 Windows 10/11，运行于 DesktopTwin（Windows Child Session）内，游戏客户区固定 **16:9**。
- **首版功能**：自动做菜（`cooking`）、内陆池塘钓鱼（`pond_fishing`）、海钓（`coastal_fishing`），并配备 Stage 3 极薄 NSH 0.10.0 桌面控制面板（`app/`）；保留清晰垂直切片结构以扩展后续玩法。
- **技术选型**：纯 Rust 单进程引擎（`engine/`）+ 极薄 NSH 0.10.0 桌面壳（`app/` + 独立 workspace 原生桥接 `app/ext/petit-native/`）；零 OpenCV 依赖的纯 Rust 视觉基础原语（`vision::cv`、`vision::ops`）；AI 推理使用 `ort` 加载随仓锁定的 `.onnx`（纯 CPU `intra=4, inter=1`，`cooking` 零加载）；v1 零 OCR；失焦即松键停机；SDR WGC 8-bit 采集 + 启动期 `DisplayConfig` HDR fail-fast。

## 文档导航

- [docs/architecture.md](docs/architecture.md)：仓库与 5 模块边界、线程并发模型、6 条硬不变量代码落点、`Engine` 4 个全 `serde` 窄接口契约、Stage 3 原生桥接架构与 Stage 0 锁定参数。
- [docs/development.md](docs/development.md)：本地开发、Rust / Windows 交叉检查以及 NSH 无头验证门禁。
- [docs/specs/stage3-bridge.md](docs/specs/stage3-bridge.md)：Stage 3 原生桥接层（`app/ext/petit-native`）JSON Envelope、错误码、同步/异步调用契约、200 ms 退出预算、路径解析与 Mock 隔离策略。
- [docs/stage0-probes.md](docs/stage0-probes.md)：Stage 0 Windows + DesktopTwin 物理探针验收手册与实机基线结论。
- [docs/index.md](docs/index.md)：项目文档索引与目录约定。

## 目录结构

```text
petit-kit/
├── engine/                 # 纯 Rust 引擎（game / platform / runtime / vision / tasks）+ 无头 CLI (petit-cli) + 探针 CLI (petit-probe)
├── app/                    # Stage 3 极薄 NSH 0.10.0 桌面控制面板（TSX 壳 + 单实例配置）
│   └── ext/petit-native/   # 独立 workspace 原生桥接 crate（nshm，仅依赖 nsh-core 与 petit-engine）
├── assets/
│   ├── templates/          # 自动做菜（10 张内嵌核心模板）与钓鱼（14 张内嵌模板）视觉资产
│   └── models/             # 随仓版本锁定的 4 个钓鱼 ONNX 模型（开箱即用）
└── docs/                   # 架构文档、开发验证指南、Stage 3 桥接规格与 Stage 0 探针验收记录
```

## 内置 ONNX 模型版本锁定

仓库 `assets/models/` 直接内置并锁定以下 4 个钓鱼 ONNX 模型（合计约 **13.56 MiB**），参考上游 `MaaPetit` 基线 commit **`e8c99e30`**（`e8c99e306516b9a782a67ee6fe7a04f0b0e1c204`）：

| 相对路径 | 用途 | 输入尺寸 | 来源 commit | 文件大小 | SHA256 |
|---|---|---|---|---|---|
| `assets/models/inland/inland_seg.onnx` | 池塘水域/白线/岸边语义分割（`pond`） | `480×288` | `593d6d06` | `3,829,480 B`（3.65 MiB） | `758a5f431cbd0c9d21f760f059bb18bb334bf6f0bdb2489ac6478e38cbd74fc6` |
| `assets/models/coastal/coastal_seg.onnx` | 海岸线/海面/木栈桥语义分割（`coastal`） | `320×192` | `3ce63fd3` | `3,869,965 B`（3.69 MiB） | `8fd4c3cfb8c9b64f0014de67bdeb6790354a581f77dea052a8ed844417af8ae5` |
| `assets/models/fish/fish_det.onnx` | 鱼影/金鱼/浮漂检测（`pond` / `coastal` 共用） | `640×384` | `263e0298` | `6,404,626 B`（6.11 MiB） | `85ebe6ce98bc816fc1726cbffe5b9ed93871a769824d96d6cb011ab1a931c417` |
| `assets/models/coastal/reticle_cls.onnx` | 抛竿准星状态分类（`pond` / `coastal` 共用） | `96×96` | `3ce63fd3` | `114,742 B`（112.1 KiB） | `ae0e3d7c76c169a71cb73ea07d0414902679f794ea202e90718b049d97f4b260` |

- **为何随仓锁定**：上游 `MaaPetit` 处于高速迭代期，模型输入尺寸、类别索引或前后处理约定变更会导致推理结果静默漂移。随仓锁定上述 4 个精确哈希版本可保证与当前 Rust 解码器完全对齐、克隆即用；`.gitignore` 通过白名单仅追踪这 4 个锁定文件，其余临时权重（以及上游未使用的 `ocr/`、`tree/`、`inland_seg_v4/v6.onnx`）均不入库。
- **ONNX Runtime 动态库说明**：`onnxruntime.dll` **不随仓提交**，仍由运行环境提供。解析顺序为 CLI `--ort-dylib` > 环境变量 `PETIT_ORT_DYLIB` > 环境变量 `ORT_DYLIB_PATH` > 系统默认搜索路径（可执行文件同目录或系统 `PATH`）。如需临时替换模型目录，仍可通过 `--models-dir` 或 `PETIT_MODELS_DIR` 覆盖默认的 `assets/models/`。自动做菜（`cooking`）严格零加载 ONNX。

## 桌面控制面板快速开始（`app/`）

Stage 3 桌面控制面板基于 NSH 0.10.0，默认自动解析仓库根目录下的 `assets/models/` 与 `assets/templates/`（详细构建、无头测试与 Mock 调试见 [docs/development.md](docs/development.md)）：

```powershell
# 启动桌面控制面板（自动使用内置 assets/models/；若 onnxruntime.dll 不在系统搜索路径，可设置 PETIT_ORT_DYLIB 或 ORT_DYLIB_PATH）
nsh run app

# 示例：显式指定 ONNX Runtime 动态库启动
$env:PETIT_ORT_DYLIB = "C:\lo\maapetit\maafw\onnxruntime_maa.dll"
nsh run app
```

## 无头 CLI 快速开始（`petit-cli`）

`petit-cli` 共享 `Engine` 的 `AppConfig`（`--config petit-kit.json`）、`AssetPaths`（`--templates-dir` / `--models-dir` / `--ort-dylib`）与 `LogRingLayer`，默认直接读取内置 `assets/models/`，启动时自动安装 panic 与 Windows Console Ctrl+C 急停释放钩子。

```powershell
# 1. Windows 实机运行（按 Ctrl+C 或 F10 优雅停机；cooking 零加载 ONNX；pond/coastal 默认读取内置 assets/models/）
cargo run --release --bin petit-cli -- --config petit-kit.json run cooking
cargo run --release --bin petit-cli -- --config petit-kit.json run pond
cargo run --release --bin petit-cli -- --config petit-kit.json run coastal

# 如 onnxruntime.dll 不在系统默认搜索路径，按需通过 --ort-dylib 或环境变量 PETIT_ORT_DYLIB / ORT_DYLIB_PATH 指定
cargo run --release --bin petit-cli -- --config petit-kit.json --ort-dylib C:\lo\maapetit\maafw\onnxruntime_maa.dll run pond

# 2. Windows 实机录制离线回放样本（每帧强制遮黑右下角 UID 且校验全零，自动生成 manifest.json）
cargo run --release --bin petit-cli -- record --fps 5 --duration 5 --out-dir replays\sample_01

# 3. 跨平台（macOS / Windows）离线回放录制目录（输出回放帧数、状态快照与最近日志）
cargo run --bin petit-cli -- replay --dir replays/sample_01 --task cooking
cargo run --bin petit-cli -- replay --dir replays/sample_01 --task pond
cargo run --bin petit-cli -- replay --dir replays/sample_01 --task coastal
```

## Stage 0 快速开始

详见 [docs/stage0-probes.md](docs/stage0-probes.md)。

```powershell
# 1. NSH in DesktopTwin 渲染/缩放/后台驻留探针（单命令自动拉起 + 客观 WGC/DPI 监测）
cargo run --release --bin petit-probe -- nsh-watch --backend win32 --launch --duration 20 --out probe-out\probe1_nsh_win32.json
cargo run --release --bin petit-probe -- nsh-watch --backend gpui --launch --duration 20 --out probe-out\probe1_nsh_gpui.json

# 2. 列出目标窗口、16:9 几何、DPI 与 HDR 状态
cargo run --release --bin petit-probe -- windows

# 3. WGC 8-bit 抓帧、HDR fail-fast、自动状态分桶冻帧探针（输出 probe-out\probe2_wgc.json）
cargo run --release --bin petit-probe -- wgc --duration 30 --freeze-threshold-ms 1500 --save-sample probe-out\wgc_sample.png

# 4. SendInput 绝对点击精度、WGC 量化 3D 转镜线性度与急停校验（输出 probe-out\probe3_*.json）
cargo run --release --bin petit-probe -- input --mode abs-grid --dry-run
cargo run --release --bin petit-probe -- input --mode rel-turn --steps 12 --dx 40 --interval-ms 80 --return-back
cargo run --release --bin petit-probe -- input --mode estop --label hotkey_f10
cargo run --release --bin petit-probe -- input --mode estop --label focus_loss

# 5. ONNX (ort) 线程数基准 + 后台 WGC 游戏掉帧实测（输出 probe-out\probe4_onnx.json）
cargo run --release --bin petit-probe -- onnx --model-dir assets\models --ort-dylib <path-to-onnxruntime.dll> --threads 1,2,4 --iters 40
```

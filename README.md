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
│   ├── models/             # 随仓版本锁定的 4 个钓鱼 ONNX 模型（开箱即用）
│   └── runtime/win-x64/    # 随仓版本锁定的官方纯 CPU Windows x64 ONNX Runtime 1.24.4 动态库与许可
├── scripts/
│   └── package-windows.ps1 # Windows 独立便携打包脚本（同步模型与 ORT 运行时并重打 zip）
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

## 内置 ONNX Runtime 动态库锁定（Windows x64 纯 CPU）

仓库 `assets/runtime/win-x64/` 随仓内置官方纯 CPU Windows x64 ONNX Runtime **`v1.24.4`**（下载自 `https://github.com/microsoft/onnxruntime/releases/download/v1.24.4/onnxruntime-win-x64-1.24.4.zip`，ZIP SHA-256 `d2319fddfb6ea4db99ccc4b60c85c517bcd855721f5daa6a06d40d7cb2ee2357`），详情与版本锁定说明见 [assets/runtime/win-x64/README.md](assets/runtime/win-x64/README.md)：

| 相对路径 | 文件大小 | SHA256 |
|---|---|---|
| `assets/runtime/win-x64/onnxruntime.dll` | `14,203,464 B`（13.55 MiB） | `b95efb2113b603bbbf3f191061c5516a871ed546893c820e4f3b7b6c358dbf2a` |
| `assets/runtime/win-x64/onnxruntime_providers_shared.dll` | `22,088 B`（21.6 KiB） | `f2540b89707b47895c2a732bfd04e34a695c580d22301ef44c0f01f09b001673` |
| `assets/runtime/win-x64/LICENSE` | `1,094 B`（1.1 KiB） | `c250d6278f0b47a6439fb7592b08b58a55eb9f535aa49a1db63211c3f982b674` |
| `assets/runtime/win-x64/ThirdPartyNotices.txt` | `331,175 B`（323.4 KiB） | `fb0af774b4d7cffc5b9d046f2aaeade2f37df2f80abf8033c95dfffcc77a8866` |

- **自动解析顺序**：CLI `--ort-dylib` > 环境变量 `PETIT_ORT_DYLIB` > 环境变量 `ORT_DYLIB_PATH` > Windows x64 默认内置 `assets/runtime/win-x64/onnxruntime.dll`（缺失/损坏时 fail-fast 阻断，不静默回退旧版系统 DLL）> 其他平台系统默认搜索路径。`Cargo.toml` 保持 `ort = "=2.0.0-rc.15"` 与 `load-dynamic` + `api-19`，既开箱运行内置 1.24.4，也兼容自定义 `1.19.2+` DLL 覆盖；Windows 需安装 Microsoft Visual C++ Redistributable x64。自动做菜（`cooking`）严格零加载 ONNX。
- **自动做菜轮数约定**：`cooking.max_rounds` 默认 **20 轮**，支持自由输入任意非负整数；设为 **`0`** 表示**一直做到材料不足**（无需外部 `cook_bag_full.png` 即可启动，仍保留可选模板命中即停与连续无奖励异常兜底保护）。

## 桌面控制面板快速开始（`app/`）

Stage 3 桌面控制面板基于 NSH 0.10.0，在 Windows x64 下自动发现内置的 `assets/models/`、`assets/runtime/win-x64/onnxruntime.dll` 与 `assets/templates/`，无需手动配置环境变量即可开箱启动（详细构建、无头测试与 Mock 调试见 [docs/development.md](docs/development.md)）：

```powershell
# 直接启动桌面控制面板（自动使用内置模型与内置 ONNX Runtime）
nsh run app

# 构建 Windows 独立便携分发包（生成 app\.nsh\out\petit-kit\ 与 app\.nsh\out\petit-kit.zip）
powershell -ExecutionPolicy Bypass -File scripts\package-windows.ps1
```

## 无头 CLI 快速开始（`petit-cli`）

`petit-cli` 共享 `Engine` 的 `AppConfig`（`--config petit-kit.json`）、统一资产根目录自动发现与 `AssetPaths`（`--templates-dir` / `--models-dir` / `--ort-dylib`）以及 `LogRingLayer`，默认直接读取内置模型与 Windows x64 内置 ONNX Runtime，启动时自动安装 panic 与 Windows Console Ctrl+C 急停释放钩子。

```powershell
# 1. Windows 实机运行（按 Ctrl+C 或 F10 优雅停机；cooking 默认 20 轮、--max-rounds 0 一直做到材料不足且零加载 ONNX）
cargo run --release --bin petit-cli -- --config petit-kit.json run cooking
cargo run --release --bin petit-cli -- --config petit-kit.json run cooking --max-rounds 0
cargo run --release --bin petit-cli -- --config petit-kit.json run pond
cargo run --release --bin petit-cli -- --config petit-kit.json run coastal

# 如需临时替换为自定义 ONNX Runtime 动态库，可通过 --ort-dylib 或 PETIT_ORT_DYLIB / ORT_DYLIB_PATH 覆盖
cargo run --release --bin petit-cli -- --config petit-kit.json --ort-dylib D:\path\to\onnxruntime.dll run pond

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

# 5. ONNX (ort) 线程数基准 + 后台 WGC 游戏掉帧实测（零参数自动使用内置模型与内置 ORT，输出 probe-out\probe4_onnx.json）
cargo run --release --bin petit-probe -- onnx
```

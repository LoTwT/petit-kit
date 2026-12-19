# petit-kit

《星布谷地》(Petit Planet) 个人自用 Lite 自动化工具箱。

## 约束边界（v1 锁死）

- **运行环境**：仅 Windows 10/11，运行于 DesktopTwin（Windows Child Session）内，游戏客户区固定 **16:9**。
- **首版功能**：自动做菜（`cooking`）、鱼塘自动钓鱼（`pond_fishing`），并保留清晰垂直切片结构以扩展后续玩法。
- **技术选型**：纯 Rust 单进程引擎（`engine/`）+ 极薄 NSH 壳（`app/`）；视觉按需混用 Rust 与 OpenCV 绑定；AI 推理使用 `ort` 复用现成 `.onnx`；v1 零 OCR；失焦即松键停机；SDR WGC 8-bit 采集 + 启动期 `DisplayConfig` HDR fail-fast。

## 目录结构

```text
petit-kit/
├── engine/         # 纯 Rust 引擎（platform / runtime / vision / game / tasks）+ Stage 0 CLI (petit-probe)
├── app/            # 极薄 NSH 壳（当前为 Stage 0 DesktopTwin 渲染探针）
└── docs/           # 探针验收手册与阶段记录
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
cargo run --release --bin petit-probe -- onnx --model-dir <path-to-resource/model> --ort-dylib <path-to-onnxruntime.dll> --threads 1,2,4 --iters 40
```

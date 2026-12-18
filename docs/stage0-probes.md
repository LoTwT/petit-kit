# Stage 0 物理探针验收手册（Windows 10/11 + DesktopTwin）

在编写 Stage 1（自动做菜）与 Stage 2（鱼塘钓鱼）业务代码之前，必须在 **Windows + DesktopTwin 子会话**实机跑完以下 4 个物理探针。

所有探针均内置**系统级/WGC 客观量化指标**，运行后自动将结构化 JSON 报告写入 `probe-out/`（已加入 `.gitignore`），无需依赖主观肉眼判断。

---

## 探针 1：NSH in DesktopTwin（渲染 / DPI / 切回不黑屏）

**客观量化项**：`GetDpiForWindow` 真实 DPI 缩放、WGC 帧非黑像素占比与亮度（黑屏判定）、相邻秒像素差（确认 250ms 心跳持续重绘而非冻帧）、从遮挡/最小化恢复到前台后的黑屏与重绘记录。

### 执行步骤（在 DesktopTwin 子会话内）
1. 在一个 PowerShell 窗口启动 NSH（分别测 Win32 与 GPUI 后端，同时重定向日志以便排查 DXGI/D2D 报错）：
   ```powershell
   # 1a. 默认 Win32 Host
   nsh run app *> probe-out\nsh_win32.log

   # 1b. 关闭后再测 GPUI Host
   nsh run app --target gpui *> probe-out\nsh_gpui.log
   ```
2. 另开一个 PowerShell 对 NSH 窗口启动 WGC 客观监测（25 秒内把 NSH 遮挡、最小化再恢复、切出再切回 DesktopTwin）：
   ```powershell
   cargo run --release --bin petit-probe -- nsh-watch --backend win32 --duration 25 --out probe-out\probe1_nsh_win32.json
   # 切换 GPUI 后端后补跑一次：
   cargo run --release --bin petit-probe -- nsh-watch --backend gpui --duration 25 --out probe-out\probe1_nsh_gpui.json
   ```

### 判定与架构分叉
- **通过**：Win32 或 GPUI 至少其一满足 `any_foreground_black_screen == false`、前台持续检测到 `repaint_detected == true` 且恢复事件无黑屏。
- **触发回退**：若两者在 Child Session 内均出现黑屏或恢复冻帧，则自动切换为预案：**主桌面运行 NSH，通过本地 NamedPipe/HTTP 遥控子会话内无头 `engine`**。

---

## 探针 2：WGC 8-bit 抓帧 + HDR fail-fast + 自动状态分桶冻帧检测

**客观量化项**：`DisplayConfig` HDR/ACM 检测、16:9 校验、通过 Z-order 叠层与 `IsIconic` 自动标记每秒 `foreground` / `occluded` / `background` / `minimized` 状态并分桶汇总 FPS、帧间像素差 `mean_frame_diff`（防重复旧纹理假 FPS）、边缘亮度与 UID 区域全零自检。

### 执行步骤
```powershell
# 2a. 核对窗口识别、16:9、DPI 与 HDR 状态
cargo run --release --bin petit-probe -- windows

# 2b. 30 秒抓帧并写入 probe-out\probe2_wgc.json 与 UID 遮黑样张
cargo run --release --bin petit-probe -- wgc --duration 30 --freeze-threshold-ms 1500 --save-sample probe-out\wgc_sample.png --out probe-out\probe2_wgc.json
```
30 秒内依次操作：
- **0–10s**：游戏保持前台；
- **10–20s**：用终端/记事本完全盖住游戏窗口；
- **20–30s**：最小化游戏窗口（或最小化 DesktopTwin 窗口）。

---

## 探针 3：SendInput 精度、WGC 量化 3D 转镜线性度与急停校验

**客观量化项**：
- `abs-grid`：`GetCursorPos()` 实测 3×3 网格每点像素误差与 `max_err_px`；
- `rel-turn`：每步前后通过 WGC 画面中段多条带 1D 互相关（NCC）计算**实际横向位移像素、步间标准差（线性度）、`px_per_dx` 比例以及回转归零残余像素漂移**；
- `estop`：直通 HAL `emergency_release_all()` 微秒级延迟 + 释放后调用 `GetAsyncKeyState` 校验 OS 键位确实已弹起（零卡键）。

### 执行步骤（每条启动后 3 秒内点进游戏窗口获焦）
```powershell
# 3a. 绝对鼠标落点误差（不点击）
cargo run --release --bin petit-probe -- input --mode abs-grid --dry-run

# 3b. 相对 3D 转镜线性度 + 回程归零漂移（WGC 自动测量）
cargo run --release --bin petit-probe -- input --mode rel-turn --steps 12 --dx 40 --interval-ms 80 --return-back

# 3c. 热键急停（按 F10 触发）
cargo run --release --bin petit-probe -- input --mode estop --label hotkey_f10

# 3d. 失焦急停（点 PowerShell 让游戏失焦触发）
cargo run --release --bin petit-probe -- input --mode estop --label focus_loss
```
输出文件：`probe-out/probe3_abs_grid.json`、`probe-out/probe3_rel_turn.json`、`probe-out/probe3_estop_hotkey_f10.json`、`probe-out/probe3_estop_focus_loss.json`。

---

## 探针 4：ONNX (`ort`) 实机基准 + 并发游戏帧率影响

**客观量化项**：1/2/4 线程（或 DirectML）下各模型与巡逻组合（`inland_seg + fish_det`）的 `load_ms` / `warmup_ms` / `mean_ms` / `p95_ms` / 进程 CPU 核数，以及后台并行 WGC 实测的**空载基线游戏 FPS vs 压测期间游戏 FPS 与掉帧百分比 (`game_fps_drop_pct`)**。

### 执行步骤
```powershell
# CPU 线程数扫描（自动附带后台 WGC 游戏帧率对比，输出 probe-out\probe4_onnx.json）
cargo run --release --bin petit-probe -- onnx `
  --model-dir C:\lo\maapetit\resource\model `
  --ort-dylib C:\lo\maapetit\maafw\onnxruntime_maa.dll `
  --threads 1,2,4 `
  --warmup 5 `
  --iters 40 `
  --out probe-out\probe4_onnx.json

# 可选：与 DirectML 对比（需 DirectML 版 onnxruntime.dll）
cargo run --release --features directml --bin petit-probe -- onnx `
  --model-dir C:\lo\maapetit\resource\model `
  --ort-dylib D:\path\to\onnxruntime-dml.dll `
  --dml `
  --warmup 5 `
  --iters 40 `
  --out probe-out\probe4_onnx_dml.json
```

---

## 实机结论记录表（跑完后由 JSON 报告回填）

| 探针 | 报告文件 | 状态 | 关键实测数据 | 决策结论 |
|---|---|---|---|---|
| 1. NSH in DesktopTwin | `probe1_nsh_*.json` | 待测 | Host / DPI / 黑屏与恢复重绘 | 直驻子会话 / 切主桌面遥控 |
| 2. WGC 8-bit | `probe2_wgc.json` | 待测 | 分状态 FPS / frame_diff / UID 全零 / HDR | 默认冻帧阈值 |
| 3. SendInput | `probe3_*.json` | 待测 | 绝对误差(px) / 转镜线性度&残余漂移 / 急停(us)&零卡键 | 相对转镜步长与冷却 |
| 4. ONNX (`ort`) | `probe4_onnx.json` | 待测 | 1/2/4 线程延迟 + CPU + `game_fps_drop_pct` | 默认 ORT 线程数与 EP |

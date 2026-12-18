# Stage 0 物理探针验收手册（Windows 10/11 + DesktopTwin）

在编写 Stage 1（自动做菜）与 Stage 2（鱼塘钓鱼）业务代码之前，必须在 **Windows + DesktopTwin 子会话**实机依次跑完以下 4 个物理探针并记录结论。

---

## 探针 1：NSH in DesktopTwin（渲染 / 缩放 / 后台驻留）

**目的**：确认最小 NSH 窗口直接运行在 DesktopTwin Child Session 内时，图形渲染、DPI 缩放、切出/切回子会话后不黑屏不假死。

### 执行步骤（在 DesktopTwin 子会话内）
1. 测试默认 Win32 Host：
   ```powershell
   nsh run app
   ```
2. 测试 GPUI Host（若使用 GPUI 渲染后端）：
   ```powershell
   nsh run app --target gpui
   ```
3. 观察并操作：
   - 心跳计数（250ms 刷新）是否持续递增；
   - 点击按钮切换对比色卡片与计数是否即时响应；
   - 在 DesktopTwin 分别尝试 **窗口缩放**、**被游戏窗口遮挡 10 秒后切回**、**最小化后恢复**、**主桌面切离再切回子会话**；
   - 若系统缩放非 100%（如 125%/150%），确认文字与按钮清晰无裁剪。

### 判定与架构分叉
- **通过**：Win32 或 GPUI 至少其一在子会话内全程清晰、不黑屏、不冻帧、恢复无残留。
- **触发回退**：若两者在 Child Session 内均出现黑屏 / D3D 初始化失败 / 切回冻帧，则立即采用预案：**主桌面运行 NSH，通过本地 NamedPipe/HTTP 遥控子会话内无头 `engine`**。

---

## 探针 2：WGC 8-bit 抓帧 + HDR fail-fast + 冻帧检测

**目的**：验证 WGC `B8G8R8A8UIntNormalized` 在 DesktopTwin 中抓取《星布谷地》的真实帧率、16:9 客户区裁剪准确性、DisplayConfig HDR 检测状态，以及三种窗口状态下的推帧行为。

### 执行步骤
1. 先确认窗口识别、16:9 与 HDR 状态：
   ```powershell
   cargo run --release --bin petit-probe -- windows
   ```
2. 运行连续抓帧探针（含 1 张已自动遮黑右下角 UID 的 PNG 样张）：
   ```powershell
   cargo run --release --bin petit-probe -- wgc --duration 30 --freeze-threshold-ms 1500 --save-sample probe-out/wgc_sample.png
   ```
3. 在 30 秒采样期间依次做以下 3 个动作，观察每秒输出中的 `fps / max_gap_ms / freeze_events / fg / iconic`：
   - **0–10s（前台）**：游戏窗口保持前台；
   - **10–20s（被遮挡）**：用记事本/终端完全盖住游戏窗口；
   - **20–30s（最小化）**：最小化游戏窗口（或最小化 DesktopTwin 查看器窗口）。

### 验收标准
- `is_hdr == false`（若检出 HDR，默认必须 fail-fast 报错退出，防误烧高品质食材）；
- 客户区严格 16:9（如 `1280×720` / `1920×1080`），且 `probe-out/wgc_sample.png` 无标题栏/黑边残留、右下角 UID 已彻底遮黑；
- 前台帧率稳定满足控制需求（>= 25 fps，p95 帧间隔 < 50ms）；
- 明确记录「被遮挡」与「最小化」是否停帧，以及最小化时是否可靠触发 `freeze_events` 报警。

---

## 探针 3：SendInput 精度、相对 3D 转镜线性度与急停直通耗时

**目的**：验证 Child Session 内 `SendInput` 绝对点击无偏移、相对鼠标转镜无 RDP 漂移、热键/失焦直通 `emergency_release_all()` 的延迟。

### 执行步骤
1. **绝对坐标点击精度**（默认先 `--dry-run` 只移动鼠标不点击，读取 `GetCursorPos()` 计算落点误差）：
   ```powershell
   cargo run --release --bin petit-probe -- input --mode abs-grid --dry-run
   ```
   确认最大误差 `<= 1px` 后，可在安全界面（如空白处）加 `--click` 验证点击落点。
2. **相对 3D 转镜线性度**（在游戏大世界空旷处先让角色面朝固定参照物，向右分步转镜后等量反向转回）：
   ```powershell
   cargo run --release --bin petit-probe -- input --mode rel-turn --steps 12 --dx 40 --interval-ms 60 --return-back
   ```
   观察去程每步是否平滑均匀、回程后视角是否基本回到原参照物（排查 RDP 鼠标加速或丢步）。
3. **热键与失焦急停耗时**（按住测试键并立即按全局急停热键 `F10`，再测一次切走游戏焦点）：
   ```powershell
   cargo run --release --bin petit-probe -- input --mode estop
   ```

### 验收标准
- 绝对坐标落点误差 `<= 1 px`（需进程 PMv2 DPI 感知）；
- 相对转镜无明显非线性跳变或严重单向漂移（若有，记录每步耗时与倍率供 Stage 2 校准）；
- 热键 / 失焦触发到 `emergency_release_all()` 完成耗时 `< 5 ms`（且实测游戏内角色立即停止移动/蓄力，无卡键）。

---

## 探针 4：ONNX (`ort`) 实机基准（开着游戏同屏压测）

**目的**：在游戏实际运行状态下，测量 `ort` 加载与推理 `inland_seg.onnx`、`fish_det.onnx`、`reticle_cls.onnx` 的冷启动预热耗时、单帧延迟分布与 CPU 占用，确定线程数和是否需要 DirectML。

### 执行步骤
默认使用 `ort` 动态加载模式（`api-19`，兼容 ONNX Runtime `>= 1.19` 的任意 `onnxruntime.dll`，避免构建期拉取外网二进制失败）。将 `onnxruntime.dll` 放在可执行文件同目录，或通过 `--ort-dylib` / `ORT_DYLIB_PATH` 指定：

```powershell
# CPU 线程数扫描（1, 2, 4 线程），含巡逻组合（1×inland_seg + 1×fish_det）
cargo run --release --bin petit-probe -- onnx `
  --model-dir D:\path\to\MaaPetit\resource\model `
  --ort-dylib D:\path\to\onnxruntime.dll `
  --threads 1,2,4 `
  --warmup 5 `
  --iters 40

# 可选：与 DirectML 对比（需 DirectML 版 onnxruntime.dll，观察显存、推理延迟与是否拖慢游戏帧率）
cargo run --release --features directml --bin petit-probe -- onnx `
  --model-dir D:\path\to\MaaPetit\resource\model `
  --ort-dylib D:\path\to\onnxruntime-dml.dll `
  --dml `
  --warmup 5 `
  --iters 40
```

### 验收标准
- 记录每个模型在不同线程数下的 `warmup_ms / mean_ms / p95_ms / cpu_cores_used`；
- 选定一个**巡逻单帧（`inland_seg` + `fish_det`）耗时可控且不引起游戏明显掉帧**的默认线程配置（通常 2 线程 CPU，或确认无副作用时启用 DirectML）。

---

## 实机结论记录表（跑完后回填）

| 探针 | 状态 | 关键实测数据 | 决策结论 |
|---|---|---|---|
| 1. NSH in DesktopTwin | 待测 | Host / DPI / 恢复表现 | 直驻子会话 / 切主桌面遥控 |
| 2. WGC 8-bit | 待测 | 前台 FPS / p95 / 遮挡&最小化行为 / HDR | 默认冻帧阈值 |
| 3. SendInput | 待测 | 绝对误差(px) / 相对转镜线性度 / 急停(us) | 相对转镜步长与冷却 |
| 4. ONNX (`ort`) | 待测 | 1/2/4 线程与 DML 延迟 + CPU | 默认 ORT 线程数与 EP |

# petit-kit 架构说明

> 本文档描述 `petit-kit` 当前已落地的引擎底座架构、模块边界、线程并发模型、6 条硬不变量代码落点、`Engine` 窄接口契约以及 Stage 0 实机锁定参数。所有符号、路径与行为均严格对应当前代码实现。

## 章节结构

1. [仓库形态与 5 模块职责边界](#1-仓库形态与-5-模块职责边界)
2. [线程与并发模型](#2-线程与并发模型)
3. [6 条硬不变量与代码落点](#3-6-条硬不变量与代码落点)
4. [`Engine` 4 个全 `serde` 窄接口契约](#4-engine-4-个全-serde-窄接口契约)
5. [Stage 0 实机锁定参数](#5-stage-0-实机锁定参数)
6. [无头 CLI 与离线回放闭环](#6-无头-cli-与离线回放闭环)
7. [Stage 3 NSH 原生桥接层与线程模型](#7-stage-3-nsh-原生桥接层与线程模型)

---

## 1. 仓库形态与 5 模块职责边界

`petit-kit` 采用 **2-Crate / 极薄壳** 目标形态：

```text
petit-kit/
├── engine/                 # Rust 核心引擎 crate (`petit-engine`) + CLI 二进制 (`petit-cli`, `petit-probe`)
│   └── src/
│       ├── game/           # 薄领域契约（坐标、逻辑键、16:9 校验、UID 遮罩）
│       ├── platform/       # Windows HAL（WGC 采集、DisplayConfig、SendInput、焦点/热键守卫、离线回放）
│       ├── runtime/        # 单任务互斥、Engine 生命周期、TaskContext、LogRing、异步诊断写盘
│       ├── vision/         # 纯 Rust 视觉原语 (`cv`) + Stage 2 通用视觉算子库 (`ops`, 含纯 Rust `rustfft`) + `ort` ONNX 模型池 (`onnx_pool`) + 探针指标
│       ├── tasks/          # 强类型任务配置与垂直切片（`cooking`, `fishing` 共享 AI/视觉层, `pond`, `coastal`）
│       └── bin/            # `petit-cli`（无头运行/录屏/回放）与 `petit-probe`（Stage 0 探针）
├── app/                    # 极薄 NSH 0.10.0 桌面壳（TSX 壳 + 独立 workspace 原生桥接 `ext/petit-native`）
├── assets/                 # 内嵌/可选模板 (`templates/`)、锁定钓鱼模型 (`models/`) 与 Windows x64 纯 CPU ORT 1.24.4 (`runtime/win-x64/`)
├── scripts/                # Windows 独立便携打包脚本 (`package-windows.ps1`)
└── docs/                   # 架构文档、开发验证指南、Stage 3 桥接契约与 Stage 0 实机验收记录
```

### 5 个逻辑模块职责与依赖边界

| 模块 | 职责边界 | 严格禁止事项 |
|---|---|---|
| `game` | 定义《星布谷地》固定 16:9 契约（`REF_WIDTH = 1280`、`REF_HEIGHT = 720`、`RefPoint` / `RefRect` / `ClientPoint` / `ClientRect`、`LogicalKey::ALL`（含 `ToolWheel` / `VK_TAB = 0x09`）、`UID_MASK_REF_RECT`、`mask_uid_bgr24`、`is_valid_16_9`、`is_petit_planet_window`）。 | 不执行任何副作用（不发输入、不读文件、不做业务恢复）。 |
| `platform` | Windows 10/11 平台抽象与离线测试替身：WGC 8-bit SDR 抓帧（`WgcSdrCapturer` / `WgcFrameSource`）、`DisplayConfig` HDR/ACM 探测与 UIPI 权限校验（`win_display`）、`SendInput` 线性化门控（`WinInputController`）、全局急停热键与失焦监视（`SafetyGuard`）、进程级 panic/Ctrl+C 兜底（`emergency`），以及跨平台 `ReplayFrameSource` / `MockInputController` / `MockClock`。 | `InputController` 内部严禁 `sleep`；复合手势不进入 HAL。 |
| `runtime` | 生命周期与安全监督：`Engine` 4 个窄接口、进程级单任务互斥 `RunLock` + `OwnedRunGuard`、每代隔离的 `RunHandle`、`StopSignal`、`StopReason::SafetyStop`、`validate_intent`、`TaskContext`（复合手势编排、光标停泊 `move_ref`、3D 限幅相对移动 `move_rel`、RAII 长按守卫 `with_key_held` / `with_mouse_left_held`、纯释放免 TTL 的 `set_held_inputs`、按压类专属前置钩子 `PreEmitHook` + `EmitBlockReason`、3 帧因果等待）、`LogRing` / `LogRingLayer`、`AppConfig` / `AssetPaths`（自动注入 `TaskContext` 与共享 `default_task_runner`）、有界异步 UID 遮黑诊断写盘 `DiagnosticWriter`。 | 不绕过 `InputController` 直接发 OS 输入；不将任务状态泄漏给 UI 层。 |
| `vision` | 无状态纯 Rust 视觉原语（`vision::cv`：720p 面积下采样 `resize_bgr_area` / 双线性缩放与单帧惰性缓存 `FrameView`（共享 720p BGR 与 BT.601 灰度）、720p 工作副本/ROI 统一 UID 遮黑 `mask_uid_in_720_bgr` / `mask_uid_in_720_crop`、ROI 裁剪、OpenCV 范围 `bgr_to_hsv` 与色相环绕遮罩、整数加速 ZNCC 与带掩码模板匹配、安全画框、ONNX NCHW RGB `f32` 预处理）、Stage 2 通用纯 Rust 钓鱼视觉算子库（`vision::ops`：OpenCV 4.10 对齐的 `INTER_NEAREST` 缩放、8U CIELAB 转换、精确椭圆/矩形形态学核与线性时间 Van Herk 矩形开/顶帽、Chamfer L2 `3×3`/`5×5` 距离变换、8-连通域标记与统计、基于纯 Rust `rustfft`（零 C/OpenCV 绑定）的 2D Hann 窗相位相关、确定性霍夫 + 共线像素行走线段检测、类别无关边界框 NMS、积分图 `BORDER_REFLECT_101` 均值滤波及数值稳定 Softmax/Argmax），以及 `ort` ONNX 模型池（`vision::onnx_pool`：`TaskModels`、`PondModelPool`、`CoastalModelPool`、`TensorOutput` 与纯文件前置校验）与探针指标（`vision::probe_metrics`）。 | 零 OpenCV 或原生 C 绑定依赖；`cooking` 任务禁止触发 ONNX 环境或模型加载。 |
| `tasks` | 强类型任务配置（`TaskConfig::{Cooking, PondFishing, CoastalFishing}`、`CookingConfig { max_rounds, max_quality, auto_max_batch }`、`PondFishingConfig` 含 `target_quality: TargetFishQuality` / `patrol_mode: PondPatrolMode` / `route_mode: PondRouteMode` / `aim_mode: PondAimMode`、`CoastalFishingConfig` 含 `target_quality`、`PondPhase`、`CoastalPhase`）、Stage 1 自动做菜纯视觉层（`tasks::cooking::vision`，10 张中文核心模板经 `include_bytes!` 编译期内嵌，含数量 `+` 按钮与 23 px 纵向开运算橙色滑块圆钮检测，仅可选 `cook_bag_full.png` 按需从文件系统加载）、Stage 1 自动做菜安全状态机（`tasks::cooking::run`，默认开启 `auto_max_batch` 每轮自动拉满并在拉满后强制双帧 140 ms 品质重检）、Stage 2 共享钓鱼 AI/视觉与核心控制层（`tasks::fishing::ai`、`tasks::fishing::vision`、`tasks::fishing::calibration`、`tasks::fishing::guard`、`tasks::fishing::rod`、`tasks::fishing::cast`、`tasks::fishing::reel`）、Stage 2 内陆池塘巡逻、预判快瞄与全链路状态机（`tasks::pond::{patrol,target,response,tracker,predictive,runner}`：纯步行白线/`water_edge` 双模式巡逻、`bank_aware` 陆地阻挡与 Skip Zone、16:9 双岸透视射程 `within_pond_cast_reach`、纯 Rust 相机平移补偿鱼速跟踪 `PondPatrolTracker`、会话延迟/逐级增益模型 `PondResponseModel`、默认 40 px 快松 `PredictiveFlickAimStrategy` 与 `DirectFlickAimStrategy` 回退），以及 Stage 2 海钓海岸线巡逻、统一木栈桥距离场绕行与全链路状态机（`tasks::coastal::{patrol,pier,target,runner}`：`OceanSide` 自动识别与最小海面覆盖护栏、`contour_2d` 距离场等距海岸线 Pure Pursuit 巡逻、默认 `UnifiedPierBypassPolicy` 2 帧防抖 + `pier_bottom_y` 门控/滞回 + `wooden_pier` 距离场合并绕行（零 3-DOF SIFT）、方向投影礁石侧绕、分段预算裁剪 180° 悬崖折返、`wooden_pier` 鱼影排除与 TTL Skip Zone，以及直接复用 PR-6 `flick_cast` 的同步状态机）。 | 不引入动态插件注册表或 schema 驱动表单；新增玩法直接增加模块与 `TaskConfig` 枚举分支；Stage 2 钓鱼全链路严格零 OpenCV、零 SIFT、零 OCR、零 WASAPI 音频、零自动吃食物、零网络重连，3D 锁指针阶段严禁任何 `MoveAbs`，且池塘与海钓巡逻严格纯步行（Q6 零 `LShift`/冲刺）。 |

---

## 2. 线程与并发模型

一次活跃运行（单代 `run_id`）最多涉及以下 6 类线程，**所有辅助线程均由 `Engine` 监督路径在外部统一回收，任何监视/采集线程绝不自 join**：

| 线程名 | 所属类型 / 文件 | 职责与生命周期 |
|---|---|---|
| `petit-wgc-capture` | `WgcFrameSource`（`platform/win_wgc.rs`） | 独占 WGC 8-bit SDR 会话，每次 `try_capture_next` 抽干到最新帧写入容量 1 `FrameSlot`；通过 `GraphicsCaptureItem.Closed`、`GetDeviceRemovedReason` 与实时几何检查检测窗口关闭、设备丢失与非 16:9/几何变更。封装于 `BoundedThreadHandle`，退出受 `DEFAULT_CAPTURE_SHUTDOWN_TIMEOUT`（500 ms）有界保护，防止 GPU 驱动卡死阻塞 `stop()`。 |
| `petit-freeze-watchdog` | `FreezeWatchdog`（`platform/mod.rs`） | 独立冻帧看门狗，仅持有 `Weak<dyn InputController>`（不跨代延长旧控制器寿命）。帧间隔达到 `freeze_threshold_ms`（默认 `1500 ms`）时直接调用 `emergency_release_all()` 并触发 `StopReason::Frozen`；无论因何原因退出都会调用 `FrameSlot::close()` 立即唤醒阻塞等帧的工作线程。 |
| `petit-estop-hotkey` | `SafetyGuard`（`platform/win_focus.rs`） | 注册系统全局热键（默认 `VK_F10 = 0x79`）并运行 `GetMessageW` 循环。收到 `WM_HOTKEY` 后在热键线程上直接调用 `InputController::emergency_release_all_timed()` 并触发 `StopReason::Hotkey`，不等待任务循环或 ONNX 推理。`Drop` 时通过 `PostThreadMessageW(..., WM_QUIT, ...)` 退出并 `join`。 |
| `petit-focus-watcher` | `SafetyGuard`（`platform/win_focus.rs`） | 以 5 ms 周期轮询目标 `HWND` 的 `IsWindow` / `GetForegroundWindow` / `IsIconic`。一旦窗口关闭、失焦或最小化，立即调用 `emergency_release_all()` 并触发 `StopReason::WindowClosed` 或 `StopReason::FocusLost`。 |
| `petit-task-<run_id>` | `Engine::start`（`runtime/engine.rs`） | 单一受监管同步工作线程，持有 `OwnedRunGuard`、`EmergencyReleaseGuard`、`TaskContext` 与按任务区分的 `TaskModels`，在 `catch_unwind` 内执行 `TaskRunnerFn`。退出时执行统一收尾：`EnginePhase::Stopping` → `emergency_release_all()` → `drop(ctx)` → `ActiveSessionGuards::shutdown()` → 发布 `EnginePhase::Stopped` → `RunHandle::mark_done()` → 释放 `OwnedRunGuard`。 |
| `petit-diag-writer` | `DiagnosticWriter`（`runtime/diagnostics.rs`） | 消费容量为 `DEFAULT_DIAGNOSTIC_QUEUE_CAPACITY`（8）的有界 `sync_channel`：先画叠加框，再强制遮黑 UID 并校验 0 非零字节，在写 PNG 前与滚动裁剪前均执行路径级非符号链接/Windows Reparse Point 复核，结合末段 `create_new(true)` 防末段符号链接覆盖与逐文件 `symlink_metadata` 过滤裁剪至 `diagnostic_max_files`（默认 50；v1 不承诺抵御本地并发/特权攻击者在编码/裁剪窗口中原子替换父目录的内核级目录句柄 TOCTOU）。满队即丢弃，绝不阻塞控制循环。 |

### 每代隔离（`Arc<RunHandle>`）与无死锁设计

- `Engine::start()` 为每次运行分配独立的 `Arc<RunHandle>`，物理隔离该代的 `StopSignal`、`done_reason` / `done_cv`、`worker_tid` 与 `JoinHandle`。
- `Engine::stop()` 与有界按代停止接口 `Engine::stop_run_with_outcome_until(expected_run_id, deadline)`（返回结构化 `EngineStopOutcome::{NoRun, SelfStop, Completed, TimedOut}`）在持 `lifecycle` 锁期间先触发 `handle.stop.trigger(StopReason::UserRequested)`，随后释放锁、先调用 `FrameSource::close()` 唤醒阻塞抓帧线程再执行输入急停排空（`emergency_release_all()` 或有界 `emergency_release_until(deadline)`，超时由后台 `petit-emergency-drain` 线程接力完成尾部白名单释放，若线程 `spawn` 失败则即时非阻塞有界尝试并保留脏清理标记待 sender 退出 syscall 时兜底），再通过 `handle.is_current_thread_worker()` 防止工作线程自停死锁，最后仅等待**该代** `RunHandle` 完成及 OS 工作线程（含 TLS 析构）退出。
- 物理输入队列所有权通过无锁原子仲裁器 `InputOwnership`（`active_gen` + `in_flight_ops`）按代递增，确保已被新代替代或因超时分离的旧代线程既不能再发按下事件，也不会错误释放新代正在使用的按键。

---

## 3. 6 条硬不变量与代码落点

| # | 硬不变量 | 核心代码落点 |
|---|---|---|
| **1** | **单权威输入门控 + 三步急停（无锁首释 + 非同线程排空/尾部补释 + 非阻塞状态清理）+ 进程级兜底**：所有正常输入经 `arm(run_id)` / `disarm()`、`io_lock`、实时窗口校验与 `LinearizedGate::try_enter_syscall` 线性化，且 HAL 内零 `sleep`；急停（热键 / 失焦 / 冻帧 / 主动停止 / panic / Ctrl+C）第 1 步原子 `disarm` 与第 2 步所有权校验下的首次白名单全释放全程无锁（绝不等待 `io_lock`）；随后对非同线程路径（同线程 panic hook 跳过自等），若存在跨线程在途 `SendInput` 系统调用则经 `drain_mu` + `Condvar` 排空等待，**排空后（含原本无在途调用、无需等待的情况）均无条件执行一次受所有权校验保护的尾部白名单释放**；第 3 步以非阻塞 `io_lock.try_lock()` 清理 `HeldInputs`，失败时保留脏标记待 `arm` / `Drop` 重试。 | `platform/mod.rs`（`InputOwnership`, `LinearizedGate`, `InputController`, `MockInputController`）<br>`platform/win_input.rs`（`WinInputController`, `send_raw_whitelist_release`）<br>`platform/emergency.rs`（`install_panic_emergency_hook`, `install_console_ctrl_emergency_handler`, `trigger_process_emergency_release`）<br>`platform/win_focus.rs`（`SafetyGuard`） |
| **2** | **因果帧屏障 + 容量 1 覆写槽 + QPC 校准 + 独立冻帧看门狗**：采集线程只写入容量 1 `FrameSlot`（绝不积压无界 FIFO）；帧头携带 `seq`、`captured_at`、`captured_at_reliable`、`system_relative_time_100ns`、`geometry_epoch`；`estimate_capture_instant` 用 QPC 扣除合成器到出队延迟（异常或超时则标不可靠，拒绝满足 `capture_fresh_after`）；动作后通过 `after_action_frame(DEFAULT_ACTION_SKIP_FRAMES = 3, ...)` 跨过 ~90 ms 渲染管线延迟；`FreezeWatchdog` 独立触发冻帧急停。 | `platform/mod.rs`（`Frame`, `FrameSlot`, `FrameSource`, `FreezeWatchdog`, `estimate_capture_instant`, `SharedGeometryState`）<br>`platform/win_wgc.rs`（`WgcSdrCapturer`, `WgcFrameSource`）<br>`runtime/context.rs`（`TaskContext::wait_frame_after_seq`, `capture_fresh_after`, `after_action_frame`） |
| **3** | **时效化 `InputIntent` 校验 + 按压类专属前置钩子 + 光标停泊 + 钓鱼输入原语与纯释放免 TTL**：每次发送原子输入前依次检查 `StopSignal`、已注册 `PreEmitHook`（**仅拦截按压/发起类动作** `MouseLeftDown`/`MouseRightDown`/`KeyDown`，且 `set_held_inputs` 仅对新增按键/鼠标键调用钩子，混合增减被拦时仍安全释放待松开的键；返回结构化 `EmitBlockReason::{HighQualityModal, Other}`；抬起 `*Up`、移动 `MoveAbs`/`MoveRel3d`、`ReleaseAll` 与纯释放/不变 `set_held_inputs` 一律绕过，杜绝卡键或阻塞光标停泊）、`validate_intent`（`run_id`、前台/未最小化、`geometry_epoch`、`expires_at`）；`set_held_inputs` 的纯释放路径及前置钩子降级释放子集免受 `DEFAULT_INTENT_TTL`（250 ms）过期拦截（仍严格校验 `StopSignal`/`run_id`/`armed`/`geometry_epoch`），防止收竿红线快松（~45 ms / `>= 2` 帧，`MIN_KEY_PULSE_MS = 70` 的明确例外）或长按后松键因帧龄超时卡键；新增 `move_rel`（限幅 `±600` / `±300` + 同 `geometry_epoch` 续发）与 RAII 长按守卫 `with_key_held`（面向 `LogicalKey::ToolWheel` 工具轮盘）/`with_mouse_left_held`（3D 锁指针态纯左键按放、绝不注入 `MoveAbs`，`Ok`/`Err`/panic 全路径释放并在失败时回退 `emergency_release_all`）；`click_left`/`click_right`/`key_tap` 强制 `MIN_KEY_PULSE_MS = 70`、`move_ref` 负责无点击光标停泊、`after_action_frame` 统一使用 `Clock::now()` 保持 `MockClock` 确定性。 | `platform/mod.rs`（`InputIntent`, `InputAction`, `MIN_KEY_PULSE_MS`）<br>`runtime/mod.rs`（`validate_intent`）<br>`runtime/context.rs`（`TaskContext`, `PreEmitHook`, `EmitGuardDecision`, `EmitBlockReason`, `is_press_action`, `move_ref`, `move_rel`, `MAX_MOVE_REL_DX`, `MAX_MOVE_REL_DY`, `with_key_held`, `with_mouse_left_held`, `PressReleaseGuard`） |
| **4** | **任务级 ONNX 模型生命周期、自包含运行时加载加固与 CPU 线程上限**：使用统一 `TaskModels::{None, Pond(Box<PondModelPool>), Coastal(Box<CoastalModelPool>)}` 与 `AssetPaths { ort_dylib, ort_dylib_source: OrtDylibSource::{Custom, Bundled, SystemDefault} }`（Windows x64 默认无条件指向内置 `assets/runtime/win-x64/onnxruntime.dll`，绝不静默回退系统旧版 DLL），配合统一 `discover_assets_base_dir`（`exe_dir/assets` > `cwd/assets` > 有界 5 层仓库根双指纹探测 > `cwd`）；在 `Engine::start` 前置无副作用阶段通过 `EngineBackend::validate_models_prestart`（串联 `validate_pond_model_files` / `validate_coastal_model_files` 与 `validate_ort_dylib_file`）在切前台与 `arm` 输入前 fail-fast 校验权重与 DLL 存在且非空；`create_ort_environment` 先补全绝对路径并校验文件，Windows 下在 `ort::init_from` 前通过 `LoadLibraryExW(..., LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS)` 预加载并随 `PROCESS_ORT_ENV` 驻留句柄（隔离 `System32` 旧 DLL，针对 Win32 126/127/1114 附带 VC++ Redist x64 提示、193 附带损坏/架构提示），调用 `builder.with_telemetry(false).build()` 关闭 ETW 遥测并使用进程级 `Mutex<Option<CachedOrtEnv<CachedOrtEnvValue>>>` 缓存首次成功创建的 `Environment`（适配 `ort 2.0.0-rc.15` 单进程单 `Environment` 限制，失败不毒化缓存、支持修正覆盖后重试，单次任务结束仍正常释放全部 `Session` 池，`cooking` 永不调用）；`default_task_runner` 在 Debug 与 Release 下均通过 `validate_task_models_match` 强制 1:1 匹配（`Cooking ↔ None`、`PondFishing ↔ Pond`、`CoastalFishing ↔ Coastal`）；`PondFishing` 加载 `inland_seg`（480×288）+ `fish_det`（640×384）+ `reticle_cls`（96×96），`CoastalFishing` 加载 `coastal_seg`（320×192）+ `fish_det`（640×384）+ `reticle_cls`（96×96），通过 `LoadedModel::run_nchw_f32_output` 提取真实张量 `TensorOutput { shape, data, elapsed }`，使用 `commit_from_memory` 避免 Windows 非 ASCII 路径问题，默认纯 CPU `intra_threads = 4, inter_threads = 1`；`petit-cli replay` 默认返回 `TaskModels::None`，开启 `--load-models` 时按需校验 DLL/模型并真实加载钓鱼模型池且禁止对 `cooking` 启用。 | `runtime/config.rs`（`BUNDLED_WIN_X64_ORT_REL_PATH`, `OrtDylibSource`, `AssetPaths::resolve_with_env_for_platform`, `discover_assets_base_dir`, `find_repo_root_ancestor`）<br>`vision/onnx_pool.rs`（`validate_ort_dylib_file`, `create_ort_environment`, `OrtPoolConfig`, `COASTAL_SEG_SPEC`, `TensorOutput`, `LoadedModel::run_nchw_f32_output`, `PondModelPool`, `CoastalModelPool`, `TaskModels`, `validate_pond_model_files`, `validate_coastal_model_files`）<br>`runtime/engine.rs`（`EngineBackend::validate_models_prestart`, `EngineBackend::load_models_for_task`, `load_task_models`, `default_task_runner`, `validate_task_models_match`, `ensure_cooking_has_no_models`）<br>`tasks/pond/mod.rs`（`PondFishingConfig`）<br>`tasks/coastal/mod.rs`（`CoastalFishingConfig`） |
| **5** | **强制右下角 UID 遮黑与全零审计**：所有落盘 PNG（诊断图、探针样张、`petit-cli record` 录制帧）严格遵循「先画叠加框、最后遮黑 `UID_MASK_REF_RECT`（`1120, 692, 160×28` @ 720p）并由 `verify_uid_mask_zeroed` 断言 0 非零字节」原则；720p 工作副本与 ROI 裁剪另提供 `mask_uid_in_720_bgr` / `mask_uid_in_720_crop` 供实机帧与录制帧在右下角重叠 HUD ROI 上一致打分；`DiagnosticWriter` 额外强制单文件名白名单、`petit_diag_` 前缀、`create_new(true)` 防符号链接覆盖与仅限自有前缀的滚动裁剪。 | `game/mod.rs`（`UID_MASK_REF_RECT`, `uid_mask_rect`, `mask_uid_bgr24`）<br>`vision/probe_metrics.rs`（`verify_uid_mask_zeroed`）<br>`vision/cv.rs`（`draw_rect_bgr`, `mask_uid_in_720_bgr`, `mask_uid_in_720_crop`）<br>`runtime/mod.rs`（`save_uid_masked_png`）<br>`runtime/diagnostics.rs`（`DiagnosticWriter`, `sanitize_diagnostic_filename`, `prune_owned_diagnostic_pngs`） |
| **6** | **单任务进程级互斥与原子启停状态机**：所有 `Engine::new()` 共享进程级 `RunLock`，第二路并发 `start()` 在 preflight 之前即以 `EngineError::TaskAlreadyRunning` 拒绝；启动顺序严格执行「无副作用前置校验（任务配置 + 模型文件 `validate_models_prestart`）→ 残留键释放 → 预检（16:9 / SDR / UIPI）→ 前台交接（5 s，不用 `AttachThreadInput`/Alt 技巧）→ 持锁前置 `arm` + 启动 `SafetyGuard`/`WgcFrameSource` → 按需加载模型 → 持 `lifecycle` 锁原子切换 `Preflight -> Running`」。 | `runtime/mod.rs`（`RunLock`, `OwnedRunGuard`, `StopSignal`, `StopReason`）<br>`runtime/engine.rs`（`Engine`, `process_run_lock`, `RunHandle`, `WinEngineBackend`） |

---

## 4. `Engine` 4 个全 `serde` 窄接口契约

`engine/src/runtime/engine.rs` 中的 `Engine` 对外只暴露 4 个完全可 `serde` 序列化/反序列化的控制面方法，供 `petit-cli`、Stage 3 NSH 桥接层以及未来可选的跨桌面本地遥控复用：

```rust
impl Engine {
    /// 启动单个任务，返回单调递增的 run_id；并发或预检失败返回可序列化的 EngineError。
    pub fn start(&self, task: TaskConfig) -> Result<u64, EngineError>;

    /// 触发当前运行立即停机、释放所有输入并等待该代工作线程安全退出（工作线程内调用不自死锁）。
    pub fn stop(&self);

    /// 获取当前可序列化的引擎生命周期快照（Idle / Preflight / Running / Stopping / Stopped）。
    pub fn status_snapshot(&self) -> EngineStatus;

    /// 从有界 LogRing 读取最近最多 limit 条结构化日志。
    pub fn recent_logs(&self, limit: usize) -> Vec<LogEntry>;
}
```

### 关键边界数据结构（均实现 `Serialize + Deserialize`）

- **入参**：`TaskConfig`（`Cooking(CookingConfig)` / `PondFishing(PondFishingConfig)` / `CoastalFishing(CoastalFishingConfig)`），配置源为 `AppConfig`（`petit-kit.json`，`pond` 与 `coastal` 均通过 `#[serde(default, deny_unknown_fields)]` 兼容旧配置并拒绝未知字段与全零停机护栏）与 `AssetPaths`（解析优先级 `CLI > 环境变量 > 默认相对路径`）。
- **错误**：`EngineError`（`#[serde(tag = "code", content = "detail", rename_all = "snake_case")]`，涵盖 `TaskAlreadyRunning`、`PreflightFailed`、`WindowUnavailable`、`WindowClosed`、`HdrUnsupported`、`InvalidAspectRatio`、`ModelLoad`、`Stopped`、`Platform`、`UnsupportedOs`、`Internal`）。
- **状态**：`EngineStatus { phase: EnginePhase, estop_vk: u32, freeze_threshold_ms: u64 }`，其中 `EnginePhase` 以 `#[serde(tag = "kind", rename_all = "snake_case")]` 编码 `idle` / `preflight` / `running` / `stopping` / `stopped`。
- **停机原因**：`StopReason`（`hotkey` / `focus_lost` / `frozen` / `geometry_changed` / `window_closed` / `device_lost` / `user_requested` / `completed` / `safety_stop { code, message }`（`Display`: `safety_stop({code}): {message}`，对应 `RuntimeError::SafetyStop`，工作线程会释放输入并记录 `tracing::warn!` 而非误报 `task_error`）/ `task_error` / `panic`）。工作线程收到 `RuntimeError::Stopped(_)` 时仅以已激活的权威 `StopSignal` 为准（无外部停机信号却返回 `Stopped` 按 `TaskError` 处理并紧急释放输入，防止伪造停机原因）。
- **日志**：`LogEntry { seq, timestamp_ms, level, message }`，通过 `LogRingLayer` 自动承接全局 `tracing` 事件并由 `LogRing`（默认容量 `DEFAULT_LOG_RING_CAPACITY = 512`）有界保留。

---

## 5. Stage 0 实机锁定参数

以下参数已于 2026-12-18 / 2026-12-19 在 **Windows + DesktopTwin 子会话** 实机通过全部 4 项客观探针并锁定（完整记录见 [stage0-probes.md](stage0-probes.md)）：

| 维度 | 实机锁定值 | 对应代码配置 / 实现 |
|---|---|---|
| 显示与几何 | 客户区固定 **16:9**（实机 `1920×1080`）、**125% DPI**、Per-Monitor DPI Awareness v2（PMv2） | `game::is_valid_16_9`（`ASPECT_16_9_TOLERANCE = 32`）、`win_display::enable_process_pmv2` / `ThreadDpiGuard` |
| 画面采集与色彩 | WGC 8-bit SDR（`B8G8R8A8UIntNormalized`），启动期 `DisplayConfig` HDR fail-fast（Win11 24H2 SDR ACM 模式 `active_color_mode == 1` 豁免不误判） | `win_wgc::WgcSdrCapturer`、`platform::crop::parse_advanced_color_info_2` |
| 冻帧阈值 | `freeze_threshold_ms = 1500`（Stage 0 探针实测前台/遮挡 ~32.4–32.7 fps 零重复帧，最小化归 0 fps 触发探针冻帧计数；生产运行下 `SafetyGuard` 的 5 ms 焦点监视在最小化时立即触发 `FocusLost`，无需等待 1500 ms，`1500 ms` 阈值是独立 `FreezeWatchdog` 对采集停帧或驱动卡死的兜底） | `runtime::config::DEFAULT_FREEZE_THRESHOLD_MS = 1500`、`platform::FreezeWatchdog`、`win_focus::SafetyGuard` |
| 输入精度与脉宽 | 像素中心归一化公式 `((px - origin) * 65536 + 32768) / span`（消除 `-1 px` 偏移）；按键/点击最小保持脉宽 **70 ms** | `platform::normalize_virtual_screen_coord`、`platform::MIN_KEY_PULSE_MS = 70` |
| 渲染管线延迟与因果屏障 | 观测到 ~90 ms 渲染管线延迟（~32 fps 下约 3 帧），动作后通过跳帧等待稳定画面 | `runtime::context::DEFAULT_ACTION_SKIP_FRAMES = 3`、`TaskContext::after_action_frame` |
| 权限与安全门禁 | 启动期检测当前进程与游戏进程 UAC 提权匹配（UIPI fail-fast）；直通 HAL 急停实测延迟 `F10` 131.9 μs / 失焦 393.1 μs，零卡键 | `win_display::check_uipi_for_window`、`win_focus::SafetyGuard`、`win_input::WinInputController` |
| 前台交接 | 仅用标准 `SetForegroundWindow` 并等待最多 5 s，禁止 `AttachThreadInput` 或 Alt 键 hack | `runtime::engine::FOREGROUND_WAIT_TIMEOUT = 5s`、`WinEngineBackend::ensure_foreground` |
| ONNX 推理后端 | 纯 CPU `ort`：**`intra_threads = 4, inter_threads = 1`**（巡逻组合 41.2 ms ≈ 24 Hz，游戏 0% 掉帧，免 DirectML 依赖） | `vision::onnx_pool::OrtPoolConfig::default()`、`tasks::pond::PondFishingConfig` |
| DesktopTwin UI 形态 | NSH Win32 / GPUI 宿主在 DesktopTwin 内均可正常渲染，首版直驻 DesktopTwin（`Engine` 窄接口保留远程扩展能力） | `app/` + `Engine` 4 个全 `serde` 窄接口 |

---

## 6. 无头 CLI 与离线回放闭环

`engine/src/bin/petit_cli.rs`（二进制 `petit-cli`）复用同一套 `Engine`、`AppConfig`、`AssetPaths`、`LogRingLayer` 与进程级急停钩子，提供 3 条工作流：

- `petit-cli run <cooking|pond|coastal>`：经 `Engine::new()` 走完整生产预检、采集、安全守卫与停机闭环，周期输出 `status_snapshot()` 与增量 `recent_logs()`，支持 Ctrl+C 优雅调用 `engine.stop()` 并打印最终 `StopReason`。`cooking` 支持 `--max-rounds <u32>`、`--max-quality <white|blue|purple|gold>` 与 `--no-auto-max-batch`；`pond` 支持 `--max-catches`、`--max-duration-min`、`--no-catch-timeout-min`、`--target-quality <all|gold-only|normal-only>`、`--patrol-mode <auto|white-line|water-edge>`、`--route-mode <loop|turnaround>` 与 `--aim-mode <predictive|direct>`（`coastal` 共享前 4 项钓鱼参数并拒绝池塘专属参数，任务专属参数跨任务传入一律 fail-closed 报错）；实机 `run` 自动将 `AssetPaths::calibration_path` 指向 `petit-kit.json` 同级的 `fishing_calibration.json`，离线 `replay` 保持 `None`（内存模式、零落盘）。启动期与运行期统一复用同一套退出码映射：`Completed` / `SafetyStop` / `UserRequested` / `Hotkey` / `FocusLost` 返回 `0`，`TaskError` / `Panic` / `Frozen` / `DeviceLost` / `WindowClosed` / `GeometryChanged` 返回非零。
- `petit-cli record`（仅 Windows）：使用 `WgcSdrCapturer` 按指定 `--fps` 与 `--duration` 录制样本帧到输出目录；每帧均经 `save_uid_masked_png` 强制遮黑右下角 UID 并校验全零，写出与 `ReplayFrameSource::from_dir()` 完全兼容的 `manifest.json`（`ReplayManifest` / `ReplayFrameEntry`）。
- `petit-cli replay --dir <path> --task <cooking|pond|coastal> [--load-models]`（跨平台）：通过 `ReplayFrameSource::from_dir_with_cancel` + `MockInputController` + `MockClock` + `Engine::with_backend` 离线回放录制目录，采用**基于帧处理进度的空闲/卡滞超时**（每完成一帧即刷新 30 s 单帧卡滞计时器，避免开启 `--load-models` 时较长录制在正常推进中误超时），并对每帧执行 `vision::cv::FrameView` 720p 归一化校验；`--load-models` 默认 `false`（免外部模型离线回放），为 `true` 时对 `pond` / `coastal` 经 `AssetPaths` 真实加载 `PondModelPool` / `CoastalModelPool` 并校验文件存在，对 `cooking` 直接报错拒绝加载 ONNX；`--task cooking` 加载 `CookingVision::from_templates_dir` 逐帧输出 `CookingFrameReport` JSONL 标注；`--task pond` / `--task coastal` 加载编译期内嵌 14 模板的 `FishingVisionBundle` 逐帧输出 `FishingFrameReport` JSONL 标注（含 HUD/持竿/咬钩/准星/红线/对话/体力状态，开启 `--load-models` 时同步执行真实 `TaskModels::Pond`/`TaskModels::Coastal` 推理并写入水面/白线/土壤/栈桥像素与鱼影/浮漂结果），随后输出回放帧数、最终状态快照与结构化日志。
  - **回放 JSONL 鱼影报告与任务上层筛选口径差异**：`petit-cli replay --load-models` 输出的 `fish_count` / `gold_fish_count` / `nearest_fish_xy` 为检测层原始结果（调用 `run_fish_det_with_lighting_norm`，采用 `FishDetOptions` 默认阈值 `conf_fish = 0.28` / `conf_gold = 0.35`、`y ∈ [65, 595]`、`max_water_dist_px = 28.0`、静态 HUD 遮罩与海钓 `pier_mask`，不含 `exclude_xy` 玩家精灵排除）；而实时任务上层筛选会额外施加业务约束——内陆池塘（`tasks::pond::target`）叠加 `TargetFishQuality`、玩家精灵排除椭圆、水域支撑窗、32 点 `bank_aware` 陆地阻挡射线、16:9 双岸透视射程与 TTL Skip Zone；海钓（`tasks::coastal::target` / `runner`）则将置信度提高至 `min_fish_confidence = 0.36`（`conf_gold = max(min_conf, 0.35)`）、收紧海面邻近距离至 `22.0 px`（`distance_transform_l2_3x3`）、限定 `y ∈ [115, 665]` 与 `dist_to_player <= 535 px`、叠加全带海面覆盖率护栏（`>= 0.04`）、玩家精灵排除椭圆、`wooden_pier` 排除、`TargetFishQuality`、TTL `CoastalSkipZoneTracker`，且在木栈桥绕行激活期直接抑制寻鱼与抛竿。

### Stage 1 自动做菜状态机安全策略（`tasks::cooking::run`）

- **零 ONNX、配置迁移与无副作用前置校验**：`default_task_runner` 在 Debug 与 Release 下均强制拒绝非 `TaskModels::None` 的已加载模型池；`CookingConfig` 反序列化显式拒绝废弃字段（`max_batches`、`block_high_quality_ingredients`）与未知字段，保留正常缺省兼容（`max_rounds` 默认 `DEFAULT_COOK_MAX_ROUNDS = 20`，`auto_max_batch` 默认 `true`）；`Engine::start` 在残留键释放、预检、前台交接和输入 `arm` 之前调用零后端副作用的 `validate_prestart`（加载并校验可选 `cook_bag_full.png`，失败或校验前后观测到外部取消时，first-writer-wins 确保 `start()` 返回值、`status_snapshot()` 与 CLI 退出码完全一致；即使取消信号与首次 `release_residual_inputs` 竞态交错，也仅发生纯松键安全动作而不触发任何按下或后续启动副作用），并将已校验的单个 `Arc<CookingVision>` 经 `TaskContext` 直接复用到 `default_task_runner`（零重复加载、消除 TOCTOU）。
- **开火前每轮自动拉满与双帧独立因果槽位校验**：单轮内共享 `round_expected_rows`（`±12 px` 容差），先通过当前帧（初检）槽位校验后再执行可选 `auto_max_batch` 调量（默认开启，最多 6 次动作：优先一次橙色滑块拖动快路径，拖不到头或无滑块时回退至 `+` 点击；每次动作后等待 `30 ms` → 光标停泊至 `+` 左侧 `84 px` → 等待剩余 `90 ms` → 抓取动作后新帧并优先检查 HQ 弹窗与 `开始烹饪` 按钮，且任意被 `PreEmitHook` 拦截的 `drag_left`/`click_left` 均进入统一 `cancel_hq_and_safety_stop` 安全停机）。凡数量实际发生上调（`actions_done > 0`），强制重置双帧计数并在保留 `round_expected_rows` 的前提下重新完整执行双帧 140 ms 独立因果槽位重检；第二帧严格经 `ctx.capture_fresh_after(frame1.captured_at + 140 ms)` 获取并复检 HQ 弹窗与 `开始烹饪` 按钮，点击时以最新第 2 确认帧作为 `source_frame` 并在点击后经 `ctx.move_ref(SAFE_CONTINUE_CLICK)` 停泊光标避免悬停干扰（`1.8 s` 无响应重试路径仅复跑双帧槽位校验，不再重复拉满）。任意槽位阻断均异步落盘 UID 涂黑诊断图（720p 槽位与按钮框换算至原始帧分辨率）并返回 `SafetyStop`。
- **高品质弹窗全阶段统一防线**：按压类专属 `PreEmitHook`（按 `frame.seq` 缓存检测）作为竞态缓解层：存在待确认许可时优先校验全部条件（`frame.seq` 匹配、未过期、`template_confirmed()`、目标坐标、单轮次数 `<= 2`），换帧或丢命中即阻断并重判；无待确认许可且弹窗可见时仅放行落点在 `取消` 容差区内的左键按下。启动、菜单、双帧复核与点击后全阶段统一开启结构兜底检测并通过同一取消入口处理：结构兜底一律严禁确认、点击 `取消` 并返回 `hq_structural_only_block`，双模板确认且档位不允许时取消返回 `hq_warning_modal`，`Purple`/`Gold` 最多确认 2 次（超次取消返回 `hq_confirm_no_response`）；点击后循环入口统一校验超时护栏并结合退避防止持续换帧绕过超时。
- **离开菜单确认、材料耗尽分离计数与背包满双层兜底**：需明确过场/奖励证据或连续 `>= 2` 帧按钮消失才确认离开菜单，防止单帧重绘闪烁误计轮次；`Insufficient` 与灰态不可用独立计数与计时避免交替误判；`max_rounds = 0`（一直做到材料不足）无论是否提供 `cook_bag_full.png` 均允许启动（直至材料耗尽正常 `Completed`、触发 `SafetyStop` 或手动停机）；加载 `cook_bag_full.png` 时除常规轮询外在启动清场与每轮每次发送 `[Esc]` 跳过前均强制复检当前帧 `BACKPACK_TOAST_ROI`（命中即返回 `SafetyStop("backpack_full")` 且本轮不计数）；未加载 `cook_bag_full.png` 时发出非阻断 `bag_full_template_missing` 提示/日志，运行期在连续 2 轮返回菜单既未见任何过场跳过/Stage 2（`Skip`/`Stage2`）也未见 Stage 3 奖励（`Reward`/`RewardFade`/`RewardClosing`）时触发安全停机（`consecutive_no_reward`），避免 Stage 2 高频点击一闪点掉奖励帧而误停健康做菜。

### Stage 2 共享钓鱼核心控制循环与标定持久化（`tasks::fishing::{calibration,guard,rod,cast,reel}`）

- **3D 锁指针阶段零 `MoveAbs` 铁律与动作后稳定因果帧屏障**：从鱼竿检测/复位/`Tab` 工具轮盘切竿（`ensure_fishing_rod_equipped` / `reset_active_rod` / `retract_cast_and_wait`）、俯视镜头归位（`pitch_to_top_down`）、直推快瞄甩竿（`flick_cast`）、等咬钩（`wait_for_bite`）、拉竿收线（`run_reel_loop`）到收获对话关闭（`dismiss_catch_dialogue`），全链路严禁发送 `MoveAbs`、`click_left`、`drag_left` 或 `MouseLeftDown(pt)`；所有镜头/轮盘/瞄准微调仅使用限幅相对位移 `TaskContext::move_rel`，所有持键/蓄力/收线与 3D 提竿仅使用 `with_key_held`、`with_mouse_left_held` 与 `set_held_inputs`（RAII 守卫确保 `Ok`/`Err`/`SafetyStop`/panic 全路径零残留按键）。所有带稳定等待的动作后复核均以 `action_done_at + settle` 锚定 `TaskContext::capture_fresh_after`，既排除动作前旧帧也排除稳定窗口结束前采集的未渲染过渡帧；`retract_cast_and_wait` 每次尝试（含首次）前均检查空闲 HUD 且在二次稳定复核中传播错误并拒绝重新活动态；`flick_cast` 取消在未确认落点上岸（`!on_red`）时等待水面收竿窗口（默认 `1050 ms`）并强制确认空闲 HUD 或成功收竿，失败显式报错不静默返回 `Cancelled`；单次鼠标位移经 `Option::take` 仅消费一次且在分类后复核超时与停机再决定是否提交标定。
- **标定原子持久化契约（用户决策 Q3，`tasks::fishing::calibration`）**：`FlickCalibration` 持久化版本化（`version = 1`）水平/垂直 `px_per_mickey` 增益、EMA 与置信状态（`Cold / Probing / Confirmed`），默认通过 `calibration_path_beside(config_path)` 落于 `AppConfig` 同级 `fishing_calibration.json`；`AdaptiveFlickTracker` 通过 `begin_attempt` / `commit` / `discard_attempt` 隔离单竿试探，仅在有效抛竿提交后经「同目录独占创建临时文件（`create_new(true)`，遇 `AlreadyExists` 自动换号且仅在独占创建成功后激活清理守卫）→ `sync_all` → 关闭句柄 → `fs::rename` 原子替换」写盘（兼容 Windows/Unix），损坏或越界 JSON 优雅降级为默认标定而不 panic；`CalibrationStoreMode::{ReadOnly, MemoryOnly}` 严格禁止离线回放与只读模式落盘。
- **Q5 45 ms 红线免 TTL 急停松手与零 OCR 收获对话结算（`tasks::fishing::reel`）**：`run_reel_loop` 在 `with_mouse_left_held` 内维护 `ReelBackgroundModel` + `RoundLineLock` 并逐帧调用 `FishingVision::detect_red_line`（默认 `DEFAULT_INITIAL_LIFT_MS = 0`，提竿首帧起即全量启用红线检测，且命中红线的帧严禁写入 `ReelBackgroundModel::observe_safe` 避免污染背景模型）；连续 `>= 2` 帧（约 `>= 45 ms`）命中红线张力预警时，立即调用 `TaskContext::set_held_inputs(&HeldInputs::empty(), &frame)` 走 PR-5a 原子纯释放路径，**显式免除 `MIN_KEY_PULSE_MS = 70` 脉宽下限与 `DEFAULT_INTENT_TTL = 250 ms` 帧龄限制**，并在纯释放返回后以 `ctx.now()` 锚定冷却起点，待红线消退确认且满足安全冷却（默认 `45 ms`）后恢复拉线；收获/图鉴/好感对话经零 OCR `DialogueDetector`（`Choice / Waiting / Teardrop / Typing`，兼顾 `[F]` 抑制）在步数与超时上限保护下通过 `LogicalKey::Interact` 安全关闭，仅在确认关闭（`Dismissed`）后计入收获统计，未关闭返回 `ReelOutcome::DialogueUnsettled`。
- **共享停机护栏、目标品质与按压专属 `PreEmitHook`（`tasks::fishing::guard`）**：`TargetFishQuality::{All, GoldOnly, NormalOnly}` 对接 `fish_det`（`PondFishingConfig` / `CoastalFishingConfig` 默认 `all` 并保持 `#[serde(default, deny_unknown_fields)]` 向后兼容）；`FishingStopGuard` 统一判定 `max_catches`、`max_duration_min`、`no_catch_timeout_min`（默认 5 分钟）与 `StaminaVision` 零 OCR 体力信号（默认启用零饥饿 `stop_on_zero_hunger = true` 与无体力图标 `stop_on_no_stamina_icon = true`，中上暗色提示条 `stop_on_center_toast_pill` 与空食物栏 `stop_on_empty_food_slot` 默认 `false` 供显式 opt-in，避免耕地+白线误触 → 命中时立即纯释放全部键鼠、可选落盘 UID 遮罩诊断图并返回 `StopReason::SafetyStop`），并可经 `with_pre_emit_guard` 挂载共享 `FishingPreEmitGuard`；所有钓鱼按压入口（切竿 / 撤竿 / 快瞄 / 等咬钩 / 收线 / 对话关闭）共享同一可消费 `StaminaAlertEvent` 上下文，捕获短暂体力告警时精确单次消费、落盘原始触发帧 UID 遮罩诊断图并输出统一 `SafetyStop`；对话推进许可（`DialogueDismissPermit`）按唯一 token 绑定单次按压的 `(frame_seq, DialogueKind)` 并在首次成功放行时原子消费（拒绝 `Waiting`、换帧、对话消失及同许可二次复用，嵌套互不干扰）。

### Stage 2 内陆池塘巡逻、预判快瞄与全链路状态机（`tasks::pond::{patrol,target,response,tracker,predictive,runner}`，PR-7a + PR-7b）

- **纯步行双模式巡逻与闭环/折返拓扑（用户决策 Q6，`tasks::pond::patrol`）**：`PondFishingConfig` 在保持 `#[serde(default, deny_unknown_fields)]` 兼容旧 JSON 的前提下扩展 `patrol_mode: PondPatrolMode::{Auto, WhiteLine, WaterEdge}`（默认 `Auto`）、`route_mode: PondRouteMode::{Loop, Turnaround}`（默认 `Loop`）与 `aim_mode: PondAimMode::{PredictiveFlick, DirectFlick}`（默认 `PredictiveFlick`）。`plan_white_line_patrol` 消费 PR-5c 的 `InlandSegResult`（耕地白线 + 土壤引导精修 + 神经种子门控）在 1/4 分辨率上执行前向 8 邻域测地 BFS Pure Pursuit，输出前瞻方位角、侧偏距与 `WASD` 8 方向步行控制量；当白线缺失（或显式选定 `WaterEdge`）时，`plan_water_edge_patrol` 利用 `vision::ops::distance_transform_l2_5x5` 提取距水面 `50 ± 16 px` 的岸边条带（拒绝跨水附着到对岸，并锁定巡逻水侧防止反向绕环）。`PondPatrolController` 结合纯 Rust `phase_correlate_hann` 地面位移检测实现失线扫视、卡滞恢复以及 `Turnaround` 端点/卡滞 180° 方向翻转；`walk_only_held_inputs` 强制过滤非 `WASD` 键，全链路 **零 `LShift` / 零冲刺**、**零 `MoveAbs`**。
- **16:9 双岸透视射程、`bank_aware` 陆地阻挡与 TTL Skip Zone（`tasks::pond::target`）**：`within_pond_cast_reach` 在 `1280×720` 参考坐标系下校验双岸高度透视射程弧（`origin_y ∈ {476, 536}`、`rx = 585`、`ry = 417`、`scale = 1 + dy / 1541`，拒绝非有限与越界坐标），并提供 `clamp_point_to_pond_cast_reach` 与 10 px 水域安全裕度裁剪 `safe_lead_in_water`；`filter_castable_pond_fishes_for_aim` / `is_ready_to_cast_pond_for_aim` 结合 `TargetFishQuality`、玩家精灵排除椭圆、水域支撑窗、32 点射线 `is_fish_separated_by_land_barrier` 与 `within_pond_cast_reach` 筛选可抛目标（超出射程时驱动接近或安全跳过，绝不盲抛）；`SkipZoneTracker` 对命中 `Red` 陆地、取消抛竿、空气墙受阻或脱钩超时的位置记录带 TTL 过期（默认 `8 s` / `14 s`，半径 `110 px`）的圆形冷却区并在步行时随画面位移平移。
- **纯 Rust 巡逻鱼速跟踪与会话响应增益模型（`tasks::pond::{tracker,response}`，PR-7b）**：`PondPatrolTracker` 在巡逻与接近阶段持续接收每帧鱼影与时间戳，通过纯 Rust 两级背景平移补偿（双独立岸边 `phase_correlate_hann` 共识 + 确定性 12 块平移 RANSAC，**零 SIFT / 零 OpenCV**）剥离相机/人物移动背景位移，以严格一对一门限关联维护世界/稳定水面坐标系鱼速 `(vx, vy)`、样本数与置信度，并在 `Patrol`/`Approach → Aim` 切换时通过 `handoff` / `PondMotionPredictor` 无缝交接速度与生存先验提前量；`PondResponseModel` 在纯内存会话内跟踪输入→准星响应延迟 `response_delay_s`（物理上下界 `[0.03 s, 0.65 s]`）、实线锁定容忍半径 `lock_margin_px` 及慢/快分包分段鼠标增益曲线（拒绝非有限值、反号与越界异常样本），与 PR-6 `AdaptiveFlickTracker` / `CalibrationStore` 协同并严格遵守 `ReadOnly` / `MemoryOnly` 零写盘契约。
- **默认 40 px 快松 `PredictiveFlickAimStrategy` 与单线程同步状态机（`tasks::pond::{predictive,runner}` & `runtime::engine`）**：`Engine::default_task_runner` 将 `(TaskConfig::PondFishing, TaskModels::Pond)` 接入 `tasks::pond::run_pond_fishing`（按 `cfg.aim_mode` 选择默认 `PredictiveFlickAimStrategy` 或回退 `DirectFlickAimStrategy`）。状态机严格沿 `PondPhase::{Patrol, Approach, Aim, WaitBite, Reel}` 迁移并共享**单一 `Arc<FishingPreEmitGuard>`**（注册到 `ctx` 并挂载于 `FishingStopGuard::with_pre_emit_guard`）：`PredictiveFlickAimStrategy` 在 RAII `with_mouse_left_held` 内融合交接鱼速、实时鱼影刷新与 `PondResponseModel` 延迟提前量计算预测落点 `(tx_pred, ty_pred)`，严格钳制在 `within_pond_cast_reach` 与水面安全范围内；一旦准星进入预测点 **40 px 快松容忍半径**（`POND_QUICK_RELEASE_TOLERANCE_PX = 40.0`）且分类 `Solid` 位于可达水面，立即松开左键抛竿；命中 `Red`/超距/超时时丢弃未确认工作标定与响应样本，执行因果后置帧核验与 fail-closed 撤竿；抛竿后通过 `CastEscapeContext` 同步至 `InlandPredictiveEscapeMonitor` 监测浮漂、波纹消退与鱼影游走早退撤竿，随后串联 `run_reel_loop`（Q5 45 ms 红线免 TTL 释放 + 零 OCR 对话结算）与反向步行归线，RAII 退出守卫确保任意终止路径零残留键鼠。

### Stage 2 海钓海岸线巡逻、统一木栈桥绕行、礁石侧绕、180° 折返与全链路接线（`tasks::coastal::{patrol,pier,target,runner}`，PR-8a + PR-8b，Stage 2 全量落地）

- **海侧判定、三个独立海面覆盖率阈值与 `contour_2d` 海岸线 Pure-Pursuit 巡逻（`tasks::coastal::patrol`）**：启动俯视归位（`pitch_to_top_down`）后以 `capture_fresh_after(pitch_done_at + settle, ...)` 锚定因果首帧，排除俯仰过程缓存帧干扰。海钓区分三个独立海面覆盖率阈值（均统计于巡逻带 `y ∈ [110, 600]`）：
  1. **半屏初始海侧识别 `0.04`**（`detect_ocean_side` / `COASTAL_MIN_OCEAN_COVERAGE`）：左/右半屏较大一侧海面占比 `>= 0.04` 才锁定 `OceanSide::{Left, Right}`，否则拒绝盲走并进入有界扫视恢复；
  2. **全带持续巡逻 `0.03`**（`plan_coastal_contour_2d` / `CoastalPatrolController` / `COASTAL_MIN_ACTIVE_OCEAN_RATIO`）：巡逻带全宽 `ocean_band_coverage >= 0.03` 维持活跃海岸线跟踪（木栈桥绕行激活并合入 `blocked_small` 时允许 `allow_without_ocean`）；
  3. **全带筛鱼与抛竿准备 `0.04`**（`filter_castable_coastal_fishes` / `is_ready_to_cast_coastal` / `COASTAL_FISH_MIN_OCEAN_COVERAGE`）：巡逻带全宽 `ocean_band_coverage >= 0.04` 才采信海钓鱼影并允许抛竿。
  `plan_coastal_contour_2d` 在 1/4 分辨率（`320×180`）上通过纯 Rust `distance_transform_l2_5x5` 提取距海面等距岸带（默认 `55 ± 16 px`），按距离场梯度切向定向执行有向测地 BFS Pure Pursuit，生成纯步行 `WASD`（Q6 零 `LShift`/冲刺）与有界相对偏航 `move_rel`（零 `MoveAbs`）控制量；距离场构造前通过可插拔 `CoastalContourObstaclePolicy` 接缝接入木栈桥绕行策略（保留 `NoOpPierBypassPolicy` 与 `run_coastal_fishing_with_policy` 便于对照测试）。
- **统一 `contour_2d` 木栈桥距离场绕行（用户决策 Q1 零 3-DOF SIFT，`tasks::coastal::pier`）**：`UnifiedPierBypassPolicy` 作为 `run_coastal_fishing` 与 `run_coastal_fishing_with_backend` 的默认策略（受 `CoastalFishingConfig::pier_bypass_enabled` 控制，默认 `true`，保持 `#[serde(default, deny_unknown_fields)]` 兼容旧 JSON）。策略先对 `coastal_seg` class 2 `wooden_pier` 掩码在**全分辨率**执行 8-CC 连通域筛选（剔除低于 `max(4000, min_component_small_cells * cell_area_full)` 的噪点且无原始噪点回退，避免 4× 下采样丢失未对齐边界），并对每个独立连通域分别执行 `fishing::ai::analyze_pier_obstacle` 与 `pier_bottom_y` / `pier_top_y` 几何门控（防止跨桥拼接绕过门控）；再以 **2 帧防抖状态机**（进入需连续 `>= 2` 帧有单个连通域满足 `triggers_bypass` 且通过 `pier_bottom_y >= 200 px` / `pier_top_y <= 430 px` 阻挡带门控，拒绝视野顶部远桥或身后桥误触；退出需连续 `>= 2` 帧无阻挡或已完全过身，单帧漏检时保持缓存 1/4 分辨率栈桥掩码防轮廓回弹撞桥）与 **`pier_bottom_y` 滞回（`200 / 170 px`）** 管理激活态；激活期间**仅将通过门控的阻挡连通域保守投影至 1/4 分辨率（`320×180`）→ 按桥墩/栏杆净空执行轻量椭圆安全膨胀（默认 `24 px`）→ 逻辑 OR 合并入 `blocked_small`**，由同一 `distance_transform_l2_5x5` 自然生成向内陆弯曲绕桥后回岸的等距轮廓（内陆开放绕行时不误判 `at_coast_end`，内陆同被悬崖封死时正常回退侧绕/折返）；绕行激活期间抑制 `Approach`/`Aim` 杜绝桥边误抛，且 `Turnaround` 锁定后自动调用 `policy.reset()` 清零瞬态防抖状态。
- **方向投影礁石侧绕与分段预算裁剪 180° 悬崖折返（`CoastalPhase::{Sidestep, Turnaround}`）**：巡逻及接近移动后均经纯 Rust `phase_correlate_hann`（优先采样背海陆地 ROI 抑制海浪反光干扰）计算画面位移并由 `evaluate_walk_progress` 沿预期运动方向投影区分 `Unmeasurable`（`None`，打破连续卡滞计数且不误判停滞）、`Stalled`（停滞或顶墙侧滑）与 `Progressed`；连续受阻时进入 `CoastalPhase::Sidestep` 执行有步数上限与最小海面占比护栏的 Walk-Only 向陆地侧绕 + 前移探测（前探严格区分真实 `Stalled` 确认受阻与低纹理 `Unmeasurable`：仅在确认 `Stalled` 或海面占比跌破护栏时升级 180° 折返，纯低纹理无法测量则在有界步数结束后回退继续巡逻而不盲目掉头），侧绕确认受阻、遇悬崖/海岸尽头或持续丢海时升级至 `CoastalPhase::Turnaround`，以末步按剩余预算严格裁剪的分段 `move_rel` 执行可急停 180° 转向，每段确认严格使用 `capture_fresh_after(move_done_at + settle)` 因果帧，**仅在视觉锁定反向海岸线且确认对侧 `OceanSide` 后才提交海侧翻转与折返计数并重置栈桥策略状态**（预算耗尽未锁定绝不虚报翻转）。
- **海钓鱼影筛选、`wooden_pier` 排除、Skip Zone 与实时追踪 `flick_cast` 同步状态机（`tasks::coastal::{target,runner}`、`runtime::engine`、`petit-cli`）**：`filter_castable_coastal_fishes` 结合 `TargetFishQuality`、默认置信度 `0.36`、最小海面覆盖率护栏、玩家/HUD 排除、`distance_transform_l2_3x3` 海面邻近距离 `<= 22 px` 与 **`wooden_pier`（class 2）掩码排除**筛选可抛鱼影；`CoastalSkipZoneTracker` 在巡逻、过桥、侧绕、接近、返回每步均基于因果后置帧位移同步平移，接近预算耗尽后无条件复核 `is_ready_to_cast_coastal`，返回海岸线仅在真实附着海岸轮廓（`is_plan_on_coastal_route`）上提前结束。`Engine::default_task_runner` 已将 `(TaskConfig::CoastalFishing, TaskModels::Coastal)` 正式接入 `tasks::coastal::run_coastal_fishing`（可注入 `CoastalAiBackend` / `OnnxCoastalAiBackend`），`petit-cli run coastal` 支持 `--max-catches`、`--max-duration-min`、`--no-catch-timeout-min`、`--target-quality`，拒绝池塘专属参数并保留 `try_with_config_path` 防覆盖校验与无界运行 fail-closed 检查；状态机共享单一 `Arc<FishingPreEmitGuard>`，瞄准抛竿通过 `flick_cast_with_provider` 接入每帧 `coastal_seg` + 屏蔽光圈中心的 `fish_det` 实时海鱼追踪、纯 Rust `HalfGrayScene` 镜头平移补偿、白圈环连续性 + `0.72` `Solid` 锁定门槛以及岸侧 5 步拉回（`cancel_pull_dx = ocean_side.inland_sign() * 240`），串联 `wait_for_bite`、Q5 45 ms 红线免 TTL 收线、零 OCR 对话结算、fail-closed 撤竿/复位校验与 RAII 退出全释放守卫；180° 掉头采用 `COASTAL_TURNAROUND_MAX_DX = 6000` 并向原海侧（`side.seaward_sign()`）扫转跨过开阔海面直至对侧海岸锁定。

---

## 7. Stage 3 NSH 原生桥接层与线程模型

Stage 3 在 `app/ext/petit-native/` 落地独立的 NSH 0.10.0 `nshm` 原生桥接 crate（`petit-native`，完整契约见 [specs/stage3-bridge.md](specs/stage3-bridge.md)），在不向 `engine/` 泄漏任何 NSH 依赖、不破坏 `Engine` 4 个全 `serde` 窄接口的前提下，将 `petit-engine` 安全接入极薄 TSX 桌面壳：

- **独立 Workspace 与零 UI 耦合**：`app/ext/petit-native/Cargo.toml` 保留独立 `[workspace]`，仅依赖 `nsh-core = "0.10.0"` 与 `petit-engine`（**不依赖 `nsh-base`**），且显式关闭 `tracing-subscriber` 的 `tracing-log` 默认 feature，避免与 NSH 宿主的 `log::set_logger` 冲突；根 `Cargo.toml` 将 `ort` 精确锁定为 `"=2.0.0-rc.15"` 保障两个 workspace 的锁文件解析一致。
- **跨代共享 `LogRing` 与进程级互斥**：`Engine::new_with_log_ring` 复用共享 `process_run_lock()` 与进程级唯一 `OnceLock` `LogRing`（若宿主已注册全局 tracing subscriber 导致 `try_init()` 失败，显式写入 `WARN` 日志并在 `statusSnapshot()` 暴露 `tracing_degraded: true`），使空闲态配置保存重建 `Engine` 后日志 `seq` 连续不断流，并通过 `LogRing::since_with_latest` 支持增量日志拉取（`logsAfter`）；`AppConfig::load_or_default()` 仅在 `ErrorKind::NotFound` 时回退默认配置，`AppConfig::save()` 采用同目录 `create_new(true)` 独占临时文件 → `sync_all` → 关闭句柄 → `fs::rename`（Windows 瞬态 `PermissionDenied` 最多 5 次尝试 / 4 次 15 ms 退避）原子替换。
- **线程与锁模型**：
  - **NSH Core 线程**：仅执行极轻量的同步调用（`statusSnapshot`、`loadConfig`、`logsAfter`、`recentLogs`、`saveConfig`、`resetConfig`、`ensureDiagnosticsDir`）以及退出钩子专用的 `stopSync()`（单 100 ms deadline + 按后端隔离的无锁急停释放 + `Engine::stop_run_with_outcome_until`，返回结构化 `EngineStopOutcome` 确保在 NSH `Application.on("quit")` 200 ms 预算内返回）。
  - **`nsh_core::blocking` 线程池**：承接所有可能阻塞或访问磁盘的异步操作（`startTask`、`stopTask`、`refreshReadiness`、`validateTask`），在释放 `BridgeState` 互斥锁后执行 `Engine::start_with_stop_signal` / `Engine::stop_run_with_outcome_until`（3 s 有界 deadline）或只读文件系统探测，绝不阻塞 UI 渲染与状态轮询。
  - **状态机与 `wedged` 保护**：`BridgeState` 串行化启动态与配置修改（`starting || wedged || phase ∉ {Idle, Stopped}` 一律拒绝并返回 `engine_busy` / `engine_wedged`）；活跃运行在 `stopTask` / `stopSync` 超时后未停机即置 `wedged = true` 并 fail-closed，防止在失控工作线程存活时重建或覆盖引擎。
- **极薄 TSX 桌面控制面板（`app/src/`）**：
  - `app/App.tsx` 为挂载入口，`app/src/PetitApp.tsx` 承接桌面 `<Window>`（`760×620`、`minSize 640×520`，禁止 `alwaysOnTop` 浮窗）、`Application` 单实例前置与安全退出钩子、250 ms 状态/增量日志轮询与防乱序异步请求状态机；`app/src/types.ts` 与 `app/src/bridge.ts` 提供与契约 1:1 对齐的 DTO 类型、安全 `parseEnvelope` 与可注入 `BridgeClient`（零引擎业务规则重复，所有启动前阻断项与就绪度均由 Rust `validateTask` / `refreshReadiness` 返回）。
  - `app/src/components/` 拆分为固定顶部 `ControlHeader`（真实运行态圆点、计时、`MOCK` 后端标识与单一主操作按钮）、按需 `AlertBanner`（`wedged` 不可关闭提示、损坏配置恢复、`SafetyStop`/异常错误横幅，正常停止 `Completed`/`UserRequested`/`Hotkey`/`FocusLost` 不弹错）、4 个功能页签（`CookingTab` / `PondTab` / `CoastalTab` / `SettingsTab`）以及底部固定高度 `LogPanel`（级别过滤、剪贴板复制与 UI 游标清空视图）。
- **编译隔离离线 Mock 与单实例**：`src/mock.rs` 严格受 `#[cfg(any(test, debug_assertions, feature = "mock"))]` 编译隔离，生产 Release 构建完全不含 Mock 逻辑且不向 JS 暴露 Mock 开关；`app/nsh.json` 开启 `"singleInstance": true`（仅防 GUI 多开，仍禁止同时与 `petit-cli run` 并发操控游戏窗口）。

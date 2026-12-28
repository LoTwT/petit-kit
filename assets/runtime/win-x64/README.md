# 内置 ONNX Runtime（Windows x64 纯 CPU，v1.24.4）

本目录随仓锁定并内置 Microsoft 官方发布的纯 CPU Windows x64 ONNX Runtime 动态库及对应许可证文件，使 `petit-kit`（桌面控制面板、`petit-cli`、`petit-probe`）在 Windows x64 下克隆或解压便携包后开箱即用，无需手动下载或配置 `PETIT_ORT_DYLIB`。

## 来源与完整性校验

- **官方版本**：`v1.24.4`（Microsoft ONNX Runtime Windows x64 纯 CPU 发行版）
- **官方 Release 下载 URL**：`https://github.com/microsoft/onnxruntime/releases/download/v1.24.4/onnxruntime-win-x64-1.24.4.zip`
- **官方 ZIP 文件大小**：`74,442,783 B`（70.99 MiB）
- **官方 ZIP SHA-256**：`d2319fddfb6ea4db99ccc4b60c85c517bcd855721f5daa6a06d40d7cb2ee2357`

### 提取并锁定的文件清单

| 文件名 | 大小 | SHA-256 |
|---|---|---|
| `onnxruntime.dll` | `14,203,464 B`（13.55 MiB） | `b95efb2113b603bbbf3f191061c5516a871ed546893c820e4f3b7b6c358dbf2a` |
| `onnxruntime_providers_shared.dll` | `22,088 B`（21.6 KiB） | `f2540b89707b47895c2a732bfd04e34a695c580d22301ef44c0f01f09b001673` |
| `LICENSE` | `1,094 B`（1.1 KiB） | `c250d6278f0b47a6439fb7592b08b58a55eb9f535aa49a1db63211c3f982b674` |
| `ThirdPartyNotices.txt` | `331,175 B`（323.4 KiB） | `fb0af774b4d7cffc5b9d046f2aaeade2f37df2f80abf8033c95dfffcc77a8866` |

## 版本锁定原因与兼容说明

1. **避免系统旧版 DLL 冲突**：Windows `System32` 可能预装不兼容的旧版 `onnxruntime.dll`（如 `1.10.0`），若依赖系统默认搜索路径会导致运行时初始化失败。随仓内置官方 `1.24.4` 并在加载前通过 `LoadLibraryExW(..., LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS)` 限定搜索目录，彻底隔离系统旧版 DLL。
2. **保持 `ort` C API 向后兼容**：根 `Cargo.toml` 继续锁定 `ort = "=2.0.0-rc.15"` 与 `load-dynamic` + `api-19`（不升级至 `api-24`），既可无缝运行内置的 `1.24.4` 动态库，又完全兼容用户通过 `--ort-dylib` / `PETIT_ORT_DYLIB` / `ORT_DYLIB_PATH` 覆盖的自定义 DLL（例如 `1.19.2` 及以上版本）。
3. **纯 CPU 锁定**：Stage 0 实机探针已确认纯 CPU `intra_threads = 4, inter_threads = 1` 满足巡逻推理性能与游戏 0% 掉帧目标，因此仅内置体积精简的纯 CPU 运行时（不引入 DirectML/CUDA 依赖）；自动做菜（`cooking`）严格零加载 ONNX。
4. **仓库卫生**：`.gitignore` 默认忽略 `assets/runtime/**/*`，仅白名单放行本目录与上述 4 个官方文件及本 `README.md`，防止 `.pdb`、`.lib` 或其他杂项 DLL 误入仓库。
5. **运行环境前置**：官方预编译二进制依赖 Microsoft Visual C++ Redistributable x64（`https://aka.ms/vc14/vc_redist.x64.exe`）；引擎初始化时已显式通过 `.with_telemetry(false)` 关闭 Windows ETW 遥测。

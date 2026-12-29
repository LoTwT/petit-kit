# 钓鱼共享视觉模板（16:9 / 1280×720）

本目录包含 `petit-engine` Stage 2 共享钓鱼视觉层使用的 16 张核心模板，原始资产均来源于 `MaaPetit`（`resource/image/{fishing,dialogue,exploration}/`），已在编译期通过 `include_bytes!` 内嵌至 `engine/src/tasks/fishing/vision.rs`（零外部文件依赖、零 OCR）。

## 钓鱼核心模板（6 张，来源 `MaaPetit/resource/image/fishing/`）

1. `bite_icon.png` — 金色上钩提示图标，多尺度检测咬钩（21×22 RGBA）
2. `cast_bobber_hit.png` — 抛竿落点实心/命中态浮漂模板（30×36 Gray）
3. `cast_bobber_miss.png` — 抛竿落点虚线/未命中态浮漂模板（30×36 Gray）
4. `rod_action_icon.png` — 右下角白色钓竿动作剪影，检测空闲持竿与激活抛竿态（43×55 Gray）
5. `tool_tab.png` — 右下角 `[Tab]` 工具栏空闲标识（40×29 RGB）
6. `wheel_rod_icon.png` — `Tab` 轮盘内钓竿槽位暗色剪影（40×41 Gray）

## 零 OCR 对话结算模板（5 张，来源 `MaaPetit/resource/image/dialogue/` 与 `exploration/`）

7. `bubble_quote.png` — 对话气泡右上角 `”` 水印，含 Alpha 透明掩码（28×19 RGBA）
8. `continue_cream.png` — 对话气泡底部奶油色继续水滴箭头，含 Alpha 透明掩码（22×15 RGBA）
9. `continue_gold.png` — 对话气泡底部金色继续水滴箭头，含 Alpha 透明掩码（22×15 RGBA）
10. `continue_dots.png` — 对话气泡底部三点等待波纹 `○ ○ ○`，含 Alpha 透明掩码（46×16 RGBA）
11. `interact_f.png` — 大世界 `[F]` 交互键帽，用于在对话关闭过渡帧抑制误判（17×14 RGB）

## 零 OCR 体力监控与自动吃食物模板（5 张，来源 `MaaPetit/resource/image/exploration/`）

12. `food_no_stamina.png` — 顶部中央深色胶囊提示“没有力气”文字灰度模板（66×24 Gray）
13. `food_zero_mask.png` — 右下角体力/饥饿归零亮橙空心 `0` 字形掩码模板（15×20 Gray）
14. `food_empty.png` — 快捷食物槽未配置时的刀叉占位图标（33×30 RGB）
15. `food_z_key.png` — 右下角快捷便携食物 `[Z]` 键帽标识，用于在判定空槽或按 `Z` 进食前强制校验食物 HUD 可见（23×19 RGB）
16. `food_ui_blocked.png` — 顶部中央深色胶囊提示“当前状态无法打开界面”文字灰度模板，用于识别当前状态拒绝进食阻挡（182×27 Gray）

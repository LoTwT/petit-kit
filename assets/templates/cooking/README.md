# 自动做菜视觉模板（16:9 / 1280×720 中文）

本目录包含 `petit-engine` 自动做菜视觉层使用的 10 张中文核心模板，原始资产均来源于 `MaaPetit`（`resource/image/cooking/`），已在编译期通过 `include_bytes!` 内嵌至 `engine/src/tasks/cooking/vision.rs`：

1. `cook_start_btn.png` — 常规 `开始烹饪` 按钮（180×42）
2. `cook_start_btn_hq.png` — 含高品质食材态 `开始烹饪` 按钮（180×42）
3. `cook_insufficient_btn.png` — `食材不足` 禁用按钮（180×42）
4. `cook_explore_btn.png` — `探索菜肴` 按钮（180×42）
5. `cook_hq_title.png` — 高品质确认弹窗标题（364×32）
6. `cook_hq_cancel.png` — 高品质确认弹窗 `取消` 按钮（198×40）
7. `cook_skip_esc.png` — 右上角 `[Esc]` 按键徽标，含 Alpha 透明掩码（38×20）
8. `cook_skip_icon.png` — 右上角 `⏭` 跳过图标，含 Alpha 透明掩码（22×21）
9. `cook_reward_title.png` — `获得物品` 金色标题横幅（80×29）
10. `cook_reward_continue.png` — `点击屏幕继续` 底部提示（102×21）

## 可选文件系统模板槽位：`cook_bag_full.png`

- 默认仓库不包含 `cook_bag_full.png`；运行时调用 `CookingVision::from_templates_dir(&templates_dir)` 会尝试从 `<templates_dir>/cooking/cook_bag_full.png` 加载该可选模板（文件或目录不存在时返回 `None`，不阻塞启动）。
- 如需启用背包已满提示检测，请从 **1280×720 归一化（16:9）** 画面中的 `BACKPACK_TOAST_ROI = (365, 115, 550, 135)` 区域内精确裁剪中文背包已满提示条（仅保留提示文字/核心条带，尺寸不得超过 `550×135`）并保存为 `cook_bag_full.png`。

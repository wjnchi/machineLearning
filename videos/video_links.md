# 代表性评测视频清单（B 类：4 段并排对照视频）

所有视频均直接来自 B 类正式评测（`configs/eval_config_b.json` / `configs/eval_config4.json`，5 Hz 录制），左右分屏分别展示同一环境初始状态与模型 seed（42）下 **Base（左）** 与 **Final LoRA（右）** 的闭环执行全过程，并覆盖不同任务及失败样例。

| 编号 | 文件路径 | 任务 | env_seed | Base 结果 | Final 结果 | 样例类型与核心观察 |
|---:|---|---|---:|---|---|---|
| 1 | [`T1_compare_seed1100_baseFAIL_finalOK.mp4`](T1_compare_seed1100_baseFAIL_finalOK.mp4) | T1 `widowx_spoon_on_towel` | 1100 | 失败（60 步） | **成功（34 步）** | **提升样例**：Base 全程停留在毛巾与勺子之间的半空反复空抓；Final 快速移至勺柄上方，初次微偏后于第 11 步张开纠偏、第 18 步稳妥抓取并于第 34 步放到毛巾中央。 |
| 2 | [`T1_compare_seed1101_baseFAIL_finalFAIL.mp4`](T1_compare_seed1101_baseFAIL_finalFAIL.mp4) | T1 `widowx_spoon_on_towel` | 1101 | 失败（60 步） | **失败（60 步）** | **失败样例**：勺子呈横向平放姿态，两模型夹爪偏航角均未与细长勺柄垂直对齐，多次在勺身两侧闭合抓空或仅轻推滑动，最终超时失败。 |
| 3 | [`T1_compare_seed1102_baseFAIL_finalOK.mp4`](T1_compare_seed1102_baseFAIL_finalOK.mp4) | T1 `widowx_spoon_on_towel` | 1102 | 失败（60 步） | **成功（28 步）** | **提升样例**：Base 尝试抓取后未成功抬起并超时；Final 第 16 步一次闭合抓取成功，28 步高效完成放置。 |
| 4 | [`T2_compare_seed2100_baseOK_finalOK.mp4`](T2_compare_seed2100_baseOK_finalOK.mp4) | T2 `widowx_put_eggplant_in_basket` | 2100 | 成功（25 步） | **成功（25 步）** | **稳定保持样例**：两模型轨迹几乎重合（第 12–13 步抓取紫色茄子，第 24 步在黄色篮上方张开落篮，均 25 步完成），说明 LoRA 微调未引起原有优势任务的遗忘退化。 |

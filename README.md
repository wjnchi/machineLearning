# SpatialVLA-4B-Bridge 轻量微调与 SimplerEnv WidowX 闭环评测（B 类：工程实践型）

本项目面向机器学习课程期末大作业 **B 类（工程实践型）**，基于公开视觉-语言-动作模型 **SpatialVLA-4B-Bridge** 与 **BridgeData V2** 真实机器人数据，完整实现「数据筛选与归一化对齐 → LoRA 轻量微调 → 独立进程加载验证 → SimplerEnv WidowX 闭环评测 → Base/Final 对比与案例分析」全流程。

---

## 1. 核心结果速览（B 类必做评测）

评测协议锁定于 [`configs/eval_config_b.json`](configs/eval_config_b.json)（原始完整四任务配置见 [`configs/eval_config4.json`](configs/eval_config4.json)），Base 与 Final 在**两个独立进程**中加载，采用相同环境初始状态（T1 seeds `1100–1109`，T2 seeds `2100–2109`）、模型 seed `42`、5 Hz 控制频率、最大 60 步、环境原生 `info['success']` 判定。

| 模型 | 训练模块 | T1 (`widowx_spoon_on_towel`) | T2 (`widowx_put_eggplant_in_basket`) | **B-SimplerScore** | 相比 Base 变化 |
|---|---|---:|---:|---:|---:|
| **Base** | 未进行本次微调（冻结原权重） | 2/10 (20.0%) | 10/10 (100.0%) | **60.0%** | — |
| **Final** | LoRA（Gemma2 线性层，`r=16, α=32`，23.75M 参数 / 0.586%） | **6/10 (60.0%)** | **10/10 (100.0%)** | **80.0%** | **+20.0 pp** |
| **变化** | — | **+4 (+40.0 pp)** | **0 (0.0 pp)** | **+20.0 pp** | — |

- 汇总表：[`results.csv`](results.csv)
- B 类必做 40 条逐 episode 完整明细：[`episodes.csv`](episodes.csv)
- 拓展大样本验证（同一 Final checkpoint 在独立 30 回合 × 4 任务配置 [`configs/eval_config_30.json`](configs/eval_config_30.json) 下的 240 回合评测）：Base 55/120 (45.8%) → Final 74/120 (61.7%)，+15.8 pp（合并 Fisher 精确检验 `p = 0.0196`，T1 7/30 → 18/30 `p = 0.0082`），明细见 [`results_extended/`](results_extended/)。

---

## 2. 基础模型与 WidowX 训练依据

| 项目 | 说明 |
|---|---|
| 模型名称 | `IPEC-COMMUNITY/spatialvla-4b-224-sft-bridge` |
| Checkpoint Revision | `cfb5ff76f7545d07c134f33810d8bf4070b5d517` |
| 模型主页 | https://huggingface.co/IPEC-COMMUNITY/spatialvla-4b-224-sft-bridge |
| 论文与官方仓库 | [SpatialVLA (arXiv:2501.15830)](https://arxiv.org/abs/2501.15830) · [SpatialVLA/SpatialVLA](https://github.com/SpatialVLA/SpatialVLA) · [DelinQu/SimplerEnv-OpenVLA](https://github.com/DelinQu/SimplerEnv-OpenVLA) |
| **WidowX 训练依据** | 1) 模型卡明确声明该权重由 `spatialvla-4b-224-pt` 在 **BridgeData V2**（真实 WidowX 250 机器人数据）上微调得到；<br>2) `processor_config.json` 内置 `statistics['bridge_orig/1.0.0']`（60,064 条 WidowX 轨迹、2,135,463 帧动作统计量）；<br>3) 模型仓库附带 `simplerenv.md` 官方 SimplerEnv WidowX 评测结果表。 |
| 动作接口适配 | 7 维末端增量 `[dx, dy, dz (m), roll, pitch, yaw (rad), gripper]`；预测 4 步动作块经 `ActionEnsembler`（`temp=-0.8`）融合，欧拉角通过 `euler2axangle` 转为轴角，夹爪由 `[0, 1]`（1=张开）映射为 `{-1.0, +1.0}`（`2 * (open_gripper > 0.5) - 1`）。 |

---

## 3. 数据来源、处理与划分

- **数据集**：`IPEC-COMMUNITY/bridge_orig_lerobot`（BridgeData V2 的 LeRobot v2.0 转换，revision `0af471b288fa12ffc155360778ceb8e21585235f`），原始 BridgeData V2 许可为 **CC BY 4.0**。
- **数据量与筛选**：通过 [`scripts/select_bridge_subset.py`](scripts/select_bridge_subset.py)（`--seed 20261024`，轨迹长度 20–200 帧，单条指令上限 6 条）按任务语义分层筛选 **400 条完整轨迹**（T1/T2/T3/T4 各 100 条，共 **14,633 帧**），完整清单见 [`configs/bridge_subset_manifest.json`](configs/bridge_subset_manifest.json)。
- **相机与字段映射**：统一读取 `observation.images.image_0`（256×256 RGB 第三人称视角，与 SimplerEnv 一致；`image_1/2/3` 存在约半数空流故舍弃），`tasks[0]` → 语言指令，`action` (7 维) → 监督动作目标。
- **归一化**：严格复用模型自带 `processor.statistics['bridge_orig/1.0.0']` 的 `q01/q99/mask`（前 6 维线性映射至 `[-1, 1]`，第 7 维夹爪 `mask=False` 保持 `{0, 1}`）。全量 14,633 帧实测统计量与参考统计量高度一致（平移 std `[0.0088, 0.0129, 0.0131]` vs `[0.0098, 0.0137, 0.0127]`，夹爪均值 `0.553` vs `0.576`）。
- **划分方法**：按**完整轨迹**随机划分 90% 训练 / 10% 验证（360 条训练 / 40 条验证；13,242 训练帧 / 1,391 验证帧），避免同一轨迹相邻帧泄露。
- **单样本展示**：见 [`figures/fig1_sample_format.png`](figures/fig1_sample_format.png)（由 [`scripts/show_sample.py`](scripts/show_sample.py) 生成）。

---

## 4. 轻量微调与 Final Checkpoint 选择规则

- **训练模块**：PEFT LoRA，注入 Gemma2 语言主干全部 7 种线性层（`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`），其余视觉编码器与主干参数完全冻结。
- **超参数与参数量**：`r = 16`，`lora_alpha = 32`，`lora_dropout = 0.05`，可训练参数 **23,752,704 / 4,051,607,435 (0.586%)**；优化器 `AdamW`（`lr = 1e-4`, `weight_decay = 0`, `grad_clip = 1.0`），`effective_batch = 8`（`bs=1 × grad_accum=8`），`bf16` 自动混合精度，固定训练 **2,000 个优化步**。
- **算力与日志**：单张 NVIDIA RTX PRO 6000 Blackwell（MIG `2g.48gb` 切片），峰值显存 **10.78 GB**，耗时 **3,827.8 s（63.8 分钟）**；前 20 步平均 train loss `0.6895` → 末 20 步平均 `0.0733`，验证 loss `0.0708`。完整记录见 [`train_log.txt`](train_log.txt)、[`logs/train_summary.json`](logs/train_summary.json) 及 [`figures/fig2_train_curve.png`](figures/fig2_train_curve.png)。
- **Final Checkpoint 选择规则（预注册）**：在正式评测开始前约定**固定取第 2,000 步保存的 LoRA 权重作为 Final**，严禁使用任何正式评测结果挑选 checkpoint 或调整超参。

---

## 5. Checkpoint 下载与独立加载方法

详见 [`checkpoint_link.txt`](checkpoint_link.txt)。轻量 LoRA 归档包 `final_checkpoint_lora_b.tar.gz`（83.87 MB）需配合基础模型 `IPEC-COMMUNITY/spatialvla-4b-224-sft-bridge`（revision `cfb5ff76f7545d07c134f33810d8bf4070b5d517`）加载：

```python
import torch
from transformers import AutoModel, AutoProcessor
from peft import PeftModel

BASE_MODEL = "IPEC-COMMUNITY/spatialvla-4b-224-sft-bridge"
REVISION = "cfb5ff76f7545d07c134f33810d8bf4070b5d517"
ADAPTER_DIR = "./final_checkpoint_lora_b"

processor = AutoProcessor.from_pretrained(BASE_MODEL, revision=REVISION, trust_remote_code=True)
base_model = AutoModel.from_pretrained(
    BASE_MODEL, revision=REVISION, torch_dtype=torch.bfloat16, trust_remote_code=True
).eval().cuda()
final_model = PeftModel.from_pretrained(base_model, ADAPTER_DIR).eval()
```

独立加载与动作差分验证命令：
```bash
python scripts/verify_adapter.py \
  --model <base_model_path_or_hf_id> \
  --adapter ./final_checkpoint_lora_b \
  --image <sample_frame.png> \
  --instruction "put the spoon on the towel" \
  --out logs/lora_final4_verify.json
```

---

## 6. 环境安装与复现步骤

### 6.1 依赖与仿真环境
- Python `3.10.22`、`torch 2.7.1+cu128`（Blackwell `sm_120` 所需）、`transformers 4.47.0`、`peft 0.15.2`、`numpy 1.24.4`、`sapien 2.2.2`
- SimplerEnv 仓库：`DelinQu/SimplerEnv-OpenVLA` @ `ccfe3809766839a2fcfb7a3d3c9abff585189188`（子模块 `ManiSkill2_real2sim` @ `cd45dd27dc6bb26d048cb6570cdab4e3f935cc37`）
- 完整依赖见 [`requirements.txt`](requirements.txt) 与 [`environment.yml`](environment.yml)

```bash
# 1. 创建环境并安装依赖
conda env create -f environment.yml
conda activate svla
pip install -r requirements.txt

# 2. 克隆并安装 SimplerEnv（固定 commit）
git clone --recursive https://github.com/DelinQu/SimplerEnv-OpenVLA.git
cd SimplerEnv-OpenVLA && git checkout ccfe3809766839a2fcfb7a3d3c9abff585189188
pip install -e ManiSkill2_real2sim --no-deps
pip install -e . --no-deps
```

### 6.2 数据处理与训练
```bash
# 可选：展示单个训练样本格式与归一化校验
python scripts/show_sample.py --model <base_model_dir> --data <bridge_train4_dir> --out figures/sample_overview.png

# 启动 LoRA 微调（2000 steps，预注册 Final）
BASE_MODEL=<base_model_dir> DATA_DIR=<bridge_train4_dir> OUT_DIR=./final_checkpoint_lora_b bash train.sh
```

### 6.3 独立进程正式评测（Base 与 Final 分离运行）
```bash
BASE_MODEL=<base_model_dir> ADAPTER_DIR=./final_checkpoint_lora_b OUT_ROOT=./eval_outputs bash eval.sh
```
或手动分进程执行：
```bash
# 进程 1：评测 Base
python evaluate.py \
  --model <base_model_dir> \
  --label base \
  --tasks widowx_spoon_on_towel,widowx_put_eggplant_in_basket \
  --eval-config configs/eval_config_b.json \
  --output-dir eval_outputs/eval_base

# 进程 2：评测 Final（独立进程加载 Base + LoRA Adapter）
python evaluate.py \
  --model <base_model_dir> \
  --adapter ./final_checkpoint_lora_b \
  --label final \
  --tasks widowx_spoon_on_towel,widowx_put_eggplant_in_basket \
  --eval-config configs/eval_config_b.json \
  --output-dir eval_outputs/eval_final
```

---

## 7. 仓库目录结构

```text
.
├── README.md                       # 本说明文档
├── requirements.txt                # pip 完整依赖锁定
├── environment.yml                 # conda/micromamba 环境配置
├── train.py                        # LoRA 微调脚本
├── train.sh                        # 一键训练启动脚本
├── evaluate.py                     # 独立进程闭环评测脚本
├── eval.sh                         # Base / Final 独立进程评测启动脚本
├── checkpoint_link.txt             # Final checkpoint 下载链接、SHA-256 与加载说明
├── train_log.txt                   # 2000 步可读文本训练日志
├── results.csv                     # B 类汇总结果表（Base vs Final）
├── episodes.csv                    # B 类必做 40 条逐 episode 明细
├── configs/
│   ├── eval_config_b.json          # B 类锁定初始状态配置（T1/T2 各 10 次）+ .sha256
│   ├── eval_config4.json           # 原始四任务 10 次锁定配置 + .sha256
│   ├── eval_config_30.json         # 拓展四任务 30 次锁定配置 + .sha256
│   ├── train_config.json           # 完整训练与模型配置元数据
│   └── bridge_subset_manifest.json # 400 条 BridgeData V2 轨迹筛选清单
├── scripts/                        # 数据筛选、导入、单样本展示、汇总与加载验证脚本
├── logs/                           # 原始 JSONL 训练日志、train_summary.json、独立加载验证记录
├── results_extended/               # 拓展四任务 10ep/30ep 完整验证结果
├── figures/                        # 样本格式图、训练曲线图、评测结果对比图、案例关键帧图
└── videos/                         # 4 段代表性 Base|Final 并排视频（含成功与失败样例）及说明
```

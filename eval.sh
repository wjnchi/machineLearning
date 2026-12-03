#!/usr/bin/env bash
# B 类正式闭环评测脚本：Base 与 Final 在两个独立进程中加载并评测同一锁定初始状态清单
set -euo pipefail

BASE_MODEL="${BASE_MODEL:-IPEC-COMMUNITY/spatialvla-4b-224-sft-bridge}"
ADAPTER_DIR="${ADAPTER_DIR:-./final_checkpoint_lora_b}"
EVAL_CONFIG="${EVAL_CONFIG:-configs/eval_config_b.json}"
OUT_ROOT="${OUT_ROOT:-./eval_outputs}"
TASKS="widowx_spoon_on_towel,widowx_put_eggplant_in_basket"

echo "=== [1/3] 独立进程评测 Base ==="
python evaluate.py \
  --model "$BASE_MODEL" \
  --label base \
  --tasks "$TASKS" \
  --eval-config "$EVAL_CONFIG" \
  --output-dir "$OUT_ROOT/eval_base"

echo "=== [2/3] 独立进程评测 Final (LoRA) ==="
python evaluate.py \
  --model "$BASE_MODEL" \
  --adapter "$ADAPTER_DIR" \
  --label final \
  --tasks "$TASKS" \
  --eval-config "$EVAL_CONFIG" \
  --output-dir "$OUT_ROOT/eval_final"

echo "=== [3/3] 汇总评测结果 ==="
python scripts/summarize.py \
  --runs base="$OUT_ROOT/eval_base" final="$OUT_ROOT/eval_final" \
  --score-tasks "$TASKS" \
  --score-name "B-SimplerScore" \
  --out "$OUT_ROOT/episodes_merged.csv" \
  --md "$OUT_ROOT/summary.md"

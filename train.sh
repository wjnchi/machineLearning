#!/usr/bin/env bash
# B 类轻量微调复现脚本（LoRA r=16, alpha=32, 固定 2000 步，预注册 Final）
set -euo pipefail

BASE_MODEL="${BASE_MODEL:-IPEC-COMMUNITY/spatialvla-4b-224-sft-bridge}"
DATA_DIR="${DATA_DIR:-../data/bridge_train4}"
OUT_DIR="${OUT_DIR:-./final_checkpoint_lora_b}"

python train.py \
  --model "$BASE_MODEL" \
  --data "$DATA_DIR" \
  --out "$OUT_DIR" \
  --max-steps 2000 \
  --grad-accum 8 \
  --lr 1e-4 \
  --lora-r 16 \
  --lora-alpha 32 \
  --lora-dropout 0.05 \
  --val-frac 0.1 \
  --val-every 250 \
  --save-every 500 \
  --seed 0

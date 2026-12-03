"""Load the LoRA adapter on top of the frozen base checkpoint and compare one
prediction against the base model. Proves the train -> save -> reload loop.

    python train/verify_adapter.py --model ../models/spatialvla-bridge \
        --adapter ../models/lora_smoke --image ../results/scene/first_frame.png \
        --instruction "put the spoon on the towel" --out ../results/lora_check.json
"""
import argparse, json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from peft import PeftModel
from transformers import AutoModel, AutoProcessor

STATS_KEY = "bridge_orig/1.0.0"


def predict(model, processor, image, instruction, unnorm_key=STATS_KEY):
    inputs = processor(
        images=[image], text=instruction, unnorm_key=unnorm_key, return_tensors="pt", do_normalize=False
    )
    with torch.inference_mode():
        gen = model.predict_action(inputs)  # expects a BatchFeature, moves itself to cuda
    out = processor.decode_actions(generation_outputs=gen, unnorm_key=unnorm_key)
    return np.asarray(out["actions"])[0].tolist(), np.asarray(out["action_ids"]).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--instruction", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    image = Image.open(args.image).convert("RGB")
    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)

    base = AutoModel.from_pretrained(args.model, torch_dtype=torch.bfloat16, trust_remote_code=True).eval().cuda()
    base_actions, base_ids = predict(base, processor, image, args.instruction)
    peak_base = torch.cuda.max_memory_allocated() / 2**30
    del base
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    model = AutoModel.from_pretrained(args.model, torch_dtype=torch.bfloat16, trust_remote_code=True).eval().cuda()
    model = PeftModel.from_pretrained(model, args.adapter).eval()
    lora_actions, lora_ids = predict(model, processor, image, args.instruction)
    peak_lora = torch.cuda.max_memory_allocated() / 2**30

    rec = {
        "base_model": args.model,
        "adapter": args.adapter,
        "instruction": args.instruction,
        "base_action": base_actions,
        "lora_action": lora_actions,
        "base_action_ids": base_ids,
        "lora_action_ids": lora_ids,
        "n_changed_tokens": int(sum(a != b for a, b in zip(base_ids, lora_ids))),
        "peak_gb_base": round(peak_base, 2),
        "peak_gb_lora": round(peak_lora, 2),
        "stats_key": STATS_KEY,
    }
    Path(args.out).write_text(json.dumps(rec, indent=2))
    print(json.dumps(rec, indent=2)[:1200])


if __name__ == "__main__":
    main()

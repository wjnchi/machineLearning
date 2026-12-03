"""LoRA fine-tuning of IPEC-COMMUNITY/spatialvla-4b-224-sft-bridge on Bridge-format data.

The base checkpoint is frozen; only LoRA adapters on the Gemma2 language model
are trained. Data may come from several roots (real BridgeData V2 subset + self
collected SimplerEnv rollouts) and is split into train/val **by whole episode**.

Final-checkpoint rule is pre-registered and fixed before any formal evaluation:
the adapter saved at the fixed step budget (`--max-steps`) is Final. The formal
evaluation results are never used to pick a checkpoint.

    python train/train_lora.py \
        --model models/spatialvla-bridge \
        --data data/bridge_train,data/sim_train \
        --out models/lora_final --max-steps 2000 --grad-accum 8 --lr 1e-4 \
        --val-frac 0.1
"""
import argparse, json, time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from peft import LoraConfig, get_peft_model
from transformers import AutoModel, AutoProcessor

STATS_KEY = "bridge_orig/1.0.0"


def load_samples(data_root: Path):
    """Return [(episode_key, frame_path, instruction, action_chunk)], chunk."""
    meta = json.loads((data_root / "meta.json").read_text())
    chunk = int(meta.get("chunk", 4))
    eps = {int(e["episode"]): e for e in meta.get("episodes", [])}
    out = []
    for ep_dir in sorted(p for p in data_root.iterdir() if p.is_dir() and p.name.startswith("episode_")):
        idx = int(ep_dir.name.split("_")[-1])
        instruction = eps.get(idx, {}).get("instruction", meta.get("instruction", ""))
        apath = ep_dir / "actions.npy"
        if not apath.exists():
            continue
        actions = np.load(apath)
        frames = sorted(ep_dir.glob("frame_*.png"))
        n = min(len(actions), len(frames))
        for i in range(n):
            ac = actions[i : i + chunk]
            if len(ac) < chunk:
                ac = np.concatenate([ac, np.repeat(ac[-1:], chunk - len(ac), axis=0)], axis=0)
            out.append((f"{data_root.name}/{ep_dir.name}", frames[i], instruction, ac.astype(np.float32)))
    return out, chunk


def normalized(actions: np.ndarray, stats: dict) -> np.ndarray:
    """Bridge normalisation used by the processor: masked dims -> [-1, 1]."""
    mask = np.array(stats.get("mask", np.ones(actions.shape[-1])), dtype=bool)
    lo = np.array(stats["q01"], dtype=np.float32)
    hi = np.array(stats["q99"], dtype=np.float32)
    return np.where(mask, 2.0 * (actions - lo) / (hi - lo) - 1.0, actions).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True, help="dataset root(s), comma separated")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-steps", type=int, default=2000, help="FINAL CHECKPOINT = this step (pre-registered)")
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--val-every", type=int, default=250)
    ap.add_argument("--val-batches", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    print("loading processor/model from", args.model, flush=True)
    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
    assert STATS_KEY in processor.statistics, processor.statistics.keys()
    stats = processor.statistics[STATS_KEY]["action"]

    model = AutoModel.from_pretrained(args.model, torch_dtype=torch.bfloat16, trust_remote_code=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    lcfg = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lcfg)
    model.to("cuda")
    model.train()
    model.print_trainable_parameters()

    samples, chunk = [], 4
    for root in [p.strip() for p in args.data.split(",") if p.strip()]:
        s, c = load_samples(Path(root))
        print(f"  {root}: {len(s)} samples (chunk={c})", flush=True)
        samples.extend(s)
        chunk = c
    assert samples, "empty dataset"

    ep_keys = sorted({s[0] for s in samples})
    n_val = max(1, int(round(len(ep_keys) * args.val_frac)))
    val_keys = set(rng.choice(ep_keys, size=n_val, replace=False).tolist()) if n_val < len(ep_keys) else set()
    train_samples = [s for s in samples if s[0] not in val_keys]
    val_samples = [s for s in samples if s[0] in val_keys]
    print(f"episodes: {len(ep_keys)} -> train {len(ep_keys)-len(val_keys)} / val {len(val_keys)}")
    print(f"samples : {len(samples)} -> train {len(train_samples)} / val {len(val_samples)}", flush=True)

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)

    def encode(sample):
        _, frame, instruction, ac = sample
        image = Image.open(frame).convert("RGB")
        inputs = processor(images=[image], text=instruction, suffix_actions=normalized(ac, stats),
                           unnorm_key=STATS_KEY, return_tensors="pt")
        return {k: (torch.as_tensor(v).cuda() if torch.is_tensor(v) else v) for k, v in inputs.items()}

    @torch.no_grad()
    def eval_val():
        if not val_samples:
            return None
        model.eval()
        losses = []
        for i in range(min(args.val_batches, len(val_samples))):
            batch = encode(val_samples[i])
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                losses.append(float(model(**batch).loss))
        model.train()
        return float(np.mean(losses))

    log_f = (out / "train_log.jsonl").open("w")
    t0 = time.time()
    step, micro, losses = 0, 0, []
    opt.zero_grad(set_to_none=True)
    order = list(range(len(train_samples)))
    rng.shuffle(order)
    cursor = 0

    while step < args.max_steps:
        if cursor >= len(order):
            rng.shuffle(order)
            cursor = 0
        sample = train_samples[order[cursor]]
        cursor += 1
        batch = encode(sample)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            loss = model(**batch).loss
        (loss / args.grad_accum).backward()
        losses.append(float(loss.detach()))
        micro += 1
        if micro % args.grad_accum:
            continue
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        rec = {"step": step, "loss": round(float(np.mean(losses[-args.grad_accum:])), 4),
               "elapsed_s": round(time.time() - t0, 1),
               "peak_alloc_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
        if step % args.val_every == 0 or step == args.max_steps:
            v = eval_val()
            if v is not None:
                rec["val_loss"] = round(v, 4)
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()
        print(rec, flush=True)
        if step % args.save_every == 0 and step < args.max_steps:
            ck = out / f"step_{step}"
            model.save_pretrained(str(ck))
            print("  saved", ck, flush=True)

    log_f.close()
    model.save_pretrained(str(out))  # FINAL (fixed step budget)
    summary = {
        "base_model": args.model,
        "data": args.data,
        "num_episodes": len(ep_keys), "num_train_episodes": len(ep_keys) - len(val_keys),
        "num_val_episodes": len(val_keys),
        "num_samples": len(samples), "num_train_samples": len(train_samples),
        "steps": step, "grad_accum": args.grad_accum, "effective_batch": args.grad_accum,
        "lr": args.lr, "lora_r": args.lora_r, "lora_alpha": args.lora_alpha,
        "trainable_params": sum(p.numel() for p in trainable),
        "total_params": sum(p.numel() for p in model.parameters()),
        "final_loss": round(float(np.mean(losses[-args.grad_accum:])), 4),
        "final_val_loss": eval_val(),
        "peak_alloc_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "elapsed_s": round(time.time() - t0, 1),
        "final_rule": f"adapter at fixed step {args.max_steps} (pre-registered, chosen before formal eval)",
    }
    (out / "train_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print("TRAIN_DONE", out)


if __name__ == "__main__":
    main()

"""Render one training sample exactly as the model sees it (project spec 4.1:
"展示至少一个样本的图像、指令与动作格式").

Writes <out>.png with the frame, the instruction, the raw 7-d action chunk, the
normalised chunk fed to the model, and the token ids produced by the processor.
"""
import argparse, json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from transformers import AutoProcessor

STATS_KEY = "bridge_orig/1.0.0"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="IPEC-COMMUNITY/spatialvla-4b-224-sft-bridge")
    ap.add_argument("--data", default="data/bridge_train4")
    ap.add_argument("--episode", default=None, help="episode dir name, default first")
    ap.add_argument("--frame", type=int, default=0)
    ap.add_argument("--out", default="figures/sample_overview.png")
    args = ap.parse_args()

    data = Path(args.data)
    meta = json.loads((data / "meta.json").read_text())
    ep_dirs = sorted(p for p in data.iterdir() if p.is_dir() and p.name.startswith("episode_"))
    ep_dir = data / args.episode if args.episode else ep_dirs[0]
    idx = int(ep_dir.name.split("_")[-1])
    info = next(e for e in meta["episodes"] if e["episode"] == idx)
    actions = np.load(ep_dir / "actions.npy")
    frame = Image.open(ep_dir / f"frame_{args.frame:06d}.png").convert("RGB")
    chunk = 4
    ac = actions[args.frame : args.frame + chunk]
    if len(ac) < chunk:
        ac = np.concatenate([ac, np.repeat(ac[-1:], chunk - len(ac), 0)], 0)

    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
    stats = processor.statistics[STATS_KEY]["action"]
    mask = np.array(stats["mask"], dtype=bool)
    lo, hi = np.array(stats["q01"]), np.array(stats["q99"])
    norm = np.where(mask, 2.0 * (ac - lo) / (hi - lo) - 1.0, ac)
    inputs = processor(images=[frame], text=info["instruction"], suffix_actions=norm.astype(np.float32),
                       unnorm_key=STATS_KEY, return_tensors="pt")

    W, H = 760, 560
    canvas = Image.new("RGB", (W, H), (245, 245, 245))
    canvas.paste(frame.resize((256, 256)), (18, 34))
    d = ImageDraw.Draw(canvas)
    d.text((18, 12), f"episode {idx} (source #{info['source_episode_index']}) frame {args.frame}", fill=(0, 0, 0))
    d.text((290, 34), f"instruction: {info['instruction']}", fill=(0, 0, 0))
    d.text((290, 56), f"camera: observation.images.image_0 (256x256)", fill=(60, 60, 60))
    d.text((290, 78), f"action chunk: {chunk} steps x 7 dims", fill=(60, 60, 60))
    d.text((18, 300), "raw action [dx,dy,dz,roll,pitch,yaw,gripper]:", fill=(0, 0, 0))
    for i, row in enumerate(ac):
        d.text((18, 318 + i * 16), "  " + "  ".join(f"{v:+.4f}" for v in row), fill=(20, 20, 90))
    d.text((18, 390), "normalised (bridge_orig/1.0.0, q01..q99 -> -1..1):", fill=(0, 0, 0))
    for i, row in enumerate(norm):
        d.text((18, 408 + i * 16), "  " + "  ".join(f"{v:+.3f}" for v in row), fill=(20, 90, 20))
    d.text((18, 480), f"token ids ({len(inputs['input_ids'][0])} total, "
                      f"{int((inputs['labels'][0] != -100).sum())} supervised):", fill=(0, 0, 0))
    d.text((18, 498), "  " + " ".join(str(int(t)) for t in inputs["input_ids"][0][-16:]), fill=(90, 20, 20))
    d.text((18, 524), f"pixel_values: {tuple(inputs['pixel_values'].shape)}   "
                      f"intrinsic: {np.asarray(inputs['intrinsic']).shape}", fill=(60, 60, 60))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.out)
    print("saved", args.out)
    print("instruction:", info["instruction"])
    print("raw action shape:", ac.shape, "normalised range:",
          float(norm.min()), float(norm.max()))


if __name__ == "__main__":
    main()

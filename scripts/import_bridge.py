"""Convert the selected BridgeData V2 episodes into the dataset layout used by
train/train_lora.py.

Input  (downloaded by scripts/11_download_bridge_subset.sh)
    data/bridge_raw/data/episode_XXXXXX.parquet      action (7,) per frame
    data/bridge_raw/videos/episode_XXXXXX.mp4        observation.images.image_0
    data/bridge_subset_manifest.json                 family + instruction

Output
    <out>/episode_XXXXXX/frame_000000.png ...
    <out>/episode_XXXXXX/actions.npy                  float32 (T, 7) raw bridge actions
    <out>/meta.json

Raw actions are kept untouched (metres, euler RPY, gripper 0/1); normalisation
happens at training time with processor.statistics["bridge_orig/1.0.0"], which
is exactly what the inference path uses.
"""
import argparse, json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import pyarrow.parquet as pq
from PIL import Image


def read_actions(parquet_path):
    t = pq.read_table(parquet_path, columns=["action", "frame_index"])
    a = np.asarray(t.column("action").to_pylist(), dtype=np.float32)
    fi = np.asarray(t.column("frame_index").to_pylist(), dtype=np.int64)
    order = np.argsort(fi)
    return a[order]


def read_frames(mp4_path):
    out = []
    rd = imageio.get_reader(str(mp4_path), "ffmpeg")
    try:
        for frame in rd:
            out.append(np.asarray(frame))
    finally:
        rd.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/bridge_raw")
    ap.add_argument("--manifest", default="configs/bridge_subset_manifest.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-episodes", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    man = json.loads(Path(args.manifest).read_text())
    raw = Path(args.raw)

    items = []
    for fam in ("T1", "T2", "T3", "T4"):
        for e in man["episodes"][fam]:
            items.append((fam, e["episode_index"], e["task"]))
    if args.max_episodes:
        items = items[: args.max_episodes]

    meta_eps, written, skipped, total_frames, total_steps = [], [], [], 0, 0
    for i, (fam, ep, task) in enumerate(items):
        pq_path = raw / "data" / f"episode_{ep:06d}.parquet"
        mp4_path = raw / "videos" / f"episode_{ep:06d}.mp4"
        if not (pq_path.exists() and mp4_path.exists()):
            skipped.append((ep, "missing file"))
            continue
        try:
            actions = read_actions(pq_path)
            frames = read_frames(mp4_path)
        except Exception as exc:  # noqa: BLE001
            skipped.append((ep, f"decode error: {exc}"))
            continue
        n = min(len(actions), len(frames))
        if n < 8:
            skipped.append((ep, f"too short ({n})"))
            continue
        actions, frames = actions[:n], frames[:n]

        ep_dir = out / f"episode_{i:06d}"
        ep_dir.mkdir(exist_ok=True)
        if not (ep_dir / f"frame_{0:06d}.png").exists():
            for k, fr in enumerate(frames):
                Image.fromarray(fr).save(ep_dir / f"frame_{k:06d}.png")
        np.save(ep_dir / "actions.npy", actions)

        meta_eps.append({
            "episode": i, "instruction": task, "steps": n,
            "family": fam, "source_episode_index": ep,
            "actions": f"episode_{i:06d}/actions.npy",
        })
        written.append(ep)
        total_frames += n
        total_steps += n - 1
        if (i + 1) % 25 == 0:
            print(f"  {i+1}/{len(items)} episodes, {total_frames} frames", flush=True)

    meta = {
        "task": "bridge_subset T1/T2/T3",
        "stats_key": "bridge_orig/1.0.0",
        "chunk": 4,
        "source": "IPEC-COMMUNITY/bridge_orig_lerobot (BridgeData V2), camera=image_0",
        "num_episodes": len(meta_eps),
        "num_frames": total_frames,
        "episodes": meta_eps,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"converted {len(written)} episodes, {total_frames} frames -> {out}")
    if skipped:
        print("skipped:", skipped[:10], "..." if len(skipped) > 10 else "")
        (out / "skipped.json").write_text(json.dumps(skipped, indent=2))


if __name__ == "__main__":
    main()

"""Calibrate which bridge_orig camera stream matches the SimplerEnv third-person view.

Downloads a few episodes' four camera clips, extracts a frame from each, and
measures brightness so a blank/absent stream (e.g. a missing wrist camera) is
obvious. Prints a table; frames land in /tmp/camchk/<ep>/cam<k>.png.
"""
import json, subprocess, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

BASE = "https://hf-mirror.com/datasets/IPEC-COMMUNITY/bridge_orig_lerobot/resolve/main"
OUT = Path("/tmp/camchk")
MANIFEST = Path("configs/bridge_subset_manifest.json")
FFMPEG = sys.argv[1] if len(sys.argv) > 1 else "ffmpeg"


def chunk(ep):
    return ep // 1000


def grab(ep, key):
    d = OUT / f"ep{ep:06d}"
    d.mkdir(parents=True, exist_ok=True)
    mp4 = d / f"cam{key}.mp4"
    png = d / f"cam{key}.png"
    if not png.exists():
        url = f"{BASE}/videos/chunk-{chunk(ep):03d}/observation.images.image_{key}/episode_{ep:06d}.mp4"
        subprocess.run(["curl", "-sL", "--max-time", "60", url, "-o", str(mp4)], check=False)
        if mp4.stat().st_size > 2000:
            subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-i", str(mp4),
                            "-frames:v", "1", "-y", str(png)], check=False)
    if not png.exists():
        return ep, key, None, None
    a = np.asarray(Image.open(png).convert("RGB"))
    return ep, key, float(a.mean()), a


def main():
    m = json.loads(MANIFEST.read_text())
    eps = [e["episode_index"] for e in m["episodes"]["T1"][:4]]
    eps += [e["episode_index"] for e in m["episodes"]["T2"][:2]]
    jobs = [(ep, k) for ep in eps for k in range(4)]
    with ThreadPoolExecutor(max_workers=8) as ex:
        res = list(ex.map(lambda a: grab(*a), jobs))
    table = {}
    for ep, k, mean, _ in res:
        table.setdefault(k, []).append(mean)
    print(f"{'episode':>8} " + " ".join(f"image_{k}" for k in range(4)))
    for ep in eps:
        row = []
        for k in range(4):
            v = [r[2] for r in res if r[0] == ep and r[1] == k][0]
            row.append("  blank " if v is None else f"{v:7.1f}")
        print(f"{ep:>8} " + " ".join(row))
    print("\nblank fraction per stream:")
    for k in range(4):
        vals = [v for v in table.get(k, [])]
        blanks = sum(1 for v in vals if v is None)
        print(f"  image_{k}: {blanks}/{len(vals)} blank")


if __name__ == "__main__":
    main()

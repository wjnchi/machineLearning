"""Write and lock the formal evaluation initial-state list.

The file is created *before* any formal evaluation, its sha256 is printed and
stored, and later runs must reuse the exact same file. Development / collection
runs use different seed ranges (30000+) so the formal states stay untouched.
"""
import argparse, hashlib, json
from datetime import datetime, timezone
from pathlib import Path

TASKS = {
    "widowx_spoon_on_towel": {"family": "T1", "seed_base": 1000},
    "widowx_put_eggplant_in_basket": {"family": "T2", "seed_base": 2000},
    "widowx_carrot_on_plate": {"family": "T3", "seed_base": 3000},
    "widowx_stack_cube": {"family": "T4", "seed_base": 4100},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="configs/eval_config_b.json")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--tasks", default="widowx_spoon_on_towel,widowx_put_eggplant_in_basket")
    ap.add_argument("--model-seed", type=int, default=42)
    ap.add_argument("--seed-offset", type=int, default=0, help="shift every seed base (keeps rounds disjoint)")
    ap.add_argument("--max-steps", type=int, default=60)
    args = ap.parse_args()

    tasks = {}
    for name in args.tasks.split(","):
        assert name in TASKS, name
        base = TASKS[name]["seed_base"] + args.seed_offset
        tasks[name] = {
            "family": TASKS[name]["family"],
            "episodes": args.episodes,
            "env_seeds": [base + i for i in range(args.episodes)],
        }
    cfg = {
        "version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol": {
            "env": "SimplerEnv WidowX Visual Matching (Same as course spec section 6)",
            "control_freq_hz": 5,
            "max_steps": args.max_steps,
            "success_source": "native env info['success'] (never infer from terminated)",
            "model_seed": args.model_seed,
            "action_adapter": "spatialvla SpatialVLAInference, widowx_bridge, exec_horizon=1",
            "note": "Seeds are frozen before any formal run. Dev/collection use 30000+.",
        },
        "tasks": tasks,
    }
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(cfg, indent=2)
    p.write_text(text)
    digest = hashlib.sha256(text.encode()).hexdigest()
    (p.parent / "eval_config.sha256").write_text(digest + "\n")
    print(text)
    print("sha256:", digest)


if __name__ == "__main__":
    main()

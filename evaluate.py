"""Formal SimplerEnv evaluation for Base and Final (independent processes).

Protocol is read from a locked eval_config.json (see train/make_eval_config.py).
Every episode gets its own directory with rollout.mp4, first_frame.png,
steps.jsonl and a row in episodes.csv. No episode is dropped; policy errors and
timeouts are recorded as failures.

    # Base
    python train/evaluate.py --model models/spatialvla-bridge \
        --label base --tasks widowx_spoon_on_towel,widowx_put_eggplant_in_basket \
        --eval-config configs/eval_config.json --output-dir results/eval_base
    # Final
    python train/evaluate.py --model models/spatialvla-bridge --adapter models/lora_final \
        --label final --tasks ... --output-dir results/eval_final
"""
import argparse, csv, json, time, traceback
from pathlib import Path

import numpy as np
import torch
import imageio.v2 as imageio
import simpler_env
from simpler_env.utils.env.observation_utils import get_image_from_maniskill2_obs_dict
from simpler_env.policies.spatialvla.spatialvla_model import SpatialVLAInference

FIELDS = ["model", "task", "episode", "env_seed", "model_seed", "success", "steps",
          "stop_reason", "elapsed_s", "peak_alloc_gb", "error"]


def build_policy(model_path, adapter_path):
    policy = SpatialVLAInference(saved_model_path=model_path, policy_setup="widowx_bridge")
    if adapter_path:
        from peft import PeftModel
        policy.vla = PeftModel.from_pretrained(policy.vla, adapter_path).eval()
        print(f"adapter loaded: {adapter_path}", flush=True)
    else:
        print("adapter: none (Base)", flush=True)
    return policy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--label", required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--eval-config", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--max-episodes", type=int, default=0, help="debug: limit episodes per task")
    args = ap.parse_args()

    cfg = json.loads(Path(args.eval_config).read_text())
    proto = cfg["protocol"]
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    policy = build_policy(args.model, args.adapter)
    rows = []
    per_task = {}
    for task in [t.strip() for t in args.tasks.split(",") if t.strip()]:
        if task not in cfg["tasks"]:
            raise SystemExit(f"{task} not in eval_config")
        spec = cfg["tasks"][task]
        seeds = spec["env_seeds"]
        if args.max_episodes:
            seeds = seeds[: args.max_episodes]
        per_task[task] = {"success": 0, "episodes": 0, "steps_sum": 0}
        print(f"\n=== {task}: {len(seeds)} episodes", flush=True)
        for ep, seed in enumerate(seeds):
            ep_dir = out / task / f"ep{ep:03d}_seed{seed}"
            ep_dir.mkdir(parents=True, exist_ok=True)
            rec = {k: "" for k in FIELDS}
            rec.update(model=args.label, task=task, episode=ep, env_seed=seed,
                       model_seed=proto["model_seed"])
            t0 = time.time()
            env = writer = None
            success, steps, stop = None, 0, "error"
            np.random.seed(proto["model_seed"])
            torch.manual_seed(proto["model_seed"])
            try:
                env = simpler_env.make(task)
                base = env.unwrapped
                obs, _ = env.reset(seed=seed)
                instruction = base.get_language_instruction()
                policy.reset(instruction)
                writer = imageio.get_writer(str(ep_dir / "rollout.mp4"), fps=5)
                image = get_image_from_maniskill2_obs_dict(base, obs)
                writer.append_data(image)
                imageio.imwrite(ep_dir / "first_frame.png", image)
                last_info = {}
                terminated = truncated = False
                with (ep_dir / "steps.jsonl").open("w") as log:
                    for step in range(proto["max_steps"]):
                        with torch.inference_mode():
                            raw, action = policy.step(image, instruction)
                        vector = np.concatenate([
                            np.asarray(action["world_vector"]).reshape(-1),
                            np.asarray(action["rot_axangle"]).reshape(-1),
                            np.asarray(action["gripper"]).reshape(-1)]).astype(np.float32)
                        obs, reward, terminated, truncated, last_info = env.step(vector)
                        steps = step + 1
                        if "success" in last_info:
                            success = bool(last_info["success"])
                        log.write(json.dumps({"step": step, "action": vector.tolist(),
                                              "success": (None if "success" not in last_info
                                                          else bool(last_info["success"]))},
                                             default=str) + "\n")
                        image = get_image_from_maniskill2_obs_dict(base, obs)
                        writer.append_data(image)
                        if terminated or truncated:
                            break
                stop = "env_end" if (terminated or truncated) else "step_limit"
                if success is None:
                    rec["error"] = "no native success key in info"
                    success = False
            except Exception:
                rec["error"] = traceback.format_exc(limit=3)
                success = False
                stop = "error"
            finally:
                rec["success"] = bool(success) if success is not None else False
                rec["steps"] = steps
                rec["stop_reason"] = stop
                rec["elapsed_s"] = round(time.time() - t0, 2)
                rec["peak_alloc_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
                if writer is not None:
                    try:
                        writer.close()
                    except Exception:
                        pass
                if env is not None:
                    try:
                        env.close()
                    except Exception:
                        pass
                (ep_dir / "result.json").write_text(json.dumps(rec, indent=2, default=str))
                rows.append(rec)
                per_task[task]["episodes"] += 1
                per_task[task]["success"] += int(rec["success"])
                per_task[task]["steps_sum"] += steps
                print(f"  ep{ep:03d} seed={seed} success={rec['success']} steps={steps} "
                      f"{rec['elapsed_s']}s {rec['error'][:60]}", flush=True)

    with (out / "episodes.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})

    summary = {
        "label": args.label,
        "model": args.model,
        "adapter": args.adapter,
        "eval_config": args.eval_config,
        "per_task": {
            t: {"success": v["success"], "episodes": v["episodes"],
                "success_rate": round(v["success"] / max(1, v["episodes"]), 4),
                "avg_steps": round(v["steps_sum"] / max(1, v["episodes"]), 1)}
            for t, v in per_task.items()},
    }
    scores = [v["success_rate"] for v in summary["per_task"].values()]
    summary["mean_success_rate"] = round(sum(scores) / len(scores), 4) if scores else None
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n" + json.dumps(summary, indent=2))
    print("EVAL_DONE", out)


if __name__ == "__main__":
    main()

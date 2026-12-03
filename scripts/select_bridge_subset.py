"""Select a task-balanced BridgeData V2 subset (T1/T2/T3) for LoRA fine-tuning.

Reads meta/episodes.jsonl from IPEC-COMMUNITY/bridge_orig_lerobot and writes a
JSON manifest of the chosen episodes. No data is downloaded here.

Selection is tiered: each family is filled from the most task-faithful rule
first (e.g. literally "put carrot on plate"), then progressively relaxed, so a
missing tier never leaves the family short.
"""
import argparse, json, random, re
from collections import Counter, defaultdict
from pathlib import Path

# Each family: ordered list of (tier name, predicate on the normalised task text)
TIERS = {
    "T1": [
        ("put_spoon_on_cloth", lambda t: "spoon" in t and re.search(r"\b(put|place)\b", t)
         and " on " in t and ("towel" in t or "cloth" in t)),
        ("spoon_with_cloth", lambda t: "spoon" in t and ("towel" in t or "cloth" in t)),
    ],
    "T2": [
        ("in_basket", lambda t: "basket" in t
         and re.search(r"(in|into)\s+(the\s+)?[a-z]*\s*basket", t)),
        ("eggplant", lambda t: "eggplant" in t),
        ("put_into_container", lambda t: re.search(r"\b(put|place)\b", t)
         and re.search(r"\b(in|into)\b", t)
         and re.search(r"\b(basket|bowl|pot|pan|bin|container)\b", t)),
        ("basket_any", lambda t: "basket" in t),
    ],
    "T3": [
        ("exact_put_carrot_on_plate", lambda t: t == "put carrot on plate"),
        ("carrot_on_plate", lambda t: "carrot" in t and "plate" in t),
        ("carrot_any", lambda t: "carrot" in t),
    ],
    "T4": [
        ("exact_green_on_yellow_block",
         lambda t: t == "put the green block on top of the yellow block"),
        ("block_on_top", lambda t: "on top of" in t
         and re.search(r"\b(cube|block|cuboid|brick)\b", t)),
        ("stack_word", lambda t: "stack" in t),
        ("cube_block_any", lambda t: re.search(r"\b(cube|block|cuboid|brick)\b", t)),
    ],
}

FAMILIES = tuple(TIERS)


def norm(task):
    if isinstance(task, list):
        task = " ".join(task)
    return re.sub(r"\s+", " ", str(task)).strip().lower()


def pick(pool, want, cap, rng):
    """Round-robin over distinct instructions, then relax the cap."""
    by_task = defaultdict(list)
    for e in pool:
        by_task[e[1]].append(e)
    order = list(by_task.keys())
    rng.shuffle(order)
    for t in order:
        rng.shuffle(by_task[t])
    picked, used = [], Counter()
    progress = True
    while len(picked) < want and progress:
        progress = False
        for t in order:
            if len(picked) >= want:
                break
            if used[t] >= cap or not by_task[t]:
                continue
            picked.append(by_task[t].pop())
            used[t] += 1
            progress = True
    if len(picked) < want:
        picked_ids = {p[0] for p in picked}
        for e in pool:
            if len(picked) >= want:
                break
            if e[0] not in picked_ids:
                picked.append(e)
                picked_ids.add(e[0])
    return picked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes-jsonl", default="/tmp/bridge_episodes.jsonl")
    ap.add_argument("--out", default="configs/bridge_subset_manifest.json")
    ap.add_argument("--n-t1", type=int, default=100)
    ap.add_argument("--n-t2", type=int, default=100)
    ap.add_argument("--n-t3", type=int, default=100)
    ap.add_argument("--n-t4", type=int, default=100)
    ap.add_argument("--min-len", type=int, default=20)
    ap.add_argument("--max-len", type=int, default=200)
    ap.add_argument("--per-task-cap", type=int, default=6)
    ap.add_argument("--seed", type=int, default=20261024)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    rows = [json.loads(l) for l in open(args.episodes_jsonl)]
    rows = [r for r in rows if args.min_len <= r["length"] <= args.max_len]
    print("usable episodes after length filter:", len(rows))

    want = {"T1": args.n_t1, "T2": args.n_t2, "T3": args.n_t3, "T4": args.n_t4}
    chosen, stats, used_ids = {}, {}, set()
    for fam in FAMILIES:
        picked = []
        tier_info = []
        for tier_name, fn in TIERS[fam]:
            pool = [(r["episode_index"], norm(r["tasks"]), r["length"])
                    for r in rows if r["episode_index"] not in used_ids and fn(norm(r["tasks"]))]
            need = want[fam] - len(picked)
            tier_info.append({"tier": tier_name, "available": len(pool), "needed": max(0, need)})
            if need <= 0 or not pool:
                continue
            got = pick(pool, need, args.per_task_cap, rng)
            picked.extend(got)
            used_ids.update(p[0] for p in got)
            tier_info[-1]["taken"] = len(got)
        chosen[fam] = picked
        stats[fam] = {
            "requested": want[fam],
            "selected": len(picked),
            "distinct_tasks": len({p[1] for p in picked}),
            "len_mean": round(sum(p[2] for p in picked) / max(1, len(picked)), 1),
            "tiers": tier_info,
        }
        print(fam, json.dumps(stats[fam]["tiers"]))
        print("   selected", len(picked), "distinct tasks", stats[fam]["distinct_tasks"],
              "len_mean", stats[fam]["len_mean"])

    manifest = {
        "source": {
            "dataset": "IPEC-COMMUNITY/bridge_orig_lerobot",
            "base_dataset": "BridgeData V2 (WidowX, 5 Hz, LeRobot v2.0 conversion)",
            "revision": "main@0af471b288fa12ffc155360778ceb8e21585235f",
        },
        "selection": {
            "seed": args.seed, "min_len": args.min_len, "max_len": args.max_len,
            "per_task_cap": args.per_task_cap,
            "tiers": {k: [t[0] for t in v] for k, v in TIERS.items()},
            "note": "4 tasks x 100 episodes, evenly split across the four group members.",
        },
        "stats": stats,
        "episodes": {fam: [{"family": fam, "episode_index": e[0], "task": e[1], "length": e[2]}
                           for e in chosen[fam]] for fam in FAMILIES},
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print("total:", sum(len(v) for v in chosen.values()), "->", args.out)


if __name__ == "__main__":
    main()

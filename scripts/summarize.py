"""Aggregate formal evaluation runs into results.csv + a markdown table.

    python train/summarize.py --runs base=results/eval_base final=results/eval_final \
        --out results/results.csv --md results/results.md
"""
import argparse, csv, json
from pathlib import Path

TASK_LABEL = {
    "widowx_spoon_on_towel": "T1 spoon_on_towel",
    "widowx_put_eggplant_in_basket": "T2 put_eggplant_in_basket",
    "widowx_carrot_on_plate": "T3 carrot_on_plate",
    "widowx_stack_cube": "T4 stack_cube",
}
SCORED = ["widowx_spoon_on_towel", "widowx_put_eggplant_in_basket"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="label=dir ...")
    ap.add_argument("--out", default="results.csv")
    ap.add_argument("--md", default="results.md")
    ap.add_argument("--score-tasks",
                    default="widowx_spoon_on_towel,widowx_put_eggplant_in_basket")
    ap.add_argument("--score-name", default="B-SimplerScore")
    args = ap.parse_args()

    scored = [t.strip() for t in args.score_tasks.split(",") if t.strip()]
    data, rows = {}, []
    for spec in args.runs:
        label, d = spec.split("=")
        d = Path(d)
        if not (d / "episodes.csv").exists():
            print("missing", d / "episodes.csv")
            continue
        ep = list(csv.DictReader((d / "episodes.csv").open()))
        per = {}
        for r in ep:
            t = r["task"]
            s = per.setdefault(t, {"n": 0, "ok": 0, "steps": 0})
            s["n"] += 1
            s["ok"] += int(r["success"] == "True")
            s["steps"] += int(float(r["steps"] or 0))
            rows.append({"model": label, **{k: r.get(k, "") for k in
                         ("model", "task", "episode", "env_seed", "model_seed", "success",
                          "steps", "stop_reason", "elapsed_s", "peak_alloc_gb", "error")}})
        for t, s in per.items():
            s["rate"] = round(s["ok"] / s["n"], 4)
            s["avg_steps"] = round(s["steps"] / s["n"], 1)
        data[label] = per

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with out.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    tasks = [t for t in scored if any(t in v for v in data.values())]
    tasks += [t for t in data.get("base", {}) if t not in tasks]
    lines = ["| 模型 | 任务 | 成功/总数 | 成功率 | 平均步数 |", "|---|---|---:|---:|---:|"]
    scores = {}
    for label, per in data.items():
        for t in tasks:
            s = per.get(t)
            if not s:
                continue
            lines.append(f"| {label} | {TASK_LABEL.get(t, t)} | {s['ok']}/{s['n']} | "
                         f"{s['rate']*100:.0f}% | {s['avg_steps']} |")
        if all(t in per for t in scored):
            scores[label] = round(sum(per[t]["rate"] for t in scored) / len(scored), 4)
    if scores:
        head = " | ".join(TASK_LABEL.get(t, t).split()[0] for t in scored)
        lines += ["", f"| 模型 | {head} | **{args.score_name}** |",
                  "|---|" + "---:|" * (len(scored) + 1)]
        for label, sc in scores.items():
            per = data[label]
            cells = " | ".join(f"{per[t]['rate']*100:.0f}%" for t in scored)
            lines.append(f"| {label} | {cells} | **{sc*100:.1f}** |")
        if len(scores) >= 2 and "base" in scores and "final" in scores:
            d = (scores["final"] - scores["base"]) * 100
            parts = [f"{TASK_LABEL.get(t, t).split()[0]} "
                     f"{(data['final'][t]['rate'] - data['base'][t]['rate'])*100:+.0f}pp" for t in scored]
            lines += ["", f"Final − Base：{'，'.join(parts)}，"
                          f"{args.score_name} {d:+.1f}pp"]
    md = "\n".join(lines) + "\n"
    Path(args.md).write_text(md)
    print(md)


if __name__ == "__main__":
    main()

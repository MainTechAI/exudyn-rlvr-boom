"""Collect the published numbers from raw run outputs into one small, committed JSON file.

Reads the (gitignored) `roihu_results/` folder copied back from CSC Roihu and writes
`docs/results/summary.json`, which `scripts/make_readme_figures.py` and the README use.
All pass@k / CI numbers are computed with the same function the leaderboard uses
(`roihu_rlvr_robotics.benchmark.summarize_model_eval`: macro over tickets, unbiased pass@k,
95% percentile bootstrap over tickets).

Usage:  python scripts/build_results_summary.py [--results roihu_results]
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from roihu_rlvr_robotics.benchmark import summarize_model_eval  # noqa: E402

MANIFEST_DIR = ROOT / "roihu_rlvr_robotics" / "manifests"
OUT = ROOT / "docs" / "results" / "summary.json"
RUN_7B = "prod_7b_3736675"


def load_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def tickets_by_id(split: str) -> dict[str, dict]:
    with open(MANIFEST_DIR / f"{split}.jsonl", encoding="utf-8") as f:
        return {t["ticket_id"]: t for t in (json.loads(x) for x in f if x.strip())}


def canonical_patch(raw: str) -> str:
    """Whitespace-insensitive identity of a completion (for policy-diversity counts)."""
    return re.sub(r"\s+", "", raw)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "roihu_results"))
    res = Path(ap.parse_args().results)
    run7 = res / RUN_7B
    out: dict = {"source": {"run_7b": RUN_7B, "run_3b": "prod_3735906"}}

    # 1) Multi-model benchmark leaderboards (base 3B/7B/14B/32B + 3B-RLVR adapter).
    out["benchmark"] = {}
    for lb in sorted((res / "benchmark").glob("leaderboard_*")):
        d = json.loads((lb / "leaderboard.json").read_text(encoding="utf-8"))
        out["benchmark"][f"{d['split']}/{d['tier']}"] = d["models"]

    # 2) 7B run: base and final adapter on test/medium, stress/medium, test/easy (cross-tier).
    seven = {}
    for key, split, fname in [
        ("test/medium", "test", "eval_test_{}.jsonl"),
        ("stress/medium", "stress", "eval_stress_{}.jsonl"),
        ("test/easy", "test", "eval_test_easy_{}.jsonl"),
    ]:
        tids = tickets_by_id(split)
        seven[key] = {
            who: summarize_model_eval(label, load_jsonl(run7 / fname.format(who)), tids)
            for who, label in [("base", "Qwen2.5-Coder-7B-Instruct (run-2 base eval)"),
                               ("adapter", "Qwen2.5-Coder-7B-Exudyn-RLVR (final adapter)")]
        }
    out["run_7b_evals"] = seven

    # 3) 7B checkpoint curve (step 0 = base eval of the same run).
    curve = {}
    for split in ("test", "stress"):
        tids = tickets_by_id(split)
        pts = [{"step": 0, **summarize_model_eval("step_0000", load_jsonl(run7 / f"eval_{split}_base.jsonl"), tids)}]
        for step in (50, 100, 150, 200):
            recs = load_jsonl(run7 / "checkpoint_evals" / f"eval_{split}_medium_step_{step:04d}.jsonl")
            pts.append({"step": step, **summarize_model_eval(f"step_{step:04d}", recs, tids)})
        curve[f"{split}/medium"] = pts
    out["run_7b_checkpoints"] = curve

    # 4) Training metrics (both runs) and 7B policy diversity per 25-iteration block.
    tm7 = load_jsonl(run7 / "train" / "train_metrics.jsonl")
    tm3 = load_jsonl(res / "train_metrics.jsonl")
    keep = ("step", "pass_rate", "mean_reward", "mean_kl", "step_zero_adv_groups", "n_groups_batch", "updated", "wall_s")
    out["run_7b_train"] = [{k: m.get(k) for k in keep} for m in tm7]
    out["run_3b_train"] = [{k: m.get(k) for k in keep} for m in tm3]
    out["run_7b_train_summary"] = json.loads((run7 / "train" / "train_summary.json").read_text(encoding="utf-8"))
    out["run_3b_train_summary"] = json.loads((res / "train_summary.json").read_text(encoding="utf-8"))

    blocks: dict[int, dict] = {}
    for t in load_jsonl(run7 / "train" / "train_trajectories.jsonl"):
        b = (int(t["step"]) // 25) * 25
        blk = blocks.setdefault(b, {"n": 0, "patterns": collections.Counter()})
        blk["n"] += 1
        blk["patterns"][(t["fault_type"], canonical_patch(t["raw_completion"]))] += 1
    def modal_share(counter: collections.Counter, family: str) -> dict:
        fam = {k: n for k, n in counter.items() if k[0] == family}
        total = sum(fam.values())
        top = max(fam.values()) if fam else 0
        return {"modal": top, "total": total, "share": (top / total) if total else 0.0}

    out["run_7b_diversity"] = [
        {
            "block_start": b,
            "n_rollouts": v["n"],
            "distinct_completions": len(v["patterns"]),  # whitespace removed before comparing
            "modal_share_by_family": {f: modal_share(v["patterns"], f) for f in ("gravity_hold", "reversal_windup")},
        }
        for b, v in sorted(blocks.items())
    ]

    # 5) Production-run 3B reports (base vs adapter, same run).
    for name in ("report_test", "report_stress"):
        rj = json.loads((res / name / "report.json").read_text(encoding="utf-8"))
        out[f"run_3b_{name}"] = {k: rj[k] for k in ("split", "tier", "base", "adapter", "macro_delta") if k in rj}

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1, default=float) + "\n", encoding="utf-8")
    print("wrote", OUT, f"({OUT.stat().st_size / 1024:.0f} KiB)")


if __name__ == "__main__":
    main()

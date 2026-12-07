"""Render the README figures from the committed results in docs/results/.

Needs matplotlib only (no GPU, no Exudyn). Writes SVGs to docs/figures/.

Usage:  python scripts/make_readme_figures.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "docs" / "results"
FIG = ROOT / "docs" / "figures"

# Palette: validated categorical slots 1-2 (blue, orange) for the two trained adapters,
# neutral gray for untuned base models, status red only for the safety limit.
BLUE, ORANGE, GRAY, GRAY_LIGHT = "#257de0", "#f47230", "#9a9a9a", "#d9d9d9"
CRITICAL = "#d03b3b"
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "text.color": INK,
    "axes.labelcolor": INK_2,
    "axes.edgecolor": GRID,
    "axes.linewidth": 0.8,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "svg.fonttype": "none",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def _save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name, bbox_inches="tight", pad_inches=0.15)
    preview = os.environ.get("FIG_PREVIEW_DIR")  # optional PNG copies for quick visual checks
    if preview:
        fig.savefig(Path(preview) / name.replace(".svg", ".png"), bbox_inches="tight", pad_inches=0.15, dpi=110)
    plt.close(fig)
    print("wrote", FIG / name)


def leaderboard(summary: dict, cf: dict) -> None:
    """Pass@1 on held-out test tickets: easy and medium tier, six policies."""
    bench = summary["benchmark"]
    seven = summary["run_7b_evals"]
    order = [  # fixed entity order in both panels
        ("7B + RLVR (trained on medium)", BLUE),
        ("3B + RLVR (trained on easy)", ORANGE),
        ("Qwen2.5-Coder-32B", GRAY),
        ("Qwen2.5-Coder-14B", GRAY),
        ("Qwen2.5-Coder-7B", GRAY),
        ("Qwen2.5-Coder-3B", GRAY),
    ]
    bench_label = {
        "3B + RLVR (trained on easy)": "Qwen2.5-Coder-3B-Exudyn-RLVR",
        "Qwen2.5-Coder-32B": "Qwen2.5-Coder-32B-Instruct",
        "Qwen2.5-Coder-14B": "Qwen2.5-Coder-14B-Instruct",
        "Qwen2.5-Coder-7B": "Qwen2.5-Coder-7B-Instruct",
        "Qwen2.5-Coder-3B": "Qwen2.5-Coder-3B-Instruct",
    }

    def row(panel: str, name: str) -> dict:
        if name.startswith("7B + RLVR"):
            return seven[panel]["adapter"]
        return next(m for m in bench[panel] if m["label"] == bench_label[name])

    # Constant-template baseline (no model): share of test tickets passed by one fixed patch per family.
    tmpl = [c for c in cf["candidates"] if c["id"] in ("G2", "W2")]
    tmpl_test = sum(c["splits"]["test"]["passed"] for c in tmpl) / sum(c["splits"]["test"]["total"] for c in tmpl)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), sharey=True)
    for ax, panel, title in [
        (axes[0], "test/medium", "Test tickets, medium prompts (qualitative instructions)"),
        (axes[1], "test/easy", "Test tickets, easy prompts (formula hints)"),
    ]:
        ys = list(range(len(order)))[::-1]
        for y, (name, color) in zip(ys, order):
            m = row(panel, name)
            p, (lo, hi) = m["macro_pass_at_1"] * 100, [v * 100 for v in m["macro_pass_at_1_ci95"]]
            ax.barh(y, p, height=0.56, color=color, zorder=3)
            ax.plot([lo, hi], [y, y], color=INK, lw=1.2, zorder=4, solid_capstyle="butt")
            ax.text(max(hi, p) + 2, y, f"{p:.0f}%", va="center", ha="left", fontsize=9.5, color=INK)
        if panel == "test/medium":
            ax.axvline(tmpl_test * 100, color=INK_2, lw=1.0, zorder=2)
            n_pass = sum(c["splits"]["test"]["passed"] for c in tmpl)
            n_tot = sum(c["splits"]["test"]["total"] for c in tmpl)
            ax.text(tmpl_test * 100 - 2, 2.5, f"one fixed patch per\nfault family, no model:\n{n_pass}/{n_tot} test tickets",
                    ha="right", va="center", fontsize=8.5, color=INK_2)
        ax.set_xlim(0, 112)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xticklabels(["0", "25", "50", "75", "100%"])
        ax.set_title(title, fontsize=10.5, loc="left", color=INK)
        ax.grid(axis="y", visible=False)
        ax.set_yticks(ys)
        ax.set_yticklabels([n for n, _ in order])
    axes[0].set_xlabel("pass@1 (macro over 12 tickets, 8 draws each, T = 1.0)")
    axes[1].set_xlabel("7B adapter here = transfer, never trained on easy")
    fig.tight_layout(w_pad=2.5)
    _save(fig, "leaderboard_test.svg")


def training_7b(summary: dict) -> None:
    """Run 2 (7B, medium): train pass rate, checkpoint evals, zero-advantage share, policy diversity."""
    tm = summary["run_7b_train"]
    steps = [m["step"] + 1 for m in tm]

    def rolling(vals: list[float], w: int = 5) -> list[float]:
        return [sum(vals[max(0, i - w + 1): i + 1]) / len(vals[max(0, i - w + 1): i + 1]) for i in range(len(vals))]

    fig, axes = plt.subplots(3, 1, figsize=(8.6, 7.4), sharex=True,
                             gridspec_kw={"height_ratios": [2.2, 1.1, 1.1], "hspace": 0.32})

    ax = axes[0]
    ax.plot(steps, [100 * v for v in rolling([m["pass_rate"] for m in tm])], color=GRAY, lw=1.6,
            label="train rollouts (5-step mean)", zorder=3)
    for key, color, label in [("test/medium", BLUE, "held-out test (12 tickets)"),
                              ("stress/medium", ORANGE, "stress (4 tickets)")]:
        pts = summary["run_7b_checkpoints"][key]
        xs = [p["step"] for p in pts]
        ys = [100 * p["macro_pass_at_1"] for p in pts]
        ax.plot(xs, ys, color=color, lw=2, marker="o", ms=7, mec="white", mew=1.5, label=label, zorder=4)
    final = summary["run_7b_evals"]["stress/medium"]["adapter"]
    ax.plot([200], [100 * final["macro_pass_at_1"]], marker="D", ms=6, color=ORANGE, mec="white", mew=1.2,
            ls="none", zorder=5, label=f"stress, final-adapter eval ({final['n_passed']}/{final['n_graded']})")
    ax.text(203, 100, "test 96/96", va="center", fontsize=8.5, color=INK)
    ax.text(203, 75, "stress 24/32\n(snapshot)", va="center", fontsize=8.5, color=INK)
    ax.set_ylim(-3, 105)
    ax.set_ylabel("pass rate (%)")
    ax.set_title("Run 2: Qwen2.5-Coder-7B + LoRA, GRPO on medium prompts (group 16, KL 0.02)",
                 loc="left", fontsize=10.5, color=INK)
    ax.legend(loc="lower right", frameon=False, fontsize=8.5)

    ax = axes[1]
    za = [100 * m["step_zero_adv_groups"] / m["n_groups_batch"] for m in tm]
    ax.plot(steps, rolling(za, 10), color=INK_2, lw=1.6)
    ax.set_ylim(-3, 105)
    ax.set_ylabel("equal-reward groups\n(%, 10-iter. mean)")
    ax.text(4, 97, "all 16 samples in the group got the same\nreward: zero advantage, no gradient",
            fontsize=8.5, color=INK_2, va="top")

    ax = axes[2]
    div = summary["run_7b_diversity"]
    ax.bar([d["block_start"] + 12.5 for d in div], [d["distinct_completions"] for d in div], width=21,
           color=GRAY_LIGHT, edgecolor="none", zorder=3)
    for d in div:
        ax.text(d["block_start"] + 12.5, d["distinct_completions"] * 1.15, str(d["distinct_completions"]),
                ha="center", va="bottom", fontsize=8, color=INK_2)
    ax.set_yscale("log")
    ax.set_ylim(10, 2500)
    ax.set_ylabel("distinct outputs per\n800 rollouts (log)")
    ax.text(224, 1500, "whitespace removed before comparing", ha="right", va="top", fontsize=8, color=INK_2)
    ax.set_xlabel("training iteration (2 groups × 16 completions each)")
    ax.set_xlim(0, 225)
    ax.set_xticks([0, 50, 100, 150, 200])
    _save(fig, "training_7b.svg")


def stress_trace(traces: dict) -> None:
    """Angular speed on stress_reve_01, light-payload lift: reference vs learned clamp-only integrator."""
    plant = traces["plant"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.3), gridspec_kw={"width_ratios": [1.0, 1.0], "wspace": 0.28})
    series = [("W1", BLUE, "reference: conditional freeze + clamp"),
              ("W2", ORANGE, "learned 7B patch: clamp only")]
    for ax, key, ylabel in [(axes[0], "omega", "angular speed ω (rad/s)"),
                            (axes[1], "u_applied", "applied torque (N·m)")]:
        for cid, color, label in series:
            rec = traces["patches"][cid]
            tr = rec["traces"]["sc_light_reversal"]
            t = [x for x in tr["t"] if x <= 0.8]
            y = list(tr[key][: len(t)])
            ev = rec.get("first_violation")
            if key == "omega" and ev is not None:
                # The per-tick trace stops before the violating physics substep; draw up to the event itself.
                t, y = t + [ev["t"]], y + [ev["omega"]]
            ax.plot(t, y, color=color, lw=2, label=label, zorder=3)
            if key == "omega" and ev is not None:
                ax.plot([ev["t"]], [ev["omega"]], marker="X", ms=9, color=color, mec="white", mew=1.2, zorder=5)
                ax.annotate(f"first speed violation:\n{ev['omega']:.3f} rad/s at {ev['t']:.3f} s,\nepisode stopped",
                            xy=(ev["t"], ev["omega"]), xytext=(0.37, 2.45), fontsize=8.5, color=INK,
                            arrowprops={"arrowstyle": "-", "color": INK_2, "lw": 0.8})
        if key == "omega":
            ax.axhline(plant["omega_max"], color=CRITICAL, lw=1.2, zorder=2)
            ax.text(0.79, plant["omega_max"] + 0.06, "hard limit 3.5 rad/s  →  reward 0", color=CRITICAL,
                    ha="right", va="bottom", fontsize=8.5)
            ax.set_ylim(-0.3, 4.1)
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False, fontsize=8.5)
        else:
            ax.axhline(plant["tau_max"], color=INK_2, lw=0.8, zorder=2)
            ax.text(0.79, plant["tau_max"] - 0.4, "actuator limit τ_max", color=INK_2, ha="right", va="top", fontsize=8.5)
        ax.set_xlim(0, 0.8)
        ax.set_xlabel("time (s), initial lift with light payload")
        ax.set_ylabel(ylabel)
    fig.suptitle("stress_reve_01: the one ticket where clamp-only anti-windup is not enough", x=0.01, ha="left",
                 fontsize=10.5, color=INK, y=1.02)
    _save(fig, "stress_reve_01.svg")


def main() -> None:
    summary = json.loads((RES / "summary.json").read_text(encoding="utf-8"))
    cf = json.loads((RES / "counterfactual_medium.json").read_text(encoding="utf-8"))
    traces = json.loads((RES / "stress_reve_01_traces.json").read_text(encoding="utf-8"))
    leaderboard(summary, cf)
    training_7b(summary)
    stress_trace(traces)


if __name__ == "__main__":
    main()

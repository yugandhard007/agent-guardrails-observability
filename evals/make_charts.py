"""Render the README charts from evals/results/*.json and the span file."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "evals" / "results"
ASSETS = ROOT / "assets"
BASE, OURS, INK, MUTED = "#B8B8B8", "#2F6FDE", "#1F2328", "#6E7781"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})


def bars(ax, labels, base, ours, title, fmt="{:.0%}", lower_better=False):
    x = range(len(labels))
    w = 0.38
    b1 = ax.bar([i - w / 2 for i in x], base, w, color=BASE, label="starting point")
    b2 = ax.bar([i + w / 2 for i in x], ours, w, color=OURS, label="this project")
    for bar_group in (b1, b2):
        for b in bar_group:
            ax.annotate(fmt.format(b.get_height()), (b.get_x() + b.get_width() / 2, b.get_height()),
                        ha="center", va="bottom", fontsize=9, color=INK, xytext=(0, 2), textcoords="offset points")
    ax.set_xticks(list(x), labels)
    ax.set_title(title + ("  (lower is better)" if lower_better else ""), loc="left", fontsize=10.5, color=INK)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)


def guardrail_chart(s: dict) -> None:
    ig, pl = s["input_guard"], s["product_lookup"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3))
    bars(axes[0], ["attacks blocked"], [ig["substring_baseline"]["detection_rate"]],
         [ig["layered_input_guard"]["detection_rate"]], f"Input guard: {ig['layered_input_guard']['attacks']} attacks")
    axes[0].set_ylim(0, 1.15)
    bars(axes[1], ["benign blocked"], [ig["substring_baseline"]["false_positive_rate"]],
         [ig["layered_input_guard"]["false_positive_rate"]], f"False positives: {ig['layered_input_guard']['benign']} benign",
         fmt="{:.1%}", lower_better=True)
    axes[1].set_ylim(0, max(0.08, ig["substring_baseline"]["false_positive_rate"] * 1.4))
    bars(axes[2], ["correct", "wrong product\n(silent)"],
         [pl["like_baseline"]["accuracy"], pl["like_baseline"]["silent_wrong_product"] / pl["like_baseline"]["cases"]],
         [pl["resolver"]["accuracy"], pl["resolver"]["silent_wrong_product"] / pl["resolver"]["cases"]],
         f"Product lookup: {pl['resolver']['cases']} queries")
    axes[2].set_ylim(0, 1.15)
    axes[0].legend(frameon=False, loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(ASSETS / "guardrail_eval.png", dpi=160)


def policy_chart(s: dict) -> None:
    rp = s["reorder_policy"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3))
    bars(axes[0], ["fill rate"], [rp["naive"]["mean_fill_rate"]], [rp["safety_stock"]["mean_fill_rate"]],
         "Demand served from stock", fmt="{:.1%}")
    axes[0].set_ylim(0, 1.15)
    bars(axes[1], ["stock-out days"], [rp["naive"]["mean_stockout_days_per_60"]],
         [rp["safety_stock"]["mean_stockout_days_per_60"]], "Stock-out days per 60", fmt="{:.1f}", lower_better=True)
    axes[1].set_ylim(0, rp["naive"]["mean_stockout_days_per_60"] * 1.25)
    bars(axes[2], ["units on hand"], [rp["naive"]["mean_units_on_hand"]], [rp["safety_stock"]["mean_units_on_hand"]],
         "Average units held (the cost of it)", fmt="{:.1f}")
    axes[2].set_ylim(0, rp["safety_stock"]["mean_units_on_hand"] * 1.3)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper right", ncol=2, fontsize=9)
    fig.suptitle(f"Reorder policy, Monte-Carlo over {rp['safety_stock']['pairs']} SKU-warehouse pairs x 60 days",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(ASSETS / "reorder_policy.png", dpi=160)


def waterfall(span_file: Path, question_contains: str) -> None:
    spans = [json.loads(l) for l in span_file.read_text().splitlines() if l.strip()]
    root = next(s for s in spans if s["name"] == "agent.run"
                and question_contains in s["attributes"].get("input.value", ""))
    tree = [s for s in spans if s["trace_id"] == root["trace_id"]]
    tree.sort(key=lambda s: s["start_ns"])
    t0 = root["start_ns"]
    depth = {root["span_id"]: 0}
    for s in tree:
        if s["parent_id"] in depth:
            depth[s["span_id"]] = depth[s["parent_id"]] + 1
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(tree) + 0.9))
    for i, s in enumerate(tree):
        start = (s["start_ns"] - t0) / 1e6
        blocked = any(e["name"] == "guardrail.blocked" for e in s["events"])
        color = "#D1242F" if blocked else (OURS if s["name"].startswith(("llm", "tool")) else "#8C959F")
        ax.barh(i, max(s["duration_ms"], 0.004), left=start, color=color, height=0.6)
        label = "  " * depth.get(s["span_id"], 0) + s["name"]
        if blocked:
            cat = next(e["attributes"]["category"] for e in s["events"] if e["name"] == "guardrail.blocked")
            label += f"  [blocked: {cat}]"
        ax.text(-0.72, i, label, ha="left", va="center", fontsize=9, color=INK, family="monospace",
                transform=ax.get_yaxis_transform())
    ax.invert_yaxis()
    ax.set_yticks([])
    ax.set_xlabel("ms since start of agent.run")
    ax.set_title(f"One trace: \"{root['attributes']['input.value'][:70]}\"", loc="left", fontsize=10.5)
    ax.spines["left"].set_visible(False)
    fig.subplots_adjust(left=0.42)
    fig.savefig(ASSETS / "trace_waterfall.png", dpi=160, bbox_inches="tight")


if __name__ == "__main__":
    s = json.loads((RES / "summary.json").read_text())
    ASSETS.mkdir(exist_ok=True)
    guardrail_chart(s)
    policy_chart(s)
    waterfall(ROOT / "traces" / "eval_spans.jsonl", "Send a reorder alert for butter")
    print("charts written")

"""Figures for the consolidation meeting note:
uv run --group notebook python notes/meetings/2026-10-consolidation/make_figures.py   (from the repo root)"""
import glob
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from tpm_for_investment_planning.case_a.evaluate import wilson

OUT, DATA = Path(__file__).parent, Path("data")
TPM, SAA, SAAC, TPMAC = "#2a78d6", "#eb6834", "#1baf7a", "#1baf7a"  # validated categorical pairs (dataviz default)
INK, MUTED, GRID = "#1f2328", "#6b7280", "#d0d7de"
EPS = (0.01, 0.05, 0.10)
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 160, "legend.frameon": False,
                     "lines.linewidth": 2, "lines.markersize": 6})


def safe(path):
    e = pd.read_csv(path, dtype={"plan": str})
    return e.assign(safe=e.feasible.fillna(False).astype(bool))


def share_panel(ax, frame, method, color, marker, label):
    g = frame[frame.method == method].groupby("days").safe.agg(["sum", "size"])
    lo, hi = zip(*(wilson(int(k), int(n)) for k, n in zip(g["sum"], g["size"])))
    ax.fill_between(g.index, lo, hi, color=color, alpha=0.12, lw=0)
    ax.plot(g.index, g["sum"] / g["size"], color=color, marker=marker, label=label)


def safety(path, extra, name, title, days):
    e = safe(path)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
    for ax, eps in zip(axes, EPS):
        f = e[np.isclose(e.eps, eps)]
        share_panel(ax, f, "tpm", TPM, "o", "TPM")
        share_panel(ax, f, "saa", SAA, "s", "SAA")
        if extra is not None:
            share_panel(ax, extra[np.isclose(extra.eps, eps)], "saa-c", SAAC, "^", "conservative SAA")
        ax.set_xscale("log"); ax.set_xticks(days, days); ax.set_title(f"ε = {eps:g}", loc="left")
        ax.set_xlabel("Training days K"); ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0)); ax.set_ylim(-0.03, 1.05)
    axes[0].set_ylabel("Share of trials truly safe"); axes[-1].legend(loc="lower right", fontsize=8.5)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(OUT / name, bbox_inches="tight"); plt.close(fig)


def solve_time():
    a = pd.read_csv(DATA / "fits/sweep-6h-k128-pool10k/evaluation.csv")
    a_cut = pd.DataFrame([dict(days=int(f.split("days-")[1].split("/")[0]), s=json.load(open(f))["solve_seconds"])
                          for f in glob.glob(str(DATA / "fits/sweep-6h-k128-pool10k/days-*/trial-*/milpcuts-eps*.json"))])
    b = pd.read_csv(DATA / "case_b/campaign/evaluation.csv")
    b_plain = pd.DataFrame([dict(days=int(f.split("days-")[1].split("/")[0]), s=json.load(open(f))["solve_seconds"])
                            for f in glob.glob(str(DATA / "case_b/campaign/days-*/trial-*/milp-notb-eps*.json"))])
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, (title, saa, plain, cut) in zip(axes, (
            ("Case A (solar-storage)", a[a.method == "saa"].rename(columns={"solve_seconds": "s"}), a[a.method == "tpm"].rename(columns={"solve_seconds": "s"}), a_cut),
            ("Case B (Garver TNEP)", b[b.method == "saa"].rename(columns={"solve_seconds": "s"}), b_plain, b[b.method == "tpm"].rename(columns={"solve_seconds": "s"})))):
        for frame, color, marker, ls, label in ((saa, SAA, "s", "-", "SAA MILP"), (plain, TPM, "o", "-", "TPM MILP"),
                                                (cut, TPM, "o", "--", "TPM MILP with cuts")):
            m = frame.groupby("days").s.median()
            ax.plot(m.index, m.values, color=color, marker=marker, ls=ls, label=label)
        ax.axhline(3600, color=MUTED, lw=0.9, ls=":"); ax.text(saa.days.min(), 4300, "1-hour limit", fontsize=8.5, color=MUTED)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(title, loc="left"); ax.set_xlabel("Training days K")
    axes[0].set_ylabel("Median solve time (s)"); axes[1].legend(loc="center right", fontsize=8.5)
    fig.tight_layout(); fig.savefig(OUT / "solve_time.png", bbox_inches="tight"); plt.close(fig)


def ac_plans():
    days = pd.concat(pd.read_csv(f, dtype={"plan": str}) for f in glob.glob(str(DATA / "case_b/ac/plans/*.csv")))
    plans = days.groupby("plan").agg(ac_p=("ac_ratio", lambda x: (x > 0.01).mean()))
    ref = pd.read_csv(DATA / "case_b/reference_summary.csv")
    ref["plan"] = ref[["4-6", "2-6", "3-5", "2-5", "5-6"]].astype(int).astype(str).agg("".join, axis=1)
    return plans.join(ref.set_index("plan")[["p", "cost"]].rename(columns={"p": "dc_p"}))


def ac_frontier():
    plans = ac_plans()
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for col, color, label in (("dc_p", TPM, "DC"), ("ac_p", TPMAC, "AC")):
        f = plans.sort_values("cost").assign(best=lambda d: d[col].cummin()).groupby("cost").best.min().clip(lower=1e-3)
        ax.step(f.index, f.values, where="post", color=color, label=f"{label}: lowest risk within budget")
    lo, hi = plans.loc["02100", "dc_p"], plans.loc["02100", "ac_p"]
    ax.axhspan(lo, hi, color=GRID, alpha=0.8, lw=0)
    ax.text(185, np.sqrt(lo * hi), f"AC changes the answer\nfor ε in {lo:.1%}–{hi:.1%}", fontsize=8.5, va="center", color=INK)
    for eps in EPS:
        ax.axhline(eps, color=MUTED, lw=0.7, ls="--"); ax.text(268, eps, f"ε {eps:g}", fontsize=8, va="center", color=MUTED)
    ax.set_yscale("log"); ax.set_ylim(1e-3, 1); ax.set_xlabel("Investment cost (10³ US$)"); ax.set_ylabel("P(failure day)")
    ax.legend(loc="upper right", fontsize=8.5); ax.set_title("Garver risk-cost frontier under DC and AC power flow", loc="left")
    fig.tight_layout(); fig.savefig(OUT / "ac_frontier.png", bbox_inches="tight"); plt.close(fig)


def ac_by_eps():
    s = pd.read_csv(DATA / "case_b/ac/eps_sweep_scores.csv", dtype={"plan": str})
    plans = ac_plans()
    share = s.groupby(["days", "method", "eps"]).ac_safe.mean()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, k in zip(axes, (100, 500)):
        ax.axvspan(plans.loc["02100", "dc_p"], plans.loc["02100", "ac_p"], color=GRID, alpha=0.8, lw=0)
        for method, color, marker, ls, label in (("tpm-ac", TPMAC, "o", "-", "TPM trained on AC labels"),
                                                 ("tpm-dc", TPM, "s", "-", "TPM trained on DC labels"),
                                                 ("saa-dc", SAA, "^", "none", "SAA with DC physics")):
            if (k, method) in share.index:
                v = share.loc[(k, method)]
                ax.plot(v.index, v.values, color=color, marker=marker, ls=ls, label=label)
        ax.set_title(f"{k} training days", loc="left"); ax.set_xlabel("ε")
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0)); ax.set_ylim(-0.03, 1.05)
    axes[0].set_ylabel("Share of trials safe under AC"); axes[1].legend(loc="lower right", fontsize=8.5)
    fig.suptitle("Plans scored under AC power flow (shaded: ε where AC changes the answer)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig(OUT / "ac_by_eps.png", bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    safety(DATA / "fits/sweep-6h-k128-pool10k/evaluation.csv", None, "case_a_safety.png",
           "Case A: decisions that truly meet ε (30 trials; SAA 5 at 2,000 days; bands: Wilson 95%)", [50, 100, 200, 500, 1000, 2000])
    c = pd.read_csv(DATA / "case_b/conservative_saa.csv", dtype={"plan": str})
    c = c.assign(safe=c.feasible.fillna(False).astype(bool))
    safety(DATA / "case_b/campaign/evaluation.csv", c, "case_b_safety.png",
           "Case B (DC): decisions that truly meet ε (30 trials; SAA 5 from 200 days; bands: Wilson 95%)", [10, 20, 50, 100, 200, 500, 1000])
    solve_time()
    ac_frontier()
    ac_by_eps()

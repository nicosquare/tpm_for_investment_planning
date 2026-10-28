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


def share_panel(ax, frame, method, color, marker, label, ls="-", band=True):
    g = frame[frame.method == method].groupby("days").safe.agg(["sum", "size"])
    lo, hi = zip(*(wilson(int(k), int(n)) for k, n in zip(g["sum"], g["size"])))
    if band:
        ax.fill_between(g.index, lo, hi, color=color, alpha=0.12, lw=0)
    ax.plot(g.index, g["sum"] / g["size"], color=color, marker=marker, ls=ls, label=label)
    few = g["size"] < 30  # hollow: sizes with only 5 trials, where the band is wide
    ax.plot(g.index[few], (g["sum"] / g["size"])[few], ls="", marker=marker, color=color, mfc="white", mew=1.5)


def safety(path, extra, name, title, days, limit_from=None):
    e = safe(path)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
    for ax, eps in zip(axes, EPS):
        f = e[np.isclose(e.eps, eps)]
        share_panel(ax, f, "tpm", TPM, "o", "TPM")
        share_panel(ax, f, "saa", SAA, "s", "SAA")
        if extra is not None:
            share_panel(ax, extra[np.isclose(extra.eps, eps)], "saa-c", SAAC, "^", "conservative SAA")
        if limit_from:
            ax.axvspan(np.sqrt(limit_from * days[days.index(limit_from) - 1]), days[-1] * 1.3, color=GRID, alpha=0.35, lw=0, zorder=0)
            ax.text(limit_from, 0.02, "SAA solves stop\nat the 1-hour limit", fontsize=8, color=MUTED)
        ax.set_xscale("log"); ax.set_xticks(days, days); ax.set_title(f"ε = {eps:g}", loc="left")
        ax.set_xlabel("Training days K"); ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0)); ax.set_ylim(-0.03, 1.05)
    axes[0].set_ylabel("Share of trials truly safe"); axes[0].legend(loc="upper left", fontsize=8.5)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(OUT / name, bbox_inches="tight"); plt.close(fig)


def rts24_safety():
    root = DATA / "case_b/rts24"
    s = pd.concat([pd.read_csv(root / "campaign-w10/scores.csv"),
                   pd.read_csv(root / "campaign/scores.csv").query("method == 'tpm'").assign(method="tpm-w0")])
    days = [10, 20, 50, 100, 200, 500, 1000]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
    for ax, eps in zip(axes, EPS):
        f = s[np.isclose(s.eps, eps)]
        share_panel(ax, f, "tpm", TPM, "o", "TPM (failure-weighted loss)")
        share_panel(ax, f, "tpm-w0", TPM, "o", "TPM, joint MLE only", ls=":", band=False)
        share_panel(ax, f, "saa", SAA, "s", "SAA")
        share_panel(ax, f, "saa-c", SAAC, "^", "conservative SAA")
        ax.axvspan(70, days[-1] * 1.3, color=GRID, alpha=0.35, lw=0, zorder=0)
        ax.set_xscale("log"); ax.set_xticks(days, days); ax.set_title(f"ε = {eps:g}", loc="left"); ax.set_xlabel("Training days K")
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0)); ax.set_ylim(-0.03, 1.05)
    axes[0].set_ylabel("Share of trials truly safe"); axes[0].legend(loc="upper left", fontsize=8)
    fig.suptitle("RTS-24: decisions that truly meet ε (TPM 30 trials; hollow: SAA 10 / 5 trials; shaded: SAA at the 1-hour limit)",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(OUT / "rts24_safety.png", bbox_inches="tight"); plt.close(fig)


def solve_time():
    a = pd.read_csv(DATA / "fits/sweep-6h-k128-pool10k/evaluation.csv")
    a_plain = pd.DataFrame([dict(days=int(f.split("days-")[1].split("/")[0]), s=json.load(open(f))["solve_seconds"])
                            for f in glob.glob(str(DATA / "fits/sweep-6h-k128-pool10k/days-*/trial-*/milp-pwl-eps*.json"))])  # original no-cut solves
    b = pd.read_csv(DATA / "case_b/campaign/evaluation.csv")
    b_plain = pd.DataFrame([dict(days=int(f.split("days-")[1].split("/")[0]), s=json.load(open(f))["solve_seconds"])
                            for f in glob.glob(str(DATA / "case_b/campaign/days-*/trial-*/milp-notb-eps*.json"))])
    r = pd.read_csv(DATA / "case_b/rts24/campaign-w10/scores.csv").rename(columns={"seconds": "s"})
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8), sharey=True)
    for ax, (title, saa, plain, cut) in zip(axes, (
            ("Case A (solar-storage)", a[a.method == "saa"].rename(columns={"solve_seconds": "s"}), a_plain, a[a.method == "tpm"].rename(columns={"solve_seconds": "s"})),
            ("Case B (Garver TNEP)", b[b.method == "saa"].rename(columns={"solve_seconds": "s"}), b_plain, b[b.method == "tpm"].rename(columns={"solve_seconds": "s"})),
            ("Case B at scale (RTS-24)", r[r.method == "saa"], None, r[r.method == "tpm"]))):
        for frame, color, marker, ls, label in ((saa, SAA, "s", "-", "SAA MILP"), (plain, TPM, "o", ":", "TPM MILP, PWL only, no cuts"),
                                                (cut, TPM, "o", "-", "TPM MILP (canonical: cuts, exact-risk check)")):
            if frame is None:
                continue
            m = frame.groupby("days").s.median()
            ax.plot(m.index, m.values, color=color, marker=marker, ls=ls, label=label)
        ax.axhline(3600, color=MUTED, lw=0.9, ls=":"); ax.text(saa.days.min(), 4300, "1-hour limit", fontsize=8.5, color=MUTED)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(title, loc="left"); ax.set_xlabel("Training days K")
    axes[0].set_ylabel("Median solve time (s)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("All cases: SAA MILP 1-hour limit, 9 threads; TPM MILP 10-minute limit, 3 threads (same server)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(OUT / "solve_time.png", bbox_inches="tight"); plt.close(fig)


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


OUTCOMES = [("safe, optimum's cost", "#0ca30c", None), ("safe, overpaid", "#fab219", None),
            ("indistinguishable from ε", "#b8b7b1", "//"), ("unsafe", "#d03b3b", None), ("no decision", "white", None)]


def outcome(row, opt):
    """Outcome of one decision: truth interval (lo, hi) against eps, and cost against the optimum's."""
    if not isinstance(row.plan, str):
        return "no decision"
    if row.lo > row.eps:
        return "unsafe"
    if row.hi > row.eps:
        return "indistinguishable from ε"
    return "safe, optimum's cost" if row.cost <= opt[row.eps] + 1e-9 else "safe, overpaid"


def outcome_bars(ax, frame, x, ticks, width=0.75):
    """100% stacked bars of the outcome shares per x value (positions 0..n-1, labelled with ticks)."""
    share = frame.groupby(x).outcome.value_counts(normalize=True).unstack(fill_value=0).reindex(ticks, fill_value=0)
    bottom = np.zeros(len(ticks))
    for name, color, hatch in OUTCOMES:
        v = share.get(name, pd.Series(0, index=ticks)).to_numpy()
        ax.bar(range(len(ticks)), v, width, bottom=bottom, color=color, hatch=hatch, edgecolor="white" if color != "white" else MUTED,
               linewidth=0.8 if color == "white" else 0.6, label=name)
        bottom += v
    ax.set_xticks(range(len(ticks)), [f"{t:g}" for t in ticks]); ax.set_ylim(0, 1); ax.grid(axis="x", visible=False)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))


def case_a_outcomes():
    e = pd.read_csv(DATA / "fits/sweep-6h-k128-pool10k/evaluation.csv")
    r = pd.read_csv(DATA / "studies/reference_summary.csv")
    r["design"] = r.battery_option_id.str[4:] + "+" + r.solar_option_id.str[3:]
    opt = {eps: r[r.p <= eps].cost.min() for eps in EPS}
    e = e.drop(columns=["cost"]).merge(r[["design", "lo", "hi", "cost"]], on="design", how="left")
    e["plan"] = e.design.where(e.status == "ok")
    e["outcome"] = [outcome(row, opt) for row in e.itertuples()]
    days = [50, 100, 200, 500, 1000, 2000]
    fig, axes = plt.subplots(2, 3, figsize=(12, 5.6), sharey=True)
    for j, eps in enumerate(EPS):
        for i, (method, label) in enumerate((("tpm", "TPM"), ("saa", "SAA"))):
            ax = axes[i, j]
            outcome_bars(ax, e[(e.method == method) & np.isclose(e.eps, eps)], "days", days)
            if i == 0: ax.set_title(f"ε = {eps:g}", loc="left")
            if j == 0: ax.set_ylabel(f"{label}\nshare of trials")
            if i == 1: ax.set_xlabel("Training days K")
    axes[0, -1].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8.5)
    fig.suptitle("Case A: outcome of each decision against the reference (Wilson 95%) and the optimum's cost", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(OUT / "case_a_outcomes.png", bbox_inches="tight"); plt.close(fig)


def ac_outcomes():
    s = pd.read_csv(DATA / "case_b/ac/eps_sweep_scores.csv", dtype={"plan": str})
    days = pd.concat(pd.read_csv(f, dtype={"plan": str}) for f in glob.glob(str(DATA / "case_b/ac/plans/*.csv")))
    k = days.assign(f=days.ac_ratio > 0.01).groupby("plan").f.agg(["sum", "size"])
    k[["lo", "hi"]] = [wilson(int(a), int(b)) for a, b in zip(k["sum"], k["size"])]
    s = s.merge(k[["lo", "hi"]], left_on="plan", right_index=True, how="left")
    opt = s.groupby("eps").ac_optimum_cost.first().to_dict()
    s["outcome"] = [outcome(row, opt) for row in s.itertuples()]
    epsilons = sorted(s.eps.unique())
    fig, axes = plt.subplots(3, 2, figsize=(12, 8), sharey=True)
    for j, d in enumerate((100, 500)):
        for i, (method, label) in enumerate((("tpm-ac", "TPM, AC labels"), ("tpm-dc", "TPM, DC labels"), ("saa-dc", "SAA, DC physics\n(ε 0.01/0.05/0.10)"))):
            ax = axes[i, j]
            outcome_bars(ax, s[(s.method == method) & (s.days == d)], "eps", epsilons)
            ax.axvspan(epsilons.index(0.03) - 0.5, epsilons.index(0.05) + 0.5, color=GRID, alpha=0.35, lw=0, zorder=0)
            if i == 0: ax.set_title(f"{d} training days", loc="left")
            if j == 0: ax.set_ylabel(f"{label}\nshare of trials")
            if i == 2: ax.set_xlabel("ε (shaded: where AC changes the answer)")
    axes[0, -1].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8.5)
    fig.suptitle("Garver under AC: outcome of each decision against the AC truth (Wilson 95%) and the AC optimum's cost", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(OUT / "ac_outcomes.png", bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    safety(DATA / "fits/sweep-6h-k128-pool10k/evaluation.csv", None, "case_a_safety.png",
           "Case A: decisions that truly meet ε (30 trials; hollow: 5 trials; bands: Wilson 95%)", [50, 100, 200, 500, 1000, 2000])
    c = pd.read_csv(DATA / "case_b/conservative_saa.csv", dtype={"plan": str})
    c = c.assign(safe=c.feasible.fillna(False).astype(bool))
    safety(DATA / "case_b/campaign/evaluation.csv", c, "case_b_safety.png",
           "Case B (DC): decisions that truly meet ε (30 trials; hollow: 5 trials; bands: Wilson 95%)", [10, 20, 50, 100, 200, 500, 1000], limit_from=500)
    solve_time()
    ac_frontier()
    case_a_outcomes()
    ac_outcomes()
    rts24_safety()

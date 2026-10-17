"""Figures for the Garver meeting note: uv run --group notebook python notes/meetings/2026-10-garver/make_figures.py"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tpm_for_investment_planning.case_b.inputs import DATA_DIR
from tpm_for_investment_planning.case_b import demand, garver, inputs, wind

OUT = Path(__file__).parent
BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1f2328", "#6b7280", "#d0d7de"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 160})


def network():
    xy = {6: (3.0, 4.3), 4: (3.0, 2.9), 2: (1.2, 2.3), 5: (4.8, 2.3), 1: (3.0, 1.4), 3: (3.0, 0.2)}
    label_at = {"4-6": (3.0, 3.6), "2-6": (2.05, 3.35), "5-6": (3.95, 3.35), "2-5": (2.1, 2.3), "3-5": (4.35, 1.05)}
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    ax.axis("off")
    ax.axhspan(3.75, 4.85, color="#eef4fb", zorder=0)
    ax.text(0.1, 4.65, "North: wind hub", color=MUTED)
    ax.text(0.1, 0.6, "South: load and\nconventional plants", color=MUTED)
    for corridor, (existing, *_rest) in garver.CORRIDORS.items():
        if existing:
            a, b = map(int, corridor.split("-"))
            ax.plot(*zip(xy[a], xy[b]), color=MUTED, lw=2.2, zorder=1)
    for corridor, most in garver.CANDIDATES.items():
        (xa, ya), (xb, yb) = (xy[int(i)] for i in corridor.split("-"))
        if garver.CORRIDORS[corridor][0]:  # existing circuit on the same corridor: draw the candidate alongside
            nx, ny = -(yb - ya), xb - xa
            shift = 0.08 / np.hypot(nx, ny)
            xa, xb, ya, yb = xa + nx * shift, xb + nx * shift, ya + ny * shift, yb + ny * shift
        ax.plot([xa, xb], [ya, yb], color=BLUE, lw=2, ls=(0, (4, 3)), zorder=1)
        ax.text(*label_at[corridor], f"{corridor}: 0–{most} × {garver.CORRIDORS[corridor][3]:g}", color=BLUE,
                fontsize=8.5, ha="center", va="center", bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=BLUE, lw=0.8),
                zorder=3)
    labels = {6: ("300 MW firm + 400 MW wind", (0, 0.35), "center"), 4: ("load 160", (0.22, 0.15), "left"),
              2: ("load 240", (-0.22, 0), "right"), 5: ("load 240", (0.22, 0), "left"),
              1: ("150 MW gen\nload 80", (0, -0.4), "center"), 3: ("360 MW gen, load 40", (0, -0.3), "center")}
    for bus, (x, y) in xy.items():
        ax.scatter(x, y, s=300, color=INK, zorder=4)
        ax.text(x, y, str(bus), color="white", ha="center", va="center", fontsize=9, weight="bold", zorder=5)
        text, (dx, dy), ha = labels[bus]
        ax.text(x + dx, y + dy, text, ha=ha, va="center", fontsize=8.5, color=INK)
    ax.plot([], [], color=MUTED, lw=2.2, label="existing line (1 circuit)")
    ax.plot([], [], color=BLUE, lw=2, ls=(0, (4, 3)), label="candidate corridor: circuits that can be added × cost (10³ US$)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.0), frameon=False, fontsize=8.5, ncol=1)
    ax.set_xlim(0.0, 6.0); ax.set_ylim(-0.25, 4.85)
    fig.savefig(OUT / "network.png", bbox_inches="tight")


def uncertainty():
    weather = inputs.weather_days()
    cf = pd.DataFrame(wind.capacity_factor(weather["wind"].to_numpy()), index=weather["wind"].index)
    loads = demand.bus_loads(weather["temperature"], seed=0)
    system = sum(frame.to_numpy() for frame in loads.values())
    days = pd.DataFrame({"wind": cf.mean(axis=1).to_numpy(), "demand": system.sum(axis=1) / 1000,
                         "month": pd.DatetimeIndex(cf.index).month})
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    monthly = days.groupby("month").mean()
    axes[0].bar(monthly.index, monthly.wind, color=BLUE, width=0.7)
    axes[0].set(title="Wind capacity factor at bus 6", xlabel="Month", ylabel="Daily mean", xticks=range(1, 13))
    axes[1].bar(monthly.index, monthly.demand, color=BLUE, width=0.7)
    axes[1].set(title="System demand", xlabel="Month", ylabel="GWh per day", xticks=range(1, 13))
    winter = days[days.month.isin((12, 1, 2))]
    top = days.demand >= days.demand.quantile(0.95)
    axes[2].scatter(days.wind[~top], days.demand[~top], s=4, color=GRID, label="all days")
    axes[2].scatter(days.wind[top], days.demand[top], s=8, color=ORANGE, label="top 5% demand days")
    axes[2].set(title="Cold days are calm days", xlabel="Daily wind capacity factor", ylabel="Demand, GWh per day")
    axes[2].legend(frameon=False, loc="upper right", markerscale=2)
    fig.tight_layout()
    fig.savefig(OUT / "uncertainty.png", bbox_inches="tight")
    print(f"top-5% demand days: {top[days.month.isin((12, 1, 2))].sum() / top.sum():.0%} in Dec-Feb, "
          f"wind {days.wind[top].mean():.3f} vs {days.wind.mean():.3f}; winter days {len(winter)}")


def reference():
    ref = pd.read_csv(DATA_DIR / "case_b/reference_summary.csv")
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    jitter = np.random.default_rng(0).uniform(-1.2, 1.2, len(ref))
    ax.errorbar(ref.cost + jitter, ref.p, yerr=[ref.p - ref.lo, ref.hi - ref.p], fmt="o", ms=4, color=BLUE,
                ecolor=BLUE, elinewidth=0.8, alpha=0.8, label="one plan (95% interval)")
    for eps in (0.10, 0.05, 0.01):
        ax.axhline(eps, color=MUTED, lw=0.9, ls="--")
        ax.text(ref.cost.max() + 4, eps, f"ε = {eps:.2f}", va="center", color=INK, fontsize=9)
    for eps, text, offset in ((0.05, "optimum ε = 0.10 and 0.05:\n2× 2-6 + 3-5, cost 80", (-135, -32)),
                              (0.01, "optimum ε = 0.01: three plans\ntie at cost 110", (-215, -6))):
        safe = ref[ref.p <= eps]
        best = safe[safe.cost == safe.cost.min()]
        ax.scatter(best.cost + jitter[best.index], best.p, s=120, facecolor="none", edgecolor=ORANGE, lw=2, zorder=5)
        ax.annotate(text, (best.cost.iloc[0] + jitter[best.index[0]], best.p.min()), xytext=offset,
                    textcoords="offset points", fontsize=8.5, color=INK, arrowprops=dict(arrowstyle="-", color=MUTED))
    twin = ref[(ref.cost == 80) & (ref.p > 0.05)].sort_values("p").iloc[[0]]
    ax.annotate(f"same cost, other topology: {twin.p.iloc[0]:.3f}", (twin.cost.iloc[0] + jitter[twin.index[0]], twin.p.iloc[0]), xytext=(15, 12),
                textcoords="offset points", fontsize=8.5, color=INK, arrowprops=dict(arrowstyle="-", color=MUTED))
    ax.set_yscale("log")
    ax.set_xlim(-10, 295)
    ax.set(xlabel="Investment cost (10³ US$; plans of equal cost spread slightly)", ylabel="P(failure day), reference", ylim=(5e-4, 1.2))
    ax.legend(frameon=False, loc="upper right")
    fig.savefig(OUT / "reference.png", bbox_inches="tight")


def saa_scaling():
    probe = pd.DataFrame({"K": [10, 20, 50, 100, 200], "variables": [6978, 13948, 34858, 69708, 139408],
                          "solve": [0.8, 6.0, 42.8, 281, 600], "limit": [False] * 4 + [True]})  # notes/case_b_instance.md
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].plot(probe.K, probe.variables / 1000, color=BLUE, marker="o")
    axes[0].set(title="SAA formulation size", xlabel="Scenario days K", ylabel="Variables (thousands)", xscale="log", yscale="log")
    axes[1].plot(probe.K, probe.solve, color=BLUE, marker="o")
    axes[1].scatter(probe.K[probe.limit], probe.solve[probe.limit], s=110, facecolor="none", edgecolor=ORANGE, lw=2, zorder=5)
    axes[1].axhline(600, color=MUTED, lw=0.9, ls="--")
    axes[1].annotate("time limit 600 s: gap 86%", (200, 600), xytext=(-175, -20), textcoords="offset points", fontsize=8.5, color=INK)
    axes[1].set(title="SAA solve time (Gurobi, 9 threads)", xlabel="Scenario days K", ylabel="Seconds", xscale="log", yscale="log")
    for ax in axes:
        ax.set_xticks(probe.K, probe.K)
    fig.tight_layout()
    fig.savefig(OUT / "saa_scaling.png", bbox_inches="tight")


if __name__ == "__main__":
    network(); uncertainty(); reference(); saa_scaling()

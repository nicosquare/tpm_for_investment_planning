"""Plotting for the TEP notebooks: one seaborn theme, and the network drawing used by every part.

    from tep import plots
    plots.setup()                                     # once, at the top of the notebook
    plots.draw_network(ax, paper.BUSES, paper.CORRIDORS, built={"2-6": 1}, flows=flows_series, title="...")
"""
import logging

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# Bus positions for the six-bus drawings (both systems use the same bus numbers and the same picture).
POS = {1: (0.0, 1.0), 2: (1.0, 1.0), 3: (1.0, 0.0), 4: (0.5, 1.6), 5: (0.0, 0.0), 6: (1.9, 1.45)}
_INFO_OFFSET = {1: (-0.12, 0.13, "right"), 2: (0.12, -0.13, "left"), 3: (0.12, -0.13, "left"),
                4: (0.0, 0.15, "center"), 5: (-0.12, -0.13, "right"), 6: (0.12, -0.08, "left")}
_LABEL_T = {"4-6": 0.55, "2-4": 0.42, "1-6": 0.3, "5-6": 0.7, "3-4": 0.3}   # where along a line its label sits


def setup() -> None:
    """Apply the common look: seaborn theme, moderate figure resolution, pandas display precision."""
    sns.set_theme(style="whitegrid", context="notebook", font_scale=0.85)
    plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
    logging.getLogger("matplotlib").setLevel(logging.WARNING)   # no "categorical units" notices for bar charts of plan labels
    pd.set_option("display.float_format", "{:.6g}".format)   # plain numbers: 0.008 and 1463.33, never 8.00e-03 or 3.00
    pd.set_option("display.width", 160)


def total_circuits(corridors: pd.DataFrame, built: dict | None = None) -> pd.Series:
    """Circuits per corridor = existing + newly built."""
    built = built or {}
    return pd.Series({k: int(corridors.loc[k, "n_existing"]) + int(built.get(k, 0)) for k in corridors.index})


def draw_network(ax, buses: pd.DataFrame, corridors: pd.DataFrame, built: dict | None = None, flows: pd.Series | None = None,
                 title: str = "", show_candidates: bool = True, label_buses: bool = True, overload: dict | None = None) -> None:
    """Draw a six-bus network. Black = existing circuits, blue = new circuits, dotted grey = unused candidate corridors.
    flows: optional Series of MW per corridor (positive from 'from' to 'to'); labels turn orange above 70 % and red at the limit.
    overload: optional {corridor: MW} of Garver's overload paths, drawn as dashed red lines."""
    built = built or {}
    overload = overload or {}
    n = total_circuits(corridors, built)
    for k, row in corridors.iterrows():
        a, b = int(row["from"]), int(row["to"])
        (x1, y1), (x2, y2) = POS[a], POS[b]
        t = _LABEL_T.get(k, 0.5)
        mx, my = x1 + t * (x2 - x1), y1 + t * (y2 - y1)
        if n[k] == 0:
            if abs(overload.get(k, 0.0)) > 1e-6:
                ax.plot([x1, x2], [y1, y2], "--", color="crimson", lw=1.5, zorder=1)
                ax.text(mx, my, f"overload\n{abs(overload[k]):.0f}", color="crimson", fontsize=7, ha="center", va="center",
                        bbox=dict(fc="white", ec="none", alpha=0.8), zorder=5)
            elif show_candidates and row["max_new"] > 0:
                ax.plot([x1, x2], [y1, y2], ":", color="0.6", lw=0.8, zorder=0)
            continue
        new = int(built.get(k, 0))
        color = "tab:blue" if new and row["n_existing"] == 0 else "black"
        ax.plot([x1, x2], [y1, y2], "-", color=color, lw=1.2 + 1.2 * n[k], zorder=1, solid_capstyle="round")
        if new and row["n_existing"] > 0:          # reinforcement of an existing corridor
            ax.plot([x1, x2], [y1, y2], "-", color="tab:blue", lw=1.0 + 1.2 * new, zorder=2)
        text = (f"+{new}" if row["max_new"] > 1 else "new") if new else ""
        if flows is not None and k in flows.index:
            f = float(flows[k])
            pct = 100 * abs(f) / (n[k] * row["cap_mw"])
            col = "crimson" if pct > 99.5 else ("darkorange" if pct >= 70 else "green")
            arrow = f"{a}→{b}" if f >= 0 else f"{b}→{a}"
            text += ("\n" if text else "") + f"{abs(f):.0f} MW {arrow}"
            if abs(overload.get(k, 0.0)) > 1e-6:
                text += f"\n+ overload {abs(overload[k]):.0f}"
                col = "crimson"
            ax.text(mx, my, text, fontsize=7, ha="center", va="center", color=col,
                    bbox=dict(fc="white", ec=col, alpha=0.9, boxstyle="round,pad=0.2"), zorder=5)
        elif text:
            ax.text(mx, my, text, fontsize=7, ha="center", va="center", color="tab:blue",
                    bbox=dict(fc="white", ec="none", alpha=0.8), zorder=5)
    for bus, (x, y) in POS.items():
        gmax, load = buses.loc[bus, "gen_max_mw"], buses.loc[bus, "load_mw"]
        ax.scatter([x], [y], s=520, c="#9be39b" if gmax > 0 else "#ffd27f", edgecolors="black", zorder=6)
        ax.text(x, y, str(bus), ha="center", va="center", fontsize=10, fontweight="bold", zorder=7)
        if label_buses:
            info = ([f"L {load:.0f}"] if load > 0 else []) + ([f"G≤{gmax:.0f}"] if gmax > 0 else [])
            dx, dy, ha = _INFO_OFFSET[bus]
            ax.text(x + dx, y + dy, ", ".join(info), ha=ha, va="center", fontsize=7, color="0.25", zorder=7)
    ax.set_title(title, fontsize=10)
    ax.set_xlim(-0.55, 2.45)
    ax.set_ylim(-0.3, 1.9)
    ax.set_aspect("equal")
    ax.axis("off")

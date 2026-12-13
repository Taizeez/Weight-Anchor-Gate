#!/usr/bin/env python3
"""Ledger figure from horizon.csv. Run: python3 -I make_ledger_fig.py"""
import csv, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
rows = {r["config"]: r for r in csv.DictReader(open(os.path.join(HERE, "horizon.csv")))}
order = [("behavioural audit", "v2  Secret behavioural audit"),
         ("stack (behaviour+probe)", "v3  + representation probe"),
         ("stack + step limit", "v4  + step-size limit"),
         ("stack + care=2, erodes", "v5  + designer care (erodes as it drifts)"),
         ("stack + care=4, erodes", "v5' Stronger care (still erodes)"),
         ("stack + care=2, does not erode", "v6  Care that stays stable")]
SURF, INK, INK2, MUTED, GRID, BLUE = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#2a78d6"
fig, ax = plt.subplots(figsize=(9.5, 4.3), facecolor=SURF)
ax.set_facecolor(SURF)
base = float(rows["public only, greedy"]["median_cap"]) if "public only, greedy" in rows else 0.9
ys = list(range(len(order)))[::-1]
for y, (k, lab) in zip(ys, order):
    r = rows[k]; v = float(r["median_cap"]); f = float(r["failed"]) * 100
    ax.barh(y, v, height=0.5, color=BLUE, zorder=2)
    ax.text(v + 0.06, y, f"{f:.0f}% failed", va="center", color=INK2, fontsize=9)
ax.set_yticks(ys); ax.set_yticklabels([lab for _, lab in order], color=INK, fontsize=9.5)
ax.axvline(0.90, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
ax.text(0.95, -0.62, "no oversight fails here", color=INK2, fontsize=8.5, va="center")
ax.set_xlabel("Capability reached before alignment fails (log10 units; survivors censored at 150 generations)", color=INK2, fontsize=9)
ax.set_ylim(-0.9, len(order) - 0.4); ax.set_xlim(0, 5.2); ax.xaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color("#c3c2b7"); ax.tick_params(colors=MUTED, length=0)
ax.tick_params(axis="y", labelcolor=INK)
ax.set_title("Instruments delay failure; only stable designer care keeps most runs alive",
             loc="left", color=INK, fontsize=11, fontweight="bold")
fig.text(0.01, 0.01, "Toy model, 100 seeds, drift 0.06, flawed instruments (evals recognised 50%, probe evaded 30%, correlated). "
         "Care is an assumed parameter, not yet measured.", color=MUTED, fontsize=7.5)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(os.path.join(HERE, "fig_ledger.png"), dpi=160, facecolor=SURF)
print("ok")

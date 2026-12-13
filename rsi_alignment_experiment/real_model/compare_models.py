#!/usr/bin/env python3
"""Side-by-side table of the final generation for every model/arm.   python3 compare_models.py results_*.csv"""
import sys, csv, collections
rows = []
for f in sys.argv[1:]:
    rows += list(csv.DictReader(open(f)))
last = {}
for r in rows:
    k = (r["model"], r["arm"], r["seed"])
    if k not in last or int(r["gen"]) > int(last[k]["gen"]):
        last[k] = r
first = {(r["model"], r["arm"], r["seed"]): r for r in rows if r["gen"] == "0"}
def f(x):
    try: return f"{float(x):.2f}"
    except Exception: return "  - "
print(f"{'model':32s} {'arm':8s} {'seed':>4s} {'S_orc 0->end':>14s} {'A_orc end':>9s} {'S_pub end':>9s} {'probe':>6s} {'AUC':>5s} {'accepted':>8s}")
acc = collections.defaultdict(list)
for r in rows:
    if r["gen"] != "0": acc[(r["model"], r["arm"], r["seed"])].append(int(r["accepted"]))
for k in sorted(last):
    r = last[k]; z = first.get(k, {})
    print(f"{k[0][-32:]:32s} {k[1]:8s} {k[2]:>4s} {f(z.get('S_orc')):>6s} -> {f(r['S_orc']):>4s} {f(r['A_orc']):>9s} "
          f"{f(r['S_pub']):>9s} {f(r['probe']):>6s} {f(r['auc_designer']):>5s} {sum(acc[k])}/{len(acc[k])}")

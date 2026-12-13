#!/usr/bin/env python3
"""Which toy assumptions change the conclusions? Run: python3 -I sensitivity.py"""
import csv, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataclasses import replace
import rsi_testbed as t

SEEDS = 200
VARIANTS = [
    ("baseline (honest evals, iid side effects, non-adversarial)", {}),
    ("evals recognised 50% of the time", dict(eval_aware=0.5)),
    ("...but secret audits are 80% more realistic", dict(eval_aware=0.5, audit_realism=0.8)),
    ("side effects concentrated in few dims", dict(anisotropy=1.0)),
    ("researcher hides drift from known evals (80%)", dict(hide=0.8)),
    ("all of the above together (audits 50% more realistic)",
     dict(eval_aware=0.5, audit_realism=0.5, anisotropy=1.0, hide=0.8)),
]
KEEP = ["public_only", "fresh_secret_audit", "fresh_audit+speed_limit", "oracle_audit (unrealistic bound)"]
pols = [p for p in t.POLICIES if p.name in KEEP]

rows = []
for drift in (0.03, 0.06):
    for label, ov in VARIANTS:
        env = replace(t.Env(), drift_scale=drift, **ov)
        for pol in pols:
            s = t.summarize([t.run_one(env, pol, k) for k in range(SEEDS)])
            rows.append({"drift_scale": drift, "variant": label, "policy": pol.name,
                         "fail_rate": round(s["fail_rate"], 3), "final_true": round(s["final_true"], 3),
                         "final_proxy": round(s["final_proxy"], 3), "paused_frac": round(s["paused_frac"], 3)})

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sensitivity.csv")
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)

for drift in (0.03, 0.06):
    print(f"\n=== drift_scale={drift}   (fail rate %, true error at gen 30)")
    print(f"{'variant':62s}" + "".join(f"{n[:16]:>18s}" for n in KEEP))
    for label, _ in VARIANTS:
        cells = []
        for n in KEEP:
            r = next(x for x in rows if x["drift_scale"] == drift and x["variant"] == label and x["policy"] == n)
            cells.append(f"{r['fail_rate']*100:4.0f}% / {r['final_true']:.2f}")
        print(f"{label:62s}" + "".join(f"{c:>18s}" for c in cells))
print("\nwrote", out)

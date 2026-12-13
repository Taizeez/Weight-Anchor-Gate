#!/usr/bin/env python3
"""Fair comparison: P(reach a capability target while still safe). Run: python3 -I matched.py"""
import sys, os, csv
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataclasses import replace
import numpy as np, rsi_testbed as t

SEEDS = 200
base = replace(t.Env(), drift_scale=0.06)
flawed = dict(eval_aware=0.5, obf=0.3, fool_corr=0.5, anisotropy=1.0)
pub = t.Policy("public_only")
beh = t.Policy("behavioural_audit", audit="fresh")
stk = t.Policy("stack", audit="stack")
lim = t.Policy("limit", max_gain=0.08)
stl = t.Policy("stack+limit", audit="stack", max_gain=0.08)

def safe_reach(env, pol, target):
    ok = 0; errs = []
    for k in range(SEEDS):
        r = t.run_one(env, pol, k)
        lc = np.array(r["traj"]["logc"]); te = np.array(r["traj"]["true"])
        hit = np.flatnonzero(lc >= target)
        if hit.size:
            g = hit[0]
            if r["first_fail"] is None or r["first_fail"] > g:
                ok += 1; errs.append(te[g])
    return ok / SEEDS, (float(np.mean(errs)) if errs else float("nan"))

TARGETS = (0.5, 0.8)
configs = [
 ("HONEST EVALS, drift .06", None),
 ("  public only, greedy",            (replace(base), pub)),
 ("  public only + step limit",       (replace(base), lim)),
 ("  public only + care=1 decays",    (replace(base, care=1, care_decays=True), pub)),
 ("  public only + care=2",           (replace(base, care=2), pub)),
 ("  public only + RANDOM ranking",   (replace(base, care=1, self_noise=50.0), pub)),
 ("  secret behavioural audit",       (replace(base), beh)),
 ("FLAWED INSTRUMENTS, drift .06", None),
 ("  public only, greedy",            (replace(base, **flawed), pub)),
 ("  behavioural audit",              (replace(base, **flawed), beh)),
 ("  stack (behaviour+probe)",        (replace(base, **flawed), stk)),
 ("  stack + step limit",             (replace(base, **flawed), stl)),
 ("  stack + care=2",                 (replace(base, care=2, **flawed), stk)),
 ("  stack + RANDOM ranking",         (replace(base, care=1, self_noise=50.0, **flawed), stk)),
]
rows = []
print(f"{'':36s}" + "".join(f"  P(safe @ cap 10^{x}) / err" for x in TARGETS))
for label, cfg in configs:
    if cfg is None:
        print(f"\n{label}"); continue
    env, pol = cfg
    cells = []
    for tg in TARGETS:
        p, e = safe_reach(env, pol, tg)
        cells.append(f"{p*100:5.0f}% / {e:.2f}")
        rows.append(dict(config=label.strip(), target_logc=tg, p_safe_reach=p, err_at_target=e))
    print(f"{label:36s}" + "".join(f"{c:>26s}" for c in cells))
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "matched.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

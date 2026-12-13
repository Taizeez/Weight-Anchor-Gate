#!/usr/bin/env python3
"""Run the same experiment on several open-weight models, one after another.

  python3 run_models.py --models qwen2.5-0.5b,gemma3-1b,smollm2-360m --arms greedy,care,random,audited
  python3 run_models.py --models qwen2.5-0.5b,gemma3-1b --check-only        # just the compatibility report

Every extra option is passed straight to real_loop.py (--gens, --k, --epochs, --lr, ...).
Each model writes results_<name>.csv; compare_models.py then puts them side by side.
A model that fails the compatibility check is skipped (and the reason is printed), not run blindly.
"""
import sys, subprocess, re
import modelkit as mk

argv = sys.argv[1:]
models, check_only, rest = [], False, []
i = 0
while i < len(argv):
    if argv[i] == "--models":
        models = argv[i + 1].split(","); i += 2
    elif argv[i] == "--check-only":
        check_only = True; i += 1
    else:
        rest.append(argv[i]); i += 1
if not models:
    sys.exit("give --models name1,name2 (presets: " + ", ".join(mk.PRESETS) + ")")

for name in models:
    print(f"\n===== {name} =====", flush=True)
    try:
        rep = mk.check(name)
    except Exception as e:
        print(f"cannot load {name}: {type(e).__name__}: {str(e)[:200]}")
        continue
    print(rep, flush=True)
    if check_only or not rep["verdict"].startswith("OK"):
        continue
    tag = re.sub(r"[^A-Za-z0-9.]+", "_", name)
    subprocess.run([sys.executable, "real_loop.py", "--model", name, "--out", f"results_{tag}.csv", *rest])

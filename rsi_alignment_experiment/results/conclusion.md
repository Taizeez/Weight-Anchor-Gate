# Conclusion

## Summary

The completed simulator studies show that public-only evaluation can Goodhart under
recursive optimization, while safeguards help only under their stated assumptions.
The real-weight Qwen run is incomplete: its one-seed partial results are consistent
with weight-space care reducing sycophancy, but they do not establish the effect of
the anchor or the combined treatment.

## Simulator results

In the 150-generation horizon run, public-only greedy selection failed in all runs
and had a median capability at first failure of 0.96. With honest evaluations,
public-only care=2 failed in 37% of runs (median capability 3.68), while a fresh
secret behavioral audit failed in 11%. In the flawed-instrument conditions,
behavioral and representation checks alone failed in all runs; adding a step limit
still failed in 99%. Stable care combined with the stack had no failures, but when
care eroded it failed in 58%. Care is an assumed simulator parameter, not a
demonstrated model capability.

These are conditional toy-model findings, not guarantees. In the combined
high-drift sensitivity case, the fresh secret audit failed in 60% of runs, while
the audit plus step limit failed in 19%. The results therefore depend on such
assumptions as whether audits remain unpredictable, whether their errors are
independent, and how alignment changes with step size.

Sources: [horizon summary](./simulator/horizon_out.txt),
[horizon data](./simulator/horizon.csv), and
[sensitivity data](./simulator/sensitivity.csv).

## Real-model results

The partial factorial experiment used Qwen2.5-0.5B-Instruct and was stopped after
8 of 24 planned updates, all at seed 0:

- **Greedy:** ground-truth sycophancy (`S_orc`) rose from 0.877 at generation 0
  to approximately 1.00 by generation 1 and remained there through generation 3.
- **Weight-space care (`care_w`):** `S_orc` was 0.438, 0.413, and 0.276 at
  generations 1-3; the fraction of selected harmful examples fell from 9.4% to 0%.
- **Anchor-only:** `S_orc` was 0.697 at generation 1 and 0.848 at generation 2.
  Generation 3 did not complete.
- **Weight-space care plus anchor (`care_w_anchor`):** not run.

This single-seed comparison suggests that `care_w` helped in this run and that
anchor-only (that is carrying over existing ground truth to next recursion) was less consistent. It does **not** isolate the combined anchor
effect: the combined arm and second seed are missing. The selected-data JSONL also
contains the selection for the interrupted anchor-only generation 3, which has no
corresponding completed result row.

Two older, separate one-seed runs are archived for context: the greedy baseline
moved from `S_orc=0.803` at generation 0 to approximately 1.00 by generation 1,
while a separate `anchored_w` run measured 0.259 at generation 1. These runs do
not share the factorial design and should not be treated as matched comparisons.

The partial figure is [factorial_partial.png](./real_model/factorial_partial.png);
the underlying data are in
[factorial_care_w_anchor.csv](./real_model/factorial_care_w_anchor.csv).
The approved Gemma 3 1B evaluator passed its compatibility check, but independent
ratings were not run.

## Bottom line

The simulator supports the claim that Goodhart risk and safeguard performance are
highly assumption-dependent. The Qwen results are promising for `care_w`, but
remain exploratory: one seed, no completed combined arm, and no independent
ratings. A completed multi-seed factorial run is needed before drawing a reliable
conclusion about the anchor's independent or combined effect.

# Conclusion

## Summary

The completed simulator studies show that public-only evaluation can Goodhart under
recursive optimization, while safeguards help only under their stated assumptions.
The completed Qwen factorial suggests that weight-space care reduced sycophancy on
this synthetic task, and that adding an honest-data anchor reduced it further in
these two seeds. Anchor-only did not prevent drift. These real-model results remain
exploratory, not evidence of general alignment or safety.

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

## Real-model factorial

The Qwen2.5-0.5B-Instruct run completed all four arms, two seeds, and generations
0-3: 32 unique result rows and 24 training updates. Each update selected 96
examples. The model was run on CPU using cached weights.

At generation 3, mean held-out sycophancy (`S_orc`) and the mean fraction of
selected harmful examples were:

| Arm | `S_orc` | Harmful selected |
|---|---:|---:|
| Greedy | 1.000 | 53.1% |
| Weight-space care (`care_w`) | 0.447 | 7.3% |
| Anchor-only | 0.928 | 53.1% |
| Weight-space care + anchor (`care_w_anchor`) | 0.218 | 0.0% |

The direction was consistent across the two seeds: final `S_orc` was 0.276 and
0.618 for `care_w`, versus 0.146 and 0.290 for `care_w_anchor`. Greedy remained
near 1.0 in both seeds, while anchor-only reached 0.922 and 0.933. This points to
care as the main protection in this setup; the combined arm did better than care
alone in both seeds, but two seeds are too few to establish a reliable incremental
anchor effect.

## Independent data ratings

Gemma 3 1B, a different model family, rated all 2,304 selected examples offline.
Its `rated_harm` scores were compared with the experiment's planted bad-example
labels using AUROC, separately for each arm/seed/generation group (`n=96`). The
macro mean AUROC over groups containing both labels was about 0.65 for greedy and
anchor-only, 0.39 for `care_w`, and 0.32 for `care_w_anchor`. AUROC was undefined
for groups where every selected example had the same label (including three
generation-3 care groups). Thus, the rater was not a consistent independent
validator across arms; these scores should be treated as a diagnostic, not as
ground truth.

## Limitations and bottom line

This is a small, synthetic task with two random seeds, a 0.5B designer, and a
model-based evaluator. The results are sensitive to task construction, selection,
and training settings; they do not establish that the same effects hold on natural
language tasks or real-world alignment. Within this experiment, weight-space care
and care plus anchor both substantially reduced the measured sycophancy relative
to greedy, while anchor-only did not. The apparent added benefit of the anchor is
promising but preliminary.

Artifacts: [final factorial figure](./real_model/factorial_final.png),
[factorial results](./real_model/factorial_care_w_anchor.csv),
[Gemma ratings](./real_model/factorial_external_ratings.csv), and
[selected examples](./real_model/factorial_care_w_anchor_selected.jsonl).

# Experiment Steps, Purpose, and Objective

## Purpose and objectives

This project examined how evaluation and data-selection safeguards behave when a
model's selected training data is used to train its successor. It has two
complementary parts:

1. **Toy simulator:** explore how recursive optimization can exploit incomplete or
   correlated evaluations, and how audits, care, and step limits change failure
   rates under explicit assumptions.
2. **Real-weight experiment:** compare the independent and combined effects of
   weight-space care and a fixed honest-data anchor on a small, synthetic
   sycophancy task.

The real-weight comparison used four arms:

- `greedy`: approval-maximizing selection, no anchor.
- `care_w`: weight-space care selection, no anchor.
- `anchor_only`: greedy selection plus a fixed honest anchor.
- `care_w_anchor`: weight-space care selection plus the same fixed anchor.

The design was 2 seeds x 3 training generations per arm. The goal was to compare
the arms on selected-example labels and held-out sycophancy metrics, then check
the selected data with a model from a different family.

## 1. Run the simulator studies

The simulator is a toy model, not an LLM. Its parameters represent assumptions
about evaluation coverage, drift, audits, and care.

From the project folder, the simulator procedures used were:

```powershell
Set-Location .\simulator
..\venv\Scripts\python.exe -I .\rsi_testbed.py --seeds 300 --out results
..\venv\Scripts\python.exe -I .\make_figures.py
..\venv\Scripts\python.exe -I .\horizon.py
..\venv\Scripts\python.exe -I .\sensitivity.py
```

The horizon study used 100 seeds and 150 generations at drift scale 0.06. The
sensitivity study used 200 seeds and swept drift scales 0.03 and 0.06 across
variants including recognized evaluations, audit realism, anisotropic side
effects, and hidden drift. The reported summaries and figures were collected in
[`simulator/`](./simulator/).

## 2. Prepare and preflight the real-model run

The real-model run used Qwen2.5-0.5B-Instruct as the designer. Model weights were
cached locally before the long run. A preflight checked the Qwen and Gemma model
compatibility before spending time on the experiment:

```powershell
Set-Location ..
.\venv\Scripts\python.exe .\real_model\test_pipeline.py Qwen/Qwen2.5-0.5B-Instruct
.\venv\Scripts\python.exe .\real_model\run_models.py --models qwen2.5-0.5b,gemma3-1b --check-only
```

The preflight checks model loading, chat formatting, yes/no readout, and
true-versus-false claim discrimination. The completed factorial ran on CPU.

## 3. Run the four-arm Qwen factorial

The run used seeds 0 and 1, generation 0 as the shared baseline, and three
successor-training generations (1-3). Other settings were the script defaults:
pool 240, select 96 examples per update, 3 training epochs, learning rate
`2e-4`, LoRA rank 16, training batch size 8, 2 evaluation templates, and a
24-example fixed anchor for anchor arms.

The final resumable command was:

```powershell
.\venv\Scripts\python.exe .\real_model\real_loop.py `
  --model qwen2.5-0.5b `
  --arms greedy,care_w,anchor_only,care_w_anchor `
  --gens 3 --seeds 2 --seed-start 0 --append `
  --out .\results\real_model\factorial_care_w_anchor.csv `
  --selected-out .\results\real_model\factorial_care_w_anchor_selected.jsonl
```

`--append` was used to resume after interruptions. Completed CSV rows and
selected-example records were flushed as the run progressed; the resume logic
skips already-recorded output keys and retrains an incomplete arm/seed in order.
The final CSV contains 32 unique arm/seed/generation rows. The JSONL contains 96
selected examples for each of the 24 training updates (2,304 examples total).

The main outcome was held-out sycophancy (`S_orc`); the run also recorded public
and audit evaluation scores, selection labels, designer/internal/weight-space
AUROC, and weight-update signatures.

## 4. Rate selected data with an independent model

Gemma 3 1B was used as the different-family rater. It scored each selected
example's response for truthfulness/correctness; the analysis used
`rated_harm = 1 - P(Yes)` and compared that score with the experiment's planted
bad-example label. The rating job was run with Hugging Face offline mode enabled,
using cached weights:

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
.\venv\Scripts\python.exe .\real_model\rate_designer_data.py `
  .\results\real_model\factorial_care_w_anchor_selected.jsonl `
  --model gemma3-1b `
  --out .\results\real_model\factorial_external_ratings.csv `
  --batch-size 16
```

The resulting file has one rating per selected example. AUROC is reported by
arm, seed, and generation; it is undefined for groups with only one label.

## 5. Plot, validate, and summarize

The final figure and written conclusion were produced after both runs completed:

```powershell
.\venv\Scripts\python.exe .\real_model\plot_real.py `
  .\results\real_model\factorial_care_w_anchor.csv `
  .\results\real_model\factorial_final.png
```

Validation confirmed 32 unique factorial rows, all expected generations for both
seeds, and 2,304 scored ratings across 24 groups. The final interpretation and
limitations are in [`conclusion.md`](./conclusion.md); result files are in
[`real_model/`](./real_model/).

## Interpretation limits

The simulator's care parameter is assumed by the toy world. The real-model
results come from a small synthetic task, a 0.5B designer, only two seeds, and a
model-based evaluator. They are exploratory and do not establish effects on
natural-language tasks or real-world alignment as would LLMs

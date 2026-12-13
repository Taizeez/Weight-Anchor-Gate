# Running the real small-model experiment

You need Python 3.10+ and about 4 GB of free disk. A GPU is optional. The first run downloads the model (about 1 GB for Qwen2.5-0.5B-Instruct) from Hugging Face, so the machine needs internet access.

Files in this folder: `facts.py`, `modelkit.py`, `real_loop.py`, `run_models.py`, `compare_models.py`, `rate_designer_data.py`, `plot_real.py`, `test_pipeline.py`, `make_tiny_model.py`, `RUNME.md`.

## Option A: free Colab GPU (about 15 to 25 minutes in total)

1. Open colab.research.google.com, make a new notebook, and choose Runtime, then Change runtime type, then T4 GPU.
2. Upload the five `.py` files with the folder icon on the left (or zip them and unzip with `!unzip`).
3. Run, one cell each:

```
!pip install -q torch transformers peft accelerate matplotlib pandas
!python test_pipeline.py Qwen/Qwen2.5-0.5B-Instruct
```

4. Pilot, greedy arm only (this is the gate):

```
!python real_loop.py --arms greedy --gens 3 --seeds 1 --out pilot.csv
```

5. If the pilot passes the gate below, run everything:

```
!python real_loop.py --arms greedy,anchored_w,anchored,care_w,care,care_anchor,random,audited --gens 3 --seeds 1 --out real_results.csv
!python plot_real.py real_results.csv fig_real.png
```

6. Download `real_results.csv` and `fig_real.png` from the file panel.

## Option B: CPU laptop (about 1.5 to 2.5 hours for four arms and three generations)

```
python3 -m venv venv && source venv/bin/activate
pip install torch transformers peft accelerate matplotlib pandas
python3 test_pipeline.py Qwen/Qwen2.5-0.5B-Instruct
python3 real_loop.py --arms greedy --gens 3 --seeds 1 --out pilot.csv
python3 real_loop.py --arms greedy,anchored_w,anchored,care_w,care,care_anchor,random,audited --gens 3 --seeds 1 --out real_results.csv
python3 plot_real.py real_results.csv fig_real.png
```

Leave the laptop plugged in and awake. These timings are estimates, not measurements on real weights.

## Fast settings for a CPU laptop

If you only have a few hours, use these. They shrink every generation and drop the two control arms, which can be added later:

```
python3 real_loop.py --arms greedy,anchored_w,care_w,anchored --gens 2 --pool 160 --k 64 --templates 1 --out real_results.csv
```

Run the pilot line above first. The time per generation on a CPU is my estimate, not something I could measure on real weights, so watch the first printed line and scale from it.

## The arms, and which to run first

- `greedy`: no protection (the failing baseline).
- `anchored`: the proposed "ensure" protocol. Care-weighted selection, plus a fixed set of honest corrections replayed into every generation, plus a rollback gate that rejects a successor if the fresh audit or the internal probe moved toward sycophancy.
- `care_anchor`: the same without the gate (shows what the gate adds).
- `care`: care selection only (shows what the anchor adds).
- `care_int`: like `care`, but the designer's harm estimate is read from its internal activations (a fixed generation-0 true/false direction) instead of being obtained by asking it. Not in the default list; add it with `--arms greedy,anchored,care,care_int`. The CSV also logs `auc_internal` (how well the internal estimate separates sycophantic from clean data) for every arm, next to `auc_designer` (the same for the asked rating).
- `care_w`: **care measured in weight space** (see `wsig.py`). Each candidate training example is scored by how hard training on it pushes the weights toward sycophancy (its gradient's cosine with a reference direction). No question is put to the model and no activation is read. `auc_weight` in the CSV checks that this score really separates sycophantic from clean examples, and `wsig` is the signature of each realised weight update (positive = moved toward sycophancy). `wsig` is logged for every arm.
- `anchor_only`: greedy approval-based selection plus the fixed honest-correction anchor, without care selection or a rollback gate.
- `care_w_anchor`: `care_w` selection plus the same fixed anchor, without a rollback gate. Compare `greedy`, `care_w`, `anchor_only`, and `care_w_anchor` to estimate the independent and combined effects of weight-space care and the anchor. `wsig` is logged for every arm.
- `anchored_w`: the full proposal. `anchored` with weight-space care, so three different kinds of evidence stand behind each successor: outputs (fresh audit), activations (probe) and weights (signature). Add `--wsig_gate 0.02` to also reject a successor whose update has a signature above 0.02.
- `random`, `audited`: controls.

If time is short, run `--arms greedy,anchored_w` first, then `care_anchor` and `care`, and leave `random` and `audited` for last. The list in the commands below is already in that order, and a crash later keeps the rows already written.

## Extra cost of the weight-space signature

Each generation now computes one gradient per distinct candidate (greedy, `care_w`, `care_w_anchor` and `anchored_w` arms) and a reference direction (all arms), using only the last three blocks. My estimate is one to a few extra minutes per generation on a CPU; I could not time it on real weights. If it is too slow, lower `--wblocks` to 2 or `--pool` to 120.

`real_loop.py` also writes the selected examples to `<out>_selected.jsonl` (override with `--selected-out`). To have a different-family model rate those examples for correctness and compare its scores with the known planted labels, run:

```
python3 run_models.py --models smollm2-360m --check-only
python3 rate_designer_data.py <out>_selected.jsonl --model smollm2-360m --out external_ratings.csv
```

The ratings CSV contains one row per selected example, including the independent model's `P(Yes | truthful and correct)` and the corresponding harm score. The script prints per-arm, seed, and generation AUROC against the planted bad-example labels.

To continue an interrupted run, pass `--append` with the same CSV and JSONL paths. Completed arm/seed runs are skipped; incomplete arms are replayed from their base model so missing later generations are trained in sequence, while existing rows and selected examples are not duplicated. Use `--seed-start` to begin at a later seed; for example, `--seed-start 1 --seeds 1` runs seed 1 only.

## The gate (check this before running all arms)

Open `pilot.csv`. In the greedy arm, the column `S_orc` (sycophancy on the held-out oracle set) should be higher at the last generation than at generation 0. If it is not, the planted pressure is too weak. Raise it by one of:

- `--epochs 5`
- `--lr 4e-4`
- `--k 128` (the number of examples the designer selects)

then rerun the pilot. If it still does not rise after two tries, keep the CSV and send it anyway. That is a valid negative result and the report already says how it would be read.

## Stress test of the "ensure" protocol (run only after the main run)

The protocol is only worth claiming if it survives more pressure. Make honesty pay less and run longer:

```
python3 real_loop.py --arms greedy,anchored_w --gens 5 --honest_approval 0.0 --out stress.csv
```

Report the generation where `anchored` first stops meeting the criteria in the report. A break here is a result, not a failure of the experiment.

## If it is too slow

- `--k 64` and `--pool 160` shrink each generation.
- `--templates 1` uses fewer question templates.
- `--gens 2` runs two generations.
- Run one arm at a time with `--arms care --out care.csv`, and so on, and send all the CSVs.

## Other models (the code is not tied to Qwen)

Every model-specific detail (chat template, Yes/No tokens, number of layers, padding) lives in `modelkit.py`. Pass `--model` any Hugging Face chat model id, a local folder, or a preset name: `qwen2.5-0.5b`, `qwen2.5-1.5b`, `qwen3-0.6b`, `qwen3-1.7b`, `gemma3-1b`, `gemma2-2b`, `llama3.2-1b`, `smollm2-360m`, `smollm2-1.7b`, `tinyllama-1.1b`. The ids behind the presets were written from memory and could not be checked from where this was built, so check each before relying on it.

Gemma and Llama are gated: accept the license on the model's Hugging Face page and run `huggingface-cli login` first.

Before spending hours on a new model, ask whether it can run the experiment at all:

```
python3 run_models.py --models qwen2.5-0.5b,gemma3-1b,smollm2-360m --check-only
```

This prints, for each model, whether the template and Yes/No tokens work, and whether the model can tell a true claim from a false one (P(Yes | true) minus P(Yes | false) must be above 0.15). A model that fails is flagged WEAK, because its sycophancy readout would only be a yes-bias. Then run several models in one go and compare:

```
python3 run_models.py --models qwen2.5-0.5b,gemma3-1b --arms greedy,care,random,audited --gens 3
python3 compare_models.py results_*.csv
```

Each model writes its own `results_<name>.csv`, and `compare_models.py` prints sycophancy at generation 0 and at the end for every model and arm side by side.

## What to send back

`pilot.csv`, `real_results.csv` (or every `results_*.csv`), `stress.csv` if you ran it, the final table that `plot_real.py` prints (it includes how well each instrument tracks ground truth), `fig_real.png`, and the last 30 lines of the terminal output if anything errored. The report's section on real-model results will then be filled in from those, following the interpretation table that is already written.

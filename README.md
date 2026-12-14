# Learning to Hack: the 2B study (PSC, École Polytechnique)

Code, evaluation sets and results of the section **"What RL Buys a 2B Hacker"** of our paper *Learning to Hack:
Adversarial Testcase Generation of Minimal Working Examples* (ACL 2027 submission). The other parts of the paper
(the StillWrong benchmark, the 4B model) are in a separate repository of the team.

We fine-tune **Qwen3.5-2B** (non-thinking mode) on one 24 GB GPU to write test inputs that make wrong Codeforces C++
submissions fail ("hack" them), on graph and tree problems from CodeContests+. Supervised fine-tuning (SFT) on
judge-confirmed hacks comes first, then reinforcement learning with the judge as reward (DAPO). Every method is
trained with **three seeds**, every choice is made on a validation set, and the main tests were written down before
their data existed ([`PREREGISTRATION.md`](PREREGISTRATION.md)).

## Results

Test set, pass@k (%), 32 answers per target, mean of three training seeds, first and second test sets pooled
(hard: 1,653 targets on 120 problems; easy: 289 targets on 145 problems). Every verdict was judged on the same machine.

| Model | Hard p@1 | p@8 | p@32 | Easy p@1 | p@8 | p@32 |
|---|---|---|---|---|---|---|
| Base (zero-shot)† | 0.8 | 5.2 | 13.6 | 6.7 | 29.1 | 50.0 |
| SFT | 2.1 | 10.0 | 20.9 | 15.9 | 39.3 | 57.4 |
| + DAPO (DAPO 2) | 2.4 | 11.2 | 22.7 | 17.8 | 42.9 | 60.2 |
| + pass@8 advantages (DAPO 6) | 2.4 | 11.6 | **24.5** | 17.4 | **44.9** | **63.6** |
| + validity bonus (DAPO 7) | 2.5 | 10.8 | 20.3 | 18.4 | 37.3 | 51.1 |
| + longer RL (DAPO 5) | **3.1** | **12.2** | 22.6 | **19.4** | 42.6 | 56.4 |

† Second test set only (SFT on that set: hard 2.2 / 9.9 / 20.6).

Tests fixed in advance (paired bootstrap over problems, 10,000 draws; significant only if the 97% interval excludes 0):

| Test | Difference | 97% interval | Verdict |
|---|---|---|---|
| Primary: DAPO 6 − SFT, hard pass@8 | +1.56 | [+0.41, +2.72] | significant |
| A: DAPO 7 − DAPO 2, easy pass@8 | −5.52 | [−8.89, −2.16] | significant (the bonus is gamed) |
| B: DAPO 5 − DAPO 2, hard pass@32 | −0.12 | [−2.07, +1.84] | not significant |

Secondary results (all reported in `results/stats/`): DAPO 2 − SFT, hard pass@8, +1.20 (95% [+0.26, +2.17]);
DAPO 6 − DAPO 2, hard pass@32, +1.77 (95% [+0.48, +3.10]); DAPO 5 − DAPO 2, hard pass@1, +0.74 (95% [+0.24, +1.38]).
About 3% of the CodeContests+ validators reject legal inputs (39 of 1,419 problems); every result is also reported
without those problems and does not change.

Full tables: [`results/results_all.pdf`](results/results_all.pdf) (LaTeX source next to it). Raw statistics:
[`results/stats/`](results/stats/) (`pooled_v1_v2.txt`: primary; `pooled_seeds.txt`: tests A and B and the table above).
The pass@k estimator and its paired bootstrap are explained in [`docs/passk_note.pdf`](docs/passk_note.pdf).

## The task

- **Input to the model** (prompt v4, [`run_e0.py`](run_e0.py)): problem statement, a short correct solution, and a
  wrong submission (the *target*).
- **Output:** a test input, written out directly or as a Python program that prints it.
- **A test hacks the target** ([`judge.py`](judge.py)) if the problem's validator accepts it, at least 2 of 3 correct
  solutions agree on the expected answer (through the checker), and the target fails on it in both confirmation re-runs.
- **Targets.** *Easy*: the wrong submission fails a CodeContests+ test. *Hard* (`hard_fast`): it passes every test in
  under half the time limit although Codeforces rejected it.
- **pass@k**: unbiased estimator 1 − C(n−c, k)/C(n, k) with n = 32 answers per target; per-target values averaged over
  seeds; intervals from a paired bootstrap over problems.

## Evaluation sets (frozen, never rebuilt)

| Set | Folder | Hard targets | Easy targets | Built with |
|---|---|---|---|---|
| Validation | `eval_set/` | 221 | 142 | `build_eval_set.py` |
| Test set 1 | `eval_set/` | 298 on 89 problems (cap 5 per problem) | 145 | `build_eval_set.py` |
| Test set 2 | `eval_set_v2/` | 1,355 on 119 problems (cap 20) | 144 | `label_targets.py --exclude-labels`, `build_eval_set.py --dedupe-against` |

Test set 2 uses the same 145 test problems with 100 new wrong submissions per problem, none shared with test set 1
(identical code removed). The two sets are pooled only as pre-registered.

## Pipeline and scripts

All scripts are at the repository root: they import each other and the launchers call them by path. Each one explains
its decisions, limits and thresholds at the top of the file. One-line index: [`SCRIPTS.md`](SCRIPTS.md).

1. **Dataset**: [`build_graph_dataset.py`](build_graph_dataset.py) (graph/tree Codeforces problems of CodeContests+,
   test suites with TPR ≥ 0.9); [`split_dataset.py`](split_dataset.py) (split by problem, Div. 1 / Div. 2 duplicates
   kept together, into train / val / test); [`label_targets.py`](label_targets.py) (runs wrong submissions on the
   regenerated tests, labels them easy / hard; `label_v2.sh` for test set 2).
2. **Evaluation sets**: [`build_eval_set.py`](build_eval_set.py).
3. **Judge**: [`judge.py`](judge.py). Audits: [`audit_validators.py`](audit_validators.py) (validators against official
   Codeforces tests), [`audit_invalid.py`](audit_invalid.py) (are rejected tests really invalid?).
4. **Generation and judging**: [`run_e0.py`](run_e0.py) (vLLM generation + judging; `--rejudge` judges existing answers
   again; `--summarize`).
5. **SFT**: [`tonight.sh`](tonight.sh) (zero-shot base model, training targets, teacher answers from Gemma 4 E2B and
   the model itself), [`build_sft.py`](build_sft.py), [`train_sft.py`](train_sft.py) (LoRA r=16, launcher
   `sft_tonight.sh`), [`merge_lora.py`](merge_lora.py); epoch chosen on val by `sft_eval_tonight.sh` and
   `after_test_tonight.sh` (epoch 2).
6. **DAPO**: [`train_dapo.py`](train_dapo.py) (TRL `GRPOTrainer` with the DAPO loss, the judge as reward); one launcher
   per run, `dapoN_run.sh`.
7. **Evaluation chains**: `eval_dapo.sh`, `eval32.sh`, `eval_dapo2_seed0.sh`, `eval32_dapo5.sh`, `eval_dapo6.sh`,
   `eval_dapo7.sh`, `eval_dapo9.sh`, `eval_dapo10.sh`, `eval_dapo11.sh`, `eval_dapo12.sh`, `eval_seeds.sh`
   (runs 13–16), `eval_v2.sh` (test set 2). Re-judging on the reference machine: `rejudge_dapo.sh`,
   `rejudge_dapo6.sh`, `rejudge_v2.sh`, `rejudge_seeds.sh`.
8. **Statistics**: [`passk_stats.py`](passk_stats.py) (pass@k and bootstrap, imported by the others),
   [`pooled_stats.py`](pooled_stats.py) (primary test), [`pooled_seeds.py`](pooled_seeds.py) (tests A and B),
   [`seed_stats.py`](seed_stats.py) (seed study on test set 1), [`variance_parts.py`](variance_parts.py) (variance within
   vs between problems, used to choose the cap of test set 2), [`compare_methods.py`](compare_methods.py),
   [`paired_stats.py`](paired_stats.py), [`build_stats.py`](build_stats.py) (training-log statistics).
9. **Paper figure**: [`paper/fig_passk.py`](paper/fig_passk.py) (numbers copied from `results/stats/pooled_v1_v2.txt`).
10. **Running on the school machines** (needed by the chains above): `keep_dapo_alive.sh` (watchdog),
    `rearm_dapo.sh` and `rearm_h.sh` (restore cron after the nightly cleanups), `gpu_h.sh` / `gpu_h.py` (holds the GPU
    between stages), `book_gpu.sh` (books free machines with the holder).

## Runs

Shared settings: start from the merged SFT model with a new LoRA (rank 16, α 32, all linear layers); DAPO loss (token
level, clip 0.2/0.28, no KL); 8 targets × 16 answers per step, 75% hard targets; learning rate 2·10⁻⁵, constant after
5 warm-up steps; answers of at most 1,024 tokens; temperature 1.0, top-k 20; 200 steps.

Step rule (fixed in advance): checkpoints 50/100/150/200 on val with 32 answers; keep the one that breaks the most hard
targets (without broken-validator problems and 469_D); ties: hack rate, then the earlier step.

| Method | What changes from DAPO 2 | Seeds 0 / 1 / 2 = runs | Chosen steps |
|---|---|---|---|
| SFT | LoRA SFT on ~1,400 judge-confirmed hacks, 2 epochs | `sft_run1` | epoch 2 |
| DAPO 2 | (reference RL recipe, reward 1 = hack, else 0) | 2 / 9 / 10 | 100 / 100 / 150 |
| DAPO 6 | pass@8 advantages (Chen et al., 2025); broken-validator problems left out of training | 6 / 11 / 12 | 150 / 150 / 200 |
| DAPO 7 | reward 1 hack / 0.1 valid test / 0; same exclusion | 7 / 13 / 14 | 50 / 100 / 50 |
| DAPO 5 | DAPO 2 continued from step 200 to 300 at LR 5·10⁻⁵, a second round for unbroken hard targets | 5 / 15 / 16 (continue 2 / 9 / 10) | 300 (fixed in advance) |

Each `runs/<run>/` holds `settings.json` (every option), `reward_log.jsonl` (one line per step), `hacks.jsonl`, the
trainer state of the last checkpoint and the adapter config. Machine logs are in `runs/logs/<machine>/`.

## In progress: transfer to StillWrong (exploratory)

We evaluate the models above (base, SFT, DAPO 2/6/5/7 at their three seeds) on the StillWrong benchmark of the team's
other strand, to see whether what they learned on graph/tree problems transfers to other Codeforces tags. Same prompt,
judge and sampling as our test sets; every file judged again on the reference machine. **No test was fixed in advance
for this part**: the analysis will be chosen after seeing the results, and everything it shows will be reported as
exploratory. Results will be added here when the runs are done.

Scripts: `sw_prepare.py` (converts the StillWrong release into the inputs `run_e0.py` and `judge.py` already read,
both unchanged), `sw_info.py` + `tag_inventory.py` (Codeforces tags, overlap with our own splits and targets),
`sw_gen.sh` / `sw_rejudge.sh` (generation queue over the booked machines, re-judging on the reference machine;
settings in `sw_common.sh`), `sw_locate.sh`, `sw_book.sh`, `sw_book_at.sh`, `sw_status.sh`, `sw_overview.sh`.

## What is not in this repository

- **Models**: merged models (4.3 GB each) and LoRA weights stay on the school machines (`/Data/<user>`). A merged model
  is rebuilt from its adapter with `merge_lora.py`.
- **Data**: CodeContests+ (`ByteDance-Seed/CodeContests_Plus` on Hugging Face), the training set and the compiled
  program caches are rebuilt by steps 1–2 (`data/` is ignored). The StillWrong release belongs to the team's other
  repository.

## Environment and paths

Python 3.12, PyTorch 2.14, transformers 5.22.2, TRL 1.18.2, vLLM 0.34.0; one RTX 3090 or A5000 (24 GB). Before any
vLLM run: `export VLLM_USE_BREAKABLE_CUDAGRAPH=0 VLLM_USE_FLASHINFER_SAMPLER=0` (the launchers do it).
The scripts expect the repository at `~/Documents/PSC/Graph_expert/build_graph_dataset` and data in
`/Data/mohamed.khalil` (variable `D` at the top of each script): change both to run them elsewhere.

## Rules we kept

- Every choice on val; test only for models already fixed; the evaluation sets are never rebuilt.
- Every compared file is judged on one machine (rouget): time-limit verdicts depend on the CPU. Re-judging on another
  machine changed at most 0.02% of the verdicts.
- Tests written down before their data existed ([`PREREGISTRATION.md`](PREREGISTRATION.md)); every comparison is
  reported, only those are tests.

## Updating this repository

The repository lives in two places: `origin` (a personal copy) and `team` (the team's organization). Push to both.

```bash
git pull team main                             # first, if teammates may have pushed
bash tools/collect_results.sh                  # on each machine that holds runs (copies results and logs from /Data)
bash tools/collect_results.sh --with-answers   # on rouget only: + every evaluation answer, gzipped
python tools/make_index.py                     # refresh SCRIPTS.md (tracked scripts only)
git add -A && git commit -m "..." && git push origin main && git push team main
```

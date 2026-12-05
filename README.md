# Learning to Hack (PSC, École Polytechnique)

Can a small open model learn to **break wrong programs**? We fine-tune **Qwen3.5-2B** (non-thinking mode) on a
single 24 GB GPU to write test inputs that make wrong Codeforces C++ submissions fail ("hack" them), on graph and
tree problems from CodeContests+. The main comparison is the same model **before vs after fine-tuning**, on a
frozen, held-out test set; every choice (prompt, model, checkpoint) is made on a validation set.

**In short.** Supervised fine-tuning (SFT) on judge-confirmed hacks mostly teaches the model to write *valid*
tests. Reinforcement learning with the judge as reward (DAPO) then raises the number of distinct hard bugs found:
pass@8 on hard test targets goes from 10.5% (SFT) to 13.0% (DAPO 2), +2.4 points [+0.2, +4.7], the test fixed in
advance. Training longer narrows the model's answers (DAPO 5: best pass@1, worst pass@32). Pass@8 advantages
(DAPO 6) keep the answers diverse and give the best model on easy targets (from k = 2 on), but do not beat
DAPO 2 on hard ones.
Along the way we found that about 3% of the CodeContests+ validators reject legal inputs; all results are also
reported without those problems.

## Results (test set, 32 answers per target, pass@k in %)

Full tables with 95% intervals and paired differences: [`results/results_table.pdf`](results/results_table.pdf)
(LaTeX source next to it). Statistics files: [`results/stats/`](results/stats/).

| Model | Hard k=1 | k=8 | k=32 | Easy k=1 | k=8 | k=32 |
|---|---|---|---|---|---|---|
| SFT | 2.0 | 10.5 | 22.5 | 14.7 | 36.3 | 55.2 |
| DAPO 2 (step 100) | 2.7 | **13.0** | **25.8** | 16.2 | 39.0 | 54.5 |
| DAPO 5 (step 300) | **3.5** | 11.5 | 18.8 | **17.0** | 33.6 | 43.4 |
| DAPO 6 (step 150) | 2.2 | 11.7 | 25.2 | 16.5 | **43.4** | **62.8** |
| DAPO 7 (step 50) | 2.2 | 11.7 | **25.8** | 15.3 | 32.3 | 47.6 |

Hard targets: 298 (89 problems); easy targets: 145. Pass@k uses the unbiased estimator 1 − C(n−c, k)/C(n, k) with
n = 32 answers; intervals come from a bootstrap over problems. All compared files were judged on the same machine.

## The task

- **Input to the model** (prompt v4, [`run_e0.py`](run_e0.py)): problem statement, a short correct solution, and a
  wrong submission (the *target*).
- **Output:** a test input, either written out directly or as a Python program that prints it.
- **A test hacks the target** ([`judge.py`](judge.py)) if the problem's validator accepts it, at least 2 of 3
  correct solutions agree on the expected answer (through the checker), and the target fails on it in every one of
  two confirmation re-runs.
- **Targets.** *Easy*: the wrong submission fails a CodeContests+ test. *Hard* (`hard_fast`): it passes every test
  in under half the time limit although Codeforces rejected it, so its bug is missed by the official-style tests.

## Pipeline and scripts

All scripts are at the repository root (they import each other and are called by path). Each one explains its
decisions, limits and thresholds at the top of the file. One-line index of every script: [`SCRIPTS.md`](SCRIPTS.md).

1. **Dataset** — [`build_graph_dataset.py`](build_graph_dataset.py): graph/tree problems of CodeContests+
   (Codeforces), split by problem into train / val / test; problems kept if their test suite accepts correct code
   (TPR ≥ 0.9). [`label_targets.py`](label_targets.py): runs wrong submissions on the regenerated tests and labels
   them easy / hard.
2. **Frozen evaluation set** — [`build_eval_set.py`](build_eval_set.py), stored in [`eval_set/`](eval_set/)
   (val: 221 hard + 142 easy targets; test: 298 hard + 145 easy). It is never rebuilt.
3. **Judge** — [`judge.py`](judge.py): validator, references, checker, target, confirmation re-runs.
4. **Zero-shot evaluation** — [`run_e0.py`](run_e0.py) (vLLM generation + judging; also `--rejudge`),
   [`live_e0.py`](live_e0.py).
5. **SFT** — [`build_sft.py`](build_sft.py) (judge-confirmed hacks), [`train_sft.py`](train_sft.py) (LoRA r=16),
   [`merge_lora.py`](merge_lora.py) (adapter merged into the weights). Epoch 2 chosen on val.
6. **DAPO** — [`train_dapo.py`](train_dapo.py): TRL `GRPOTrainer` with the DAPO loss, the judge as reward, a new
   LoRA r=16 on the merged SFT model, 8 targets × 16 answers per step. Options for the variants below. One launcher
   per run: `dapoN_run.sh`.
7. **Evaluation and statistics** — `eval_dapoN.sh` (checkpoints 50/100/150/200 on val with 32 answers, chosen step
   on test), [`passk_stats.py`](passk_stats.py) (pass@k curves, paired bootstrap),
   [`paired_stats.py`](paired_stats.py), [`build_stats.py`](build_stats.py).
8. **Audits** — [`audit_validators.py`](audit_validators.py) (validators vs official Codeforces tests: 39 of 1,419
   problems reject legal inputs), [`audit_invalid.py`](audit_invalid.py).
9. **Operations on the school machines** — [`keep_dapo_alive.sh`](keep_dapo_alive.sh) (watchdog, cron),
   [`rearm_dapo.sh`](rearm_dapo.sh) (restores cron after the nightly cleanups), [`watch_dapo.py`](watch_dapo.py),
   [`scan_machines.sh`](scan_machines.sh), [`find_gpu.sh`](find_gpu.sh), [`mem_test.py`](mem_test.py).

## Runs

Shared settings: SFT model + new LoRA (rank 16, α 32, all linear layers), DAPO loss (token level, clip 0.2/0.28, no
KL), 16 answers per target, learning rate 2·10⁻⁵, answers of at most 1,024 tokens, temperature 1.0 / top-k 20, seed 0.

| Run | What changes | Chosen step | Logs |
|---|---|---|---|
| SFT | LoRA SFT on judge-confirmed hacks, 2 epochs | epoch 2 | `runs/sft_run1/` |
| DAPO 1 | 8 answers per target, 50% hard targets, LR 10⁻⁵ (8-answer evaluation only) | 100 | `runs/dapo_run1/` |
| DAPO 2 | 16 answers, 75% hard targets, binary reward (1 = hack) | 100 | `runs/dapo_run2/` |
| DAPO 5 | DAPO 2 continued from step 200 to 300 at LR 5·10⁻⁵, one extra round of answers for hard targets with no hack | 300 | `runs/dapo_run5/` |
| DAPO 6 | DAPO 2 with pass@8 advantages (Chen et al., 2025); broken-validator problems excluded | 150 | `runs/dapo_run6/` |
| DAPO 7 | DAPO 2 with reward 1 hack / 0.1 valid test / 0; broken-validator problems excluded | 50 | `runs/dapo_run7/` |
| DAPO 8 | DAPO 2 with a RepExp exploration bonus (Tuyls et al., 2025), projection dimension 8 | planned | — |

Each `runs/<run>/` holds `settings.json` (every option), `reward_log.jsonl` (one line per step: hacks, valid
tests, informative groups, per target), `hacks.jsonl` (every hacking answer), `answers.jsonl(.gz)` (every judged
answer, runs 6 and 7), and the trainer state of the last checkpoint. Machine logs are in `runs/logs/<machine>/`.

## What is not in this repo

- **Models**: the merged models (4.3 GB each) and LoRA weights stay on the school machines (`/Data/<user>`); a merged
  model is rebuilt from its adapter with `merge_lora.py` in seconds.
- **Data**: CodeContests+ (`ByteDance-Seed/CodeContests_Plus` on Hugging Face), the training set and the compiled-
  program caches are rebuilt by steps 1–2 (`data/` is ignored).

## Environment

Python 3.12, PyTorch 2.14, transformers 5.22.2, TRL 1.18.2, vLLM 0.34.0, one RTX 3090 or A5000 (24 GB). Before any
vLLM run: `export VLLM_USE_BREAKABLE_CUDAGRAPH=0 VLLM_USE_FLASHINFER_SAMPLER=0` (the launchers do it).

## Rules we kept

- Every choice on val; test only for models already fixed; the evaluation set is never rebuilt.
- Numbers that are compared are judged on the same machine (time limits depend on the CPU).
- Paired statistics with a bootstrap over problems; every comparison is reported, only the primary one fixed in
  advance is a test.

## Updating this repository

```bash
bash tools/collect_results.sh          # on each machine with runs (copies results and logs from /Data)
python tools/make_index.py             # refresh SCRIPTS.md
git add -A && git commit -m "..." && git push
```

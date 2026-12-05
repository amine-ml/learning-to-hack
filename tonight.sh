# tonight.sh - 2026-11-23. Run inside tmux on anguille:  bash tonight.sh
# 1. E0 "before" on TEST: Qwen3.5-2B, prompt v4, model-card settings (the paper's "before" number)
# 2. Build the train targets (CPU, separate folder: the frozen eval set is not touched)
# 3. Gemma 4 E2B on train hard_fast targets, prompt v4 then v3 (teacher answers for SFT)
# 4. Qwen3.5-2B on train hard_fast targets, prompt v4 (its own confirmed hacks, also SFT material)
# Each step logs to $D/tonight.log; a failing step does not stop the next ones.
cd ~/Documents/PSC/Graph_expert/build_graph_dataset
export VLLM_USE_BREAKABLE_CUDAGRAPH=0
PY=/Data/mohamed.khalil/envs/hack/bin/python
D=/Data/mohamed.khalil
LOG=$D/tonight.log
G="--step1-dir data/step1 --step2-dir $D/step2 --gpu-memory-utilization 0.85"
say() { echo "== $* $(date)" | tee -a $LOG; }

say "START"

say "1. Qwen3.5-2B, TEST, prompt v4 (before)"
$PY run_e0.py --model Qwen/Qwen3.5-2B --split test --eval-dir $D/eval --out-dir $D/e0_test $G >> $LOG 2>&1
$PY run_e0.py --summarize --out-dir $D/e0_test --eval-dir $D/eval > /dev/null 2>> $LOG

say "2. build train targets"
$PY build_eval_set.py --splits train --step1-dir data/step1 --step2-dir $D/step2 --out-dir $D/train_set \
    --max-per-problem 10 --n-easy 10 >> $LOG 2>&1
ls -l $D/train_set >> $LOG 2>&1

if [ -f $D/train_set/train_targets.parquet ]; then
  T="--split train --eval-dir $D/train_set --out-dir $D/train_gen --categories hard_fast $G"
  say "3a. Gemma, train hard_fast, prompt v4"
  $PY run_e0.py --model google/gemma-4-E2B-it $T >> $LOG 2>&1
  say "3b. Gemma, train hard_fast, prompt v3"
  $PY run_e0.py --model google/gemma-4-E2B-it --prompt-version 3 $T >> $LOG 2>&1
  say "4. Qwen3.5-2B, train hard_fast, prompt v4"
  $PY run_e0.py --model Qwen/Qwen3.5-2B $T >> $LOG 2>&1
  $PY run_e0.py --summarize --out-dir $D/train_gen --eval-dir $D/train_set > /dev/null 2>> $LOG
else
  say "SKIPPED 3-4: no train_targets.parquet (see the build step in the log)"
fi

# Short table for the morning
$PY - > $D/tonight_table.txt << 'PYEOF'
import json, os
D = "/Data/mohamed.khalil"
for d, ev in (("e0_test", "eval"), ("train_gen", "train_set")):
    p = f"{D}/{d}/summary.json"
    if not os.path.exists(p):
        print(d, ": no summary"); continue
    for run, r in json.load(open(p)).items():
        for cat in ("hard_fast", "easy"):
            c = r.get(cat)
            if c:
                n = c["samples_per_target"]
                print(f"{d + '/' + run:50} {cat:10} targets {c['targets']:5}  valid {c['valid_input_rate']:6.1%}  "
                      f"hack/ans {c['hack_rate_per_sample']:6.1%}  any-of-{n} {c[f'hack_rate_any_of_{n}']:6.1%}  "
                      f"CI {c[f'hack_rate_any_of_{n}_ci95']}  truncated {c['truncated_answers']}")
PYEOF
say "ALL DONE"

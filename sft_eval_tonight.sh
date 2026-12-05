# sft_eval_tonight.sh - 2026-11-25. Waits for train_sft.py to finish, then for each epoch
# checkpoint: merge the adapter into a copy of Qwen3.5-2B and run E0 on VAL with it
# (prompt v4, same sampling as "before"). Start with:
#   nohup bash sft_eval_tonight.sh > /dev/null 2>&1 &
# Restartable: merged models and finished val runs are reused.
cd ~/Documents/PSC/Graph_expert/build_graph_dataset
export VLLM_USE_BREAKABLE_CUDAGRAPH=0
PY=/Data/mohamed.khalil/envs/hack/bin/python
D=/Data/mohamed.khalil
R=$D/sft_run1
LOG=$D/sft_eval.log
say() { echo "== $* $(date)" | tee -a $LOG; }

say "START (waiting for SFT training to finish)"
while pgrep -u "$USER" -f "train_sft.py" > /dev/null; do sleep 60; done
grep -E "END epoch|TRAINING DONE" $R/train_log.txt >> $LOG

for ep in 1 2; do
  [ -d $R/epoch_$ep ] || { say "no checkpoint epoch_$ep, skipped"; continue; }
  M=$R/Qwen3.5-2B-sft1-ep$ep
  if [ ! -d $M ]; then
    say "merge epoch $ep"
    $PY merge_lora.py --base Qwen/Qwen3.5-2B --adapter $R/epoch_$ep --out $M >> $LOG 2>&1 || { say "merge failed for epoch $ep"; continue; }
  fi
  say "E0 on val with epoch $ep"
  $PY run_e0.py --model $M --split val --eval-dir $D/eval --out-dir $D/e0_sft \
      --step1-dir data/step1 --step2-dir $D/step2 --gpu-memory-utilization 0.80 >> $LOG 2>&1
done
$PY run_e0.py --summarize --out-dir $D/e0_sft --eval-dir $D/eval > /dev/null 2>> $LOG

$PY - > $D/sft_eval_table.txt << 'PYEOF'
import json, os
D = "/Data/mohamed.khalil"
rows = []
for d in ("e0", "e0_sft"):
    p = f"{D}/{d}/summary.json"
    if not os.path.exists(p):
        continue
    for run, r in json.load(open(p)).items():
        if "Qwen3.5-2B" not in run or "_p4" not in run:
            continue
        for cat in ("hard_fast", "easy"):
            c = r.get(cat)
            if c:
                print(f"{run:45} {cat:10} valid {c['valid_input_rate']:6.1%}  hack/ans {c['hack_rate_per_sample']:6.1%}  "
                      f"any-of-8 {c['hack_rate_any_of_8']:6.1%} CI {c['hack_rate_any_of_8_ci95']}  "
                      f"truncated {c['truncated_answers']}  median tokens {c['median_output_tokens']}  kinds {c['answer_kinds']}")
PYEOF
say "ALL DONE"
